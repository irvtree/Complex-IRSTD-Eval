import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


prepare = load_module("prepare_flir_raw_variant", ROOT / "dynamic_range/tools/prepare_flir_raw_variant.py")
evaluate = load_module("evaluate_flir_raw_preprocess", ROOT / "dynamic_range/tools/evaluate_flir_raw_preprocess.py")


def method_args(method):
    return SimpleNamespace(
        method=method, low_percentile=1.0, high_percentile=99.0,
        guided_radius=2, guided_epsilon=0.0004, plateau_factor=4.0, detail_gain=2.0,
        gradient_alpha_percentile=90.0, gradient_beta=0.85,
        gradient_gain_min=0.25, gradient_gain_max=4.0, gradient_lambda=0.2,
        loc_block_size=8, loc_bias=256.0, loc_gaussian_sigma=2.0,
        loc_guided_radius=2, loc_guided_epsilon=0.0004, loc_global_bias=256.0,
        loc_brightness=128.0, loc_global_weight=0.5, loc_detail_gain=2.0,
        fieldscale_max_diff=100.0, fieldscale_min_diff=100.0,
        fieldscale_iteration=7, fieldscale_gamma=1.5, fieldscale_clahe=True,
        gamma_exponent=0.5, clahe_clip_limit=2.0, clahe_tile_grid_size=8,
    )


class PercentileLinearTests(unittest.TestCase):
    def test_clips_and_rounds_to_uint8(self):
        raw = np.arange(100, dtype=np.uint16).reshape(10, 10)
        mapped, stats = prepare.percentile_linear(raw, 10, 90)
        self.assertEqual(mapped.dtype, np.uint8)
        self.assertEqual(int(mapped.min()), 0)
        self.assertEqual(int(mapped.max()), 255)
        self.assertEqual(stats["fallback"], "none")
        self.assertTrue(np.all(mapped[raw <= 9] == 0))
        self.assertTrue(np.all(mapped[raw >= 90] == 255))

    def test_constant_image_falls_back_to_zero(self):
        mapped, stats = prepare.percentile_linear(np.full((3, 4), 17, dtype=np.uint16), 1, 99)
        self.assertTrue(np.all(mapped == 0))
        self.assertEqual(stats["fallback"], "constant_zero")

    def test_minmax_uses_exact_raw_range(self):
        raw = np.array([[100, 150], [200, 300]], dtype=np.uint16)
        mapped, stats = prepare.minmax_linear(raw)
        self.assertEqual(mapped.tolist(), [[0, 64], [128, 255]])
        self.assertEqual(stats["low_value"], 100.0)
        self.assertEqual(stats["high_value"], 300.0)

    def test_gamma_formula_is_explicit(self):
        raw = np.array([[0, 64], [128, 255]], dtype=np.uint16)
        mapped, stats = prepare.gamma_mapping(raw, 0.5)
        expected = np.rint(255.0 * np.sqrt(raw.astype(np.float64) / 255.0)).astype(np.uint8)
        self.assertTrue(np.array_equal(mapped, expected))
        self.assertEqual(stats["gamma_exponent"], 0.5)

    def test_clahe_is_deterministic_uint8(self):
        if importlib.util.find_spec("cv2") is None:
            self.skipTest("OpenCV is an optional runtime dependency")
        raw = np.tile(np.arange(64, dtype=np.uint16), (64, 1))
        first, stats = prepare.clahe_mapping(raw, 2.0, 8)
        second, _ = prepare.clahe_mapping(raw, 2.0, 8)
        self.assertEqual(first.dtype, np.uint8)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(stats["clahe_tile_grid_size"], 8)

    def test_non_finite_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            prepare.percentile_linear(np.array([[0.0, np.nan]]), 1, 99)

    def test_non_grayscale_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "2-D"):
            prepare.percentile_linear(np.zeros((2, 2, 3)), 1, 99)

    def test_three_literature_methods_are_deterministic_uint8(self):
        yy, xx = np.mgrid[:32, :40]
        raw = (6000 + 9 * xx + 5 * yy + 300 * ((xx - 20) ** 2 + (yy - 16) ** 2 < 9)).astype(np.uint16)
        for method in ("guided_filter_dde", "gradient_domain_zhang2014", "drce_loc_2023"):
            first, stats = prepare.process_image(raw, method_args(method))
            second, _ = prepare.process_image(raw, method_args(method))
            self.assertEqual(first.dtype, np.uint8, method)
            self.assertEqual(first.shape, raw.shape, method)
            self.assertTrue(np.array_equal(first, second), method)
            self.assertGreater(int(first.max()), int(first.min()), method)
            self.assertIn("runtime_ms", stats)

    def test_official_fieldscale_is_deterministic_uint8(self):
        if not prepare.FIELDSCALE_SOURCE.is_file():
            self.skipTest("official Fieldscale checkout has not been bootstrapped")
        yy, xx = np.mgrid[:32, :40]
        raw = (6000 + 9 * xx + 5 * yy + 500 * (xx > 20)).astype(np.uint16)
        first, stats = prepare.process_image(raw, method_args("fieldscale"))
        second, _ = prepare.process_image(raw, method_args("fieldscale"))
        self.assertEqual(first.dtype, np.uint8)
        self.assertEqual(first.shape, raw.shape)
        self.assertTrue(np.array_equal(first, second))
        self.assertGreater(int(first.max()), int(first.min()))
        self.assertEqual(stats["fallback"], "none")


class MetadataTests(unittest.TestCase):
    def test_annotation_extension_changes_without_mutating_source(self):
        source = {"images": [{"id": 7, "file_name": "folder/frame.jpg"}], "annotations": []}
        result = prepare.changed_extension(source)
        self.assertEqual(result["images"][0]["file_name"], "frame.png")
        self.assertEqual(source["images"][0]["file_name"], "folder/frame.jpg")

    def test_method_directory_name_is_stable(self):
        manifest = {"method": "percentile_linear", "parameters": {"low_percentile": 1.0, "high_percentile": 99.0}}
        self.assertEqual(evaluate.method_name(manifest), "percentile_p01_p99")

    def test_metric_columns_includes_per_class_ap(self):
        metrics = {"AP": 0.5, "per_class": {"person": {"category_id": 0, "AP": 0.4}}}
        self.assertEqual(evaluate.metric_columns(metrics), {"AP": 0.5, "AP_person": 0.4})

    def test_dqdetr_eval_does_not_require_train_split(self):
        command, _, _ = evaluate.model_command(
            "dqdetr", Path("/dataset"), Path("/checkpoint.pth"), Path("/output"), 2
        )
        self.assertIn("train_image_set=val", command)


if __name__ == "__main__":
    unittest.main()
