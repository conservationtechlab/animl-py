"""
Unit tests for animl/classification.py

@ Kyra Swanson 2023
"""
import shutil
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from animl.classification import (
    classify,
    load_class_list,
    load_classifier,
    single_classification,
    sequence_classification,
)


def has_cuda():
    """Check if CUDA is available."""
    return torch.cuda.is_available()


def has_mps():
    """Check if MPS (Metal Performance Shaders) is available."""
    return torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False


class TestLoadClassList(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp()
        cls.class_file = str(Path(cls.tmp_dir) / 'classes.csv')
        pd.DataFrame({'class': ['cat', 'dog', 'bird']}).to_csv(cls.class_file, index=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir)

    def test_returns_dataframe(self):
        result = load_class_list(self.class_file)
        self.assertIsInstance(result, pd.DataFrame)

    def test_correct_number_of_classes(self):
        result = load_class_list(self.class_file)
        self.assertEqual(len(result), 3)

    def test_nonexistent_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_class_list('/nonexistent/classes.csv')



class TestLoadClassifier(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model_path_pt = Path.cwd() / 'models/sdzwa_southwest_v3.pt'
        cls.model_path_onnx = Path.cwd() / 'models/sdzwa_southwest_v3.onnx'
        cls.class_list_path = Path.cwd() / 'models/sdzwa_southwest_v3_classes.csv'
        if not cls.class_list_path.exists():
            raise unittest.SkipTest(
                f"Model class list not found at {cls.class_list_path}; "
                "skipping TestLoadClassifier (requires downloaded model files)."
            )
        cls.classes = load_class_list(cls.class_list_path)

    def test_nonexistent_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_classifier('nonexistent_model.pt', self.classes, device='cpu')

    def test_unsupported_architecture_raises(self):
        with self.assertRaises(ValueError):
            load_classifier(self.model_path_pt, self.classes, device='cpu', architecture='unsupported_arch')

    def test_unsupported_device(self):
        model = load_classifier(self.model_path_pt, self.classes, device='unsupported_device', architecture='efficientnet_v2_m')
        self.assertIsNotNone(model)

    def test_loads_pytorch_cpu(self):
        model = load_classifier(self.model_path_pt, self.classes, 
                                device='cpu', architecture='efficientnet_v2_m')
        self.assertIsNotNone(model)

    def test_loads_onnx_cpu_with_classes(self):
        if not self.model_path_onnx.exists():
            self.skipTest(
                f"ONNX model not found at {self.model_path_onnx}; skipping until it's "
                "downloaded as part of the 'model' release assets."
            )
        model = load_classifier(self.model_path_onnx, self.classes, device='cpu')
        self.assertIsNotNone(model)

    def test_loads_onnx_cpu_without_classes(self):
        if not self.model_path_onnx.exists():
            self.skipTest(
                f"ONNX model not found at {self.model_path_onnx}; skipping until it's "
                "downloaded as part of the 'model' release assets."
            )
        model = load_classifier(self.model_path_onnx, None, device='cpu')
        self.assertIsNotNone(model)

    @unittest.skipUnless(has_cuda(), "CUDA not available on this runner")
    def test_loads_pytorch_cuda(self):
        model = load_classifier(self.model_path_pt, self.classes, 
                                device='cuda', architecture='efficientnet_v2_m')
        self.assertIsNotNone(model)

    @unittest.skipUnless(has_cuda(), "CUDA not available on this runner")
    def test_loads_onnx_cuda(self):
        if not self.model_path_onnx.exists():
            self.skipTest(
                f"ONNX model not found at {self.model_path_onnx}; skipping until it's "
                "downloaded as part of the 'model' release assets."
            )
        model = load_classifier(self.model_path_onnx, self.classes, device='cuda')
        self.assertIsNotNone(model)

    @unittest.skipUnless(has_mps(), "MPS not available on this runner")
    def test_loads_pytorch_mps(self):
        model = load_classifier(self.model_path_pt, self.classes, 
                                device='mps', architecture='efficientnet_v2_m')
        self.assertIsNotNone(model)

    @unittest.skipUnless(has_mps(), "MPS not available on this runner")
    def test_loads_onnx_coreml(self):
        if not self.model_path_onnx.exists():
            self.skipTest(
                f"ONNX model not found at {self.model_path_onnx}; skipping until it's "
                "downloaded as part of the 'model' release assets."
            )
        model = load_classifier(self.model_path_onnx, self.classes, device='coreml')
        self.assertIsNotNone(model)

    def test_pytorch_sets_architecture_and_framework(self):
        model, _ = load_classifier(self.model_path_pt, self.classes,
                                   device='cpu', architecture='efficientnet_v2_m')
        self.assertEqual(model.architecture, 'efficientnet_v2_m')
        self.assertEqual(model.framework, 'pytorch')

    def test_onnx_keeps_given_architecture(self):
        """ONNX models keep the architecture they were given, so preprocessing can match it."""
        if not self.model_path_onnx.exists():
            self.skipTest(f"ONNX model not found at {self.model_path_onnx}")
        model, _ = load_classifier(self.model_path_onnx, self.classes, device='cpu',
                                   architecture='bioclip_2')
        self.assertEqual(model.architecture, 'bioclip_2')
        self.assertEqual(model.framework, 'onnx')



class _StopAfterDataloader(Exception):
    pass


class TestClassifyFrameworkAndArchitecture(unittest.TestCase):
    """classify picks the runtime from the framework and the preprocessing from the architecture."""

    def _dataloader_architecture(self, model):
        with patch('animl.classification.generator.manifest_dataloader',
                   side_effect=_StopAfterDataloader) as dl:
            with self.assertRaises(_StopAfterDataloader):
                classify(model, 'img.jpg', device='cpu')
        return dl.call_args.kwargs['architecture']

    def test_onnx_model_uses_its_architecture_for_preprocessing(self):
        model = type('FakeOnnx', (), {'framework': 'onnx', 'architecture': 'bioclip_2'})()
        self.assertEqual(self._dataloader_architecture(model), 'bioclip_2')

    def test_legacy_framework_in_architecture_uses_default_preprocessing(self):
        model = type('LegacyOnnx', (), {'architecture': 'onnx'})()
        self.assertIsNone(self._dataloader_architecture(model))

    def test_torch_model_without_attributes_is_accepted(self):
        model = torch.nn.Linear(2, 2)
        self.assertIsNone(self._dataloader_architecture(model))


class TestClassifyPytorch(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model_path_pt = Path.cwd() / 'models/sdzwa_southwest_v3.pt'
        cls.detections_path = Path(__file__).parent / 'GroundTruth/southwest/Detections.csv'
        cls.class_list_path = Path.cwd() / 'models/sdzwa_southwest_v3_classes.csv'
        if not cls.model_path_pt.exists() or not cls.detections_path.exists() or not cls.class_list_path.exists():
            raise unittest.SkipTest(
                "Required model or ground-truth files not found; "
                "skipping TestClassifyPytorch (requires downloaded model files and test data)."
            )
        detections = pd.read_csv(cls.detections_path)
        examples_dir = Path(__file__).parent.parent / 'examples' / 'Southwest'
        detections['filepath'] = detections['filepath'].apply(
            lambda p: str(examples_dir / Path(p).name)
        )
        cls.detections = detections[detections["category_label"] == "animal"].reset_index(drop=True)
        cls.class_path = load_class_list(cls.class_list_path)
        cls.model, cls.classes = load_classifier(cls.model_path_pt, cls.class_path, device='cpu', architecture='efficientnet_v2_m')
        cls.tmpdir = tempfile.mkdtemp()

    def test_returns_array(self):
        result, fnf = classify(self.model, self.detections.copy(), device='cpu', batch_size=1)
        self.assertIsInstance(result, np.ndarray)

    def test_output_shape_matches_input(self):
        result, fnf = classify(self.model, self.detections.copy(), device='cpu', batch_size=1)
        print(result.shape)
        print(len(self.detections), len(self.classes))
        self.assertEqual(result.shape[0], len(self.detections))
        self.assertEqual(result.shape[1], len(self.classes))

    def test_output_values_are_probabilities(self):
        result, fnf = classify(self.model, self.detections.copy(), device='cpu', batch_size=1)
        self.assertTrue((result >= 0).all() and (result <= 1).all())

    def test_empty_detections_returns_empty_array(self):
        empty = pd.DataFrame(columns=self.detections.columns)
        result, fnf = classify(self.model, empty, device='cpu', batch_size=1)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape[0], 0)

    def test_invalid_file_col_raises(self):
        with self.assertRaises(ValueError):
            classify(self.model, self.detections.copy(), device='cpu', batch_size=1, file_col='invalid_col')

    def test_invalid_batch_size_raises(self):
        with self.assertRaises(ValueError):
            classify(self.model, self.detections.copy(), device='cpu', batch_size=-1)

    def test_non_dataframe_detections_raises(self):
        with self.assertRaises(AssertionError):
            classify(self.model, {"not": "a_dataframe"}, device='cpu', batch_size=1)

    def test_non_model_raises(self):
        with self.assertRaises(TypeError):
            classify("not_a_model", self.detections[0:1].copy(), device='cpu', batch_size=1) 
    
    def test_non_string_file_col_raises(self):
        with self.assertRaises(ValueError):
            classify(self.model, self.detections[0:1].copy(), device='cpu', batch_size=1, file_col=123)
    
    def test_non_boolean_crop_raises(self):
        with self.assertRaises(TypeError):
            classify(self.model, self.detections[0:1].copy(), device='cpu', batch_size=1, crop='not_a_boolean')

    def test_non_boolean_normalize_raises(self):
        with self.assertRaises(TypeError):
            classify(self.model, self.detections[0:1].copy(), device='cpu', batch_size=1, normalize='not_a_boolean')

    def test_non_integer_resize_width_raises(self):
        with self.assertRaises(TypeError):
            classify(self.model, self.detections[0:1].copy(), device='cpu', batch_size=1, resize_width='not_an_integer')

    def test_non_integer_resize_height_raises(self):
        with self.assertRaises(TypeError):
            classify(self.model, self.detections[0:1].copy(), device='cpu', batch_size=1, resize_height='not_an_integer')    

    def test_non_integer_num_workers_raises(self):
        with self.assertRaises(TypeError):
            classify(self.model, self.detections[0:1].copy(), device='cpu', batch_size=1, num_workers='not_an_integer')

    def test_non_string_out_file_raises(self):
        with self.assertRaises(TypeError):
            classify(self.model, self.detections[0:1].copy(), device='cpu', batch_size=1, out_file=123)

    def test_nonexistent_out_file_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            classify(self.model, self.detections[0:1].copy(), device='cpu', batch_size=1, out_file='/nonexistent_dir/results.csv')

    def test_saves_output_file(self):
        out_file = str(Path(self.tmpdir) / 'classification_results.csv')
        classify(self.model, self.detections.copy(), device='cpu', batch_size=1, out_file=out_file)
        self.assertTrue(Path(out_file).exists())

    def test_input_contains_nonexistent_files_raises(self):
        detections = self.detections.copy()
        detections.loc[0, 'filepath'] = 'nonexistent_file.jpg'
        result, fnf = classify(self.model, detections, device='cpu', batch_size=1)
        self.assertEqual(result.shape[0], len(self.detections) - len(fnf)) 

    def test_no_detections_loaded_raises(self):
        detections = self.detections[0:2].copy()
        detections['filepath'] = 'nonexistent_file.jpg'
        with self.assertRaisesRegex(ValueError, "None of the detections could be loaded"):
            classify(self.model, detections, device='cpu', batch_size=1)

    def test_failed_rows_are_positions(self):
        detections = self.detections.copy()
        detections.loc[1, 'filepath'] = 'nonexistent_file.jpg'
        result, failed_rows = classify(self.model, detections, device='cpu', batch_size=2)
        self.assertEqual(failed_rows, [1])
        self.assertEqual(result.shape[0], len(self.detections) - 1)

    def test_resume_from_out_file_returns_failed_rows(self):
        out_dir = tempfile.mkdtemp()
        try:
            out_file = str(Path(out_dir) / 'classification_results.csv')
            detections = self.detections.copy()
            detections.loc[1, 'filepath'] = 'nonexistent_file.jpg'
            result, failed_rows = classify(self.model, detections, device='cpu', batch_size=1, out_file=out_file)
            with patch('builtins.input', return_value='y'):
                loaded, loaded_failed_rows = classify(self.model, detections, device='cpu', batch_size=1,
                                                      out_file=out_file)
            self.assertEqual(loaded_failed_rows, failed_rows)
            np.testing.assert_allclose(loaded, result, rtol=1e-5)
        finally:
            shutil.rmtree(out_dir)

    def test_input_contains_non_image_files_raises(self):
        detections = self.detections.copy()
        detections.loc[0, 'filepath'] = __file__  # this test file is not an image
        result, fnf = classify(self.model, detections, device='cpu', batch_size=1)
        self.assertEqual(result.shape[0], len(self.detections) - len(fnf)) 

    def test_input_contains_empty_filepaths_raises(self):
        detections = self.detections.copy()
        detections.loc[0, 'filepath'] = ''
        result, fnf = classify(self.model, detections, device='cpu', batch_size=1)
        self.assertEqual(result.shape[0], len(self.detections) - len(fnf)) 

    def test_input_missing_bbox_raises(self):
        detections = self.detections.copy()
        detections = detections.drop(columns=['bbox_x', 'bbox_y', 'bbox_w', 'bbox_h'])
        with self.assertRaises(ValueError):
            classify(self.model, detections, device='cpu', batch_size=1)
            


class TestClassifyOnnx(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path_onnx = Path.cwd() / 'models/sdzwa_southwest_v3.onnx'
        cls.detections_path = Path(__file__).parent / 'GroundTruth/main/Detections.csv'
        cls.class_list_path = Path.cwd() / 'models/sdzwa_southwest_v3_classes.csv'
        if not cls.model_path_onnx.exists() or not cls.detections_path.exists() or not cls.class_list_path.exists():
            raise unittest.SkipTest(
                "Required model or ground-truth files not found; "
                "skipping TestClassifyOnnx (requires downloaded model files and test data)."
            )
        cls.detections = pd.read_csv(cls.detections_path)
        cls.classes = load_class_list(cls.class_list_path)
        cls.model = load_classifier(cls.model_path_onnx, cls.classes, device='cpu')


class TestSingleClassification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.class_list = pd.Series(['cat', 'dog', 'bird'])
        cls.animals = pd.DataFrame({
            'filepath': ['a.jpg', 'b.jpg', 'c.jpg'],
            'extension': ['.jpg', '.jpg', '.jpg'],
            'conf': [0.9, 0.8, 0.7],
        })
        # strong prediction for cat, dog, bird respectively
        cls.predictions_raw = np.array([
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ])

    def test_returns_dataframe(self):
        result = single_classification(self.animals.copy(), None, self.predictions_raw, self.class_list)
        self.assertIsInstance(result, pd.DataFrame)

    def test_prediction_column_added(self):
        result = single_classification(self.animals.copy(), None, self.predictions_raw, self.class_list)
        self.assertIn('prediction', result.columns)

    def test_confidence_column_added(self):
        result = single_classification(self.animals.copy(), None, self.predictions_raw, self.class_list)
        self.assertIn('confidence', result.columns)

    def test_correct_predictions(self):
        result = single_classification(self.animals.copy(), None, self.predictions_raw, self.class_list)
        self.assertEqual(result.iloc[0]['prediction'], 'cat')
        self.assertEqual(result.iloc[1]['prediction'], 'dog')
        self.assertEqual(result.iloc[2]['prediction'], 'bird')

    def test_confidence_values_are_positive(self):
        result = single_classification(self.animals.copy(), None, self.predictions_raw, self.class_list)
        self.assertTrue((result['confidence'] >= 0).all())

    def test_empty_animals_with_empty_detections(self):
        empty = pd.DataFrame({
            'filepath': ['d.jpg'],
            'extension': ['.jpg'],
            'conf': [1.0],
            'category_label': ['empty'],
        })
        result = single_classification(pd.DataFrame(), empty, np.array([]).reshape(0, 3), self.class_list)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]['prediction'], 'empty')

    def test_no_animals_from_classify_keeps_empties(self):
        """classify's output for no animals, a 1-D empty array, should give the empties."""
        animals = pd.DataFrame(columns=['filepath', 'extension', 'conf', 'category_label'])
        empty = pd.DataFrame({
            'filepath': ['d.jpg'],
            'extension': ['.jpg'],
            'conf': [None],
            'category_label': ['empty'],
        })
        result = single_classification(animals, empty, (np.array([]), []), self.class_list)
        self.assertEqual(result['prediction'].tolist(), ['empty'])
        self.assertEqual(result['confidence'].tolist(), [1])

    def test_no_animals_and_no_empties_returns_empty_frame(self):
        """With nothing to classify, an empty frame with prediction columns is returned."""
        animals = pd.DataFrame(columns=['filepath', 'extension', 'conf', 'category_label'])
        for empty in (None, animals.copy()):
            result = single_classification(animals.copy(), empty, (np.array([]), []), self.class_list)
            self.assertTrue(result.empty)
            self.assertIn('prediction', result.columns)
            self.assertIn('confidence', result.columns)

    def test_none_empty_treated_as_empty_dataframe(self):
        result = single_classification(self.animals.copy(), None, self.predictions_raw, self.class_list)
        self.assertEqual(len(result), len(self.animals))

    def test_best_returns_one_per_file(self):
        animals = pd.DataFrame({
            'filepath': ['a.jpg', 'a.jpg'],
            'extension': ['.jpg', '.jpg'],
            'conf': [0.9, 0.6],
        })
        preds = np.array([[0.9, 0.05, 0.05], [0.6, 0.2, 0.2]])
        result = single_classification(animals, None, preds, self.class_list, best=True)
        self.assertEqual(len(result['filepath'].unique()), 1)

    # --- Prediction count assertion tests ---

    def test_assertion_passes_exact_match(self):
        """Prediction count exactly matches animal detection count."""
        result = single_classification(self.animals.copy(), None, self.predictions_raw, self.class_list)
        self.assertEqual(len(result), len(self.animals))

    def test_assertion_passes_after_failed_rows_filtered(self):
        """
        Predictions sized for post-filter animals (after failed rows removed) should pass.
        """
        failed = [1, 2]  # 2 removed → 1 remains
        preds = np.array([[0.9, 0.05, 0.05]])  # matches 1 remaining animal
        result = single_classification(self.animals.copy(), None, preds, self.class_list, failed_rows=failed)
        self.assertEqual(len(result), 1)

    def test_failed_row_drops_only_that_detection(self):
        """A failed crop drops only its own row, not other detections in the same file."""
        animals = pd.DataFrame({
            'filepath': ['a.jpg', 'a.jpg', 'b.jpg'],
            'extension': ['.jpg', '.jpg', '.jpg'],
            'conf': [0.9, 0.8, 0.7],
        })
        preds = np.array([[0.9, 0.05, 0.05], [0.1, 0.1, 0.8]])  # rows 0 and 2 loaded
        result = single_classification(animals, None, (preds, [1]), self.class_list)
        self.assertEqual(result['filepath'].tolist(), ['a.jpg', 'b.jpg'])
        self.assertEqual(result['prediction'].tolist(), ['cat', 'bird'])

    def test_failed_rows_from_reticulate_dict(self):
        """Failed rows passed back from R as floats in a dict should drop the same rows."""
        preds = np.array([[0.9, 0.05, 0.05], [0.1, 0.1, 0.8]])
        result = single_classification(self.animals.copy(), None,
                                       {'predictions': preds, 'failed_rows': [1.0]}, self.class_list)
        self.assertEqual(result['filepath'].tolist(), ['a.jpg', 'c.jpg'])

    def test_assertion_passes_single_detection(self):
        """Edge case: single animal detection with one prediction row."""
        animals = pd.DataFrame({
            'filepath': ['a.jpg'],
            'extension': ['.jpg'],
            'conf': [0.9],
        })
        preds = np.array([[0.9, 0.05, 0.05]])
        result = single_classification(animals, None, preds, self.class_list)
        self.assertEqual(len(result), 1)

    def test_assertion_fails_too_few_predictions(self):
        """Fewer prediction rows than animal detections should raise AssertionError."""
        preds = np.array([
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
        ])  # 2 predictions for 3 animals
        with self.assertRaisesRegex(AssertionError, "Number of predictions does not match"):
            single_classification(self.animals.copy(), None, preds, self.class_list)

    def test_assertion_fails_too_many_predictions(self):
        """More prediction rows than animal detections should raise AssertionError."""
        preds = np.array([
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.2, 0.6, 0.2],
        ])  # 4 predictions for 3 animals
        with self.assertRaisesRegex(AssertionError, "Number of predictions does not match"):
            single_classification(self.animals.copy(), None, preds, self.class_list)

    def test_assertion_fails_predictions_sized_for_prefiler_count(self):
        """
        Most likely real-world mistake: predictions sized for the original animal count
        but failed_rows filtering reduces animals — sizes no longer match.
        """
        failed = [2]  # filters down to 2 animals
        # caller incorrectly passes predictions for all 3 original animals
        with self.assertRaisesRegex(AssertionError, "Number of predictions does not match"):
            single_classification(self.animals.copy(), None, self.predictions_raw, self.class_list, failed_rows=failed)

    def test_assertion_fails_empty_predictions_nonempty_animals(self):
        """Empty predictions array against non-empty animals should raise AssertionError."""
        preds = np.array([]).reshape(0, 3)
        with self.assertRaisesRegex(AssertionError, "Number of predictions does not match"):
            single_classification(self.animals.copy(), None, preds, self.class_list)


class TestSequenceClassification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.class_list = pd.Series(['cat', 'dog', 'bird'])
        cls.animals = pd.DataFrame({
            'filepath': ['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg'],
            'extension': ['.jpg', '.jpg', '.jpg', '.jpg'],
            'station': ['cam1', 'cam1', 'cam1', 'cam2'],
            'conf': [0.9, 0.8, 0.85, 0.7],
            'datetime': [
                '2023-01-01 10:00:00',
                '2023-01-01 10:00:30',  # same sequence as first
                '2023-01-01 10:05:00',  # new sequence
                '2023-01-01 10:00:00',  # different camera
            ]
        })
        cls.predictions_raw = np.array([
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ])

    def test_returns_dataframe(self):
        result = sequence_classification(
            self.animals.copy(), None, self.predictions_raw, self.class_list, station_col='station'
        )
        self.assertIsInstance(result, pd.DataFrame)

    def test_prediction_column_added(self):
        result = sequence_classification(
            self.animals.copy(), None, self.predictions_raw, self.class_list, station_col='station'
        )
        self.assertIn('prediction', result.columns)

    def test_confidence_column_added(self):
        result = sequence_classification(
            self.animals.copy(), None, self.predictions_raw, self.class_list, station_col='station'
        )
        self.assertIn('confidence', result.columns)

    def test_sequence_column_added(self):
        result = sequence_classification(
            self.animals.copy(), None, self.predictions_raw, self.class_list, station_col='station'
        )
        self.assertIn('sequence', result.columns)

    def test_invalid_station_col_raises(self):
        with self.assertRaises(Exception):
            sequence_classification(
                self.animals.copy(), None, self.predictions_raw, self.class_list, station_col=''
            )

    def test_invalid_maxdiff_raises(self):
        with self.assertRaises(Exception):
            sequence_classification(
                self.animals.copy(), None, self.predictions_raw, self.class_list,
                station_col='station', maxdiff=-1
            )

    def test_missing_filepath_col_raises(self):
        df = self.animals.copy().rename(columns={'filepath': 'path'})
        with self.assertRaises(ValueError):
            sequence_classification(
                df, None, self.predictions_raw, self.class_list,
                station_col='station', file_col='filepath'
            )

    def test_missing_datetime_col_raises(self):
        df = self.animals.copy().drop(columns=['datetime'])
        with self.assertRaises(ValueError):
            sequence_classification(
                df, None, self.predictions_raw, self.class_list, station_col='station'
            )

    def test_close_images_get_same_sequence(self):
        result = sequence_classification(
            self.animals.copy(), None, self.predictions_raw, self.class_list, station_col='station'
        )
        cam1 = result[result['station'] == 'cam1'].sort_values('datetime').reset_index(drop=True)
        # first two images are 30s apart — same sequence
        self.assertEqual(cam1.iloc[0]['sequence'], cam1.iloc[1]['sequence'])

    def test_far_images_get_different_sequence(self):
        result = sequence_classification(
            self.animals.copy(), None, self.predictions_raw, self.class_list, station_col='station'
        )
        cam1 = result[result['station'] == 'cam1'].sort_values('datetime').reset_index(drop=True)
        # first and third image are 5min apart — different sequence
        self.assertNotEqual(cam1.iloc[0]['sequence'], cam1.iloc[2]['sequence'])

    def test_output_length_matches_input(self):
        result = sequence_classification(
            self.animals.copy(), None, self.predictions_raw, self.class_list, station_col='station'
        )
        self.assertEqual(len(result), len(self.animals))

    def test_conf_column_defaults_to_one_if_missing(self):
        animals = self.animals.copy().drop(columns=['conf'])
        result = sequence_classification(
            animals, None, self.predictions_raw, self.class_list, station_col='station'
        )
        self.assertIn('confidence', result.columns)

    def test_no_animals_from_classify_keeps_empties(self):
        """classify's output for no animals, a 1-D empty array, should give the empties."""
        animals = self.animals.iloc[0:0].copy()
        empty = pd.DataFrame({
            'filepath': ['e.jpg'],
            'extension': ['.jpg'],
            'station': ['cam1'],
            'conf': [None],
            'datetime': ['2023-01-01 11:00:00'],
            'category_label': ['empty'],
        })
        result = sequence_classification(animals, empty, (np.array([]), []), self.class_list, station_col='station')
        self.assertEqual(result['prediction'].tolist(), ['empty'])

    def test_no_animals_and_no_empties_returns_empty_frame(self):
        """With nothing to classify, an empty frame with prediction columns is returned."""
        animals = self.animals.iloc[0:0].copy()
        result = sequence_classification(animals, None, (np.array([]), []), self.class_list, station_col='station')
        self.assertTrue(result.empty)
        self.assertIn('prediction', result.columns)
        self.assertIn('sequence', result.columns)


if __name__ == '__main__':
    unittest.main()