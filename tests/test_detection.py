"""
Unit tests for animl/detection.py

@ Kyra Swanson 2023
"""
import json
import pickle
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch

from animl.detection import (
    _convert_detections,
    _save_detection_checkpoint as save_detection_checkpoint,
    detect,
    get_animals,
    get_empty,
    parse_detections,
    load_detector,
)
from animl.model_architecture import MD_LABELS, MEGADETECTORv5_SIZE


# ---------------------------------------------------------------------------
# Device detection helpers
# ---------------------------------------------------------------------------

def has_cuda():
    """Check if CUDA is available."""
    return torch.cuda.is_available()


def has_mps():
    """Check if MPS (Metal Performance Shaders) is available."""
    return torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False


def get_available_devices():
    """Return list of available device strings for testing."""
    devices = ['cpu']
    if has_cuda():
        devices.append('cuda')
    if has_mps():
        devices.append('mps')
    return devices


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _raw_v5(boxes_per_image, n_anchors=20, n_classes=3):
    """Build raw YOLOv5-style pytorch output [batch, anchors, 5 + n_classes].

    Args:
        boxes_per_image (list): one list per image of (cx, cy, w, h, class, score) tuples
        n_anchors (int): number of anchor rows; rows past the given boxes stay zero
        n_classes (int): number of class columns

    Returns:
        torch.Tensor: raw output, with score as objectness and 1.0 for the box's class
    """
    raw = torch.zeros(len(boxes_per_image), n_anchors, 5 + n_classes)
    for image_index, boxes in enumerate(boxes_per_image):
        for anchor, (center_x, center_y, width, height, class_id, score) in enumerate(boxes):
            raw[image_index, anchor, :4] = torch.tensor([center_x, center_y, width, height])
            raw[image_index, anchor, 4] = score
            raw[image_index, anchor, 5 + class_id] = 1.0
    return raw


def _make_image_tensor(h=640, w=640, batch=1):
    """Return a (batch, 3, h, w) float tensor."""
    return torch.zeros(batch, 3, h, w)

def _make_detection_result(filepath='a.jpg', frame=0, max_conf=0.9, detections=None):
    """Return a single result dict as produced by detect()."""
    if detections is None:
        detections = [{
            'bbox_x': 0.1, 'bbox_y': 0.1,
            'bbox_w': 0.2, 'bbox_h': 0.3,
            'conf': 0.9, 'category': 1,
            'category_label': 'animal',
        }]
    return {
        'filepath': filepath,
        'frame': frame,
        'max_detection_conf': max_conf,
        'detections': detections,
    }


# ---------------------------------------------------------------------------
# load_detector
# ---------------------------------------------------------------------------
class TestLoadDetector(unittest.TestCase):

    def _assert_loads_on(self, mock_torch_load, device):
        """
        The checkpoint is always loaded on cpu (it can hold float64 tensors, which MPS
        does not support), then the float32 model is moved to the requested device.
        """
        checkpoint = MagicMock()
        mock_torch_load.return_value = checkpoint
        with tempfile.NamedTemporaryFile(suffix='.pt') as f:
            load_detector(f.name, 'MDV5', device=device)
        mock_torch_load.assert_called_once()
        self.assertEqual(str(mock_torch_load.call_args[1].get('map_location')), 'cpu')
        model = checkpoint.__getitem__.return_value.float.return_value.fuse.return_value.eval.return_value
        model.to.assert_called_once()
        self.assertEqual(str(model.to.call_args[0][0]), device)

    def test_nonexistent_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_detector('/nonexistent/model.pt', 'MDV5')

    def test_unsupported_model_type_returns_none(self):
        with tempfile.NamedTemporaryFile(suffix='.pt') as f:
            result = load_detector(f.name, 'UNSUPPORTED')
            self.assertIsNone(result)

    @patch('animl.detection.torch.load')
    def test_loads_on_cpu(self, mock_torch_load):
        """Test that load_detector loads the checkpoint on cpu and moves the model to cpu."""
        self._assert_loads_on(mock_torch_load, 'cpu')

    @unittest.skipUnless(has_cuda(), "CUDA not available on this runner")
    @patch('animl.detection.torch.load')
    def test_loads_on_cuda(self, mock_torch_load):
        """Test that load_detector loads the checkpoint on cpu and moves the model to CUDA."""
        self._assert_loads_on(mock_torch_load, 'cuda')

    @unittest.skipUnless(has_mps(), "MPS not available on this runner")
    @patch('animl.detection.torch.load')
    def test_loads_on_mps(self, mock_torch_load):
        """Test that load_detector loads the checkpoint on cpu and moves the model to MPS."""
        self._assert_loads_on(mock_torch_load, 'mps')


class TestDetectMDv5(unittest.TestCase):
    """
    End-to-end smoke test against a real, downloaded MegaDetector v5a
    checkpoint, mirrored to the animl-py 'megadetector' GitHub release and
    fetched in CI via `gh release download`, the same pattern used for the
    classifier assets under the 'model' release. This redistribution is
    fine specifically for MDv5 -- unlike MiewID, the maintainers' own model
    card states "no restrictions are placed on the use of the model by the
    MegaDetector developers", and the weights are already hosted publicly
    for direct download at https://github.com/agentmorris/MegaDetector/releases.
    animl-py also ships animl.models.download.download_model, pointed at
    that original source, as an alternative way to fetch this file locally.
    """

    @classmethod
    def setUpClass(cls):
        cls.model_path = Path.cwd() / 'models' / 'md_v5a.0.0.pt'
        if not cls.model_path.exists():
            raise unittest.SkipTest(
                f"MegaDetector v5a not found at {cls.model_path}; skipping TestDetectMDv5. "
                "Download it with: gh release download megadetector --repo "
                "conservationtechlab/animl-py --dir models --pattern 'md_v5a.0.0.pt'"
            )
        examples_dir = Path(__file__).parent.parent / 'examples' / 'Southwest'
        images = sorted(examples_dir.glob('*.JPG'))
        if not images:
            raise unittest.SkipTest(f"No example images found under {examples_dir}")
        cls.image_path = str(images[0])

    def test_loads_real_checkpoint_cpu(self):
        detector = load_detector(str(self.model_path), 'mdv5', device='cpu')
        self.assertIsNotNone(detector)

    def test_detect_single_image_returns_list_of_dicts_cpu(self):
        detector = load_detector(str(self.model_path), 'mdv5', device='cpu')
        results = detect(detector, self.image_path,
                         resize_width=MEGADETECTORv5_SIZE, resize_height=MEGADETECTORv5_SIZE,
                         device='cpu')
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIn('filepath', result)
        self.assertIn('detections', result)
        self.assertIsInstance(result['detections'], list)
        for det in result['detections']:
            self.assertIn('category_label', det)
            self.assertIn(det['category_label'], MD_LABELS.values())
            for key in ('bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'conf'):
                self.assertIn(key, det)

    @unittest.skipUnless(has_cuda(), "CUDA not available on this runner")
    def test_loads_real_checkpoint_cuda(self):
        detector = load_detector(str(self.model_path), 'mdv5', device='cuda')
        self.assertIsNotNone(detector)

    @unittest.skipUnless(has_cuda(), "CUDA not available on this runner")
    def test_detect_single_image_returns_list_of_dicts_cuda(self):
        detector = load_detector(str(self.model_path), 'mdv5', device='cuda')
        results = detect(detector, self.image_path,
                         resize_width=MEGADETECTORv5_SIZE, resize_height=MEGADETECTORv5_SIZE,
                         device='cuda')
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIn('filepath', result)
        self.assertIn('detections', result)

    @unittest.skipUnless(has_mps(), "MPS not available on this runner")
    def test_loads_real_checkpoint_mps(self):
        detector = load_detector(str(self.model_path), 'mdv5', device='mps')
        self.assertIsNotNone(detector)

    @unittest.skipUnless(has_mps(), "MPS not available on this runner")
    def test_detect_single_image_returns_list_of_dicts_mps(self):
        detector = load_detector(str(self.model_path), 'mdv5', device='mps')
        results = detect(detector, self.image_path,
                         resize_width=MEGADETECTORv5_SIZE, resize_height=MEGADETECTORv5_SIZE,
                         device='mps')
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIn('filepath', result)
        self.assertIn('detections', result)


class TestResumeFromCheckpoint(unittest.TestCase):
    """detect() resumes from a checkpoint under either the 'images' or 'detections' key."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.files = ['a.jpg', 'b.jpg']
        self.results = [_make_detection_result(filepath=f) for f in self.files]

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)

    def _resume(self, key):
        path = str(Path(self.tmp_dir) / 'checkpoint.json')
        with open(path, 'w') as f:
            json.dump({key: self.results}, f)
        # the checkpoint covers every image, so detect returns before touching the model;
        # answer 'y' to the load-checkpoint prompt
        with patch('builtins.input', return_value='y'):
            return detect(MagicMock(), self.files, MEGADETECTORv5_SIZE, MEGADETECTORv5_SIZE,
                          checkpoint_path=path)

    def test_resume_from_images_key(self):
        detections, failed_files = self._resume('images')
        self.assertEqual(detections, self.results)
        self.assertEqual(failed_files, [])

    def test_resume_from_detections_key(self):
        detections, failed_files = self._resume('detections')
        self.assertEqual(detections, self.results)
        self.assertEqual(failed_files, [])


class TestSaveDetectionCheckpoint(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir)

    def test_creates_checkpoint_file(self):
        path = str(Path(self.tmp_dir) / 'checkpoint.json')
        save_detection_checkpoint(path, [{'image': 'a.jpg'}])
        self.assertTrue(Path(path).exists())

    def test_checkpoint_contains_images_key(self):
        path = str(Path(self.tmp_dir) / 'checkpoint2.json')
        results = [{'image': 'a.jpg', 'detections': []}]
        save_detection_checkpoint(path, results)
        with open(path) as f:
            data = json.load(f)
        self.assertIn('images', data)
        self.assertEqual(data['images'], results)

    def test_overwrites_existing_checkpoint(self):
        path = str(Path(self.tmp_dir) / 'checkpoint3.json')
        save_detection_checkpoint(path, [{'image': 'a.jpg'}])
        save_detection_checkpoint(path, [{'image': 'b.jpg'}])
        with open(path) as f:
            data = json.load(f)
        self.assertEqual(data['images'][0]['image'], 'b.jpg')

    def test_none_path_raises(self):
        with self.assertRaises(AssertionError):
            save_detection_checkpoint(None, [])

# ---------------------------------------------------------------------------
# _convert_detections (pytorch YOLOv6+ Results)
# ---------------------------------------------------------------------------

def _make_results(boxes):
    """Build a fake Ultralytics Results object, as pytorch v6+ predict() returns per image.

    Args:
        boxes (list): (x1, y1, x2, y2, conf, class) tuples, coordinates relative to the image

    Returns:
        MagicMock: object with boxes.xyxyn, boxes.conf and boxes.cls tensors
    """
    rows = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6)
    results = MagicMock()
    results.boxes.xyxyn = rows[:, :4]
    results.boxes.conf = rows[:, 4]
    results.boxes.cls = rows[:, 5]
    return results


class TestConvertPytorchYoloDetections(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.batch = [_make_image_tensor(), ['a.jpg'], [0], np.array([[480, 640]])]

    def _make_pred(self, num_detections=2, conf_val=0.9):
        """Build one image's fake Results with boxes from (0, 0) to (0.5, 0.5).

        Args:
            num_detections (int): number of boxes
            conf_val (float): confidence of every box

        Returns:
            MagicMock: fake Results object
        """
        return _make_results([(0, 0, 0.5, 0.5, conf_val, 0)] * num_detections)

    def test_returns_list(self):
        preds = [self._make_pred()]
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolo')
        self.assertIsInstance(result, list)

    def test_result_length_matches_input(self):
        preds = [self._make_pred()]
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolo')
        self.assertEqual(len(result), 1)

    def test_result_has_required_keys(self):
        preds = [self._make_pred()]
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolo')
        for key in ('filepath', 'frame', 'max_detection_conf', 'detections'):
            self.assertIn(key, result[0])

    def test_no_detections_returns_empty_list(self):
        preds = [_make_results([])]
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolo')
        self.assertEqual(result[0]['detections'], [])
        self.assertIsNone(result[0]['max_detection_conf'])

    def test_detection_keys_present(self):
        preds = [self._make_pred(num_detections=1)]
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolo')
        for key in ('bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'conf', 'category'):
            self.assertIn(key, result[0]['detections'][0])

    def test_relative_boxes_not_renormalized(self):
        """Results boxes are already relative, so a half-image box stays 0.5 wide."""
        preds = [self._make_pred(num_detections=1)]
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolo')
        self.assertAlmostEqual(result[0]['detections'][0]['bbox_w'], 0.5, places=4)

    def test_filepath_preserved(self):
        batch = [_make_image_tensor(), ['my_image.jpg'], [0], np.array([[480, 640]])]
        preds = [self._make_pred()]
        result = _convert_detections(preds, batch, letterbox=False, model_type='yolo')
        self.assertEqual(result[0]['filepath'], 'my_image.jpg')

    def test_category_is_zero_indexed(self):
        """Plain yolo categories are passed through as-is (0-indexed, not incremented)."""
        preds = [self._make_pred(num_detections=1)]
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolo')
        self.assertEqual(result[0]['detections'][0]['category'], 0)

    def test_md_type_category_is_one_indexed(self):
        """MegaDetector v6+ categories are incremented by 1."""
        preds = [self._make_pred(num_detections=1)]
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='mdv1000-sorrel')
        self.assertEqual(result[0]['detections'][0]['category'], 1)

    def test_multiple_images(self):
        tensors = _make_image_tensor(batch=2)
        paths = ['a.jpg', 'b.jpg']
        frames = [0, 0]
        sizes = np.array([[480, 640], [480, 640]])
        batch = [tensors, paths, frames, sizes]
        preds = [self._make_pred(), self._make_pred()]
        result = _convert_detections(preds, batch, letterbox=False, model_type='yolo')
        self.assertEqual(len(result), 2)


# ---------------------------------------------------------------------------
# _convert_detections (YOLO model types)
# ---------------------------------------------------------------------------

class TestConvertYoloDetections(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.image_tensors = _make_image_tensor().numpy()
        cls.image_paths = ['a.jpg']
        cls.image_frames = np.array([0])
        cls.image_sizes = np.array([[480, 640]])
        cls.batch = [cls.image_tensors, cls.image_paths, cls.image_frames, cls.image_sizes]

    def _make_yolov5_pred(self, num_detections=2, conf_val=0.9):
        """Fake raw YOLOv5 output for one image, boxes spanning pixels (0, 0) to (320, 240).

        Args:
            num_detections (int): number of boxes; each gets its own class so NMS keeps them all
            conf_val (float): objectness score of every box

        Returns:
            torch.Tensor: raw output [1, anchors, 5 + n_classes]
        """
        return _raw_v5([[(160, 120, 320, 240, class_id, conf_val) for class_id in range(num_detections)]])

    def test_returns_list(self):
        preds = self._make_yolov5_pred()
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolov5')
        self.assertIsInstance(result, list)

    def test_result_has_required_keys(self):
        preds = self._make_yolov5_pred()
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolov5')
        for key in ('filepath', 'frame', 'max_detection_conf', 'detections'):
            self.assertIn(key, result[0])

    def test_nms_runs_on_raw_pytorch_output(self):
        """Raw pytorch output goes through NMS: two boxes survive, an identical duplicate does not."""
        preds = _raw_v5([[(160, 120, 320, 240, 0, 0.9),
                          (160, 120, 320, 240, 0, 0.8),
                          (160, 120, 320, 240, 1, 0.7)]])
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolov5')
        self.assertEqual(len(result[0]['detections']), 2)
        self.assertAlmostEqual(result[0]['detections'][0]['bbox_w'], 0.5, places=4)

    def test_no_detections_returns_empty_list(self):
        preds = _raw_v5([[]])
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolov5')
        self.assertEqual(result[0]['detections'], [])

    def test_unsupported_model_type_raises(self):
        preds = self._make_yolov5_pred()
        with self.assertRaises(ValueError):
            _convert_detections(preds, self.batch, letterbox=False, model_type='UNKNOWN')

    def test_filepath_preserved(self):
        preds = self._make_yolov5_pred()
        batch = [self.image_tensors, ['my_img.jpg'], self.image_frames, self.image_sizes]
        result = _convert_detections(preds, batch, letterbox=False, model_type='yolov5')
        self.assertEqual(result[0]['filepath'], 'my_img.jpg')

    def test_detection_bbox_values_are_floats(self):
        preds = self._make_yolov5_pred(num_detections=1)
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='yolov5')
        if result[0]['detections']:
            det = result[0]['detections'][0]
            for key in ('bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'conf'):
                self.assertIsInstance(det[key], float)

    def test_category_is_one_indexed(self):
        """MegaDetector (mdv5) categories are incremented by 1; plain yolov5 is not."""
        preds = self._make_yolov5_pred(num_detections=1)
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='mdv5')
        if result[0]['detections']:
            self.assertEqual(result[0]['detections'][0]['category'], 1)

    def test_mdv5_alias_works(self):
        preds = self._make_yolov5_pred()
        result = _convert_detections(preds, self.batch, letterbox=False, model_type='mdv5')
        self.assertIsInstance(result, list)


# ---------------------------------------------------------------------------
# parse_detections
# ---------------------------------------------------------------------------

class TestParseDetections(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.results_with_detections = [
            _make_detection_result('a.jpg', detections=[
                {'bbox_x': 0.1, 'bbox_y': 0.1, 'bbox_w': 0.2, 'bbox_h': 0.3, 'conf': 0.9, 'category': 1, 'category_label': 'animal'}
            ]),
            _make_detection_result('b.jpg', detections=[
                {'bbox_x': 0.2, 'bbox_y': 0.2, 'bbox_w': 0.1, 'bbox_h': 0.1, 'conf': 0.5, 'category': 1, 'category_label': 'animal'}
            ]),
        ]
        cls.results_no_detections = [
            _make_detection_result('c.jpg', max_conf=0.0, detections=[]),
        ]
        cls.results_mixed = cls.results_with_detections + cls.results_no_detections

    def test_returns_dataframe(self):
        result = parse_detections(self.results_with_detections)
        self.assertIsInstance(result, pd.DataFrame)

    def test_required_columns_present(self):
        result = parse_detections(self.results_with_detections)
        for col in ('filepath', 'frame', 'max_detection_conf', 'category', 'conf',
                    'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h'):
            self.assertIn(col, result.columns)

    def test_one_row_per_detection(self):
        result = parse_detections(self.results_with_detections)
        self.assertEqual(len(result), 2)

    def test_empty_detections_produces_row_with_none_conf(self):
        result = parse_detections(self.results_no_detections)
        self.assertEqual(len(result), 1)
        self.assertIsNone(result.iloc[0]['conf'])

    def test_mixed_results_correct_length(self):
        result = parse_detections(self.results_mixed)
        self.assertEqual(len(result), 3)

    def test_non_list_input_raises(self):
        with self.assertRaises(TypeError):
            parse_detections("not a list")

    def test_empty_list_returns_empty_frame(self):
        """An empty list (e.g. every image unreadable) used to raise an AssertionError"""
        result = parse_detections([])
        self.assertTrue(result.empty)
        self.assertTrue({'filepath', 'frame', 'category_label', 'conf', 'bbox_x'}.issubset(result.columns))
        self.assertTrue(get_animals(result).empty)
        self.assertTrue(get_empty(result).empty)

    def test_empty_list_merged_onto_manifest(self):
        manifest = pd.DataFrame({'filepath': ['a.jpg', 'b.jpg'], 'frame': [0, 0]})
        result = parse_detections(([], ['a.jpg', 'b.jpg']), manifest=manifest)
        self.assertEqual(result['filepath'].tolist(), ['a.jpg', 'b.jpg'])
        self.assertTrue(result['conf'].isna().all())

    def test_confidence_threshold_filters_detections(self):
        result = parse_detections(self.results_with_detections, threshold=0.6)
        # only the 0.9 conf detection should pass
        self.assertEqual(len(result), 1)
        self.assertGreater(result.iloc[0]['conf'], 0.6)

    def test_bbox_values_clipped_between_0_and_1(self):
        results = [_make_detection_result('a.jpg', detections=[
            {'bbox_x': -0.1, 'bbox_y': 1.5, 'bbox_w': 0.2, 'bbox_h': 0.3, 'conf': 0.9, 'category': 1, 'category_label': 'animal'}
        ])]
        result = parse_detections(results)
        self.assertGreaterEqual(result.iloc[0]['bbox_x'], 0.0)
        self.assertLessEqual(result.iloc[0]['bbox_y'], 1.0)

    def test_merge_with_manifest(self):
        manifest = pd.DataFrame({
            'filepath': ['a.jpg', 'b.jpg'],
            'frame': [0, 0],
            'station': ['cam1', 'cam2'],
        })
        result = parse_detections(self.results_with_detections, manifest=manifest)
        self.assertIn('station', result.columns)
        self.assertEqual(len(result), 2)

    def test_merge_with_invalid_file_col_raises(self):
        manifest = pd.DataFrame({'path': ['a.jpg'], 'frame': [0]})
        with self.assertRaises(ValueError):
            parse_detections(self.results_with_detections, manifest=manifest, file_col='filepath')

    def test_saves_to_out_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_file = str(Path(tmp) / 'detections.csv')
            with patch('animl.file_management.check_file', return_value=False):
                parse_detections(self.results_with_detections, out_file=out_file)
            self.assertTrue(Path(out_file).exists())

    def test_filepath_column_values_correct(self):
        result = parse_detections(self.results_with_detections)
        self.assertIn('a.jpg', result['filepath'].values)
        self.assertIn('b.jpg', result['filepath'].values)


# ---------------------------------------------------------------------------
# category_map in _convert_detections
# ---------------------------------------------------------------------------

class TestCategoryMapConvertDetections(unittest.TestCase):
    """Tests that _convert_detections applies category_map to set category_label."""

    @classmethod
    def setUpClass(cls):
        cls.batch = [_make_image_tensor(), ['a.jpg'], [0], np.array([[480, 640]])]

    def _make_pred(self, class_id=0, conf_val=0.9):
        """Return raw YOLOv5 output for one image with a single detection.

        Args:
            class_id (int): class of the detection; 100 class columns leave room for out-of-map IDs
            conf_val (float): objectness score of the detection

        Returns:
            torch.Tensor: raw output [1, 200, 5 + 100]
        """
        # anchors must outnumber columns or the shape check reads the output as transposed
        return _raw_v5([[(160, 120, 320, 240, class_id, conf_val)]], n_anchors=200, n_classes=100)

    def test_custom_category_map_label_applied(self):
        """A custom category_map should produce the matching category_label."""
        custom_map = {0: 'cat', 1: 'dog', 2: 'bird'}
        pred = self._make_pred(class_id=1)
        result = _convert_detections(pred, self.batch, letterbox=False,
                                     model_type='yolov5', category_map=custom_map)
        self.assertEqual(result[0]['detections'][0]['category_label'], 'dog')

    def test_custom_category_map_all_labels(self):
        """Each category ID is mapped to the correct label."""
        custom_map = {0: 'lion', 1: 'elephant', 2: 'giraffe'}
        for class_id, expected_label in custom_map.items():
            pred = self._make_pred(class_id=class_id)
            result = _convert_detections(pred, self.batch, letterbox=False,
                                         model_type='yolov5', category_map=custom_map)
            self.assertEqual(result[0]['detections'][0]['category_label'], expected_label,
                             f"category_label for class_id={class_id} should be '{expected_label}'")

    def test_unknown_category_id_returns_unknown(self):
        """A category ID absent from the map should produce 'unknown'."""
        custom_map = {0: 'cat'}
        pred = self._make_pred(class_id=99)
        result = _convert_detections(pred, self.batch, letterbox=False,
                                     model_type='yolov5', category_map=custom_map)
        self.assertEqual(result[0]['detections'][0]['category_label'], 'unknown')

    def test_none_category_map_falls_back_to_md_labels(self):
        """category_map=None should fall back to MD_LABELS."""
        # MD models increment category by 1; plain yolov5 does not — use mdv5 so category becomes 1 -> 'animal'
        image_tensors = _make_image_tensor().numpy()
        batch = [image_tensors, ['a.jpg'], np.array([0]), np.array([[480, 640]])]
        # class 0; mdv5 adds 1 -> category 1 -> MD_LABELS[1] = 'animal'
        pred = _raw_v5([[(160, 120, 320, 240, 0, 0.9)]])
        result = _convert_detections(pred, batch, letterbox=False,
                                     model_type='mdv5', category_map=None)
        self.assertEqual(result[0]['detections'][0]['category_label'], MD_LABELS[1])

    def test_default_md_labels_used_when_no_map_provided(self):
        """Default category_map=MD_LABELS produces correct MD labels for mdv5."""
        image_tensors = _make_image_tensor().numpy()
        batch = [image_tensors, ['a.jpg'], np.array([0]), np.array([[480, 640]])]
        # class 1; mdv5 adds 1 -> category 2 -> MD_LABELS[2] = 'human'
        pred = _raw_v5([[(160, 120, 320, 240, 1, 0.9)]])
        result = _convert_detections(pred, batch, letterbox=False,
                                     model_type='mdv5', category_map=MD_LABELS)
        self.assertEqual(result[0]['detections'][0]['category_label'], 'human')


# ---------------------------------------------------------------------------
# category_map passed through detect()
# ---------------------------------------------------------------------------

class TestDetectCategoryMap(unittest.TestCase):
    """Tests that detect() forwards category_map to _convert_detections."""

    def _make_fake_batch(self):
        """Return a fake batch tuple as produced by image_to_tensor."""
        tensor = _make_image_tensor()
        return (tensor, ['fake.jpg'], [0], np.array([[640, 640]]))

    def _make_fake_pred(self):
        """Return a single-detection ONNX-style array (category 0, conf 0.9)."""
        pred = np.zeros((1, 6), dtype=np.float32)
        pred[0, 2] = 0.5
        pred[0, 3] = 0.5
        pred[0, 4] = 0.9
        pred[0, 5] = 0
        return pred

    @patch('animl.detection._convert_detections')
    @patch('animl.detection.image_to_tensor')
    def test_custom_category_map_forwarded_to_convert_detections(
            self, mock_image_to_tensor, mock_convert):
        """detect() must pass the caller-supplied category_map to _convert_detections."""
        fake_batch = self._make_fake_batch()
        mock_image_to_tensor.return_value = fake_batch
        mock_convert.return_value = [{'filepath': 'fake.jpg', 'frame': 0,
                                      'max_detection_conf': 0.9,
                                      'detections': [{'category': 0,
                                                       'category_label': 'fox',
                                                       'conf': 0.9,
                                                       'bbox_x': 0.0, 'bbox_y': 0.0,
                                                       'bbox_w': 0.5, 'bbox_h': 0.5}]}]

        custom_map = {0: 'fox', 1: 'rabbit'}

        # Build a minimal fake detector (onnx path is simplest to mock)
        detector = MagicMock()
        detector.model_type = 'onnx'
        detector.framework = 'onnx'
        detector.get_inputs.return_value = [MagicMock(name='input')]
        # ONNX sessions return [batch, n, 6]
        detector.run.return_value = [self._make_fake_pred()[None]]

        with patch('animl.detection.get_onnx_device', return_value=['CPUExecutionProvider']):
            detect(detector, 'fake.jpg', resize_width=640, resize_height=640,
                   letterbox=False, category_map=custom_map, device='cpu')

        mock_convert.assert_called_once()
        _, call_kwargs = mock_convert.call_args
        # _convert_detections signature: (predictions, batch, letterbox, model_type, category_map)
        # category_map is at index 4 (the 5th positional argument)
        call_args_pos = mock_convert.call_args[0]
        passed_map = call_args_pos[4] if len(call_args_pos) > 4 else call_kwargs.get('category_map')
        self.assertEqual(passed_map, custom_map)

    @patch('animl.detection._convert_detections')
    @patch('animl.detection.image_to_tensor')
    def test_category_label_reflects_custom_map_in_detect_output(
            self, mock_image_to_tensor, mock_convert):
        """detect() output should contain category_label from the custom map."""
        fake_batch = self._make_fake_batch()
        mock_image_to_tensor.return_value = fake_batch

        custom_map = {0: 'wolf'}
        expected_label = 'wolf'
        mock_convert.return_value = [{'filepath': 'fake.jpg', 'frame': 0,
                                      'max_detection_conf': 0.9,
                                      'detections': [{'category': 0,
                                                       'category_label': expected_label,
                                                       'conf': 0.9,
                                                       'bbox_x': 0.0, 'bbox_y': 0.0,
                                                       'bbox_w': 0.5, 'bbox_h': 0.5}]}]

        detector = MagicMock()
        detector.model_type = 'onnx'
        detector.framework = 'onnx'
        detector.get_inputs.return_value = [MagicMock(name='input')]
        # ONNX sessions return [batch, n, 6]
        detector.run.return_value = [self._make_fake_pred()[None]]

        with patch('animl.detection.get_onnx_device', return_value=['CPUExecutionProvider']):
            results = detect(detector, 'fake.jpg', resize_width=640, resize_height=640,
                             letterbox=False, category_map=custom_map, device='cpu')

        self.assertEqual(results[0]['detections'][0]['category_label'], expected_label)


# ---------------------------------------------------------------------------
# ONNX post-processing (raw MegaDetector / YOLO exports)
# ---------------------------------------------------------------------------

def _raw_v1000(boxes_per_image, n_anchors=50, n_classes=3):
    """Build raw YOLOv8-style output [batch, 4 + n_classes, anchors].
    boxes_per_image: list (one per image) of (cx, cy, w, h, class, score) tuples."""
    raw = np.zeros((len(boxes_per_image), 4 + n_classes, n_anchors), dtype=np.float32)
    for b, boxes in enumerate(boxes_per_image):
        for a, (cx, cy, w, h, cls, score) in enumerate(boxes):
            raw[b, :4, a] = (cx, cy, w, h)
            raw[b, 4 + cls, a] = score
    return raw


class TestConvertRawOnnxDetections(unittest.TestCase):
    """_convert_detections runs NMS on raw output from ONNX exports."""

    def _batch(self, n=1):
        sizes = np.array([[640, 640]] * n)
        return [_make_image_tensor(batch=n), [f'{i}.jpg' for i in range(n)], [0] * n, sizes]

    def _convert(self, raw, model_type, confidence_threshold=0.1):
        return _convert_detections(raw, self._batch(len(raw)), letterbox=False, model_type=model_type,
                                   framework='onnx', confidence_threshold=confidence_threshold)

    def test_v1000_every_image_in_batch_gets_detections(self):
        raw = _raw_v1000([[(100, 100, 40, 40, 0, 0.9)],
                          [(320, 320, 64, 64, 1, 0.8)]])
        result = self._convert(raw, 'mdv1000-sorrel')
        self.assertEqual(len(result[0]['detections']), 1)
        det = result[1]['detections'][0]
        self.assertEqual(det['category'], 2)  # MD categories are shifted by 1
        self.assertEqual(det['category_label'], 'human')
        self.assertAlmostEqual(det['conf'], 0.8, places=4)
        self.assertAlmostEqual(det['bbox_x'], 0.45, places=4)
        self.assertAlmostEqual(det['bbox_w'], 0.1, places=4)

    def test_v1000_confidence_threshold_applied(self):
        raw = _raw_v1000([[(100, 100, 40, 40, 0, 0.9), (400, 400, 40, 40, 0, 0.05)]])
        result = self._convert(raw, 'mdv1000-sorrel')
        self.assertEqual(len(result[0]['detections']), 1)

    def test_v1000_nms_uses_iou_0_7(self):
        # two same-class boxes at IoU 0.6 are both kept; an identical box is suppressed
        raw = _raw_v1000([[(100, 100, 100, 100, 0, 0.9),
                           (125, 100, 100, 100, 0, 0.8),   # IoU 0.6 with the first
                           (100, 100, 100, 100, 0, 0.7)]])  # IoU 1.0 with the first
        result = self._convert(raw, 'mdv1000-sorrel')
        self.assertEqual(len(result[0]['detections']), 2)

    def test_v1000_nms_built_in_export_raises(self):
        raw = np.zeros((2, 300, 6), dtype=np.float32)
        with self.assertRaises(ValueError):
            self._convert(raw, 'mdv1000-sorrel')

    def test_v5_raw_output(self):
        raw = np.zeros((1, 20, 8), dtype=np.float32)  # [batch, anchors, 5 + 3 classes]
        raw[0, 0, :4] = (100, 100, 40, 40)
        raw[0, 0, 4] = 0.9   # objectness
        raw[0, 0, 6] = 1.0   # class 1
        result = self._convert(raw, 'mdv5')
        self.assertEqual(len(result[0]['detections']), 1)
        self.assertEqual(result[0]['detections'][0]['category'], 2)

    def test_v5_type_on_v1000_output_raises(self):
        raw = _raw_v1000([[(100, 100, 40, 40, 0, 0.9)]])
        with self.assertRaises(ValueError):
            self._convert(raw, 'mdv5')

    def test_v5_nms_built_in_export_raises(self):
        """A flat scores output from an export with NMS built in raises a clear ValueError."""
        scores = np.array([0.9, 0.5], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "NMS built in"):
            self._convert(scores, 'mdv5')

    def test_v1000_flat_nms_built_in_export_raises(self):
        """A flat scores output also raises the NMS-built-in error for v6+ types, not an IndexError."""
        scores = np.array([0.9, 0.5], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "NMS built in"):
            self._convert(scores, 'mdv1000-sorrel')

    def test_onnx_model_type_raises(self):
        """'onnx' is a framework, not a model type, so it is rejected."""
        raw = np.zeros((1, 300, 6), dtype=np.float32)
        with self.assertRaises(ValueError):
            self._convert(raw, 'onnx')


class TestLoadOnnxDetector(unittest.TestCase):

    def test_known_type_with_onnx_file_uses_onnxruntime(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'md_v1000.0.0-sorrel.onnx'
            path.touch()
            with patch('onnxruntime.InferenceSession') as session, \
                 patch('animl.detection.get_onnx_device', return_value=['CPUExecutionProvider']):
                model = load_detector(str(path), 'mdv1000-sorrel')
        session.assert_called_once()
        self.assertEqual(model.model_type, 'mdv1000-sorrel')
        self.assertEqual(model.framework, 'onnx')

    def test_mixed_case_path_passed_through_unchanged(self):
        """An uppercase .ONNX suffix picks onnx, and the session gets the path exactly as given."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'Models' / 'MDV5.ONNX'
            path.parent.mkdir()
            path.touch()
            with patch('onnxruntime.InferenceSession') as session, \
                 patch('animl.detection.get_onnx_device', return_value=['CPUExecutionProvider']):
                model = load_detector(str(path), 'mdv5')
        self.assertEqual(session.call_args.args[0], str(path))
        self.assertEqual(model.framework, 'onnx')

    def test_onnx_bytes_with_bin_suffix_uses_onnxruntime(self):
        """A .bin file that is neither a zip nor a pickle is loaded with ONNX Runtime."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'detector.bin'
            # ONNX protobuf starts with field 1 (ir_version) as a varint
            path.write_bytes(b'\x08\x07\x12\x07pytorch')
            with patch('onnxruntime.InferenceSession') as session, \
                 patch('animl.detection.get_onnx_device', return_value=['CPUExecutionProvider']):
                model = load_detector(str(path), 'mdv5')
        session.assert_called_once()
        self.assertEqual(model.framework, 'onnx')

    def test_torch_checkpoint_with_bin_suffix_uses_pytorch(self):
        """A .bin file written by torch.save (a zip archive) is loaded as a pytorch model."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'detector.bin'
            torch.save({'weights': torch.zeros(1)}, path)
            with patch('animl.detection.YOLO') as yolo, \
                 patch('onnxruntime.InferenceSession') as session:
                model = load_detector(str(path), 'yolo', device='cpu')
        yolo.assert_called_once()
        session.assert_not_called()
        self.assertEqual(model.framework, 'pytorch')

    def test_uppercase_model_framework_is_accepted(self):
        """model_framework is case-insensitive and overrides the file extension."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'detector.pt'
            path.touch()
            with patch('onnxruntime.InferenceSession') as session, \
                 patch('animl.detection.get_onnx_device', return_value=['CPUExecutionProvider']):
                model = load_detector(str(path), 'mdv5', model_framework='ONNX')
        session.assert_called_once()
        self.assertEqual(model.framework, 'onnx')

    def test_unknown_model_framework_raises(self):
        """A model_framework other than onnx or pytorch raises instead of loading as pytorch."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'detector.pt'
            path.touch()
            with self.assertRaises(ValueError):
                load_detector(str(path), 'mdv5', model_framework='tensorflow')



class TestYolov5CheckpointClassNames(unittest.TestCase):
    """Checkpoints pickle YOLOv5 classes by their public names, so those names must stay importable."""

    def test_pickled_class_names_resolve(self):
        """models.yolo.Model (mdv5) and models.yolo.DetectionModel (redwood, spruce) unpickle to the model class."""
        # importing animl's yolo module puts its models package on sys.path, as load_detector does
        import animl.models.yolo  # noqa: F401
        for name in ('Model', 'DetectionModel'):
            # protocol 0 GLOBAL opcode, the lookup torch.load does for a pickled class;
            # models.yolo is a second import of the same file, so compare names, not identity
            resolved = pickle.loads(f'cmodels.yolo\n{name}\n.'.encode())
            self.assertEqual(resolved.__qualname__, '_DetectionModel', name)

if __name__ == '__main__':
    unittest.main()