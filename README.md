# animl-py 3.4.0

AniML comprises a variety of machine learning tools for analyzing ecological data. This Python package includes a set of functions to classify subjects within camera trap field data and can handle both images and videos. 
This package is also available in R: [animl](https://github.com/conservationtechlab/animl)

Table of Contents
1. Installation
2. [Usage](#usage)
3. [Models](#models)

## Installation Instructions

It is recommended that you set up a conda environment for using animl.
See **Dependencies** below for more detail. You will have to activate the conda environment first each
time you want to run AniML from a new terminal.

### GPU support
Running on an NVIDIA GPU requires NVIDIA driver 580 or newer (check with `nvidia-smi`).

**Windows:** PyPI only provides the CPU-only build of PyTorch, so install the CUDA 13.0 build **before** installing animl:
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```
If you install with [uv](https://docs.astral.sh/uv/) instead of pip, the CUDA 13.0 build is selected automatically, so this step is not needed.

**Linux:** no extra step. The PyTorch build on PyPI already includes CUDA.

**macOS:** no extra step. PyTorch uses the Apple GPU (MPS) where available.

### From GitHub
```
git clone https://github.com/conservationtechlab/animl-py.git
cd animl-py
pip install -e .
```

### From PyPi
```
pip install animl
```

### Dependencies
We recommend running AniML on GPU-enabled hardware. If using an NVIDIA GPU, follow **GPU support** above.
The CUDA builds of PyTorch include the CUDA libraries they need; only the NVIDIA driver must be installed separately.

**Python** >= 3.12

**PyTorch** <br>
Animl currently depends on torch >= 2.9.0 and torchvision >= 0.24.0.
See **GPU support** above to install the CUDA-enabled version.

Python Package Dependencies
* dill>=0.4.0
* huggingface_hub>=0.23.0
* numpy>=2.0.2
* onnxruntime-gpu>=1.19.2 (onnxruntime>=1.19.2 on macOS)
* pandas>=2.2.2, <3.0.0
* pillow>=11.0.0
* pyexiftool>=0.5.6
* opencv-python>=4.12.0.88
* open_clip_torch>=2.24.0
* peft>=0.12.0
* safetensors>=0.4.3
* scikit-learn>=1.5.2
* timm>=1.0.9
* torch>=2.9.0
* torchvision>=0.24.0
* transformers>=4.40.0
* tqdm>=4.66.5
* ultralytics>=8.3.95
* wget>=3.2

Optional, for experiment tracking during training (`pip install animl[mlops]`):
* comet-ml>=3.54.2


**Exiftool** <br>
Exiftool is not required for animl to run, but is required for reading metadata from images and videos and is recommended for sequence_calculation. Please install exiftool before running animl.

macOS:
```
brew install exiftool
```

Windows:
```
winget install -e --id OliverBetz.ExifTool
```

Linux:
```
sudo apt install libimage-exiftool-perl
```

Exiftool can also be installed via https://exiftool.org/install.html


### Verify Install 
We recommend you download the [examples](https://github.com/conservationtechlab/animl-py/blob/main/examples/Southwest.zip) folder within this repository.
Download and unarchive the zip folder. Then with the conda environment active:
```
python -m animl /path/to/example/folder
```
This should create an Animl-Directory subfolder within
the example folder. Add `-s` to sort the images into species folders. Add `-v` to add copies of the images with the bounding boxes plotted.

Or, if using your own data/models, animl can be given the paths to those files:
Download and unarchive the zip folder. Then with the conda environment active:
```
python -m animl /example/folder --detector /path/to/megadetector --classifier /path/to/classifier --classlist /path/to/classlist.txt
```
You can use animl in this fashion on any image directory.

For a detector other than MegaDetector v5, give its type with `--detector_type`, e.g. `--detector_type mdv1000-sorrel`. It defaults to `mdv5`. For an ONNX export with non-max suppression built in, use `--detector_type onnx`.

Finally you can use the animl.yml config file to specify parameters:
```
python -m animl /path/to/animl.yml
```

## Usage

See the [Reference Manual](https://conservationtechlab.github.io/animl-py/) for detailed information on functions and usage.

### Inference
The functionality of animl can be parcelated into its individual functions to suit your data and scripting needs.

1. It is recommended that you use the animl working directory for storing intermediate steps.

   ```python
   import animl
   working_dir = animl.WorkingDirectory('/path/to/save/data')
   ```

2. Build the file manifest of your given directory. This will find both images and videos.

   ```python
   files = animl.build_file_manifest('/path/to/images', exif=True, out_file=working_dir.filemanifest, data_timezone='America/Los_Angeles')
   ```

3. If there are videos, extract individual frames for processing.
   Select either the number of frames or fps using the argumments.
   The other option can be set to None or removed.

   ```python
   allframes = animl.extract_frames(files, frames=3, out_file=working_dir.imageframes, parallel=True)
   ```

4. Pass all images into MegaDetector. We recommend [MDv5a](https://github.com/agentmorris/MegaDetector/releases/download/v5.0/md_v5a.0.0.pt).
   The function parse_detections will convert the output of detect to a pandas DataFrame and merge detections with the original file manifest, if provided.

   ```python
   detector = animl.load_detector('/path/to/mdmodel.pt', model_type="mdv5", device='cuda:0')
   mdresults = animl.detect(detector,
                           allframes,
                           resize_width=animl.MEGADETECTORv5_SIZE,
                           resize_height=animl.MEGADETECTORv5_SIZE, 
                           letterbox=True,
                           batch_size=4,
                           device='cuda:0',
                           checkpoint_path=working_dir.mdraw,
                           checkpoint_frequency=1000)
   detections = animl.parse_detections(mdresults, manifest=allframes, out_file=working_dir.detections)
   ```

5. For speed and efficiency, extract the empty/human/vehicle detections before classification.

   ```python
   animals = animl.get_animals(detections)
   empty = animl.get_empty(detections)
   ```

6. Classify using the appropriate species model. Merge the output with the rest of the detections
   if desired.

   ```python
   classifier, class_list = animl.load_classifier('/path/to/model', '/path/to/classlist.txt', device='cuda:0')
   predictions_output = animl.classify(classifier,
                                    animals,
                                    resize_width=480,
                                    resize_height=480,
                                    batch_size=4,
                                    out_file=working_dir.predictions)
   ```

7. Apply labels from class list with or without utilizing timestamp-based sequences.

   ```python
   manifest = animl.single_classification(animals, empty, predictions_output, class_list['class'])
   ```

   or, after defining a station column,

   ```python
   manifest = animl.sequence_classification(animals,
                                            empty, 
                                            predictions_output,
                                            class_list['class'],
                                            station_col='station',
                                            empty_class="",
                                            sort_columns=None,
                                            file_col="filepath",
                                            timestamp_col="datetime",
                                            maxdiff=60)
   ```

8. (OPTIONAL) Save the Pandas DataFrame's required columns to csv and then use it to create json for TimeLapse compatibility

   ```python
   csv_loc = animl.export_timelapse(manifest, 'animl_export/timelapse/', only_animal = True)
   animl.export_megadetector(manifest, out_file ="final_result.json", detector = 'MegaDetector v5a')
   ```

9. (OPTIONAL) Create symlinks within a given directory for file browser access.

   ```python
   manifest = animl.export_folders(manifest, out_dir=working_dir.linkdir, out_file=working_dir.results)
   ```

---
### Training

Training workflows are still under development. Please submit Issues as you come upon them.

1. Assuming a file manifest of training data with species labels, first split the data into training, validation and test splits.
   This function splits each label proportionally by the given percentages, by default 0.8 training, 0.1 validation, 0.1 Test.

   ```python
   train, val, test = animl.export_train_val_test(manifest,
                                                  label_col="species",
                                                  out_dir='path/to/save/data/',
                                                  val_size=0.1,
                                                  test_size=0.1,
                                                  seed=42)
   ```

2. Set up training configuration file. Specify the paths to the data splits from the previous step. 
Example configs are available in the `config/` folder.

3. Using the config file, begin training.

   ```bash
   python -m animl.train --config /path/to/config.yaml
   ```

   Every 10 epochs (or define custom 'checkpoint_frequency'), the model will be checkpointed to the 'experiment_folder' parameter in the config file, and will contain performance metrics for selection.


4. Testing of a model checkpoint can be done with the "test.py" module.  Add an 'active_model' parameter to the config 
file that contains the path of the checkpoint to test. This will produce a confusion matrix of the test dataset as well 
as a csv containing predicted and ground truth labels for each image.

   ```bash
   python -m animl.test --config /path/to/config.yaml
   ```

# Models

The Conservation Technology Lab has several models available for use. 
You can use the download function within animl or access them here:

   ```python
   animl.download_model(animl.CLASSIFIER['sdzwa_andes_v1'], out_dir='models/')
   ```

* Southwest United States [v3](https://sandiegozoo.box.com/s/0mait8k3san3jvet8251mpz8svqyjnc3)
* [Amazon](https://sandiegozoo.box.com/s/dfc3ozdslku1ekahvz635kjloaaeopfl)
* [Savannah](https://sandiegozoo.box.com/s/ai6yu45jgvc0to41xzd26moqh8amb4vw)
* [Andes](https://sandiegozoo.box.com/s/kvg89qh5xcg1m9hqbbvftw1zd05uwm07)
* [MegaDetector](https://github.com/agentmorris/MegaDetector/releases/download/v5.0/md_v5a.0.0.pt)

### MegaDetector v5 as ONNX

animl runs non-max suppression itself, so ONNX detectors must be exported **without NMS built in**.
Exports that include NMS return finished boxes with no image index, so animl cannot split them by image,
and they are rejected with a `ValueError`. To make a compatible MDv5 ONNX file from the `.pt` release:

   ```python
   import torch
   import animl

   model = animl.load_detector('models/md_v5a.0.0.pt', model_type='mdv5', device='cpu')


   class RawOutput(torch.nn.Module):
       def __init__(self, detector):
           super().__init__()
           self.detector = detector

       def forward(self, images):
           # raw [batch, anchors, 5 + n_classes] output, before NMS
           return self.detector(images)[0]


   with torch.no_grad():
       torch.onnx.export(RawOutput(model).eval(), torch.zeros(1, 3, 1280, 1280), 'models/md_v5a.0.0.onnx',
                         input_names=['images'], output_names=['output'],
                         dynamic_axes={'images': {0: 'batch'}, 'output': {0: 'batch'}},
                         opset_version=17, dynamo=False)
   ```

The input size is fixed at 1280x1280 (`animl.MEGADETECTORv5_SIZE`) and the batch size can vary.
Load it with the same model type as the `.pt` file:

   ```python
   detector = animl.load_detector('models/md_v5a.0.0.onnx', model_type="mdv5", device='cuda:0')
   ```
