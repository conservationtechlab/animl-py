'''
Tools for Saving, Loading, and Using Species Classifiers

@ Kyra Swanson 2023
'''
import json
from typing import Optional, Union
import pandas as pd
import numpy as np
from pathlib import Path
from time import time
from tqdm import tqdm

import torch
import onnxruntime

from animl import generator, file_management
from animl.model_architecture import BioCLIP, EfficientNet, ConvNeXtBase, DinoV3Head
from animl.utils.general import (get_torch_device, get_onnx_device, get_model_framework,
                                 _softmax, _tensor_to_onnx, NUM_THREADS)

FAILED_FILES_NAME = "classification_failed_files.txt"


def load_classifier(model_path: str,
                    classes: Union[int, str, Path, pd.DataFrame],
                    device: Optional[str] = None,
                    architecture: str = "efficientnet_v2_m",
                    quiet: bool = True):
    '''
    Creates a model instance and loads the latest model state weights.

    Args:
        model_path (str): file or directory path to model weights
        classes (int | str | Path | pd.DataFrame): number of classes, path to associated class list,
                                                   or pd.DataFrame of class list
        device (str): specify to run on cpu or gpu
        architecture (str): model architecture (e.g. "efficientnet_v2_m", "convnext_base", "bioclip_2").
            Required to build .pt models; for .pth and .onnx files it sets the image preprocessing.
        quiet (bool): whether to suppress GPU warnings

    Returns:
        model: model object of given architecture with loaded weights, with 'architecture'
            and 'framework' ("pytorch" or "onnx") attributes set
        class_list: list of class names
    '''
    class_list = None
    model_path = Path(model_path)

    # get number of classes
    if isinstance(classes, str) or isinstance(classes, Path):
        class_list = load_class_list(classes)
        num_classes = len(class_list)
    elif isinstance(classes, pd.DataFrame):
        class_list = classes
        num_classes = len(class_list)
    else:
        class_list = None
        num_classes = classes

    # Create a new model instance for training (pytorch only)
    if model_path.is_dir():
        supported_architectures = ["efficientnet_v2_m", "convnext_base", "bioclip_2"]
        if architecture not in supported_architectures:
            raise ValueError(f"""Unsupported architecture: {architecture}.
                             Supported architectures are: {supported_architectures}""")

        # check to make sure GPU is available if chosen
        device = get_torch_device(user_set=device, quiet=quiet)
        model_path = str(model_path)
        if architecture == "efficientnet_v2_m":
            model = EfficientNet(num_classes, device=device)
        elif architecture == "convnext_base":
            model = ConvNeXtBase(num_classes)
        elif architecture == "bioclip_2":
            model = BioCLIP(num_classes)
        else:  # can only resume models from a directory at this time
            raise AssertionError('Please provide the correct model')
        model.architecture = architecture
        model.framework = "pytorch"
        return model, class_list

    # load a specific model file
    elif model_path.is_file():
        print(f'Loading model at {model_path}')
        start_time = time()
        # PyTorch dict
        if model_path.suffix == '.pt':
            supported_architectures = ["efficientnet_v2_m", "convnext_base", "bioclip_2"]
            if architecture not in supported_architectures:
                raise ValueError(f"""Unsupported architecture: {architecture}.
                                 Supported architectures are: {supported_architectures}""")
            # check to make sure GPU is available if chosen
            device = get_torch_device(user_set=device, quiet=quiet)
            if architecture == "efficientnet_v2_m":
                model = EfficientNet(num_classes, device=device, tune=False)
                # TODO: torch 2.6 defaults to weights_only = True, revert on retrain
                checkpoint = torch.load(model_path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint['model'])
                model.to(device)
                model.eval()
            elif architecture == "convnext_base":
                model = ConvNeXtBase(num_classes, tune=False)
                checkpoint = torch.load(model_path, map_location=device)
                model.load_state_dict(checkpoint['model'])
                model.to(device)
                model.eval()
            elif architecture == "bioclip_2":
                model = BioCLIP(num_classes, tune=False)
                checkpoint = torch.load(model_path, map_location=device)
                model.load_state_dict(checkpoint['model'], strict=False)
                model.to(device)
                model.eval()

            # set architecture
            model.architecture = architecture
            model.framework = "pytorch"

        # PyTorch full modelspeak
        elif model_path.suffix == '.pth':
            # check to make sure GPU is available if chosen
            device = get_torch_device(user_set=device, quiet=quiet)
            if architecture == "dinov3_vitb16":
                # state dict in timm format, with labels
                checkpoint = torch.load(model_path, map_location=device, weights_only=True)
                labels = list(checkpoint['labels'])
                class_list = pd.DataFrame({'class': labels})

                model = DinoV3Head(len(labels))
                if 'backbone.storage_tokens' in checkpoint['model_state_dict']:
                    raise ValueError(f"{model_path} uses the original DINOv3 format. Convert it to timm format first with "
                                     "animl.model_architecture.DinoV3Head.convert_checkpoint(in_path, out_path)")
                model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            else:
                model = torch.load(model_path, map_location=device)
            model.to(device)
            model.eval()
            model.architecture = architecture
            model.framework = "pytorch"
        elif model_path.suffix == '.onnx':
            providers = get_onnx_device(user_set=device)
            model = onnxruntime.InferenceSession(model_path,
                                                 providers=providers)
            model.architecture = architecture
            model.framework = "onnx"
            # try to load class dict from metadata
            props = model.get_modelmeta().custom_metadata_map
            if "class_dict" in props:
                print("Loaded class_dict from ONNX metadata.")
                class_dict = json.loads(props["class_dict"])
                class_list = [class_dict[str(i)] for i in range(len(class_dict))]
                class_list = pd.DataFrame({'class': class_list})
        else:
            raise ValueError('Unrecognized model format: {}'.format(model_path))
        elapsed = time() - start_time
        print('Loaded model in %.2f seconds' % elapsed)

        return model, class_list

    # no dir or file found
    else:
        raise FileNotFoundError("Model not found at given path")


def load_class_list(classlist_file: str):
    """
    Return classlist file as pd.DataFrame.

    Args:
        classlist_file (str): file path to class list

    Returns:
        pd.DataFrame of class list
    """
    if not Path(classlist_file).is_file():
        raise FileNotFoundError(f"Class list file not found at {classlist_file}")
    return pd.read_csv(classlist_file)


def classify(model,
             detections,
             resize_width: int = 480,
             resize_height: int = 480,
             file_col: str = 'filepath',
             crop: bool = True,
             normalize: bool = True,
             batch_size: int = 1,
             num_workers: int = NUM_THREADS,
             device: Optional[str] = None,
             out_file: Optional[str] = None):
    """
    Predict species using classifier model.

    Args:
        model: preloaded classifier model
        detections (mult): dataframe of (animal) detections, list of filepaths or filepath str
        resize_width (int): image width input size
        resize_height (int): image height input size
        file_col (str): column name containing file paths
        crop (bool): use bbox to crop images before feeding into model
        normalize (bool): normalize the tensor before inference
        batch_size (int): data generator batch size
        num_workers (int): number of cores
        device (str): specify to run model on cpu or gpu, default to cpu
        out_file (Optional[str]): path to save prediction results to

    Returns:
        predictions (np.array): array of softmaxed logits for each class for each image that loaded
        failed_rows (list): positions of the detections that failed to load
    """
    # load from file if out_file provided and exists, with the rows that failed to load then
    if file_management.check_file(out_file, output_type="Classification results"):
        failed_rows = file_management.load_failed_rows(Path(out_file).parent / FAILED_FILES_NAME)
        return file_management.load_data(out_file).to_numpy(), failed_rows

    # input checks
    if resize_width <= 0 or resize_height <= 0:
        raise ValueError("resize_width and resize_height must be positive integers")
    if num_workers <= 0:
        raise ValueError("num_workers must be a positive integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    # unpack model
    if isinstance(model, (list, tuple)) and len(model) == 2:
        model, _ = model
    # handle reticulate output
    elif isinstance(model, dict):
        model = model.get('model')
        if model is None:
            raise ValueError("Model dictionary does not contain 'model' key.")
    else:
        pass

    # framework decides how to run the model, architecture decides the image preprocessing
    framework = get_model_framework(model)
    architecture = getattr(model, "architecture", None)
    if architecture in ("pytorch", "onnx"):  # older convention stored the framework here
        architecture = None
    if framework == "pytorch" and not isinstance(model, torch.nn.Module):
        raise TypeError(f"Model must be a torch.nn.Module or onnxruntime.InferenceSession, got {type(model).__name__}")

    # move to device if not already there
    if framework == "pytorch":
        device = get_torch_device(user_set=device)
        model = model.to(device)  # move model to given device before inference

    # initialize lists
    raw_output = []
    failed_rows = []

    # Manifest
    if isinstance(detections, pd.DataFrame):
        if detections.empty:
            print("No detections to classify.")
            return np.array(raw_output), failed_rows

        if file_col not in detections.columns:
            raise ValueError(f"file_col {file_col} not found in manifest columns")
        # no frame column, assume all images and set to 0
        if 'frame' not in detections.columns:
            print("Warning: 'frame' column not found in manifest columns. Defaulting to 0 assuming images.")
            detections['frame'] = 0

        dataset = generator.manifest_dataloader(detections,
                                                file_col=file_col,
                                                crop=crop,
                                                resize_width=resize_width,
                                                resize_height=resize_height,
                                                architecture=architecture,
                                                normalize=normalize,
                                                batch_size=batch_size,
                                                num_workers=num_workers)
    # Single File
    elif isinstance(detections, str):
        detections = pd.DataFrame({file_col: detections, 'frame': 0}, index=[0])
        dataset = generator.manifest_dataloader(detections,
                                                file_col=file_col,
                                                crop=False,
                                                resize_width=resize_width,
                                                resize_height=resize_height,
                                                architecture=architecture,
                                                normalize=normalize,
                                                batch_size=1,
                                                num_workers=1)
    # List of Files
    elif isinstance(detections, list):
        detections = pd.DataFrame({file_col: detections, 'frame': 0}, index=range(len(detections)))
        dataset = generator.manifest_dataloader(detections,
                                                file_col=file_col,
                                                crop=False,
                                                resize_width=resize_width,
                                                resize_height=resize_height,
                                                architecture=architecture,
                                                normalize=normalize,
                                                batch_size=batch_size,
                                                num_workers=1)
    else:
        raise AssertionError("Input must be a data frame of crops, single file path or vector of file paths.")

    # Predict
    start_time = time()
    with torch.no_grad():
        for _, batch in tqdm(enumerate(dataset), total=len(dataset)):
            collated, failed = batch
            failed_rows.extend(failed)
            if collated is None:  # entire batch was bad
                continue
            # pytorch
            if framework == "pytorch":
                data = collated[0]
                data = data.to(device)
                output = model(data)
                raw_output.extend(torch.nn.functional.softmax(output, dim=1).cpu().detach().numpy())
            # onnx
            elif framework == "onnx":
                data = collated[0]
                data = _tensor_to_onnx(data)
                output = model.run(None, {model.get_inputs()[0].name: data})[0]
                raw_output.extend(_softmax(output))
            else:
                raise AssertionError(f"Model framework not supported: {framework}")

    if len(raw_output) == 0:
        raise ValueError("None of the detections could be loaded; see failed rows above.")
    raw_output = np.vstack(raw_output)

    if out_file:
        if not Path(out_file).parent.is_dir():
            raise FileNotFoundError(f"Directory not found for out_file: {out_file}")
        file_management.save_data(pd.DataFrame(raw_output), out_file)
        file_management.save_failed_rows(dataset.dataset.x, failed_rows,
                                         Path(out_file).parent / FAILED_FILES_NAME, file_col=file_col)

    print(f"\nFinished classification. Total images processed: {len(raw_output)}",
          f" at {round(len(raw_output)/(time() - start_time), 1)} img/s.")

    return raw_output, failed_rows


def _unpack_predictions(predictions_output, failed_rows):
    """
    Unpack classify output into predictions and failed rows.

    Args:
        predictions_output (Union[np.array, tuple, dict]): classify output, reticulate dict or predictions only
        failed_rows (Optional[list]): failed rows to use when predictions_output is predictions only

    Returns:
        tuple of predictions and failed rows
    """
    if isinstance(predictions_output, (list, tuple)) and len(predictions_output) == 2:
        predictions_raw, failed_rows = predictions_output
    elif isinstance(predictions_output, dict):
        predictions_raw = predictions_output.get('predictions', np.array([[]]))
        failed_rows = predictions_output.get('failed_rows', [])
    else:
        predictions_raw = predictions_output
    return predictions_raw, failed_rows


def _drop_failed_rows(animals: pd.DataFrame, failed_rows: Optional[list]) -> pd.DataFrame:
    """
    Remove the detections that failed to load from animals.

    Args:
        animals (pd.DataFrame): animal detections passed to classify, in the same order
        failed_rows (Optional[list]): positions of the detections that failed to load

    Returns:
        animals dataframe without the failed rows
    """
    animals = animals.reset_index(drop=True)
    if failed_rows is not None and len(failed_rows) > 0:
        # reticulate can pass the rows back as floats
        failed_rows = [int(r) for r in failed_rows]
        print(f"Warning: {len(failed_rows)} detections failed to load during classification",
              "and will be excluded from results.")
        animals = animals.drop(index=failed_rows).reset_index(drop=True)
    return animals


def single_classification(animals: pd.DataFrame,
                          empty: Optional[pd.DataFrame],
                          predictions_output: Union[np.array, tuple],
                          class_list: Union[list, pd.Series],
                          best: bool = False,
                          count: bool = False,
                          file_col: str = "filepath",
                          failed_rows: Optional[list] = None):
    """
    Get maximum likelihood prediction from softmaxed logits.

    Args:
        animals (pd.DataFrame): animal detections from manifest
        empty (Optional[pd.DataFrame]): empty detections from manifest
        predictions_output (Union[np.array, tuple]): softmaxed logits from classify()
            and optionally the rows that failed to load, i.e. classify's output
        class_list (Union[list, pd.Series]): class list associated with model
        best (bool): whether to return one prediction per file
        count (bool): whether to add a count column with number of detections of each species per file
        file_col (str): column name for file paths in the dataframe
        failed_rows (Optional[list]): positions in animals of the rows that failed to load
            during classification, when predictions_output is only the predictions

    Returns:
        animals dataframe with "prediction" label an "confidence" columns
    """
    # convert None to empty dataframe fo concat
    if empty is None:
        empty = pd.DataFrame()
    else:
        empty = empty.reset_index(drop=True)
        empty['prediction'] = empty['category_label']
        empty['confidence'] = empty['conf']
        empty['confidence'] = empty['confidence'].replace(np.nan, 1)

    if isinstance(class_list, pd.Series):
        class_list = class_list.to_list()

    predictions_raw, failed_rows = _unpack_predictions(predictions_output, failed_rows)

    # check predictions are correct shape
    assert predictions_raw is not None, "Predictions output is None."
    # classify returns a 1-D empty array when there are no animals
    predictions_raw = np.asarray(predictions_raw)
    if predictions_raw.size == 0:
        predictions_raw = predictions_raw.reshape(0, len(class_list))
    assert predictions_raw.shape[1] == len(class_list), "Number of classes in predictions does not match length of class list."

    if not animals.empty:
        animals = _drop_failed_rows(animals, failed_rows)

        # ensure the number of predictions matches the number of animal detections after failed rows are removed
        assert predictions_raw.shape[0] == len(animals), "Number of predictions does not match number of animal detections."

        animals["prediction"] = [class_list[i] for i in np.argmax(predictions_raw, axis=1).astype(int)]
        animals["confidence"] = animals["conf"].mul(np.max(predictions_raw, axis=1))

    # no animals and no empties, e.g. every file failed to load
    if animals.empty and empty.empty:
        return animals.assign(prediction=pd.Series(dtype=object), confidence=pd.Series(dtype=float))

    manifest = pd.concat([animals if not animals.empty else None, empty if not empty.empty else None]).reset_index(drop=True)

    # add extension column if not present for video handling
    if 'extension' not in manifest.columns:
        manifest['extension'] = manifest[file_col].apply(lambda x: Path(x).suffix.lower())

    # remove empties from videos
    files = manifest.groupby(file_col)

    for f, file in files:
        if file['extension'].iloc[0] in file_management.VIDEO_EXTENSIONS:
            predictions = file['prediction'].unique()
            if 'empty' in predictions and len(predictions) > 1:
                file = file[file['prediction'] != 'empty']
                # replace empty predictions with most confident non-empty prediction
                top = file.sort_values("confidence", ascending=False).iloc[0]
                cols = ['prediction', 'confidence', 'frame', 'conf', 'max_detection_conf',
                        'category', 'category_label', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']
                mask = manifest[file_col] == f
                manifest.loc[mask, cols] = top[cols].values

        # get counts of each prediction for the file if count = True
        if count:
            file['count'] = file['prediction'].map(file['prediction'].value_counts())
            manifest.loc[manifest[file_col] == f, 'count'] = file['count'].values

    # best guess
    if best:
        # take most confident guess
        manifest = manifest.sort_values("confidence", ascending=False)
        manifest = manifest.drop_duplicates(subset=file_col, keep="first")

    return manifest.reset_index(drop=True)


def sequence_classification(animals: pd.DataFrame,
                            empty: Optional[pd.DataFrame],
                            predictions_output: Union[np.array, tuple],
                            class_list: pd.DataFrame,
                            station_col: str,
                            empty_class: str = "",
                            sort_columns: list[str] = None,
                            file_col: str = "filepath",
                            timestamp_col: str = "datetime",
                            failed_rows: Optional[list] = None,
                            maxdiff: int = 60):
    # TODO: align with R version
    """
    Applies class labels to images based on sequential information.

    This function applies image classifications at a sequence level by leveraging information from
    multiple images. A sequence is defined as all images at the same camera and station where the
    time between consecutive images is <=maxdiff. This can improve classification accuracy, but
    assumes that only one species is present in each sequence. If you regularly expect multiple
    species to occur in an image or sequence don't use this function.

    Args:
        animals (pd.DataFrame): Sub-selection of all images that contain animals
        empty (Optional) (pd.DataFrame): Sub-selection of all images that do not contain animals
        predictions_output (Union[np.array, tuple]): Logits of all entries in "animals"
        class_list (pd.DataFrame): class list associated with classifier model
        station_col (str): The name of the station column
        empty_class (str) (Optional): the name of class_list 'empty' label
        sort_columns (List of Strings): Defines sorting order for the DataFrame
        file_col (str): The name of the filepath column
        timestamp_col (str): The name of the timestamp column
        failed_rows (Optional[list]): positions in animals of the rows that failed to load
            during classification, when predictions_output is only the predictions
        maxdiff (int): Maximum time difference in seconds between any two images in a sequence

    Returns:
        final_df (pd.DataFrame): Sequence classified data from both animals and empty

    Raises:
        Exception: If 'sort_columns' is not a list or is empty
        Exception: If 'station_col' is not a string or is empty
        Exception: If 'empty' is defined and is not a pandas DataFrame
        Exception: If maxdiff is defined and is not a positive number
    """
    if not isinstance(station_col, str) or station_col == '':
        raise Exception("'station_col' must be a non-empty string")

    # Sanity check to verify that empty is a Pandas DataFrame, if defined
    if empty is not None and not isinstance(empty, pd.DataFrame):
        raise Exception("'empty' must be a DataFrame")

    # Sanity check to verify that maxdiff is a positive number
    if not isinstance(maxdiff, (int, float)) or maxdiff < 0:
        raise Exception("'maxdiff' must be a number >= 0")

    if not {file_col}.issubset(animals.columns):
        raise ValueError(f"DataFrame must contain '{file_col}' column.")

    if not {timestamp_col}.issubset(animals.columns):
        raise ValueError(f"DataFrame must contain '{timestamp_col}' column.")

    if "conf" not in animals.columns:
        animals["conf"] = 1

    if empty_class > "":
        empty_col = class_list[class_list == empty_class].index[0]
    else:
        empty_col = None

    # unpack predictions and failed rows
    predictions_raw, failed_rows = _unpack_predictions(predictions_output, failed_rows)

    # classify returns a 1-D empty array when there are no animals
    predictions_raw = np.asarray(predictions_raw)
    if predictions_raw.size == 0:
        predictions_raw = predictions_raw.reshape(0, len(class_list))

    # remove the rows that failed to load from animals dataframe
    animals = _drop_failed_rows(animals, failed_rows)

    # check predictions are correct shape
    assert predictions_raw.shape[0] == len(animals), "Number of predictions does not match number of animal detections."
    assert predictions_raw.shape[1] == len(class_list), "Number of classes in predictions does not match length of class list."

    # prepare empty dataframe for concat
    if empty is not None and not empty.empty:
        if not {'category_label', 'conf'}.issubset(empty.columns):
            raise ValueError("Empty DataFrame must contain 'category_label' and 'conf' columns.")
        # set confidence to 1 for empties if conf column is missing or all NaN
        empty = empty.reset_index(drop=True)
        empty['prediction'] = empty['category_label']
        empty['confidence'] = empty['conf']
        empty['confidence'] = empty['confidence'].replace(np.nan, 1)

        empty["ID"] = range(0, empty.shape[0])
        predempty = empty.pivot(index="ID", columns="prediction", values="confidence")
        # Replace NaN with 0
        predempty = predempty.fillna(0)
        predempty = pd.concat([pd.DataFrame(np.zeros((empty.shape[0], len(class_list)))), predempty], axis=1)

        if empty_class > "":
            if 'empty' in predempty.columns:
                predempty[empty_col] = predempty["empty"]
                predempty = predempty.drop("empty", axis=1)
            class_list = pd.concat([class_list,
                                    pd.Series([x for x in empty["prediction"].unique() if x != "empty"])], ignore_index=True)
        else:
            class_list = pd.concat([class_list, pd.Series(empty["prediction"].unique())], ignore_index=True)
            empty_col = predempty.columns.get_loc("empty")

        # placeholders
        animals["prediction"] = list(class_list[np.argmax(predictions_raw, axis=1).astype(int)])
        animals["confidence"] = animals["conf"].mul(np.max(predictions_raw, axis=1))

        empty["conf"] = 1
        animals_merged = pd.concat([animals, empty.iloc[:, :-1]]).reset_index(drop=True)  # dont add ID column
        predictions = np.hstack((predictions_raw, np.zeros((predictions_raw.shape[0],
                                                            len(predempty.columns) - predictions_raw.shape[1]))))
        # concat
        predictions = np.vstack((predictions, np.array(predempty)))

    # if no empty class, just use animal predictions
    else:
        animals["prediction"] = list(class_list[np.argmax(predictions_raw, axis=1)])
        animals["confidence"] = animals["conf"].mul(np.max(predictions_raw, axis=1))
        animals_merged = animals
        predictions = predictions_raw

    if sort_columns is None:
        sort_columns = [station_col, timestamp_col]

    animals_merged[timestamp_col] = pd.to_datetime(animals_merged[timestamp_col], format="%Y-%m-%d %H:%M:%S")

    sort = animals_merged.sort_values(by=sort_columns).index
    animals_sort = animals_merged.loc[sort].reset_index(drop=True)
    predsort = predictions[sort]

    conf_placeholder = np.zeros(len(animals_sort))
    predict_placeholder = np.empty(len(animals_sort), dtype='U30')
    sequence_placeholder = np.zeros(len(animals_sort))

    i = 0
    s = 0
    while i < len(animals_sort):
        rows = [i]
        last_index = i+1

        while (last_index < len(animals_sort) and not pd.isna(animals_sort.loc[i, timestamp_col]) and
               not pd.isna(animals_sort.loc[last_index, timestamp_col]) and
               animals_sort.loc[last_index, station_col] == animals_sort.loc[i, station_col] and
               (animals_sort.loc[last_index, timestamp_col] - animals_sort.loc[i, timestamp_col]).total_seconds() <= maxdiff):
            rows.append(last_index)
            last_index += 1

        rows = np.array(rows)

        # multiple detections in sequence
        if len(rows) > 1:
            predclass = np.argmax(predsort[rows], axis=1)

            # no empties
            if empty_col is None or empty_col not in predclass:
                predsort_confidence = predsort[rows] * np.reshape(animals_sort.loc[rows, 'conf'].values, (-1, 1))
                predbest = np.mean(predsort_confidence, axis=0)
                conf_placeholder[rows] = np.max(predsort_confidence[:, np.argmax(predbest)])
                predict_placeholder[rows] = class_list[np.argmax(predbest)]
                sequence_placeholder[rows] = int(s)

            else:
                mask = pd.DataFrame((predclass == empty_col))
                filtered_animals = animals_sort.loc[rows, file_col].reset_index(drop=True)
                sum_values = mask.groupby(filtered_animals).sum()
                count_values = mask.groupby(filtered_animals).count()

                sel_all_empty = count_values == sum_values
                sel_mixed = np.where(filtered_animals.isin(sel_all_empty[~sel_all_empty[0]].index))[0]
                sel_no_empties = np.where(filtered_animals.isin(sel_all_empty[~sel_all_empty[0]].index) & (predclass != empty_col))[0]

                if len(sel_mixed) > 0 and len(sel_no_empties) > 0:
                    predsort_confidence = predsort[rows[sel_no_empties]] * np.reshape(animals_sort.loc[rows[sel_no_empties], 'conf'].values, (-1, 1))
                    predbest = np.mean(predsort_confidence, axis=0)
                    conf_placeholder[rows[sel_mixed]] = np.max(predsort_confidence[:, np.argmax(predbest)])
                    predict_placeholder[rows[sel_mixed]] = class_list[np.argmax(predbest)]
                    sequence_placeholder[rows[sel_mixed]] = int(s)
                for file in sel_all_empty[sel_all_empty[0]].index:
                    empty_row = np.where(animals_sort[file_col] == file)
                    predsort_confidence = predsort[empty_row] * np.reshape(animals_sort.loc[empty_row, 'conf'].values, (-1, 1))
                    predbest = np.mean(predsort_confidence, axis=0)
                    conf_placeholder[empty_row] = np.max(predsort_confidence[:, np.argmax(predbest)])
                    sequence_placeholder[empty_row] = int(s)
                    predict_placeholder[empty_row] = class_list[np.argmax(predbest)]
        # single row in sequence
        else:
            predbest = predsort[rows]
            conf_placeholder[rows] = np.max(predbest * animals_sort.loc[rows, 'conf'].values)
            predict_placeholder[rows] = class_list[np.argmax(predbest)]
            sequence_placeholder[rows] = int(s)

        i = last_index
        s += 1

    animals_sort['confidence'] = conf_placeholder
    animals_sort['prediction'] = predict_placeholder
    animals_sort['sequence'] = sequence_placeholder

    return animals_sort
