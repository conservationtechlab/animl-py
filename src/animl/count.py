"""
Count Module

Functions for counting animal detections across image sequences.

@ Nikita Sharma 2026
"""
import os
import pandas as pd
from animl import file_management
from animl.utils.general import get_iou


# ==============================================================================
# DEDUPLICATION
# ==============================================================================

def deduplicate(image_detections: pd.DataFrame,
                iou_threshold: float = 0.9) -> pd.DataFrame:
    """
    Remove duplicate detections within a single image using IOU.
    When two detections overlap above the threshold, keep the one
    with higher confidence.

    Args:
        image_detections (pd.DataFrame): detections for a single image
        iou_threshold (float): IOU threshold above which two detections
                               are considered the same animal

    Returns:
        pd.DataFrame: deduplicated detections
    """
    # kept holds the detections we have decided to keep so far
    kept = []

    # go through the detections in this image one at a time
    for _, row in image_detections.iterrows():
        # the box of this detection as [x, y, width, height]
        bbox_a = [row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"]]
        # assume it is a new animal until we find a kept box that overlaps it
        is_duplicate = False

        # compare it against every detection we have already kept
        for i, kept_row in enumerate(kept):
            bbox_b = [kept_row["bbox_x"], kept_row["bbox_y"],
                      kept_row["bbox_w"], kept_row["bbox_h"]]
            # IOU = how much the two boxes overlap (0 = none, 1 = identical)
            iou = get_iou(bbox_a, bbox_b)
            # overlaps enough, so treat it as the same animal
            if iou >= iou_threshold:
                is_duplicate = True
                # if this detection is more confident, swap it in for the kept one
                if row["conf"] > kept_row["conf"]:
                    kept[i] = row
                # already matched, so stop checking the other kept boxes
                break

        # no overlap with anything we kept, so this is a new animal: keep it
        if not is_duplicate:
            kept.append(row)
    # put the kept rows back together into one DataFrame
    return pd.DataFrame(kept)


# ==============================================================================
# COUNTING
# ==============================================================================

def count_detections(detections: pd.DataFrame,
                     station_col: str = "station",
                     confidence_threshold: float = 0.5,
                     iou_threshold: float = 0.9,
                     maxdiff: int = 60,
                     max_n: int = None,
                     count_type: str = "max",
                     classes: list = None,
                     file_col: str = "filepath",
                     timestamp_col: str = "datetime") -> pd.DataFrame:
    """
    Count detections per species across image sequences.

    Args:
        detections (pd.DataFrame): output of parse_detections()
        station_col (str): column name representing the station or camera
        confidence_threshold (float): minimum confidence to consider a detection
        iou_threshold (float): IOU threshold for duplicate detection removal
        maxdiff (int): max time difference in seconds between images in a sequence
        max_n (int): optional max number of images per sequence to consider,
            taking the earliest images in capture order
        count_type (str): "max" or "mean" to determine how to aggregate counts
        classes (list): list of category labels to count
        file_col (str): column name containing the image file path
        timestamp_col (str): column name containing the image timestamp

    Returns:
        pd.DataFrame: one row per sequence with aggregated (max or mean)
            counts per species. Sequences with no confident detections are
            kept, with a count of 0 for every species.
    """
    # only max or mean makes sense for combining counts across images
    if count_type not in ("max", "mean"):
        raise ValueError("count_type must be 'max' or 'mean'")

    # Step 1: assign sequence IDs using station and datetime already in detections
    detections = file_management.sequence_calculation(
        detections, station_col=station_col, file_col=file_col,
        timestamp_col=timestamp_col, maxdiff=maxdiff
    )

    # keep a copy of every row (even empty or low-confidence ones) so that
    # sequences with no detections still show up in the output with zeros
    all_rows = detections

    # Step 2: get unique classes from detections if not specified
    if classes is None:
        classes = detections['category_label'].dropna().unique().tolist()
        classes = [c for c in classes if c != 'empty']

    # Step 3: filter out null and low confidence detections
    detections = detections[detections["conf"].notna()]
    detections = detections[detections["conf"] >= confidence_threshold]

    # Step 4: filter to target classes only
    detections = detections[detections["category_label"].isin(classes)]

    # Step 5: process every sequence, including ones with no detections
    results = []

    for seq_id, seq_all in all_rows.groupby("sequence"):
        image_counts = []
        # every image in this sequence, in capture order, so max_n takes the first N
        seq_all = seq_all.sort_values([timestamp_col, file_col], kind="stable")
        # only the confident detections of the wanted classes (can be empty)
        seq_group = detections[detections["sequence"] == seq_id]
        # the images come from seq_all, so images with no animals count as 0
        for i, filepath in enumerate(seq_all[file_col].unique()):
            # optionally cap number of images per sequence
            if max_n is not None and i >= max_n:
                break
            # detections for this one image (can be zero rows)
            image_group = seq_group[seq_group[file_col] == filepath]
            # deduplicate detections within this image
            kept = deduplicate(image_group, iou_threshold)
            # start every class at 0, then add 1 for each remaining detection
            counts = {cls: 0 for cls in classes}
            for _, det in kept.iterrows():
                label = det["category_label"]
                if label in counts:
                    counts[label] += 1
            image_counts.append(counts)

        # Step 6: combine the per-image counts for this sequence
        if image_counts:
            if count_type == "max":
                agg_counts = {cls: max(c[cls] for c in image_counts) for cls in classes}
            else:
                agg_counts = {cls: sum(c[cls] for c in image_counts) / len(image_counts)
                              for cls in classes}
            agg_counts["sequence"] = seq_id
            results.append(agg_counts)
    return pd.DataFrame(results)


# ==============================================================================
# FIRST APPEARANCE DETECTION
# ==============================================================================

def get_window_starts(n: int, window_size: int, step_size: int) -> list:
    """
    Get the start position of every sliding window over n sequences.
    The last window always reaches the final sequence, so the newest
    sequences are never skipped.

    Args:
        n (int): number of sequences at one station
        window_size (int): number of sequences per window
        step_size (int): how far the window slides each step

    Returns:
        list: start position of each window
    """
    # the last start position where a full window still fits
    last_start = max(n - window_size, 0)
    # start positions go 0, step_size, 2 * step_size, ...
    starts = list(range(0, last_start + 1, step_size))
    # if the steps skipped the end, add one more window that reaches it
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def build_sequence_table(counts: pd.DataFrame,
                         detections: pd.DataFrame,
                         station_col: str,
                         timestamp_col: str,
                         file_col: str) -> pd.DataFrame:
    """
    Combine counts with the station, time and file of each sequence.
    counts has no station or timestamp of its own, so we get them from
    detections. Sequences missing from counts had no detections, so their
    counts are set to 0.

    Args:
        counts (pd.DataFrame): output of count_detections()
        detections (pd.DataFrame): detections with a `sequence` column
        station_col (str): column in detections with the station or camera
        timestamp_col (str): column in detections with the image timestamp
        file_col (str): column in detections with the image file path

    Returns:
        pd.DataFrame: one row per sequence, sorted by sequence
    """
    # keep one row per sequence: its earliest image
    first_images = detections.sort_values(timestamp_col)
    first_images = first_images.drop_duplicates(subset="sequence")
    first_images = first_images[["sequence", station_col, timestamp_col, file_col]]

    # start from every sequence, then add the counts next to it
    table = first_images.merge(counts, on="sequence", how="left")

    # a sequence with no row in counts had no detections, so its counts are 0
    count_cols = [c for c in counts.columns if c != "sequence"]
    table[count_cols] = table[count_cols].fillna(0)

    return table.sort_values("sequence").reset_index(drop=True)


def first_appearance_density_curve(counts: pd.DataFrame,
                            detections: pd.DataFrame,
                            target_class: str,
                            station_col: str = "station",
                            window_size: int = 20,
                            step_size: int = 5,
                            density_metric: str = "fraction",
                            timestamp_col: str = "datetime",
                            file_col: str = "filepath") -> pd.DataFrame:
    """
    Compute the sliding-window density curve for each station, with no
    threshold applied. detect_first_appearance() uses this function to get its
    window densities. It is also useful by itself: plot density against
    time to see how the target class builds up, and to choose
    window_size and density_threshold before running detect_first_appearance().

    How it differs from detect_first_appearance(): this returns every window (one
    row per window). detect_first_appearance() applies a threshold to those
    windows and returns one row per station saying if and when
    first appearance happened.

    Args:
        counts (pd.DataFrame): output of count_detections()
        detections (pd.DataFrame): detections with a `sequence` column
        target_class (str): the class column in `counts` to track
        station_col (str): column in detections with the station or camera
        window_size (int): number of consecutive sequences per window
        step_size (int): number of sequences to slide the window forward
        density_metric (str): "fraction" = fraction of sequences in the
            window with target_class > 0; "sum" = total target_class count
        timestamp_col (str): column in detections with the image timestamp
        file_col (str): column in detections with the image file path

    Returns:
        pd.DataFrame: one row per (station, window) with columns
            station, window_start_sequence, window_end_sequence,
            window_start_datetime, density, window_start_filepath
    """
    if target_class not in counts.columns:
        raise ValueError(
            f"target_class '{target_class}' not found in counts columns: "
            f"{list(counts.columns)}"
        )
    if density_metric not in ("fraction", "sum"):
        raise ValueError(
            f"density_metric must be 'fraction' or 'sum', got '{density_metric}'"
        )

    # one table with counts + station + time + file for every sequence
    table = build_sequence_table(counts, detections, station_col,
                                 timestamp_col, file_col)

    rows = []

    # work on one station at a time
    for station, station_group in table.groupby(station_col):
        station_group = station_group.sort_values("sequence").reset_index(drop=True)
        n = len(station_group)

        # slide the window across this station's sequences
        for start in get_window_starts(n, window_size, step_size):
            end = min(start + window_size, n)
            window = station_group.iloc[start:end]

            # density of the target class inside this window
            if density_metric == "fraction":
                density = (window[target_class] > 0).mean()
            else:
                density = window[target_class].sum()

            rows.append({
                "station": station,
                "window_start_sequence": window.iloc[0]["sequence"],
                "window_end_sequence": window.iloc[-1]["sequence"],
                "window_start_datetime": window.iloc[0][timestamp_col],
                "density": density,
                "window_start_filepath": window.iloc[0][file_col],
            })

    return pd.DataFrame(rows)


def detect_first_appearance(counts: pd.DataFrame,
                     detections: pd.DataFrame,
                     target_class: str,
                     station_col: str = "station",
                     window_size: int = 20,
                     step_size: int = 5,
                     density_metric: str = "fraction",
                     density_threshold: float = 0.3,
                     sustained_windows: int = 3,
                     timestamp_col: str = "datetime",
                     file_col: str = "filepath") -> pd.DataFrame:
    """
    Detect the first sustained appearance of a target class across image
    sequences, using a sliding window to distinguish real, sustained
    presence from isolated false-positive detections.

    Gets the density of every window from first_appearance_density_curve(), then
    declares first appearance at the first window where density reaches
    `density_threshold` and stays there for `sustained_windows`
    consecutive windows. Detection is done separately for each station,
    since different cameras or burrows have independent timelines.

    Args:
        counts (pd.DataFrame): output of count_detections(), one row per
            sequence with a `sequence` column and one column per class
        detections (pd.DataFrame): output of parse_detections() /
            sequence_calculation(), used to look up the station, time and
            file of each sequence
        target_class (str): the class column in `counts` to track
            (e.g. "owl_juvenile")
        station_col (str): column in detections with the station or camera
        window_size (int): number of consecutive sequences per window
        step_size (int): number of sequences to slide the window forward
        density_metric (str): "fraction" = fraction of sequences in the
            window with target_class > 0; "sum" = total target_class
            count summed across the window (weights multi-individual
            detections more heavily)
        density_threshold (float): density value that must be reached for
            a window to count as a candidate. For "fraction" this is a
            0-1 proportion. For "sum" it is an absolute count and should
            be scaled to window_size.
        sustained_windows (int): number of consecutive windows that must
            stay at or above density_threshold (guards against a single
            fluke window)
        timestamp_col (str): column in detections with the image timestamp
        file_col (str): column in detections with the image file path

    Returns:
        pd.DataFrame: one row per station with columns
            station, appeared (bool), first_appearance_sequence, first_appearance_datetime,
            first_appearance_filename, first_appearance_filepath, window_density, notes
    """
    # density of every window at every station (the threshold comes later)
    curve = first_appearance_density_curve(
        counts, detections, target_class, station_col=station_col,
        window_size=window_size, step_size=step_size,
        density_metric=density_metric, timestamp_col=timestamp_col,
        file_col=file_col
    )

    results = []

    # check one station at a time
    for station, windows in curve.groupby("station"):
        windows = windows.reset_index(drop=True)
        densities = windows["density"].tolist()

        # look for the first run of `sustained_windows` windows above the threshold
        first_appearance_pos = None
        for i in range(len(densities) - sustained_windows + 1):
            run = densities[i:i + sustained_windows]
            if all(d >= density_threshold for d in run):
                first_appearance_pos = i
                break

        if first_appearance_pos is not None:
            # first appearance starts at the first window of that run
            first = windows.iloc[first_appearance_pos]
            filepath = first["window_start_filepath"]
            results.append({
                "station": station,
                "appeared": True,
                "first_appearance_sequence": first["window_start_sequence"],
                "first_appearance_datetime": first["window_start_datetime"],
                "first_appearance_filename": os.path.basename(str(filepath)),
                "first_appearance_filepath": filepath,
                "window_density": round(first["density"], 3),
                "notes": (
                    f"First window of {window_size} sequences starting at "
                    f"sequence {first['window_start_sequence']} crossed density "
                    f"{density_threshold} ({density_metric}) and stayed "
                    f"crossed for {sustained_windows} consecutive windows."
                ),
            })
        else:
            # no first appearance: report the highest density we saw
            max_density = max(densities, default=0)
            results.append({
                "station": station,
                "appeared": False,
                "first_appearance_sequence": None,
                "first_appearance_datetime": None,
                "first_appearance_filename": None,
                "first_appearance_filepath": None,
                "window_density": round(max_density, 3),
                "notes": (
                    f"No sustained first appearance found. Max window density "
                    f"observed was {round(max_density, 3)}, below threshold "
                    f"of {density_threshold}."
                ),
            })

    return pd.DataFrame(results)
