"""Resolve MARS input-sizing study settings and feature-channel selections."""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import import_module
from typing import Literal

Split = Literal["train", "test", "val"]

MMCUPOSE_MODULE     = "config.model_mmcupose"
DEFAULT_DATA_SPEC   = "f32p64"
DEFAULT_BATCH_TAG   = 128

# The optional batch tag supports legacy pipeline filenames, not training batch size.
DATA_SPEC_RE = re.compile(
    r"^f(?P<frames>\d+)p(?P<points>\d+)(?:_b(?P<batch>\d+))?$",
    re.IGNORECASE,
)

INFO_ATTR = {
    "train": "train_info",
    "val": "val_info",
    "test": "test_info",
}
PIPELINE_ATTR = {
    "train": "train_pipeline",
    "val": "test_pipeline",
    "test": "test_pipeline",
}

# Post-pipeline channel order: [x, y, z, range, Doppler, intensity].
FEATURE_CHANNEL_INDEX = {"x": 0, "y": 1, "z": 2, "r": 3, "d": 4, "i": 5}


@dataclass
class DatasetRunConfig:
    """Dataset paths, preprocessing, and input/output dimensions."""
    data_root: str
    data_info: str
    data_prefix: dict
    pipeline: list
    keypoints_involved: list
    num_frames: int
    point_cloud_size: int


@dataclass
class TrainingRunConfig(DatasetRunConfig):
    """Dataset settings plus the study output path and training settings."""
    train_root: str
    train_cfg: dict
    hyperp_train_cfg: dict


def feature_indices(feature: str) -> tuple[int, ...]:
    """Map a feature tag such as 'xyzrdi' or 'xyzr' to channel indices."""
    tag = feature.strip().lower()
    try:
        return tuple(FEATURE_CHANNEL_INDEX[ch] for ch in tag)
    except KeyError as exc:
        raise ValueError(
            f"Invalid feature tag {feature!r}; expected letters from {{x,y,z,r,d,i}}"
        ) from exc


def parse_data_spec(data_spec: str = DEFAULT_DATA_SPEC) -> tuple[int, int, int]:
    """Parse f{frames}p{points}, optionally with a legacy _b{batch} filename tag."""
    match = DATA_SPEC_RE.fullmatch(data_spec.strip())
    if match is None:
        raise ValueError(
            f"Invalid data_spec {data_spec!r}; expected 'f{{frames}}p{{points}}' "
            "or 'f{frames}p{points}_b{batch}'"
        )
    frames  = int(match.group("frames"))
    points  = int(match.group("points"))
    batch   = int(match.group("batch") or DEFAULT_BATCH_TAG)
    return frames, points, batch


def data_pipeline_module_candidates(
    dataset: str,
    data_spec: str = DEFAULT_DATA_SPEC,
) -> list[str]:
    """Return study pipeline module candidates for the selected MARS layout."""
    if dataset != "mars":
        raise ValueError(f"The input-sizing study supports only 'mars', got {dataset!r}")
    frames, points, batch = parse_data_spec(data_spec)
    return [
        f"config.data_pipeline_f{frames}p{points}_{dataset}",
        f"config.data_pipeline_f{frames}p{points}_b{batch}_{dataset}",
    ]


def _load_data_pipeline_config(
    dataset: str,
    split: Split,
    data_spec: str = DEFAULT_DATA_SPEC,
) -> dict:
    """Select split metadata and preprocessing from the input-layout module."""
    if split not in INFO_ATTR:
        raise ValueError(f"Unknown split: {split!r}")

    candidates  = data_pipeline_module_candidates(dataset, data_spec)
    data_mod    = None
    last_exc    = None
    for module_name in candidates:
        try:
            data_mod = import_module(module_name)
            break
        except ModuleNotFoundError as exc:
            last_exc = exc
    if data_mod is None:
        raise ModuleNotFoundError(
            f"No data pipeline config for dataset={dataset!r}, "
            f"data_spec={data_spec!r} (tried {candidates!r})"
        ) from last_exc

    return {
        "data_root": data_mod.data_root,
        "data_info": getattr(data_mod, INFO_ATTR[split]),
        "data_prefix": data_mod.data_prefix,
        "pipeline": getattr(data_mod, PIPELINE_ATTR[split]),
        "keypoints_involved": data_mod.keypoints_involved,
        "num_frames": data_mod.num_frames,
        "point_cloud_size": data_mod.point_cloud_size,
    }


def load_dataset_config(
    dataset: str,
    split: Split = "train",
    data_spec: str = DEFAULT_DATA_SPEC,
) -> DatasetRunConfig:
    """Load MARS settings for training, evaluation, or calibration data."""
    return DatasetRunConfig(**_load_data_pipeline_config(dataset, split, data_spec))


def load_mmcupose_config(
    dataset: str,
    hyperp_train_id: str,
    split: Split = "train",
    data_spec: str = DEFAULT_DATA_SPEC,
) -> TrainingRunConfig:
    """Load the study's fixed _set_A settings and selected MARS input layout."""
    if hyperp_train_id != "_set_A":
        raise ValueError(
            f"The input-sizing study supports only '_set_A', got {hyperp_train_id!r}"
        )
    data_cfg    = _load_data_pipeline_config(dataset, split, data_spec)
    model_mod   = import_module(MMCUPOSE_MODULE)
    return TrainingRunConfig(
        train_root          = model_mod.train_root,
        train_cfg           = dict(model_mod.train_cfg_mars),
        hyperp_train_cfg    = dict(model_mod.hyperp_train_cfg_a),
        **data_cfg,
    )
