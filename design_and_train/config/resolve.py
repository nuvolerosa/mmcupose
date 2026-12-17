"""Combine dataset pipelines with training settings and build baseline models.

The public load_* functions return configuration records for the runners.
Dataset pipelines define inputs and splits; model configs define training settings.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from importlib import import_module
from typing import Literal

# Model configuration modules and hyperparameter sets.
BASELINE_MODULES    = {
    "large_baseline": "config.model_large_baseline",
    "tiny_baseline": "config.model_tiny_baseline",
}
MODEL_DESIGN_MODULE = "config.model_md"
MMCUPOSE_MODULE     = "config.model_mmcupose"
HYPERP_ATTR         = {
    "_set_A": "hyperp_train_cfg_a",
    "_set_B": "hyperp_train_cfg_b",
}

# Dataset metadata and preprocessing selected by each split.
KNOWN_DATASETS: tuple[str, ...] = ("mars", "mmfi", "mri", "mmcupose")
Split                           = Literal["train", "test", "val", "unseen", "seen"]
INFO_ATTR                       = {
    "train": "train_info",
    "val": "val_info",
    "test": "test_info",      # Seen + unseen where subject splits are provided.
    "seen": "seen_info",      # Held-out samples from training subjects.
    "unseen": "unseen_info",  # Subjects absent from training.
}
PIPELINE_ATTR                   = {
    "train": "train_pipeline",
    "val": "test_pipeline",
    "test": "test_pipeline",
    "seen": "test_pipeline",
    "unseen": "test_pipeline",
}

# Input layout: f{frames}p{points}; optional _b{batch} supports legacy filenames.
# The batch tag selects a filename, while hyperparameters set training batch size.
DEFAULT_DATA_SPEC   = "f32p64"
DEFAULT_BATCH_TAG   = 128
DATA_SPEC_RE        = re.compile(
    r"^f(?P<frames>\d+)p(?P<points>\d+)(?:_b(?P<batch>\d+))?$",
    re.IGNORECASE,
)

# Configuration records returned to runners.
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
    """Dataset settings plus the training path, schedule, and hyperparameters."""
    train_root: str
    train_cfg: dict
    hyperp_train_cfg: dict
@dataclass
class BaselineRunConfig(TrainingRunConfig):
    """Shared training settings plus the baseline identifier and architecture."""
    model_id: str
    model_config: dict


# Internal helpers: resolve input layouts, dataset pipelines, and training settings.

def parse_data_spec(data_spec: str = DEFAULT_DATA_SPEC) -> tuple[int, int, int]:
    """Parse a data layout tag like 'f32p64' or 'f32p10_b128'."""
    match   = DATA_SPEC_RE.fullmatch(data_spec.strip())
    if match is None:
        raise ValueError(
            f"Invalid data_spec {data_spec!r}; expected 'f{{frames}}p{{points}}' "
            f"or 'f{{frames}}p{{points}}_b{{batch}}' (e.g. 'f32p10', 'f32p64_b128')"
        )
    frames  = int(match.group("frames"))
    points  = int(match.group("points"))
    batch   = int(match.group("batch") or DEFAULT_BATCH_TAG)
    return frames, points, batch

def data_pipeline_module_candidates(
    dataset: str,
    data_spec: str = DEFAULT_DATA_SPEC,
) -> list[str]:
    """Candidate config modules for dataset + f/p(/b) layout (first existing wins)."""
    if dataset not in KNOWN_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset!r}")
    frames, points, batch   = parse_data_spec(data_spec)
    return [
        f"config.data_pipeline_f{frames}p{points}_b{batch}_{dataset}",
        f"config.data_pipeline_f{frames}p{points}_{dataset}",
    ]

def _load_data_pipeline_config(
    dataset: str,
    split: Split,
    data_spec: str = DEFAULT_DATA_SPEC,
) -> dict:
    """Load split metadata and preprocessing from a dataset pipeline module."""
    if split not in INFO_ATTR:
        raise ValueError(f"Unknown split: {split!r}")

    candidates                              = data_pipeline_module_candidates(dataset, data_spec)
    data_mod                                = None
    last_exc: ModuleNotFoundError | None    = None
    for module_name in candidates:
        try:
            data_mod    = import_module(module_name)
            break
        except ModuleNotFoundError as exc:
            last_exc    = exc
    if data_mod is None:
        raise ModuleNotFoundError(
            f"No data pipeline config for dataset={dataset!r}, "
            f"data_spec={data_spec!r} (tried {candidates!r})"
        ) from last_exc

    # Preserve the original mRI protocol: evaluation uses the validation metadata.
    if split == "test" and dataset == "mri":
        data_info   = data_mod.val_info
    else:
        info_attr   = INFO_ATTR[split]
        if not hasattr(data_mod, info_attr):
            raise ValueError(
                f"Dataset {dataset!r} has no {info_attr!r} "
                f"(split={split!r}; define it in the data pipeline config)"
            )
        data_info   = getattr(data_mod, info_attr)

    return {
        "data_root": data_mod.data_root,
        "data_info": data_info,
        "data_prefix": data_mod.data_prefix,
        "pipeline": getattr(data_mod, PIPELINE_ATTR[split]),
        "keypoints_involved": data_mod.keypoints_involved,
        "num_frames": data_mod.num_frames,
        "point_cloud_size": data_mod.point_cloud_size,
    }


def _load_hyperp_train_cfg(model_mod, hyperp_train_id: str) -> dict:
    """Select a hyperparameter dictionary from the model configuration."""
    extra   = getattr(model_mod, "hyperp_train_cfgs", None)
    if isinstance(extra, dict) and hyperp_train_id in extra:
        return dict(extra[hyperp_train_id])
    if hyperp_train_id not in HYPERP_ATTR:
        known   = list(extra) if isinstance(extra, dict) else list(HYPERP_ATTR)
        raise ValueError(
            f"Unknown hyperparameter set: {hyperp_train_id!r} (known: {known})"
        )
    return dict(getattr(model_mod, HYPERP_ATTR[hyperp_train_id]))

def _load_training_run_config(
    model_module: str,
    dataset: str,
    hyperp_train_id: str,
    split: Split = "train",
    data_spec: str = DEFAULT_DATA_SPEC,
) -> TrainingRunConfig:
    """Combine dataset and training settings for model-design or mmcupose."""
    model_mod   = import_module(model_module)
    data_cfg    = _load_data_pipeline_config(dataset, split, data_spec)

    return TrainingRunConfig(
        train_root=model_mod.train_root,
        train_cfg=dict(getattr(model_mod, f"train_cfg_{dataset}")),
        hyperp_train_cfg=_load_hyperp_train_cfg(model_mod, hyperp_train_id),
        **data_cfg,
    )

# Public loaders used by training, quantization, and evaluation runners.
def load_dataset_config(
    dataset: str,
    split: Split = "train",
    data_spec: str = DEFAULT_DATA_SPEC,
) -> DatasetRunConfig:
    """Load dataset settings without selecting a model or hyperparameter set."""
    return DatasetRunConfig(**_load_data_pipeline_config(dataset, split, data_spec))

def load_md_config(
    dataset: str,
    hyperp_train_id: str,
    split: Split = "train",
    data_spec: str = DEFAULT_DATA_SPEC,
) -> TrainingRunConfig:
    """Load model-design training settings and the selected dataset pipeline."""
    return _load_training_run_config(
        MODEL_DESIGN_MODULE,
        dataset,
        hyperp_train_id,
        split=split,
        data_spec=data_spec,
    )

def load_mmcupose_config(
    dataset: str,
    hyperp_train_id: str,
    split: Split = "train",
    data_spec: str = DEFAULT_DATA_SPEC,
) -> TrainingRunConfig:
    """Load mmcupose training settings and the selected dataset pipeline."""
    return _load_training_run_config(
        MMCUPOSE_MODULE,
        dataset,
        hyperp_train_id,
        split=split,
        data_spec=data_spec,
    )

def load_baseline_config(
    baseline: str,
    dataset: str,
    hpid: str,
    split: Split = "train",
    data_spec: str = DEFAULT_DATA_SPEC,
) -> BaselineRunConfig:
    """Load baseline architecture, training settings, and dataset preprocessing."""
    if baseline not in BASELINE_MODULES:
        raise ValueError(f"Unknown baseline: {baseline!r}")

    model_mod   = import_module(BASELINE_MODULES[baseline])
    data_cfg    = _load_data_pipeline_config(dataset, split, data_spec)

    return BaselineRunConfig(
        train_root=model_mod.train_root,
        model_id=model_mod.model_id,
        model_config=dict(model_mod.model_config),
        train_cfg=dict(getattr(model_mod, f"train_cfg_{dataset}")),
        hyperp_train_cfg=_load_hyperp_train_cfg(model_mod, hpid),
        **data_cfg,
    )


# Baseline construction; MD and mmcupose runners instantiate their model classes.
def build_baseline_model(
    baseline: str,
    cfg: BaselineRunConfig,
    optimizer=None,
    in_channels: int = 6,
):
    """Build a baseline for the configured input dimensions, joints, and loss."""
    if baseline == "large_baseline":
        from models.large_baseline.mmmesh import MmMeshPredictorTF

        model_config_train                                      = copy.deepcopy(cfg.model_config)
        model_config_train["fusion_module_cfg"]["channels"][-1] = (
            len(cfg.keypoints_involved) * 3
        )
        # Adapt PointNet widths to the selected input feature count.
        concat_channels                                                             = min(4, in_channels)
        base_out                                                                    = model_config_train["base_pointnet_cfg"]["channels"][3] + concat_channels
        model_config_train["base_pointnet_cfg"]["channels"]                         = [
            in_channels,
            *model_config_train["base_pointnet_cfg"]["channels"][1:],
        ]
        model_config_train["global_module_cfg"]["global_pointnet_cfg"]["channels"]  = [
            base_out,
            *model_config_train["global_module_cfg"]["global_pointnet_cfg"]["channels"][1:],
        ]
        model_config_train["anchor_module_cfg"]["anchor_pointnet_cfg"]["channels"]  = [
            3 + base_out,
            *model_config_train["anchor_module_cfg"]["anchor_pointnet_cfg"]["channels"][1:],
        ]

        model   = MmMeshPredictorTF(
            model_config_train["base_pointnet_cfg"],
            model_config_train["global_module_cfg"],
            model_config_train["anchor_module_cfg"],
            model_config_train["fusion_module_cfg"],
            point_cloud_size=cfg.point_cloud_size,
            frame_len=cfg.num_frames,
            in_channels=in_channels,
            criterion=cfg.hyperp_train_cfg["loss_function"],
        )
        model.build(input_shape=(1, cfg.num_frames, cfg.point_cloud_size, in_channels))
        model.summary(expand_nested=True)
        return model

    if baseline == "tiny_baseline":
        from models.tiny_baseline.tinyssimo import get_tinyssimonn

        input_shape = (cfg.num_frames, cfg.point_cloud_size, in_channels)
        model       = get_tinyssimonn(
            input_shape,
            cnn_cfg=cfg.model_config["cnn_cfg"],
            tcn_cfg=cfg.model_config["tcn_cfg"],
            reg_cfg=cfg.model_config["reg_cfg"],
            num_outputs=len(cfg.keypoints_involved) * 3,
        )
        if optimizer is None:
            raise ValueError("optimizer is required for tiny_baseline")
        model.compile(optimizer=optimizer, loss=cfg.hyperp_train_cfg["loss_function"])
        model.summary()
        return model

    raise ValueError(f"Unknown baseline: {baseline!r}")
