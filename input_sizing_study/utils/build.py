"""Build study static mmcupose graphs and copy weights from trained SavedModels."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import tensorflow as tf

from quantize_and_test.utils.copy_weights import copy_weights, verify_forward_match

_STUDY_ROOT = Path(__file__).resolve().parents[1]

_BACKBONE_MODULES = {
    "tcn": "qc_tcn",
    "srnn": "qc_srnn",
}


def _prefer_study_models_package() -> None:
    """Make bare ``models`` resolve to ``input_sizing_study/models``.

    ``design_and_train`` is often on ``PYTHONPATH`` (quantize runners). Its
    ``models/`` package then shadows the study's parameterized static graphs and
    ``static_model(num_frames=...)`` fails. Force the study root first and drop
    any cached ``models*`` modules that came from ``design_and_train``.
    """
    study_root = str(_STUDY_ROOT)
    while study_root in sys.path:
        sys.path.remove(study_root)
    sys.path.insert(0, study_root)

    for name in list(sys.modules):
        if name != "models" and not name.startswith("models."):
            continue
        mod = sys.modules.get(name)
        if mod is None:
            continue
        file = getattr(mod, "__file__", None) or ""
        paths = list(getattr(mod, "__path__", []) or [])
        origins = [file, *paths]
        if any("design_and_train" in p for p in origins):
            del sys.modules[name]


def import_predictor(ablation_case: str, temporal_backbone: str):
    """Return the uninitialized static class under ``models.static``."""
    mod = _BACKBONE_MODULES.get(temporal_backbone)
    if mod is None:
        raise ValueError(
            f"Unknown temporal_backbone={temporal_backbone!r}; "
            f"expected one of {sorted(_BACKBONE_MODULES)}"
        )
    _prefer_study_models_package()
    module = importlib.import_module(
        f"models.static.{ablation_case}.{mod}"
    )
    module_file = Path(getattr(module, "__file__", "") or "")
    if "input_sizing_study" not in module_file.as_posix():
        raise ImportError(
            f"Expected study static model under input_sizing_study, got {module_file}"
        )
    return getattr(module, "static_model")


def build_model(
    ablation_case: str,
    temporal_backbone: str,
    full_model_path: str | Path | None = None,
    *,
    full_model: tf.keras.Model | None = None,
    njoint: int,
    num_frames: int,
    point_cloud_size: int,
    in_channels: int = 6,
    input_size: tuple[int, int, int, int] | None = None,
    verify_forward: bool = True,
    forward_atol: float = 1e-5,
) -> tf.keras.Model:
    """Rebuild ``input_sizing_study`` static graph and copy trained weights.

    Instantiates ``models.static.<case>.qc_*`` with explicit
    ``(num_frames, point_cloud_size, in_channels)`` so every study layout works.

    Pass ``full_model=`` to reuse an already-loaded SavedModel (avoids a second
    disk load). Otherwise ``full_model_path`` is required and loaded here.
    """
    if full_model is None:
        if full_model_path is None:
            raise ValueError("Provide full_model= or full_model_path=")
        full_model = tf.keras.models.load_model(Path(full_model_path), compile=False)

    if input_size is None:
        input_size = (1, num_frames, point_cloud_size, in_channels)

    dummy_input = tf.zeros(input_size, dtype=tf.float32)

    qc_cls = import_predictor(ablation_case, temporal_backbone)
    qc_model = qc_cls(
        njoint=njoint,
        num_frames=num_frames,
        point_cloud_size=point_cloud_size,
        in_channels=in_channels,
    )
    _ = qc_model(dummy_input, training=False)

    report = copy_weights(full_model, qc_model, strict=False)
    for line in report.submodule_pairs:
        print(f"  weights: {line}")
    if report.skipped_dst:
        print("  weights: submodule copy had gaps, structure fallback may apply")
        try:
            qc_model.set_weights(full_model.get_weights())
            print("  weights: applied flat set_weights fallback")
        except ValueError as exc:
            raise RuntimeError(
                "Submodule weight copy incomplete and flat fallback failed: "
                + "; ".join(report.skipped_dst)
            ) from exc
    print(f"{ablation_case} weights: copied {report.copied} submodule(s)")

    if verify_forward:
        max_diff = verify_forward_match(
            full_model, qc_model, dummy_input
        )
        print(f"Forward check max|src-dst|={max_diff:.6e} (atol={forward_atol})")
        if max_diff > forward_atol:
            raise RuntimeError(
                f"Weight copy verification failed: max diff {max_diff} > {forward_atol}"
            )

    return qc_model
