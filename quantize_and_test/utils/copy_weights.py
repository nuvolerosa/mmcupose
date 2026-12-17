"""Shared helpers for copying trained model weights into static inference graphs."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

import tensorflow as tf

# Trained attribute -> destination attribute candidates (first match on dst wins).
SUBMODULE_DST_ALIASES: dict[str, tuple[str, ...]] = {
    "base_pointnet": ("base_pointnet", ),
    "global_pointnet": ("gpointnet", "global_pointnet"),
    "global_rnn": ("grnn", "global_rnn"),
    "anchor_module": ("anchor_module", ),
    "fusion_module": ("fusion_module", ),
}

def resolve_submodule_pairs(src: tf.keras.Model, dst: tf.keras.Model) -> list[tuple[str, str]]:
    """Build (src_attr, dst_attr) pairs from trained attrs and static naming."""
    pairs: list[tuple[str, str]] = []
    used_dst: set[str] = set()
    for src_attr, dst_candidates in SUBMODULE_DST_ALIASES.items():
        if not hasattr(src, src_attr):
            continue
        dst_attr = next(
            (name for name in dst_candidates if hasattr(dst, name) and name not in used_dst),
            None,
        )
        if dst_attr is None:
            continue
        used_dst.add(dst_attr)
        pairs.append((src_attr, dst_attr))
    return pairs


@dataclass
class WeightCopyReport:
    copied: int = 0
    skipped_dst: list[str] = field(default_factory=list)
    submodule_pairs: list[str] = field(default_factory=list)


def reorder_list_pointnet_to_interleaved(weights: list) -> list:
    """Reorder list-based GlobalPointNet weights to conv+bn block layout.

    Legacy list-based GlobalPointNet models store all conv layers, then all BN
    gamma/beta, then all BN moving statistics. The static PointNet blocks use interleaved
    conv+bn blocks per stage.
    """
    if len(weights) not in (18, 20):
        raise ValueError(f"Expected 18 or 20 GlobalPointNet tensors, got {len(weights)}")
    conv            = weights[:6]
    gammas_betas    = weights[6:12]
    means_vars      = weights[12:18]
    reordered: list = []
    for i in range(3):
        reordered.extend([
            conv[i * 2],
            conv[i * 2 + 1],
            gammas_betas[i * 2],
            gammas_betas[i * 2 + 1],
            means_vars[i * 2],
            means_vars[i * 2 + 1],
        ])
    if len(weights) == 20:
        reordered.extend(weights[18:])
    return reordered


def _weights_compatible(src_weights: list, dst_weights: list) -> bool:
    if len(src_weights) != len(dst_weights):
        return False
    return all(sw.shape == dw.shape for sw, dw in zip(src_weights, dst_weights))


def _set_submodule_weights(
    dst: tf.keras.Model,
    src_weights: list,
    *,
    label: str,
) -> None:
    dst_weights = dst.get_weights()
    if _weights_compatible(src_weights, dst_weights):
        dst.set_weights(src_weights)
        return

    reordered = reorder_list_pointnet_to_interleaved(src_weights)
    if _weights_compatible(reordered, dst_weights):
        dst.set_weights(reordered)
        return

    mismatches = []
    for i, (sw, dw) in enumerate(zip(src_weights, dst_weights)):
        if sw.shape != dw.shape:
            mismatches.append(f"  [{i}] {sw.shape} vs {dw.shape}")
    if len(src_weights) != len(dst_weights):
        mismatches.insert(0, f"  count {len(src_weights)} vs {len(dst_weights)}")
    raise ValueError(f"Cannot copy weights for {label}:\n" + "\n".join(mismatches))


def copy_submodule_weights(
    src: tf.keras.Model,
    dst: tf.keras.Model,
    *,
    label: str,
) -> int:
    """Copy one submodule via ``set_weights`` (with PointNet reorder if needed)."""
    _set_submodule_weights(dst, src.get_weights(), label=label)
    return len(dst.get_weights())


def copy_weights_by_submodules(
    src: tf.keras.Model,
    dst: tf.keras.Model,
    *,
    pairs: list[tuple[str, str]] | tuple[tuple[str, str], ...] | None = None,
    strict: bool = True,
) -> WeightCopyReport:
    """Copy weights submodule-by-submodule using explicit attribute names."""
    if pairs is None:
        pairs = resolve_submodule_pairs(src, dst)
    report = WeightCopyReport()
    for src_attr, dst_attr in pairs:
        if not hasattr(src, src_attr):
            continue
        if not hasattr(dst, dst_attr):
            report.skipped_dst.append(f"{dst_attr} (missing on destination)")
            continue
        src_mod     = getattr(src, src_attr)
        dst_mod     = getattr(dst, dst_attr)
        pair_label  = f"{src_attr} -> {dst_attr}"
        try:
            n = copy_submodule_weights(src_mod, dst_mod, label=pair_label)
        except ValueError as exc:
            report.skipped_dst.append(f"{pair_label}: {exc}")
            continue
        report.copied += 1
        report.submodule_pairs.append(f"{pair_label} ({n} tensors)")

    if strict and report.skipped_dst:
        raise RuntimeError("Submodule weight copy failed:\n  " + "\n  ".join(report.skipped_dst))
    return report


def copy_weights(
    src: tf.keras.Model,
    dst: tf.keras.Model,
    *,
    strict: bool = True,
) -> WeightCopyReport:
    """Copy trained weights into a static graph by matching submodule names."""
    return copy_weights_by_submodules(src, dst, strict=strict)


def verify_forward_match(
    src: tf.keras.Model,
    dst: tf.keras.Model,
    inputs: tf.Tensor,
) -> float:
    """Run one forward pass; return max abs diff (float32)."""
    out_src = src(inputs, training=False)
    try:
        out_dst = dst(inputs, training=False)
    except TypeError:
        out_dst = dst(inputs)
    if out_src.shape != out_dst.shape:
        raise ValueError(
            f"Output shape mismatch after weight copy: {out_src.shape} vs {out_dst.shape}")
    max_diff = float(tf.reduce_max(tf.abs(out_src - out_dst)).numpy())
    if not isfinite(max_diff):
        raise RuntimeError("Forward verification failed: model output difference contains NaN or infinity")
    return max_diff
