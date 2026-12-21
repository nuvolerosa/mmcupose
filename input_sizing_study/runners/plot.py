#!/usr/bin/env python3
"""Plot input-sizing study MPJPE panels (time frames / points / features).

Discovers split-specific ``eval_{split}.txt`` logs (and legacy ``eval.txt``) under ``--logs-root`` (also accepts legacy
``*/eval_metrics/*.txt``). Prefers INT8 MPJPE (last MPJPE line in the float-vs-
quant log); use ``--source float`` for the Keras section.

Saves under ``input_sizing_study/logs/mmcupose/plots/<case>/<tb>/<dataset>/<hpid>/``:
  - ``input_ablation_test.png``          — combined figure (available panels only)
  - ``mpjpe_vs_time_frames_test.png``
  - ``mpjpe_vs_point_clouds_test.png``
  - ``mpjpe_vs_features_test.png``

Error bars show the interquartile range (25th–75th percentile) across evaluated samples.

Missing ablations are skipped with a warning (e.g. no reference / features yet).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
sys.path.insert(0, ROOT)
REPO_ROOT = os.path.abspath(os.path.join(ROOT, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib.pyplot as plt
import numpy as np

from config.resolve import DATA_SPEC_RE

FIGURES_DIR = Path(ROOT) / "logs" / "mmcupose" / "plots"
# Discover the full-input f32p64 / xyzrdi reference in the study logs.
# External references remain explicit through --reference-log.

# Match the paper-style feature axis (reference first, then ablations).
FEATURE_ORDER = [
    "xyzrdi",
    "xyzdi",
    "xyzd",
    "xyzri",
    "xyzi",
    "xyzrd",
    "xyzr",
    "xyz",
]

TEAL        = "#2A9D8F"
ORANGE      = "#E07A3D"
REF_LINE    = "#9AA0A6"

# ||MPJPE: 3.9387 (-1.3498, +3.0393) cm || MPJPE (mean ± std): 6.1301 ± 6.4756 cm ||
_METRIC_RE = re.compile(
    r"\|\|(?P<name>MAE|MPJPE|P-MPJPE):\s*"
    r"(?P<median>[-+]?\d*\.?\d+)\s*"
    r"\((?P<lo>[-+]?\d*\.?\d+),\s*(?P<hi>[-+]?\d*\.?\d+)\)\s*cm\s*\|\|"
    r".*?\(mean\s*±\s*std\):\s*"
    r"(?P<mean>[-+]?\d*\.?\d+)\s*±\s*(?P<std>[-+]?\d*\.?\d+)\s*cm",
    re.DOTALL,
)


@dataclass(frozen=True)
class EvalPoint:
    data_spec: str
    frames: int
    points: int
    feature: str
    study_dir: str
    mpjpe_median: float
    mpjpe_iqr_lo: float
    mpjpe_iqr_hi: float
    is_reference: bool
    source: str  # "float" | "int8"
    path: Path


def _parse_data_spec(data_spec: str) -> tuple[int, int]:
    match = DATA_SPEC_RE.fullmatch(data_spec.strip())
    if match is None:
        raise ValueError(f"Invalid data_spec {data_spec!r}")
    return int(match.group("frames")), int(match.group("points"))


def _study_dir_for_path(path: Path, logs_root: Path) -> str:
    try:
        rel = path.resolve().relative_to(logs_root.resolve())
    except ValueError:
        return path.parent.name
    parts = rel.parts
    return parts[0] if parts else path.parent.name


def _is_reference(study_dir: str, data_spec: str, feature: str) -> bool:
    return data_spec == "f32p64" and feature == "xyzrdi"


def _pick_mpjpe_match(text: str, source: str):
    matches = [m for m in _METRIC_RE.finditer(text) if m.group("name") == "MPJPE"]
    if not matches:
        return None
    # Log order: float section first, INT8 second → last match is INT8.
    if source == "float":
        return matches[0]
    return matches[-1]


_SHAPE_RE = re.compile(
    r"Input dtype:.*?shape:\s*\(\s*1\s*,\s*(?P<frames>\d+)\s*,\s*(?P<points>\d+)\s*,\s*(?P<channels>\d+)\s*\)",
    re.DOTALL,
)


def _infer_layout_from_text(text: str, path: Path) -> tuple[str, str, int, int] | None:
    """Return (data_spec, feature, frames, points) from log fields, path, or I/O shape."""
    data_spec_m = re.search(r"^Data spec:\s*(\S+)", text, re.MULTILINE)
    feature_m   = re.search(r"^Feature:\s*(\S+)", text, re.MULTILINE)
    if data_spec_m is not None and feature_m is not None:
        data_spec   = data_spec_m.group(1)
        feature     = feature_m.group(1)
        try:
            frames, points = _parse_data_spec(data_spec)
        except ValueError:
            return None
        return data_spec, feature, frames, points

    # Study run dir: .../f16p64_xyzrdi/eval.txt
    parent = path.parent.name
    if "_" in parent:
        data_spec, feature = parent.rsplit("_", 1)
        try:
            frames, points = _parse_data_spec(data_spec)
            return data_spec, feature, frames, points
        except ValueError:
            pass

    # quantize_and_test logs: infer from TFLite I/O shape (1, F, P, C).
    shape_m = _SHAPE_RE.search(text)
    if shape_m is None:
        return None
    frames      = int(shape_m.group("frames"))
    points      = int(shape_m.group("points"))
    channels    = int(shape_m.group("channels"))
    data_spec   = f"f{frames}p{points}"
    feature     = "xyzrdi" if channels >= 6 else "xyz"
    return data_spec, feature, frames, points


def _parse_eval_log(
    path: Path,
    *,
    logs_root: Path | None,
    source: str,
    force_reference: bool = False,
) -> EvalPoint | None:
    text    = path.read_text(encoding="utf-8")
    layout  = _infer_layout_from_text(text, path)
    if layout is None:
        return None
    data_spec, feature, frames, points = layout

    m = _pick_mpjpe_match(text, source)
    if m is None:
        return None

    study_dir = (
        _study_dir_for_path(path, logs_root)
        if logs_root is not None
        else "reference"
    )
    is_ref = force_reference or _is_reference(study_dir, data_spec, feature)
    return EvalPoint(
        data_spec       = data_spec,
        frames          = frames,
        points          = points,
        feature         = feature,
        study_dir       = "reference" if is_ref else study_dir,
        mpjpe_median    = float(m.group("median")),
        mpjpe_iqr_lo    = float(m.group("lo")),
        mpjpe_iqr_hi    = float(m.group("hi")),
        is_reference    = is_ref,
        source          = source,
        path            = path,
    )


def _manual_reference_point(mpjpe_cm: float, *, source: str) -> EvalPoint:
    """Synthetic f32p64 / xyzrdi reference when the user supplies the MPJPE directly."""
    return EvalPoint(
        data_spec       = "f32p64",
        frames          = 32,
        points          = 64,
        feature         = "xyzrdi",
        study_dir       = "reference",
        mpjpe_median    = float(mpjpe_cm),
        mpjpe_iqr_lo    = 0.0,
        mpjpe_iqr_hi    = 0.0,
        is_reference    = True,
        source          = source,
        path            = Path(f"<manual:f32p64_xyzrdi={mpjpe_cm}>"),
    )


def _run_identity(path: Path) -> tuple[str, str, str, str]:
    """Read architecture, backbone, dataset, and hyperparameter ID from a report."""
    text    = path.read_text(encoding="utf-8")
    values  = []
    for field in ("Baseline", "Model id", "Dataset", "Hyperparameter set"):
        match = re.search(rf"^{field}:\s*(\S+)", text, re.MULTILINE)
        values.append(match.group(1) if match else "?")
    values[2] = values[2].removesuffix("_test").removesuffix("_val").removesuffix("_train")
    return tuple(values)


def _log_split(path: Path) -> str:
    """Read the evaluation split; legacy unsuffixed reports used test."""
    text    = path.read_text(encoding="utf-8")
    match   = re.search(r"^Dataset:\s*\S+_(train|val|test)\s*$", text, re.MULTILINE)
    if match:
        return match.group(1)
    name = path.stem.removeprefix("eval_")
    return name if name in ("train", "val", "test") else "test"


def collect_eval_points(
    logs_root: Path,
    *,
    source: str,
    reference_log: Path | None = None,
    reference_root: Path | None = None,
    reference_mpjpe: float | None = None,
    model_case: str | None = None,
    tb: str | None = None,
    dataset: str | None = None,
    hpid: str | None = None,
    split: str = "test",
) -> list[EvalPoint]:
    """Collect one split from eval_{split}.txt, with legacy eval.txt support."""
    logs_root = Path(logs_root)
    paths: list[Path] = []
    paths.extend(sorted(logs_root.rglob(f"eval_{split}.txt")))
    paths.extend(sorted(logs_root.rglob("eval.txt")))
    paths.extend(sorted(logs_root.rglob("eval_metrics/*.txt")))

    by_key: dict[tuple, EvalPoint] = {}
    identities  = set()
    requested   = (model_case, tb, dataset, hpid)
    for path in paths:
        if _log_split(path) != split:
            continue
        if path.name == "eval.txt" and path.with_name(f"eval_{split}.txt").is_file():
            continue
        identity = _run_identity(path)
        if any(wanted is not None and actual != wanted for wanted, actual in zip(requested, identity)):
            continue
        point = _parse_eval_log(path, logs_root=logs_root, source=source)
        if point is None:
            continue
        identities.add(identity)
        key                     = (point.data_spec, point.feature, point.source)
        prev                    = by_key.get(key)
        reference_dir           = "reference"
        in_reference_dir        = _study_dir_for_path(point.path, logs_root) == reference_dir
        prev_in_reference_dir   = prev is not None and _study_dir_for_path(prev.path, logs_root) == reference_dir
        if prev is None or (point.is_reference and not prev.is_reference) or (in_reference_dir and not prev_in_reference_dir):
            by_key[key] = point

    if len(identities) > 1:
        raise ValueError(
            "Multiple study runs found; select --model-case, --tb, --dataset, and --hpid "
            "to avoid mixing different model configurations"
        )

    if reference_mpjpe is not None:
        point = _manual_reference_point(reference_mpjpe, source=source)
        by_key[(point.data_spec, point.feature, point.source)] = point
        print(
            f"Reference: manual f32p64_xyzrdi MPJPE={point.mpjpe_median:.4f} cm [{source}]"
        )
    elif reference_log is not None:
        path = Path(reference_log)
        if not path.is_file():
            print(f"Warning: reference log not found: {path}")
        else:
            if _log_split(path) != split:
                raise ValueError(f"Reference log split does not match {split!r}: {path}")
            text        = path.read_text(encoding="utf-8")
            model_id_m  = re.search(r"^Model id:\s*(\S+)", text, re.MULTILINE)
            model_id    = model_id_m.group(1) if model_id_m else "?"
            point       = _parse_eval_log(
                path, logs_root=None, source=source, force_reference=True
            )
            if point is None:
                print(f"Warning: could not parse reference log: {path}")
            else:
                key = (point.data_spec, point.feature, point.source)
                by_key[key] = point
                print(
                    f"Reference: {path.name} (Model id: {model_id}) → "
                    f"{point.data_spec}_{point.feature} "
                    f"MPJPE={point.mpjpe_median:.4f} cm [{source}]"
                )
    elif reference_root is not None:
        print(
            f"Warning: --reference-root={reference_root} ignored; "
            "pass --reference-mpjpe or --reference-log"
        )

    if reference_mpjpe is None and reference_log is None:
        reference = by_key.get(("f32p64", "xyzrdi", source))
        if reference is not None:
            print(f"Reference: {reference.path} → f32p64_xyzrdi "
                  f"MPJPE={reference.mpjpe_median:.4f} cm [{source}]")
        else:
            print("Warning: no f32p64_xyzrdi reference evaluation found")

    return list(by_key.values())


def _reference_mpjpe(points: list[EvalPoint]) -> float | None:
    refs = [p for p in points if p.is_reference
            and p.data_spec == "f32p64" and p.feature == "xyzrdi"]
    return refs[0].mpjpe_median if refs else None


def _style_axes(ax, *, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, pad=8)
    ax.grid(True, axis="y", linestyle="-", linewidth=0.6, color="#D0D5DD", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#98A2B3")
    ax.spines["bottom"].set_color("#98A2B3")
    ax.tick_params(colors="#344054")


def _draw_reference_line(ax, ref: float | None) -> None:
    if ref is None:
        return
    ax.axhline(
        ref,
        color       = REF_LINE,
        linestyle   = "--",
        linewidth   = 1.2,
        zorder      = 1,
        label       = "Reference (f32p64, xyzrdi)",
    )


def _descending_categories(values: list[int]) -> list[int]:
    return sorted(set(values), reverse=True)


def _iqr_errors(points: list[EvalPoint]) -> np.ndarray:
    """Convert logged signed offsets into Matplotlib's lower/upper distances."""
    errors = np.array([[-p.mpjpe_iqr_lo, p.mpjpe_iqr_hi] for p in points], dtype=float).T
    if np.any(errors < 0):
        raise ValueError("Logged IQR offsets must have a nonpositive lower and nonnegative upper value")
    return errors


def _draw_iqr(ax, xs, ys, points: list[EvalPoint]) -> np.ndarray:
    errors = _iqr_errors(points)
    ax.errorbar(xs, ys, yerr=errors, fmt="none", ecolor="#344054",
                elinewidth=1.1, capsize=4, capthick=1.1, zorder=2.5)
    return errors


def _panel_ylim(ax, ys: list[float], ref: float | None, yerr: np.ndarray | None = None) -> None:
    vals = list(ys)
    if yerr is not None:
        vals.extend((np.asarray(ys) - yerr[0]).tolist())
        vals.extend((np.asarray(ys) + yerr[1]).tolist())
    if ref is not None:
        vals.append(ref)
    if not vals:
        return
    lo  = min(vals)
    hi  = max(vals)
    pad = max(0.12, 0.12 * (hi - lo + 1e-6))
    ax.set_ylim(lo - pad, hi + pad)


def _has_temporal(points: list[EvalPoint]) -> bool:
    return any(p.points == 64 and p.feature == "xyzrdi" for p in points)


def _has_density(points: list[EvalPoint]) -> bool:
    return any(p.frames == 32 and p.feature == "xyzrdi" for p in points)


def _has_features(points: list[EvalPoint]) -> bool:
    abl = (set(FEATURE_ORDER) - {"xyzrdi"})
    return any(
        p.frames == 32 and p.points == 64 and p.feature in abl for p in points
    )


def plot_temporal_resolution(ax, points: list[EvalPoint], ref: float | None) -> bool:
    """MPJPE vs frames (P=64, xyzrdi), x descending."""
    selected = [p for p in points if p.points == 64 and p.feature == "xyzrdi"]
    if not selected:
        return False

    by_f    = {p.frames: p for p in selected}
    cats    = _descending_categories(list(by_f))
    xs      = np.arange(len(cats))
    ys      = [by_f[f].mpjpe_median for f in cats]

    _draw_reference_line(ax, ref)
    ax.plot(xs, ys, color=TEAL, linewidth=2.0, zorder=2)
    yerr = _draw_iqr(ax, xs, ys, [by_f[f] for f in cats])
    for x, f, y in zip(xs, cats, ys):
        is_ref = by_f[f].is_reference or (ref is not None and abs(y - ref) < 1e-6)
        ax.plot(
            x,
            y,
            "o",
            markersize      = 8,
            markerfacecolor = "white" if is_ref else TEAL,
            markeredgecolor = TEAL,
            markeredgewidth = 2.0,
            zorder          = 3,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels([str(f) for f in cats])
    _style_axes(
        ax,
        xlabel  = r"Frames, $F$",
        ylabel  = "MPJPE (cm)",
        title   = r"Temporal resolution ($P = 64$, xyzrdi)",
    )
    _panel_ylim(ax, ys, ref, yerr)
    return True


def plot_point_density(ax, points: list[EvalPoint], ref: float | None) -> bool:
    """MPJPE vs points (F=32, xyzrdi), x descending."""
    selected = [p for p in points if p.frames == 32 and p.feature == "xyzrdi"]
    if not selected:
        return False

    by_p    = {p.points: p for p in selected}
    cats    = _descending_categories(list(by_p))
    xs      = np.arange(len(cats))
    ys      = [by_p[p].mpjpe_median for p in cats]

    _draw_reference_line(ax, ref)
    ax.plot(xs, ys, color=ORANGE, linewidth=2.0, zorder=2)
    yerr = _draw_iqr(ax, xs, ys, [by_p[p] for p in cats])
    for x, p, y in zip(xs, cats, ys):
        is_ref  = by_p[p].is_reference or (ref is not None and abs(y - ref) < 1e-6)
        marker  = "o" if is_ref else "s"
        ax.plot(
            x,
            y,
            marker,
            markersize      = 8,
            markerfacecolor = ORANGE if is_ref else "white",
            markeredgecolor = ORANGE,
            markeredgewidth = 2.0,
            zorder          = 3,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels([str(p) for p in cats])
    _style_axes(
        ax,
        xlabel  = r"Points per frame, $P$",
        ylabel  = "MPJPE (cm)",
        title   = r"Point-cloud density ($F = 32$, xyzrdi)",
    )
    _panel_ylim(ax, ys, ref, yerr)
    return True


def plot_features(ax, points: list[EvalPoint], ref: float | None) -> bool:
    """MPJPE vs feature set (F=32, P=64)."""
    selected        = [p for p in points if p.frames == 32 and p.points == 64]
    abl_features    = (set(FEATURE_ORDER) - {"xyzrdi"})
    if not selected or not any(p.feature in abl_features for p in selected):
        return False

    by_feature: dict[str, EvalPoint] = {}
    for p in selected:
        prev = by_feature.get(p.feature)
        if prev is None or (p.is_reference and not prev.is_reference):
            by_feature[p.feature] = p

    ordered = [by_feature[f] for f in FEATURE_ORDER if f in by_feature]
    labels  = [p.feature for p in ordered]
    ys      = [p.mpjpe_median for p in ordered]
    xs      = np.arange(len(ordered))
    colors  = [TEAL if f == "xyzrdi" else ORANGE for f in labels]

    _draw_reference_line(ax, ref)
    ax.bar(xs, ys, color=colors, width=0.72, zorder=2, edgecolor="none")
    yerr = _draw_iqr(ax, xs, ys, ordered)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    _style_axes(
        ax,
        xlabel  = "Feature combination",
        ylabel  = "MPJPE (cm)",
        title   = r"Point features ($F = 32$, $P = 64$)",
    )
    _panel_ylim(ax, ys, ref, yerr)
    return True


def save_combined_figure(
    points: list[EvalPoint], out_path: Path, *, source: str
) -> Path | None:
    ref         = _reference_mpjpe(points)
    available   = []
    if _has_temporal(points):
        available.append(("time_frames", plot_temporal_resolution))
    if _has_density(points):
        available.append(("point_clouds", plot_point_density))
    if _has_features(points):
        available.append(("features", plot_features))
    if not available:
        return None

    n           = len(available)
    fig, axes   = plt.subplots(1, n, figsize=(4.5 * n, 3.8), dpi=160)
    if n == 1:
        axes = [axes]
    for ax, (_, fn) in zip(axes, available):
        fn(ax, points, ref)

    if ref is not None:
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9)

    fig.suptitle(
        f"Input ablation — median MPJPE ({source})",
        fontsize    = 13,
        y           = 1.02,
    )
    fig.tight_layout()
    fig.text(0.5, -0.025, "Error bars: IQR (25th–75th percentile)",
             ha="center", fontsize=9, color="#344054")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_single_panel(
    kind: str, points: list[EvalPoint], out_path: Path, *, source: str
) -> Path | None:
    ref     = _reference_mpjpe(points)
    fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=160)
    writers = {
        "time_frames": plot_temporal_resolution,
        "point_clouds": plot_point_density,
        "features": plot_features,
    }
    ok = writers[kind](ax, points, ref)
    if not ok:
        plt.close(fig)
        return None
    fig.tight_layout()
    fig.text(0.5, -0.025, "Error bars: IQR (25th–75th percentile)",
             ha="center", fontsize=9, color="#344054")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices = ["all", "combined", "time_frames", "point_clouds", "features"],
        default = "all",
        help    = "Which figure(s) to write (default: all)",
    )
    parser.add_argument(
        "--logs-root",
        type    = Path,
        default = Path(ROOT) / "logs" / "mmcupose",
        help    = "Root of study logs (default: input_sizing_study/logs/mmcupose)",
    )
    parser.add_argument(
        "--out-dir",
        type    = Path,
        default = None,
        help    = "Output directory (default: plots/<case>/<tb>/<dataset>/<hpid>)",
    )
    parser.add_argument(
        "--source",
        choices = ["int8", "float"],
        default = "int8",
        help    = "Which MPJPE block to plot (default: int8 = last MPJPE in eval log)",
    )
    parser.add_argument(
        "--reference-mpjpe",
        type    = float,
        default = None,
        help    = "Manual f32p64 xyzrdi reference MPJPE in cm (e.g. 4.8)",
    )
    parser.add_argument(
        "--reference-log",
        type    = Path,
        default = None,
        help    = "Optional f32p64 xyzrdi reference eval log (must match study backbone, e.g. SRNN)",
    )
    parser.add_argument(
        "--reference-root",
        type    = Path,
        default = None,
        help    = "Unused unless paired with an explicit --reference-log (kept for CLI compatibility)",
    )
    parser.add_argument("--model-case", help="Architecture case to plot")
    parser.add_argument("--tb", help="Temporal backbone to plot")
    parser.add_argument("--dataset", help="Dataset to plot")
    parser.add_argument("--hpid", help="Hyperparameter set to plot")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    args = parser.parse_args()

    points = collect_eval_points(
        args.logs_root,
        source          = args.source,
        reference_log   = args.reference_log,
        reference_root  = args.reference_root,
        reference_mpjpe = args.reference_mpjpe,
        model_case      = args.model_case,
        tb              = args.tb,
        dataset         = args.dataset,
        hpid            = args.hpid,
        split           = args.split,
    )
    if not points:
        raise SystemExit(f"No eval logs found under {args.logs_root}")

    print(f"Loaded {len(points)} eval point(s) from {args.logs_root} [{args.source}]")
    for p in sorted(points, key=lambda x: (x.study_dir, x.data_spec, x.feature)):
        tag = "ref" if p.is_reference else "abl"
        print(
            f"  [{tag}] {p.study_dir}/{p.data_spec}_{p.feature}  "
            f"MPJPE={p.mpjpe_median:.4f} cm"
        )

    identity    = next((_run_identity(point.path) for point in points if point.path.is_file()), None)
    out_dir     = args.out_dir or (FIGURES_DIR.joinpath(*identity) if identity else FIGURES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Path]] = []
    if args.case in ("all", "combined"):
        jobs.append(("combined", out_dir / f"input_ablation_{args.split}.png"))
    if args.case in ("all", "time_frames"):
        jobs.append(("time_frames", out_dir / f"mpjpe_vs_time_frames_{args.split}.png"))
    if args.case in ("all", "point_clouds"):
        jobs.append(("point_clouds", out_dir / f"mpjpe_vs_point_clouds_{args.split}.png"))
    if args.case in ("all", "features"):
        jobs.append(("features", out_dir / f"mpjpe_vs_features_{args.split}.png"))

    for kind, path in jobs:
        if kind == "combined":
            written = save_combined_figure(points, path, source=args.source)
        else:
            written = save_single_panel(kind, points, path, source=args.source)
        if written is None:
            print(f"Skip {kind}: not enough eval points yet")
        else:
            print(f"Wrote {written}")


if __name__ == "__main__":
    main()
