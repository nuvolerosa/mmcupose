#!/usr/bin/env python3
"""Export all input-study .tflite files to TFLM C++ arrays and headers.

Source: input_sizing_study/logs/mmcupose/.
Destination: externals/tflite-micro/runners_mmcupose/models/input_sizing_study/.
Run directories are mirrored, with concise filenames such as
``time_frame_GF_woa_1tb_tcn_f8p64.h``. Existing flatbuffer bytes are embedded
unchanged; no model construction, quantization, or evaluation is performed.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT           = Path(__file__).resolve().parents[2]
DEFAULT_SRC_ROOT    = REPO_ROOT / "input_sizing_study" / "logs" / "mmcupose"
TFLM_RUNNER_ROOT    = REPO_ROOT / "externals" / "tflite-micro" / "runners_mmcupose"
DEFAULT_DST_ROOT    = TFLM_RUNNER_ROOT / "models" / "input_sizing_study"
STUDY_NAMES         = {
    "reference": "reference",
    "time_frames_ablation": "time_frame",
    "point_clouds_ablation": "point_cloud",
    "features_ablation": "features",
}


def _array_name_for(tflite_path: Path, src_root: Path) -> str:
    """Use short study/backbone/layout names, retaining channels where needed."""
    relative_dir = tflite_path.parent.relative_to(src_root)
    if relative_dir.parts and relative_dir.parts[0] in STUDY_NAMES:
        study, case, tb, dataset, hpid, layout = relative_dir.parts
        data_spec, channels = layout.rsplit("_", 1)
        name = f"{STUDY_NAMES[study]}_{case}_{tb}_{data_spec}"
        if study == "features_ablation" or channels != "xyzrdi":
            name += f"_{channels}"
        if dataset != "mars" or hpid != "_set_A":
            name += f"_{dataset}_{hpid.lstrip('_')}"
        if tflite_path.stem != "saved_model":
            name += f"_{tflite_path.stem}"
    else:
        # Also support profiling-only files under calibration_models/.
        name = "_".join((*relative_dir.parts, tflite_path.stem))
    name = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    return f"model_{name}" if name[0].isdigit() else name


def export_tflite_to_c(tflite_path: Path, *, src_root: Path, dst_root: Path):
    """Embed one flatbuffer beside a matching header in its mirrored run directory."""
    array_name  = _array_name_for(tflite_path, src_root)
    out_dir     = dst_root / tflite_path.parent.relative_to(src_root)
    cpp_path    = out_dir / f"{array_name}.cpp"
    h_path      = out_dir / f"{array_name}.h"
    if (cpp_path.is_file() and h_path.is_file()
            and cpp_path.stat().st_mtime >= tflite_path.stat().st_mtime
            and h_path.stat().st_mtime >= tflite_path.stat().st_mtime):
        return None

    from tensorflow.lite.python.util import convert_bytes_to_c_source

    source_text, header_text = convert_bytes_to_c_source(
        tflite_path.read_bytes(), array_name=array_name, include_path=h_path.name,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cpp_path.write_text(source_text, encoding="utf-8")
    h_path.write_text(header_text, encoding="utf-8")
    return cpp_path, h_path


def export_all(*, src_root: Path, dst_root: Path, clean: bool = False):
    """Export every study flatbuffer; cleanup affects only the study destination."""
    if not src_root.is_dir():
        raise FileNotFoundError(f"Missing source directory: {src_root}")
    models = sorted(src_root.rglob("*.tflite"))
    if not models:
        print(f"No .tflite files found under {src_root}")
        return 0, 0, 0

    names = [_array_name_for(model, src_root) for model in models]
    if len(set(names)) != len(names):
        raise ValueError("Two study flatbuffers would produce the same C array symbol")
    if clean:
        generated = [p for p in dst_root.rglob("*") if p.is_file() and p.suffix in {".cpp", ".c", ".h"}]
        for path in generated:
            path.unlink()
        print(f"[clean] Removed {len(generated)} generated study model files")

    written = 0
    for model in models:
        result = export_tflite_to_c(model, src_root=src_root, dst_root=dst_root)
        if result is None:
            print(f"[skip] {model.relative_to(src_root)} (up to date)")
        else:
            written += 1
            print(f"[write] {model.relative_to(src_root)} -> {result[0].relative_to(dst_root)} + .h")
    return len(models), written, len(models) - written


def main() -> None:
    """Export study arrays and regenerate the shared TFLM model registry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true", help="Remove old study C arrays before re-exporting.")
    args        = parser.parse_args()
    src_root    = DEFAULT_SRC_ROOT.resolve()
    dst_root    = DEFAULT_DST_ROOT.resolve()
    print(f"Source: {src_root}\nDestination: {dst_root}")
    total, written, skipped = export_all(src_root=src_root, dst_root=dst_root, clean=args.clean)
    print(f"Done: {total} model(s), {written} exported, {skipped} skipped")
    registry_script = TFLM_RUNNER_ROOT / "generate_models_registry.py"
    if registry_script.is_file():
        subprocess.run([sys.executable, str(registry_script)], check=True)


if __name__ == "__main__":
    main()
