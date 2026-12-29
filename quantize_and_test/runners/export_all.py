"""Export all ``.tflite`` models under ``quant_models`` to embedded C arrays.

Output matches ``tensorflow.lite.util.convert_bytes_to_c_source`` format:
one ``.cpp`` plus one ``.h`` per model, mirroring the folder layout under
``quantize_and_test/quant_models/`` (``baselines/``, ``mmcupose/``,
``model_design/``, …).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC_ROOT = REPO_ROOT / "quantize_and_test" / "quant_models"
DEFAULT_DST_ROOT = (
    REPO_ROOT / "externals" / "tflite-micro" / "runners_mmcupose" / "models"
)

_INVALID_C_IDENT = re.compile(r"[^0-9a-zA-Z_]")
_QUANT_TOKENS = frozenset({"int8", "int8xint16", "dynamic"})


def _sanitize_array_name(stem: str) -> str:
    name = _INVALID_C_IDENT.sub("_", stem)
    if not name or name[0].isdigit():
        name = f"model_{name}"
    return name


def _array_name_for(tflite_path: Path, src_root: Path) -> str:
    """C array symbol; disambiguate families / quant modes that share stems.

    mmcupose stems already encode dataset/epochs/data_spec/quant/case/tb/set
    (e.g. ``mmcupose_e300_f16p64_int8_GF_woa_1tb_srnn_set_B``), so use them as-is.
    """
    stem = tflite_path.stem
    rel_parts = tflite_path.parent.relative_to(src_root).parts
    family = rel_parts[0] if rel_parts else ""
    quant = next((p for p in rel_parts if p in _QUANT_TOKENS), None)

    if family == "mmcupose":
        return _sanitize_array_name(stem)

    prefixes: list[str] = []
    if family == "baselines":
        # baselines/<tiny|large>_baseline/<quant>/…
        if len(rel_parts) >= 2:
            prefixes.append(rel_parts[1])
    elif family == "model_design":
        prefixes.append("md")

    if quant == "int8xint16":
        prefixes.append("i8x16")
    elif quant == "dynamic":
        prefixes.append("dyn")
    elif quant == "int8" and family in {"model_design", "baselines"}:
        # Keep int8 distinct from int8xint16/dynamic when stems collide.
        prefixes.append("i8")

    if prefixes:
        return _sanitize_array_name("_".join([*prefixes, stem]))
    return _sanitize_array_name(stem)


def _iter_tflite_models(src_root: Path) -> list[Path]:
    return sorted(src_root.rglob("*.tflite"))


def export_tflite_to_c(
    tflite_path: Path,
    *,
    src_root: Path,
    dst_root: Path,
) -> tuple[Path, Path] | None:
    """Convert one ``.tflite`` flatbuffer to ``.cpp`` + ``.h`` under ``dst_root``."""
    rel_dir = tflite_path.parent.relative_to(src_root)
    array_name = _array_name_for(tflite_path, src_root)
    header_name = f"{array_name}.h"
    out_dir = dst_root / rel_dir
    cpp_path = out_dir / f"{array_name}.cpp"
    h_path = out_dir / f"{array_name}.h"

    if (
        cpp_path.is_file()
        and h_path.is_file()
        and cpp_path.stat().st_mtime >= tflite_path.stat().st_mtime
        and h_path.stat().st_mtime >= tflite_path.stat().st_mtime
    ):
        return None

    from tensorflow.lite.python.util import convert_bytes_to_c_source

    model_bytes = tflite_path.read_bytes()
    source_text, header_text = convert_bytes_to_c_source(
        model_bytes,
        array_name=array_name,
        include_path=header_name,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cpp_path.write_text(source_text, encoding="utf-8")
    h_path.write_text(header_text, encoding="utf-8")
    return cpp_path, h_path


def export_all(
    *,
    src_root: Path,
    dst_root: Path,
    clean: bool = False,
) -> tuple[int, int, int]:
    """Export every ``.tflite`` under ``src_root``. Returns (total, written, skipped)."""
    if not src_root.is_dir():
        raise FileNotFoundError(f"Missing source directory: {src_root}")

    models = _iter_tflite_models(src_root)
    if not models:
        print(f"No .tflite files found under {src_root}")
        return 0, 0, 0

    if clean:
        # Input-study arrays are managed by its separate exporter.
        generated_files = sorted(
            path for path in dst_root.rglob("*")
            if path.is_file() and path.suffix in {".cpp", ".c", ".h"}
            and path.relative_to(dst_root).parts[0] != "input_sizing_study"
        )
        for path in generated_files:
            path.unlink()
        print(f"[clean] Removed {len(generated_files)} generated model files from {dst_root}")

    written = 0
    skipped = 0
    for tflite_path in models:
        result = export_tflite_to_c(
            tflite_path,
            src_root=src_root,
            dst_root=dst_root,
        )
        if result is None:
            skipped += 1
            rel = tflite_path.relative_to(src_root)
            print(f"[skip] {rel} (up to date)")
        else:
            written += 1
            cpp_path, _ = result
            rel_src = tflite_path.relative_to(src_root)
            print(f"[write] {rel_src} -> {cpp_path.relative_to(dst_root)} + .h")

    return len(models), written, skipped


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export all quant_models .tflite files to embedded C flatbuffers.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing .cpp/.c/.h model arrays in the fixed destination before re-exporting.",
    )
    args = parser.parse_args()

    src_root = DEFAULT_SRC_ROOT.resolve()
    dst_root = DEFAULT_DST_ROOT.resolve()

    print(f"Source: {src_root}")
    print(f"Destination: {dst_root}")
    total, written, skipped = export_all(
        src_root=src_root,
        dst_root=dst_root,
        clean=args.clean,
    )
    print(
        f"Done: {total} model(s), {written} exported, {skipped} skipped"
    )

    registry_script = REPO_ROOT / "externals/tflite-micro/runners_mmcupose/generate_models_registry.py"
    if registry_script.is_file():
        import subprocess

        subprocess.run(
            [sys.executable, str(registry_script)],
            check=True,
        )
        print("Regenerated externals/tflite-micro/runners_mmcupose/models_registry.h")

    return 0


if __name__ == "__main__":
    sys.exit(main())
