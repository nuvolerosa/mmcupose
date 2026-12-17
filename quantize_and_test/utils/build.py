"""Build static mmcupose and model-design graphs and copy weights from trained SavedModels."""

from __future__ import annotations

import importlib

import flatbuffers
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema_fb

from quantize_and_test.utils.copy_weights import copy_weights, verify_forward_match

_STATIC_ROOTS   =  {
                    "model_design": "design_and_train.models.static.model_design",
                    "mmcupose": "design_and_train.models.static.mmcupose",
                    }
_ABLATION_PACKAGES = {
    "BGAF_wa": "BGAF_wa",
    "BGF_wa": "BGF_wa",
    "GF_wa": "GF_wa",
    "GF_woa": "GF_woa",
    "BGF_woa": "BGF_woa",
    "GF_woa_1tb": "GF_woa_1tb",
    "BGF_woa_1tb": "BGF_woa_1tb",
}
_BACKBONE_MODULES = {
    "lstm": "qc_lstm",
    "tcn": "qc_tcn",
    "srnn": "qc_srnn",
}


def import_predictor(ablation_case: str, temporal_backbone: str, study_phase: str):
    """Return the uninitialized static class (not an instance)."""
    if study_phase == "mmcupose" and (ablation_case != "BGF_woa_1tb" or temporal_backbone != "srnn"):
        raise ValueError("mmcupose supports only BGF_woa_1tb with srnn")
    pkg     = _ABLATION_PACKAGES.get(ablation_case)
    mod     = _BACKBONE_MODULES.get(temporal_backbone)
    root    = _STATIC_ROOTS.get(study_phase)
    if pkg is None or mod is None or root is None:
        raise ValueError(
            f"No static mapping for study_phase={study_phase!r} "
            f"ablation_case={ablation_case!r} temporal_backbone={temporal_backbone!r}"
        )
    module = importlib.import_module(f"{root}.{pkg}.{mod}")
    return getattr(module, "static_model")

def build_model(ablation_case: str,
                temporal_backbone: str, 
                full_model_path: str,
                study_phase: str,
                njoint: int = 19,
                input_size: tuple[int, int, int, int] = (1, 32, 64, 6),
                verify_forward: bool = True,
                forward_atol: float = 1e-5,
                forward_seed: int = 42,
                ) -> tf.keras.Model:

    """Rebuild static graph and copy weights from a trained SavedModel."""

    dummy_input = tf.zeros(input_size, dtype=tf.float32)
    full_model  = tf.keras.models.load_model(full_model_path, compile=False)

    qc_model    = import_predictor(ablation_case, temporal_backbone, study_phase)(njoint=njoint)
    _           = qc_model(dummy_input, training=False)

    report                              = copy_weights(full_model, qc_model, strict=False)
    for line in report.submodule_pairs:
        print(f"  weights: {line}")
    if report.skipped_dst:
        print("  weights: submodule copy had gaps, structure fallback may apply")
        # Flat fallback when submodule names do not line up (common for GF_*).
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
        # A local stateless RNG keeps the check reproducible without advancing global RNGs.
        random_input = tf.random.stateless_uniform(
            input_size, seed=[int(forward_seed), 0], minval=-1.0, maxval=1.0,
            dtype=tf.float32,
        )
        for name, check_input in (("zeros", dummy_input), ("random", random_input)):
            max_diff = verify_forward_match(full_model, qc_model, check_input)
            print(f"Forward check ({name}) max|src-dst|={max_diff:.6e} (atol={forward_atol})")
            if max_diff > forward_atol:
                raise RuntimeError(
                    f"Weight copy verification failed ({name}): max diff {max_diff} > {forward_atol}"
                )

    return qc_model

def fix_tflite_shapes_for_tflm(model_bytes: bytes) -> tuple[bytes, int]:
    """Rewrite tensor shapes in the flatbuffer to match TFLite runtime allocation.

    TFLM uses static shapes from the flatbuffer at prepare time. Dynamic reshapes
    often leave incorrect placeholder shapes (e.g. [1, 64, 6] instead of [32, 64, 6])
    and RESHAPE shape buffers containing -1 that desktop TFLite resolves at runtime.
    """
    import numpy as np

    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    details     = {t["index"]: t for t in interpreter.get_tensor_details()}
    resolved    = {i: list(t["shape"]) for i, t in details.items()}

    model       = schema_fb.Model.GetRootAsModel(model_bytes, 0)
    model_t     = schema_fb.ModelT.InitFromObj(model)
    subgraph    = model_t.subgraphs[0]

    nfixed = 0
    for i, tensor in enumerate(subgraph.tensors):
        old = list(tensor.shape) if tensor.shape is not None else []
        if old != resolved[i]:
            nfixed += 1
        tensor.shape = resolved[i]

    # Concrete-ize RESHAPE shape inputs that still contain -1 (TFLM cannot resolve).
    reshape_code        = schema_fb.BuiltinOperator.RESHAPE
    opcode_is_reshape   = []
    for oc in model_t.operatorCodes:
        code = oc.deprecatedBuiltinCode
        if code == 0 and oc.builtinCode is not None:
            code = oc.builtinCode
        opcode_is_reshape.append(code == reshape_code)

    for op in subgraph.operators:
        if not opcode_is_reshape[op.opcodeIndex]:
            continue
        if op.inputs is None or len(op.inputs) < 2:
            continue
        out_idx         = int(op.outputs[0])
        shape_idx       = int(op.inputs[1])
        out_shape       = resolved[out_idx]
        shape_tensor    = subgraph.tensors[shape_idx]
        buf             = model_t.buffers[shape_tensor.buffer]
        if buf.data is None or len(buf.data) == 0:
            continue
        arr = np.frombuffer(bytes(buf.data), dtype=np.int32).copy()
        if arr.size != len(out_shape):
            continue
        if np.any(arr < 0) or list(arr) != out_shape:
            buf.data = np.asarray(out_shape, dtype=np.int32).tobytes()
            nfixed += 1

    builder = flatbuffers.Builder(8 * 1024 * 1024)
    offset  = model_t.Pack(builder)
    builder.Finish(offset, file_identifier=b"TFL3")
    return bytes(builder.Output()), nfixed
