"""Copy weights from the trained Tinyssimo graph into the static rebuild."""

from __future__ import annotations

from collections import defaultdict

import tensorflow as tf


def _layer_signature(layer: tf.keras.layers.Layer) -> tuple:
    """Identify a layer by its type and weight tensor shapes."""
    return (
        layer.__class__.__name__,
        tuple(tuple(w.shape.as_list()) for w in layer.weights),
    )


def _collect_weight_layers(model: tf.keras.Model) -> list[tf.keras.layers.Layer]:
    """Collect weighted layers in depth-first model order."""
    layers_out: list[tf.keras.layers.Layer] = []

    def visit(module: tf.keras.Model) -> None:
        for layer in module.layers:
            if isinstance(layer, tf.keras.Model):
                visit(layer)
            elif layer.weights:
                layers_out.append(layer)

    visit(model)
    return layers_out


def copy_weights_by_structure(
    src: tf.keras.Model,
    dst: tf.keras.Model,
) -> tuple[int, int]:
    """Match layers by (type, weight shapes) in depth-first order."""
    buckets: dict[tuple, list[tf.keras.layers.Layer]]   = defaultdict(list)
    for layer in _collect_weight_layers(src):
        buckets[_layer_signature(layer)].append(layer)

    copied  = 0
    skipped = 0
    for dst_layer in _collect_weight_layers(dst):
        sig         = _layer_signature(dst_layer)
        candidates  = buckets.get(sig)
        if not candidates:
            skipped += 1
            continue
        src_layer   = candidates.pop(0)
        dst_layer.set_weights(src_layer.get_weights())
        copied += 1
    return copied, skipped


def copy_weights_from_tiny_baseline(
    src: tf.keras.Model,
    dst: tf.keras.Model,
) -> tuple[int, int]:
    """Copy matching tiny-baseline layers; return copied and skipped counts."""
    return copy_weights_by_structure(src, dst)
