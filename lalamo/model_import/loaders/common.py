from jaxtyping import Array, Float

from lalamo.modules.linear import Linear
from lalamo.utils.surgery import load_as_at
from lalamo.weight_matrix import FullPrecisionMatrix, FullPrecisionSpec, ShapeDtypeMatrix, WeightMatrix

__all__ = [
    "load_full_precision",
    "load_linear_matrix",
]


def load_full_precision(
    template: WeightMatrix,
    weights: Float[Array, "*components out_channels in_channels"],
) -> FullPrecisionMatrix:
    if not isinstance(template, ShapeDtypeMatrix):
        raise TypeError(f"Expected ShapeDtypeMatrix, got {type(template).__name__}.")
    dtype = template.dtype
    if template.dummy_weights.weak_type:
        dtype = weights.dtype
    return FullPrecisionSpec(layout=template.spec.layout).compress(
        weights.astype(dtype),
        sharding_config=template.sharding_config,
        is_sharded=template.is_sharded,
    )


def load_linear_matrix(module: Linear, matrix: Array) -> Linear:
    return load_as_at(lambda linear: (linear.weights,), module, (load_full_precision(module.weights, matrix),))
