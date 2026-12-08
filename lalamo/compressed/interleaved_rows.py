import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import accumulate

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import ShapeDtypeStruct
from jaxtyping import Array, DTypeLike, Float, Key, UInt8, UInt32

from lalamo.exportable import ExportResults
from lalamo.module import Keychain
from lalamo.preconditioner import Preconditioner
from lalamo.utils.dtype import DType
from lalamo.utils.dummy_array import supports_dummy_arrays
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.sharding import ShardingConfig
from lalamo.weight_matrix import (
    CompressionImplementation,
    EmbeddingMatrix,
    FullPrecisionMatrix,
    FullPrecisionSpec,
    Layout,
    MatmulConfig,
    WeightMatrixSpec,
)

from .int import IntMatrix, IntSpec
from .mlx import MLXMatrix, MLXSpec
from .quantized_spec import QuantizedSpec

__all__ = [
    "InterleavedRowsMatrix",
    "InterleavedRowsSpec",
]

# Part of the exported format, so it must not follow the order of the table's export dict.
RECORD_FIELD_ORDER = ("weights", "scales", "zero_points", "biases")


@dataclass(frozen=True)
class InterleavedRowsSpec(WeightMatrixSpec):
    """An embedding table stored as one `records` row per table row, so a row is a single contiguous read.

    A record is the row's packed codes, then its scales, then its zero points (`IntSpec`) or biases (`MLXSpec`),
    with no padding. Without a quantization spec, a record is the row's values. `float_dtype` is the type of the
    floats in a record: the scales and biases, or the row's values when unquantized.
    """

    quantization_spec: QuantizedSpec | None
    float_dtype: DType

    def __post_init__(self) -> None:
        match self.quantization_spec:
            case None | IntSpec(layout=Layout.INPUT_OUTPUT) | MLXSpec(layout=Layout.INPUT_OUTPUT):
                pass
            case spec:
                raise ValueError(f"Interleaved rows require an input-output IntSpec or MLXSpec, got {spec}")

    @property
    def layout(self) -> Layout:
        return Layout.INPUT_OUTPUT

    @property
    def table_spec(self) -> WeightMatrixSpec:
        if self.quantization_spec is None:
            return FullPrecisionSpec(layout=Layout.INPUT_OUTPUT)
        return self.quantization_spec

    @supports_dummy_arrays()
    def compress(
        self,
        weights: Float[Array, "*components out_channels in_channels"],
        *,
        key: Key[Array, ""] | None = None,
        preconditioner: Preconditioner | None = None,
        implementation: CompressionImplementation = CompressionImplementation.INFERENCE,
        sharding_config: ShardingConfig,
        is_sharded: bool = True,
    ) -> "InterleavedRowsMatrix":
        table = self.table_spec.compress(
            weights,
            key=key,
            preconditioner=preconditioner,
            implementation=implementation,
            sharding_config=sharding_config,
            is_sharded=is_sharded,
        )
        assert isinstance(table, IntMatrix | MLXMatrix | FullPrecisionMatrix)
        return InterleavedRowsMatrix(
            spec=self,
            sharding_config=sharding_config,
            is_sharded=is_sharded,
            table=table.astype(self.float_dtype.jax_dtype),
        )


class InterleavedRowsMatrix(EmbeddingMatrix[InterleavedRowsSpec]):
    table: IntMatrix | MLXMatrix | FullPrecisionMatrix

    @classmethod
    def of(cls, table: IntMatrix | MLXMatrix | FullPrecisionMatrix) -> "InterleavedRowsMatrix":
        quantization_spec = None if isinstance(table, FullPrecisionMatrix) else table.spec
        return cls(
            spec=InterleavedRowsSpec(quantization_spec, DType.of(table.dtype)),
            sharding_config=table.sharding_config,
            is_sharded=table.is_sharded,
            table=table,
        )

    def __check_init__(self) -> None:
        if self.table.spec != self.spec.table_spec:
            raise ValueError(f"Interleaved table spec {self.table.spec} does not match {self.spec.table_spec}")
        if self.table.ndim != 2:
            raise ValueError(f"Interleaved rows require a single table, got shape {self.table.shape}")
        if jnp.dtype(self.table.dtype) != self.spec.float_dtype.jax_dtype:
            raise ValueError(f"Interleaved table dtype {self.table.dtype} does not match {self.spec.float_dtype}")

    @property
    def shape(self) -> tuple[int, ...]:
        return self.table.shape

    @property
    def dtype(self) -> DTypeLike:
        return self.table.dtype

    def astype(self, dtype: DTypeLike) -> "InterleavedRowsMatrix":
        return InterleavedRowsMatrix(
            spec=replace(self.spec, float_dtype=DType.of(dtype)),
            sharding_config=self.sharding_config,
            is_sharded=self.is_sharded,
            table=self.table.astype(dtype),
        )

    def to_full_precision(self) -> FullPrecisionMatrix:
        return self.table.to_full_precision()

    def decompress(self) -> Float[Array, "*components out_channels in_channels"]:
        return self.table.decompress()

    def switch_implementation(self, implementation: CompressionImplementation) -> "InterleavedRowsMatrix":
        return replace(self, table=self.table.switch_implementation(implementation))

    def lookup_embedding(
        self,
        row_index: UInt32[Array, "*batch"],
        *,
        dtype: DTypeLike | None = None,
        keychain: Keychain,
        forward_pass_config: MatmulConfig = MatmulConfig(),
    ) -> Float[Array, "*batch out_channels"]:
        return self.table.lookup_embedding(
            row_index,
            dtype=dtype,
            keychain=keychain,
            forward_pass_config=forward_pass_config,
        )

    def dot(
        self,
        vector: Float[Array, " source_channels"],
        *,
        keychain: Keychain,
        forward_pass_config: MatmulConfig = MatmulConfig(),
        transposed: bool = False,
    ) -> Float[Array, " target_channels"]:
        return self.table.dot(
            vector,
            keychain=keychain,
            forward_pass_config=forward_pass_config,
            transposed=transposed,
        )

    def export(self) -> ExportResults:
        fields = _fields_in_record_order(self.table.export().arrays)
        records = jnp.concatenate([_row_bytes_of(array) for _, array in fields], axis=-1)
        return ExportResults(arrays={"records": records}, metadata={"spec": self.spec.to_json()})

    def load_exported(
        self,
        exported_data: ExportResults,
        *,
        prefix: ParameterPath | None = None,
    ) -> "InterleavedRowsMatrix":
        if prefix is None:
            prefix = ParameterPath()
        loaded_spec = WeightMatrixSpec.from_json(exported_data.metadata[prefix / "spec"])
        if loaded_spec != self.spec:
            raise ValueError(f"WeightMatrix spec mismatch: expected {self.spec}, got {loaded_spec}")

        templates = _fields_in_record_order(eqx.filter_eval_shape(lambda table: table.export().arrays, self.table))
        field_widths = [_bytes_per_row(template) for _, template in templates]
        records = exported_data.arrays[prefix / "records"]
        expected_shape = (templates[0][1].shape[0], sum(field_widths))
        if records.shape != expected_shape or records.dtype != jnp.uint8:
            raise ValueError(f"Expected uint8 records of shape {expected_shape}, got {records.dtype} {records.shape}")

        field_bytes = jnp.split(records, list(accumulate(field_widths))[:-1], axis=-1)
        root = ParameterPath()
        table = self.table.load_exported(
            ExportResults(
                arrays={
                    root / name: _from_row_bytes(row_bytes, template)
                    for (name, template), row_bytes in zip(templates, field_bytes, strict=True)
                },
                metadata={root / "spec": self.table.spec.to_json()},
            ),
        )
        assert isinstance(table, IntMatrix | MLXMatrix | FullPrecisionMatrix)
        return replace(self, table=table)


def _fields_in_record_order[ArrayT: (Array, ShapeDtypeStruct)](
    arrays: Mapping[str, ArrayT],
) -> list[tuple[str, ArrayT]]:
    unknown = arrays.keys() - set(RECORD_FIELD_ORDER)
    if unknown:
        raise ValueError(f"Cannot store arrays {sorted(unknown)} in interleaved rows")
    return [(name, arrays[name]) for name in RECORD_FIELD_ORDER if name in arrays]


def _bytes_per_row(array: Array | ShapeDtypeStruct) -> int:
    return math.prod(array.shape[1:]) * jnp.dtype(array.dtype).itemsize


def _row_bytes_of(array: Array) -> UInt8[Array, "rows row_bytes"]:
    return jax.lax.bitcast_convert_type(array, jnp.uint8).reshape(array.shape[0], -1)


def _from_row_bytes(row_bytes: UInt8[Array, "rows row_bytes"], like: ShapeDtypeStruct) -> Array:
    itemsize = jnp.dtype(like.dtype).itemsize
    if itemsize == 1:
        return jax.lax.bitcast_convert_type(row_bytes, like.dtype).reshape(like.shape)
    return jax.lax.bitcast_convert_type(row_bytes.reshape(*like.shape, itemsize), like.dtype)
