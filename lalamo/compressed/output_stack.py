from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from typing import Self, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, DTypeLike, Float, Key, UInt32

from lalamo.exportable import ExportResults
from lalamo.module import Keychain
from lalamo.preconditioner import Preconditioner
from lalamo.utils.dummy_array import supports_dummy_arrays
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.sharding import ShardingConfig, lookup_sharded_indices, sharding_of
from lalamo.weight_matrix import (
    CompressionImplementation,
    EmbeddingMatrix,
    FullPrecisionMatrix,
    FullPrecisionSpec,
    Layout,
    MatmulConfig,
    WeightMatrix,
    WeightMatrixSpec,
)


@dataclass(frozen=True)
class OutputStackPart:
    rows: int
    spec: WeightMatrixSpec


@dataclass(frozen=True)
class OutputStackSpec(WeightMatrixSpec):
    parts: tuple[OutputStackPart, ...]
    has_row_positions: bool

    def __post_init__(self) -> None:
        if not self.parts or any(part.rows <= 0 for part in self.parts):
            raise ValueError("Output stacks require parts with positive row counts")

    @property
    def layout(self) -> Layout:
        # Parts stack along their first stored axis: the output rows of a projection or, when they are stored
        # input-output, the vocabulary rows of an embedding table.
        return getattr(self.parts[0].spec, "layout", Layout.OUTPUT_INPUT)

    @supports_dummy_arrays()
    def compress(
        self,
        weights: Float[Array, "out_channels in_channels"],
        *,
        key: Key[Array, ""] | None = None,  # noqa: ARG002
        preconditioner: Preconditioner | None = None,  # noqa: ARG002
        implementation: CompressionImplementation = CompressionImplementation.INFERENCE,  # noqa: ARG002
        sharding_config: ShardingConfig,
        is_sharded: bool = True,
    ) -> "OutputStackMatrix":
        if not isinstance(weights, Tracer):
            raise NotImplementedError("Output stacks are loaded from saved parameters, not fitted")
        stacks_outputs = self.layout == Layout.OUTPUT_INPUT
        if sum(part.rows for part in self.parts) != weights.shape[0 if stacks_outputs else 1]:
            raise ValueError("Output-stack part rows must sum to the stacked dimension")
        boundaries = pairwise(accumulate((part.rows for part in self.parts), initial=0))
        parts = tuple(
            part.spec.compress(
                weights[start:end] if stacks_outputs else weights[:, start:end],
                sharding_config=sharding_config,
                is_sharded=is_sharded,
            )
            for (start, end), part in zip(boundaries, self.parts, strict=True)
        )
        row_positions = None
        if self.has_row_positions:
            row_positions = jax.device_put(
                jnp.zeros(sum(part.rows for part in self.parts), dtype=jnp.uint32),
                sharding_config.resolve_sharding((None,)),
            )
        return OutputStackMatrix(self, sharding_config, is_sharded, parts, row_positions)


class OutputStackMatrix(EmbeddingMatrix[OutputStackSpec]):
    parts: tuple[WeightMatrix, ...]
    # Logical row -> row in the concatenated parts.
    row_positions: UInt32[Array, " rows"] | None = None

    def __check_init__(self) -> None:
        if self.spec.has_row_positions != (self.row_positions is not None):
            raise ValueError("Output-stack row_positions presence must match its spec")
        if self.row_positions is not None and (
            self.row_positions.shape != (self.shape[0],) or self.row_positions.dtype != jnp.uint32
        ):
            raise ValueError("Output-stack row_positions must contain one uint32 per row")
        assert tuple(OutputStackPart(part.shape[0], part.spec) for part in self.parts) == self.spec.parts
        assert all(
            part.shape[1] == self.parts[0].shape[1] and part.dtype == self.parts[0].dtype for part in self.parts
        )

    @property
    def shape(self) -> tuple[int, int]:
        return sum(part.shape[0] for part in self.parts), self.parts[0].shape[1]

    @property
    def dtype(self) -> DTypeLike:
        return self.parts[0].dtype

    def astype(self, dtype: DTypeLike) -> Self:
        return replace(self, parts=tuple(part.astype(dtype) for part in self.parts))

    def load_exported(self, exported_data: ExportResults, *, prefix: ParameterPath | None = None) -> Self:
        path = (prefix or ParameterPath()) / "row_positions"
        if self.spec.has_row_positions != (path in exported_data.arrays):
            raise ValueError(f"{path} presence must match the output-stack spec")
        if self.spec.has_row_positions:
            rows = np.asarray(exported_data.arrays[path])
            if rows.dtype != np.uint32 or not np.array_equal(np.sort(rows), np.arange(self.shape[0])):
                raise ValueError(f"{path} must be a uint32 permutation of the stack rows")
        return cast("Self", super().load_exported(exported_data, prefix=prefix))

    def _logical_rows(self, packed: Array) -> Array:
        if self.row_positions is None:
            return packed
        return lookup_sharded_indices(packed, self.row_positions, out_sharding=sharding_of(packed))

    def decompress(self) -> Array:
        axis = 0 if self.spec.layout == Layout.OUTPUT_INPUT else 1
        packed = jnp.concatenate(tuple(part.decompress() for part in self.parts), axis=axis)
        return self._logical_rows(packed.swapaxes(0, axis)).swapaxes(0, axis)

    def to_full_precision(self) -> FullPrecisionMatrix:
        return FullPrecisionSpec(layout=self.spec.layout).compress(
            self.decompress(), sharding_config=self.sharding_config, is_sharded=self.is_sharded
        )

    def lookup_embedding(
        self,
        row_index: UInt32[Array, "*batch"],
        *,
        keychain: Keychain,
        dtype: DTypeLike | None = None,
        forward_pass_config: MatmulConfig = MatmulConfig(),
    ) -> Float[Array, "*batch out_channels"]:
        if self.spec.layout != Layout.INPUT_OUTPUT:
            raise ValueError("Embedding lookup requires input-output layout")
        if self.row_positions is not None:
            row_index = lookup_sharded_indices(self.row_positions, row_index)
        result = None
        boundaries = pairwise(accumulate((part.shape[0] for part in self.parts), initial=0))
        for (start, end), part in zip(boundaries, self.parts, strict=True):
            if not isinstance(part, EmbeddingMatrix):
                raise TypeError(f"Cannot look rows up in a {type(part).__name__}")
            # Every part is read at a clipped index; a row keeps the read of the last part that starts at or before it.
            rows = part.lookup_embedding(
                jnp.clip(row_index, start, end - 1) - start,
                keychain=keychain,
                dtype=dtype,
                forward_pass_config=forward_pass_config,
            )
            result = rows if result is None else jnp.where((row_index >= start)[..., None], rows, result)
        assert result is not None
        return result

    def dot(
        self,
        vector: Float[Array, " source_channels"],
        *,
        keychain: Keychain,
        forward_pass_config: MatmulConfig = MatmulConfig(),
        transposed: bool = False,
    ) -> Array:
        if transposed != (self.spec.layout == Layout.INPUT_OUTPUT):
            raise ValueError("Output-stack dot requires the stacked rows to be the output dimension")
        packed = jnp.concatenate(
            tuple(
                part.dot(vector, keychain=keychain, forward_pass_config=forward_pass_config, transposed=transposed)
                for part in self.parts
            )
        )
        return self._logical_rows(packed)
