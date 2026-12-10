# Each 16 x 16 tile is coded as one tail-biting trellis path (the encoder searches it with a beam); a weight is the
# path's centered integer code times the matrix's code_scale and its row scale, with Hadamard rotations on both sides.
from dataclasses import dataclass, replace
from math import isfinite, prod
from typing import NamedTuple, Self, cast

import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.sharding import PartitionSpec
from jaxtyping import Array, DTypeLike, Float, Key, UInt8, UInt32

from lalamo.exportable import ExportResults
from lalamo.initializer import RandomInitializer
from lalamo.module import Keychain, field
from lalamo.preconditioner import Preconditioner
from lalamo.utils.dtype import dtype_to_str, str_to_dtype
from lalamo.utils.dummy_array import supports_dummy_arrays
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.sharding import ShardingConfig, sharding_of, with_sharding
from lalamo.weight_matrix import (
    CompressionImplementation,
    FullPrecisionMatrix,
    FullPrecisionSpec,
    Layout,
    MatmulConfig,
    WeightMatrix,
    WeightMatrixSpec,
)

from .incoherence import kronecker_transform

__all__ = ["TailBitingTrellisMatrix", "TailBitingTrellisSpec"]

TILE = 16
# A tile is a path of 64 steps; every step emits 4 values.
STEPS = 64


class TrellisCode(NamedTuple):
    window_bits: int
    # Coarse path bits per step; the codes without fine bits hash the whole window into 4 values.
    coarse_bits: int
    # Uncoded fine bits per value.
    fine_bits: int
    coarse_multiplies: int
    coarse_scale: int
    fine_scale: int
    centre256: int

    @property
    def words(self) -> int:
        return (STEPS * self.coarse_bits + STEPS * 4 * self.fine_bits) // 32


# Keyed by bits per weight, which the spec stores as JSON numbers.
CODES = {
    1.0: TrellisCode(24, 4, 0, 1, 0, 0, 32347),
    1.5: TrellisCode(24, 6, 0, 1, 0, 0, 32347),
    2.0: TrellisCode(32, 8, 0, 1, 0, 0, 32347),
    2.5: TrellisCode(32, 10, 0, 1, 0, 0, 32347),
    3.0: TrellisCode(32, 12, 0, 1, 0, 0, 32347),
    3.5: TrellisCode(24, 6, 2, 1, 1, 4, 5376),
    4.0: TrellisCode(32, 8, 2, 2, 1, 4, 7296),
    5.0: TrellisCode(32, 8, 3, 2, 4, 7, 29312),
    6.0: TrellisCode(32, 8, 4, 2, 4, 3, 28800),
}


def _check_blocks(spec: "TailBitingTrellisSpec", rows: int, columns: int) -> None:
    # The block sizes follow from the shape, so a different block is a different rotation, not a different layout.
    assert rows > 0 and columns > 0 and rows % 128 == 0 and columns % 128 == 0, (
        f"{rows} x {columns} matrix must be positive multiples of 128"
    )
    assert spec.input_hadamard_block == min(4096, columns & -columns), f"{spec} for {columns} columns"
    assert spec.output_hadamard_block == 128, f"{spec} for {rows} rows"


@dataclass(frozen=True)
class TailBitingTrellisSpec(WeightMatrixSpec):
    # Describes saved matrices only: compress builds the empty template they are loaded into.
    input_hadamard_block: int
    output_hadamard_block: int
    # One entry per stacked matrix (one for a plain matrix, one per expert for an expert stack).
    bits_per_weight: tuple[float, ...]
    # Per matrix, the step of the integer code.
    code_scales: tuple[float, ...]

    def __post_init__(self) -> None:
        assert len(self.bits_per_weight) == len(self.code_scales) > 0, f"{self}: one code and one scale per matrix"
        assert all(bits in CODES for bits in self.bits_per_weight), f"{self.bits_per_weight} not in {tuple(CODES)}"
        assert all(isfinite(scale) and scale > 0 for scale in self.code_scales), self.code_scales

    @supports_dummy_arrays()
    def compress(
        self,
        weights: Float[Array, "*matrices out_channels in_channels"],
        *,
        key: Key[Array, ""] | None = None,  # noqa: ARG002
        preconditioner: Preconditioner | None = None,  # noqa: ARG002
        implementation: CompressionImplementation = CompressionImplementation.INFERENCE,  # noqa: ARG002
        sharding_config: ShardingConfig,
        is_sharded: bool = True,
    ) -> "TailBitingTrellisMatrix":
        if not isinstance(weights, Tracer):
            raise NotImplementedError("Tail-biting trellis matrices are loaded from saved parameters, not fitted")
        *matrices, rows, columns = weights.shape
        _check_blocks(self, rows, columns)
        assert len(self.bits_per_weight) == prod(matrices), f"{len(self.bits_per_weight)} codes for {matrices}"
        stack_axes = Layout.OUTPUT_INPUT.weight_partition(len(matrices), is_sharded=is_sharded)[: len(matrices)]
        tiles = (rows // TILE) * (columns // TILE)
        words = max(CODES[bits].words for bits in self.bits_per_weight)
        initializer = RandomInitializer(weights.dtype, sharding_config)
        return TailBitingTrellisMatrix(
            spec=self,
            sharding_config=sharding_config,
            is_sharded=is_sharded,
            dtype_=weights.dtype,
            codes=initializer.zeros((*matrices, tiles, words), (*stack_axes, None, None), jnp.uint32),
            row_scales=initializer.zeros((*matrices, rows), (*stack_axes, None), jnp.float16),
            input_signs=initializer.zeros((*matrices, columns // 32), (*stack_axes, None), jnp.uint32),
            output_signs=initializer.zeros((*matrices, rows // 32), (*stack_axes, None), jnp.uint32),
            code_indices=initializer.zeros(tuple(matrices), stack_axes, jnp.uint8),
            code_scales=initializer.zeros(tuple(matrices), stack_axes, jnp.float32),
        )


def _reshape_tail(values: Array, leading: int, tail: tuple[int, ...]) -> Array:
    # Reshape the axes after the first `leading` ones, keeping those axes' sharding (experts stay sharded).
    leading_spec = tuple(sharding_of(values).spec)[:leading]
    tail_spec = (None,) * (leading - len(leading_spec) + len(tail))
    return values.reshape(*values.shape[:leading], *tail, out_sharding=PartitionSpec(*leading_spec, *tail_spec))


def _per_code(code_indices: UInt8[Array, "*matrices"], values: np.ndarray) -> Array:
    # values[code_indices] as a where chain rather than a gather or jnp.select, so sharded vmap over experts works.
    result = jnp.full(code_indices.shape, values[0], dtype=values.dtype)
    for index in range(1, len(CODES)):
        result = jnp.where(code_indices == index, values[index], result)
    return result


def decode_tiles(
    codes: UInt32[Array, "*matrices tiles words"],
    code_indices: UInt8[Array, "*matrices"],
) -> UInt8[Array, "*matrices tiles 256"]:
    # The 256 integer values of every tile, in tile order (row-major), for a stack of matrices that each have their own
    # code. The code's constants are selected per matrix, so a vmap over experts sees arrays.
    window_bits, coarse_bits, fine_bits, coarse_multiplies, coarse_scale, fine_scale, _ = (
        _per_code(code_indices, np.asarray(column, np.uint32))[..., None, None]
        for column in zip(*CODES.values(), strict=True)
    )
    coarse_words = STEPS * coarse_bits // 32
    step = jnp.arange(STEPS, dtype=jnp.uint32)
    gather_shape = (*codes.shape[:-1], STEPS)

    def word(index: Array) -> Array:
        index = jnp.minimum(index, codes.shape[-1] - 1).astype(jnp.int32)
        return jnp.take_along_axis(codes, jnp.broadcast_to(index, gather_shape), axis=-1)

    # Step t reads the window of `window_bits` path bits that ends just before bit (t + 1) * coarse_bits of the
    # circular (tail-biting) MSB-first path of 64 * coarse_bits = 32 * coarse_words bits.
    path_bits = STEPS * coarse_bits
    start = ((step + 1) * coarse_bits + path_bits - window_bits) % path_bits
    first_word = start >> 5
    shift = start & 31
    high = word(first_word)
    low = word((first_word + 1) % coarse_words)
    joined = jnp.where(shift == 0, high, (high << shift) | (low >> ((32 - shift) & 31)))
    state = joined >> (32 - window_bits)

    phase = (step & 3).astype(jnp.int32)
    hashed = state * jnp.asarray((0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED), dtype=jnp.uint32)[phase]
    hashed = (hashed & np.uint32(0x87878787)) * 0x11 + hashed

    nibbles = state * jnp.asarray((0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423), dtype=jnp.uint32)[phase]
    coarse = (nibbles & np.uint32(0x0F0F0F0F)) + ((nibbles >> 4) & np.uint32(0x0F0F0F0F))
    second = (
        state * jnp.asarray((0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37), dtype=jnp.uint32)[phase]
    ) & np.uint32(0x0F0F0F0F)
    coarse = coarse + jnp.where(coarse_multiplies == 2, second, 0)

    fine2 = (word(coarse_words + (step >> 2)) >> (2 * (step & 3))) & np.uint32(0x03030303)
    fine4 = (word(coarse_words + (step >> 1)) >> (4 * (step & 1))) & np.uint32(0x0F0F0F0F)
    group = coarse_words + 3 * (step >> 3)
    u0, u1, u2 = word(group), word(group + 1), word(group + 2)
    fine3 = ((u1 >> 7) & np.uint32(0x01010101)) | ((u2 >> 5) & np.uint32(0x06060606))
    lane6 = ((u0 >> 6) & np.uint32(0x03030303)) | ((u1 >> 4) & np.uint32(0x04040404))
    for index, value in enumerate((u0, u0 >> 3, u1, u1 >> 3, u2, u2 >> 3, lane6)):
        fine3 = jnp.where((step & 7) == index, value, fine3)
    fine3 = fine3 & np.uint32(0x07070707)
    fine = jnp.where(fine_bits == 2, fine2, jnp.where(fine_bits == 3, fine3, fine4))
    split = coarse_scale * coarse + fine_scale * fine

    value_words = jnp.where(fine_bits == 0, hashed, split)
    values = (value_words[..., None] >> jnp.asarray([0, 8, 16, 24], dtype=jnp.uint32)) & 0xFF
    return _reshape_tail(values, codes.ndim - 1, (STEPS * 4,)).astype(jnp.uint8)


def _signs(bits: UInt32[Array, "*matrices words"]) -> Float[Array, "*matrices channels"]:
    # Sign c is bit c mod 32 of word c / 32; a set bit means -1.
    shifts = jnp.arange(32, dtype=jnp.uint32)
    flags = (bits[..., None] >> shifts) & 1
    return _reshape_tail(1.0 - 2.0 * flags.astype(jnp.float32), bits.ndim - 1, (bits.shape[-1] * 32,))


def _hadamard(values: Float[Array, "... channels"], block: int) -> Float[Array, "... channels"]:
    blocks = _reshape_tail(values, values.ndim - 1, (values.shape[-1] // block, block))
    rotated = kronecker_transform(blocks, jnp.ones((1, 1), dtype=values.dtype))
    return _reshape_tail(rotated, values.ndim - 1, values.shape[-1:])


class TailBitingTrellisMatrix(WeightMatrix[TailBitingTrellisSpec]):
    dtype_: DTypeLike = field(static=True)
    codes: UInt32[Array, "*matrices tiles words"]
    row_scales: Float[Array, "*matrices rows"]
    input_signs: UInt32[Array, "*matrices column_words"]
    output_signs: UInt32[Array, "*matrices row_words"]
    # Per matrix, so that slicing a stack (vmapping over experts) hands each matrix its own code and code scale.
    code_indices: UInt8[Array, "*matrices"]
    code_scales: Float[Array, "*matrices"]

    def __check_init__(self) -> None:
        *matrices, rows = self.row_scales.shape
        columns = self.input_signs.shape[-1] * 32
        assert self.codes.shape[:-1] == (*matrices, (rows // TILE) * (columns // TILE))
        assert self.codes.dtype == jnp.uint32
        assert self.row_scales.dtype == jnp.float16
        assert self.output_signs.shape == (*matrices, rows // 32)
        assert self.code_indices.shape == self.code_scales.shape == tuple(matrices)

    @property
    def shape(self) -> tuple[int, ...]:
        return *self.row_scales.shape, self.input_signs.shape[-1] * 32

    @property
    def dtype(self) -> DTypeLike:
        return self.dtype_

    def astype(self, dtype: DTypeLike) -> Self:
        return replace(self, dtype_=jnp.dtype(dtype))

    def rotated_weights(self) -> Float[Array, "*matrices rows columns"]:
        # ((q - centre) * code_scale) * row_scale in fp32, left to right: the weights in the rotated basis.
        *matrices, rows, columns = self.shape
        values = decode_tiles(self.codes, self.code_indices).astype(jnp.float32)
        centres = np.asarray([code.centre256 / 256 for code in CODES.values()], dtype=np.float32)
        centre = _per_code(self.code_indices, centres)[..., None, None]
        values = (values - centre) * self.code_scales[..., None, None]
        tiles = _reshape_tail(values, len(matrices), (rows // TILE, columns // TILE, TILE, TILE)).swapaxes(-3, -2)
        return _reshape_tail(tiles, len(matrices), (rows, columns)) * self.row_scales.astype(jnp.float32)[..., None]

    def decompress(self) -> Float[Array, "*matrices out_channels in_channels"]:
        # W = diag(output_signs) H_out W~ H_in diag(input_signs).
        weights = _hadamard(self.rotated_weights(), self.spec.input_hadamard_block)
        weights = weights * _signs(self.input_signs)[..., None, :]
        weights = _hadamard(weights.swapaxes(-1, -2), self.spec.output_hadamard_block).swapaxes(-1, -2)
        weights = (weights * _signs(self.output_signs)[..., :, None]).astype(self.dtype)
        axes = Layout.OUTPUT_INPUT.weight_partition(self.ndim - 2, is_sharded=self.is_sharded)
        return with_sharding(weights, self._resolve_sharding(axes))

    def to_full_precision(self) -> FullPrecisionMatrix:
        return FullPrecisionSpec(Layout.OUTPUT_INPUT).compress(
            self.decompress(), sharding_config=self.sharding_config, is_sharded=self.is_sharded
        )

    def dot(
        self,
        vector: Float[Array, " source_channels"],
        *,
        keychain: Keychain,  # noqa: ARG002
        forward_pass_config: MatmulConfig = MatmulConfig(),
        transposed: bool = False,
    ) -> Array:
        # W x = output_signs * H_out(W~ H_in(input_signs * x)).
        self._raise_if_batched()
        if transposed:
            raise ValueError("A tail-biting trellis matrix multiplies row by row, so its rows are the output channels")
        rotated = _hadamard(vector.astype(jnp.float32) * _signs(self.input_signs), self.spec.input_hadamard_block)
        outputs = jnp.matmul(self.rotated_weights(), rotated, precision=forward_pass_config.precision)
        return (_hadamard(outputs, self.spec.output_hadamard_block) * _signs(self.output_signs)).astype(vector.dtype)

    def export(self) -> ExportResults:
        *matrices, rows, columns = self.shape
        _check_blocks(self.spec, rows, columns)
        arrays, metadata = super().export()
        arrays = {name: array for name, array in arrays.items() if name not in ("code_indices", "code_scales")}
        # Each matrix's tiles at that matrix's own words, matrix after matrix, without padding. Repacked on the host,
        # as in load_exported: the stack may be sharded over its matrices.
        codes = np.asarray(self.codes).reshape(prod(matrices), *self.codes.shape[-2:])
        arrays["codes"] = jnp.asarray(
            np.concatenate(
                [codes[index, :, : CODES[bits].words].ravel() for index, bits in enumerate(self.spec.bits_per_weight)]
            )
        )
        return ExportResults(arrays, {**metadata, "dtype": dtype_to_str(self.dtype)})

    def load_exported(self, exported_data: ExportResults, *, prefix: ParameterPath | None = None) -> Self:
        if prefix is None:
            prefix = ParameterPath()
        saved_dtype = exported_data.metadata[prefix / "dtype"]
        assert isinstance(saved_dtype, str)
        dtype = str_to_dtype(saved_dtype)
        assert jnp.issubdtype(dtype, jnp.floating)
        *matrices, tiles, words = self.codes.shape
        saved = np.asarray(exported_data.arrays[prefix / "codes"])
        assert saved.ndim == 1 and saved.dtype == np.uint32, f"{saved.shape} {saved.dtype} saved codes"
        padded = np.zeros((len(self.spec.bits_per_weight), tiles, words), dtype=np.uint32)
        start = 0
        for index, bits in enumerate(self.spec.bits_per_weight):
            code_words = CODES[bits].words
            padded[index, :, :code_words] = saved[start : start + tiles * code_words].reshape(tiles, code_words)
            start += tiles * code_words
        assert start == saved.size, f"{saved.size} saved code words, the spec's codes take {start}"
        # Only this matrix's arrays: copying the lazy dict would read the whole checkpoint for every matrix.
        code_indices = [list(CODES).index(bits) for bits in self.spec.bits_per_weight]
        arrays: dict[str, Array] = {
            prefix / name: exported_data.arrays[prefix / name]
            for name in ("row_scales", "input_signs", "output_signs")
        }
        arrays[prefix / "codes"] = jnp.asarray(padded.reshape(self.codes.shape))
        arrays[prefix / "code_indices"] = jnp.asarray(code_indices, jnp.uint8).reshape(matrices)
        arrays[prefix / "code_scales"] = jnp.asarray(self.spec.code_scales, jnp.float32).reshape(matrices)
        template = replace(self, dtype_=dtype) if self.row_scales.weak_type else self
        return cast(
            "Self", WeightMatrix.load_exported(template, ExportResults(arrays, exported_data.metadata), prefix=prefix)
        )
