from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite, prod
from typing import NamedTuple, Self, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.sharding import NamedSharding, PartitionSpec
from jaxtyping import Array, DTypeLike, Float, Key, UInt8, UInt32

from lalamo.exportable import ExportResults
from lalamo.initializer import RandomInitializer
from lalamo.module import Keychain, field
from lalamo.preconditioner import Preconditioner
from lalamo.utils.dtype import dtype_to_str, str_to_dtype
from lalamo.utils.dummy_array import supports_dummy_arrays
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.precision import use_dot_algorithm_preset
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

__all__ = ["TailBitingTrellisMatrix", "TailBitingTrellisSpec"]

TILE = 16
STEPS = 64


class TrellisCode(NamedTuple):
    window_bits: int
    coarse_bits: int
    fine_bits: int
    coarse_multiplies: int
    coarse_scale: int
    fine_scale: int
    center: float

    @property
    def words(self) -> int:
        return (STEPS * self.coarse_bits + STEPS * 4 * self.fine_bits) // 32


CODES = {
    1.0: TrellisCode(24, 4, 0, 1, 0, 0, 32347 / 256),
    1.5: TrellisCode(24, 6, 0, 1, 0, 0, 32347 / 256),
    2.0: TrellisCode(32, 8, 0, 1, 0, 0, 32347 / 256),
    2.5: TrellisCode(32, 10, 0, 1, 0, 0, 32347 / 256),
    3.0: TrellisCode(32, 12, 0, 1, 0, 0, 32347 / 256),
    3.5: TrellisCode(24, 6, 2, 1, 1, 4, 5376 / 256),
    4.0: TrellisCode(32, 8, 2, 2, 1, 4, 7296 / 256),
    5.0: TrellisCode(32, 8, 3, 2, 4, 7, 29312 / 256),
    6.0: TrellisCode(32, 8, 4, 2, 4, 3, 28800 / 256),
}


@dataclass(frozen=True)
class TailBitingTrellisSpec(WeightMatrixSpec):
    bits_per_weight: tuple[float, ...]
    code_scales: tuple[float, ...]

    def __post_init__(self) -> None:
        assert len(self.bits_per_weight) == len(self.code_scales) > 0, f"{self}: one code and one scale per matrix"
        assert all(bits in CODES for bits in self.bits_per_weight), f"{self.bits_per_weight} not in {tuple(CODES)}"
        assert all(isfinite(scale) and scale > 0 for scale in self.code_scales), self.code_scales

    @supports_dummy_arrays()
    def compress(
        self,
        weights: Float[Array, "*components out_channels in_channels"],
        *,
        key: Key[Array, ""] | None = None,  # noqa: ARG002
        preconditioner: Preconditioner | None = None,  # noqa: ARG002
        implementation: CompressionImplementation = CompressionImplementation.INFERENCE,  # noqa: ARG002
        sharding_config: ShardingConfig,
        is_sharded: bool = True,
    ) -> "TailBitingTrellisMatrix":
        if not isinstance(weights, Tracer):
            raise NotImplementedError("Tail-biting trellis matrices are loaded from saved parameters, not fitted")
        *components, rows, columns = weights.shape
        assert rows % TILE == 0 and columns % TILE == 0, f"{rows} x {columns} matrix is not made of 16 x 16 tiles"
        assert len(self.bits_per_weight) == prod(components), f"{len(self.bits_per_weight)} codes for {components}"
        *component_axes, _, _ = Layout.OUTPUT_INPUT.weight_partition(len(components), is_sharded=is_sharded)
        tiles = (rows // TILE) * (columns // TILE)
        words = max(CODES[bits].words for bits in self.bits_per_weight)
        initializer = RandomInitializer(weights.dtype, sharding_config)
        return TailBitingTrellisMatrix(
            spec=self,
            sharding_config=sharding_config,
            is_sharded=is_sharded,
            dtype_=weights.dtype,
            codes=initializer.zeros((*components, tiles, words), (*component_axes, None, None), jnp.uint32),
            row_scales=initializer.zeros((*components, rows), (*component_axes, None), jnp.float16),
            code_indices=initializer.zeros(tuple(components), tuple(component_axes), jnp.uint8),
            code_scales=initializer.zeros(tuple(components), tuple(component_axes), jnp.float32),
        )


def reshape_tail(values: Array, leading: int, tail: tuple[int, ...]) -> Array:
    sharding = sharding_of(values)
    leading_spec = tuple(sharding.spec)[:leading]
    tail_spec = (None,) * (leading - len(leading_spec) + len(tail))
    out_sharding = NamedSharding(sharding.mesh, PartitionSpec(*leading_spec, *tail_spec))
    return values.reshape(*values.shape[:leading], *tail, out_sharding=out_sharding)


def per_code(code_indices: UInt8[Array, "*components"], values: Sequence[int | float], dtype: DTypeLike) -> Array:
    # values[code_indices] as a where chain rather than a gather or jnp.select, so sharded vmap over experts works.
    result = jnp.full(code_indices.shape, values[0], dtype=dtype)
    for index, value in enumerate(values[1:], start=1):
        result = jnp.where(code_indices == index, jnp.asarray(value, dtype=dtype), result)
    return result


def decode_tiles(
    codes: UInt32[Array, "*components tiles words"],
    code_indices: UInt8[Array, "*components"],
) -> UInt8[Array, "*components tiles 256"]:
    *code_columns, _ = zip(*CODES.values(), strict=True)
    window_bits, coarse_bits, fine_bits, coarse_multiplies, coarse_scale, fine_scale = (
        per_code(code_indices, column, jnp.uint32)[..., None, None] for column in code_columns
    )
    path_bits = STEPS * coarse_bits
    coarse_words = path_bits // 32
    step = jnp.arange(STEPS, dtype=jnp.uint32)
    *components, tiles, words = codes.shape
    gather_shape = (*components, tiles, STEPS)

    def word(index: Array) -> Array:
        index = jnp.minimum(index, words - 1).astype(jnp.int32)
        return jnp.take_along_axis(codes, jnp.broadcast_to(index, gather_shape), axis=-1)

    # Each step reads `window_bits` bits ending before bit (step + 1) * coarse_bits of the circular path.
    start = ((step + 1) * coarse_bits + path_bits - window_bits) % path_bits
    first_word = start >> 5
    shift = start & 31
    high = word(first_word)
    low = word((first_word + 1) % coarse_words)
    joined = jnp.where(shift == 0, high, (high << shift) | (low >> ((32 - shift) & 31)))
    state = joined >> (32 - window_bits)

    phase = (step & 3).astype(jnp.int32)
    hashed = state * jnp.asarray((0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED), dtype=jnp.uint32)[phase]
    hashed = (hashed & jnp.uint32(0x87878787)) * 0x11 + hashed

    nibbles = state * jnp.asarray((0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423), dtype=jnp.uint32)[phase]
    coarse = (nibbles & 0x0F0F0F0F) + ((nibbles >> 4) & 0x0F0F0F0F)
    second = (
        state * jnp.asarray((0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37), dtype=jnp.uint32)[phase]
    ) & 0x0F0F0F0F
    coarse = coarse + jnp.where(coarse_multiplies == 2, second, 0)

    fine2 = (word(coarse_words + (step >> 2)) >> (2 * (step & 3))) & 0x03030303
    fine4 = (word(coarse_words + (step >> 1)) >> (4 * (step & 1))) & 0x0F0F0F0F
    group = coarse_words + 3 * (step >> 3)
    word0, word1, word2 = word(group), word(group + 1), word(group + 2)
    fine3 = ((word1 >> 7) & 0x01010101) | ((word2 >> 5) & 0x06060606)
    lane6 = ((word0 >> 6) & 0x03030303) | ((word1 >> 4) & 0x04040404)
    for index, value in enumerate((word0, word0 >> 3, word1, word1 >> 3, word2, word2 >> 3, lane6)):
        fine3 = jnp.where((step & 7) == index, value, fine3)
    fine3 = fine3 & 0x07070707
    fine = jnp.where(fine_bits == 2, fine2, jnp.where(fine_bits == 3, fine3, fine4))
    split = coarse_scale * coarse + fine_scale * fine

    value_words = jnp.where(fine_bits == 0, hashed, split)
    return reshape_tail(jax.lax.bitcast_convert_type(value_words, jnp.uint8), codes.ndim - 1, (STEPS * 4,))


class TailBitingTrellisMatrix(WeightMatrix[TailBitingTrellisSpec]):
    dtype_: DTypeLike = field(static=True)
    codes: UInt32[Array, "*components tiles words"]
    row_scales: Float[Array, "*components rows"]
    code_indices: UInt8[Array, "*components"] = field(trainable=False)
    code_scales: Float[Array, "*components"] = field(trainable=False)

    def __check_init__(self) -> None:
        *components, rows = self.row_scales.shape
        *code_components, tiles, _ = self.codes.shape
        assert code_components == components and rows > 0 and rows % TILE == 0 and tiles % (rows // TILE) == 0
        assert self.codes.dtype == jnp.uint32
        assert self.row_scales.dtype == jnp.float16
        assert self.code_indices.shape == self.code_scales.shape == tuple(components)

    @property
    def shape(self) -> tuple[int, ...]:
        *components, rows = self.row_scales.shape
        *_, tiles, _ = self.codes.shape
        return (*components, rows, tiles // (rows // TILE) * TILE)

    @property
    def dtype(self) -> DTypeLike:
        return self.dtype_

    def astype(self, dtype: DTypeLike) -> Self:
        return replace(self, dtype_=jnp.dtype(dtype))

    def _decode(self) -> Float[Array, "*components out_channels in_channels"]:
        *components, rows, columns = self.shape
        values = decode_tiles(self.codes, self.code_indices).astype(jnp.float32)
        center = per_code(self.code_indices, [code.center for code in CODES.values()], jnp.float32)[..., None, None]
        values = (values - center) * self.code_scales[..., None, None]
        tiles = reshape_tail(values, len(components), (rows // TILE, columns // TILE, TILE, TILE)).swapaxes(-3, -2)
        return reshape_tail(tiles, len(components), (rows, columns)) * self.row_scales.astype(jnp.float32)[..., None]

    def decompress(self) -> Float[Array, "*components out_channels in_channels"]:
        axes = Layout.OUTPUT_INPUT.weight_partition(self.ndim - 2, is_sharded=self.is_sharded)
        return with_sharding(self._decode().astype(self.dtype), self._resolve_sharding(axes))

    def to_full_precision(self) -> FullPrecisionMatrix:
        return FullPrecisionSpec().compress(
            self.decompress(), sharding_config=self.sharding_config, is_sharded=self.is_sharded
        )

    def dot(
        self,
        vector: Float[Array, " source_channels"],
        *,
        keychain: Keychain,  # noqa: ARG002
        forward_pass_config: MatmulConfig = MatmulConfig(),
        transposed: bool = False,
    ) -> Float[Array, " target_channels"]:
        self._raise_if_batched()
        if transposed:
            raise ValueError("Tail-biting trellis matrices do not support transposed dot")
        weights = self._decode()
        with use_dot_algorithm_preset(forward_pass_config.precision):
            outputs = weights @ vector.astype(jnp.float32)
        return outputs.astype(vector.dtype)

    def export(self) -> ExportResults:
        *components, tiles, words = self.codes.shape
        replicated = self._resolve_sharding((None,) * self.codes.ndim)
        codes = with_sharding(self.codes, replicated).reshape(prod(components), tiles, words)
        packed_codes = jnp.concatenate(
            [codes[index, :, : CODES[bits].words].ravel() for index, bits in enumerate(self.spec.bits_per_weight)]
        )
        return ExportResults(
            arrays={"codes": packed_codes, "row_scales": self.row_scales},
            metadata={"spec": self.spec.to_json(), "dtype": dtype_to_str(self.dtype)},
        )

    def load_exported(self, exported_data: ExportResults, *, prefix: ParameterPath | None = None) -> Self:
        if prefix is None:
            prefix = ParameterPath()
        saved_dtype = exported_data.metadata[prefix / "dtype"]
        assert isinstance(saved_dtype, str)
        dtype = str_to_dtype(saved_dtype)
        assert jnp.issubdtype(dtype, jnp.floating)
        *components, tiles, words = self.codes.shape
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
            prefix / "row_scales": exported_data.arrays[prefix / "row_scales"],
            prefix / "codes": jnp.asarray(padded.reshape(self.codes.shape)),
            prefix / "code_indices": jnp.asarray(code_indices, jnp.uint8).reshape(components),
            prefix / "code_scales": jnp.asarray(self.spec.code_scales, jnp.float32).reshape(components),
        }
        if self.row_scales.weak_type:
            template = replace(self, dtype_=dtype)
        else:
            template = self
        return cast(
            "Self", WeightMatrix.load_exported(template, ExportResults(arrays, exported_data.metadata), prefix=prefix)
        )
