import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.compressed.hybrid import HybridMatrix, HybridSpec
from lalamo.compressed.incoherence import PackedHadamardSpec
from lalamo.compressed.output_stack import OutputStackMatrix, OutputStackPart, OutputStackSpec
from lalamo.compressed.tail_biting_trellis import CODES, TailBitingTrellisMatrix, TailBitingTrellisSpec, decode_tiles
from lalamo.exportable import ExportResults
from lalamo.initializer import EmptyInitializer
from lalamo.module import Keychain
from lalamo.weight_matrix import FullPrecisionSpec
from tests.helpers import make_test_sharding_config

pytestmark = [pytest.mark.fast, pytest.mark.usefixtures("fake_mesh")]

# Reference vectors of the format, per code: the sum and the check of the 256 values decoded from the xorshift32 tile,
# the fp32 bits of the code scale, and the fp32 bits of the first 4 rotated weights with row scale fp16 0x3555.
REFERENCE_VECTORS = {
    1.0: (32146, 0x003DD098, 0x3C93986F, (0xBF04BC2A, 0xBE1BE4AC, 0xBF0332AC, 0x3E4EDB61)),
    1.5: (32661, 0x00414C64, 0x3C93986F, (0x3DC05FF4, 0xBE9DDFE8, 0xBC67B6E2, 0xBECBFCA9)),
    2.0: (32953, 0x0043D88E, 0x3C99E99B, (0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C)),
    2.5: (31815, 0x003F11F1, 0x3CA84241, (0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46)),
    3.0: (33981, 0x0040FF36, 0x3CAB35F1, (0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D)),
    3.5: (5395, 0x000A6906, 0x3E14F4B8, (0xBF3A2642, 0xBEADBD4F, 0x3E14EB69, 0x00000000)),
    4.0: (7444, 0x000E8E63, 0x3DF62ACF, (0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124)),
    5.0: (29464, 0x00395CEA, 0x3D073D59, (0xBD4ACF58, 0x3E5BB5F4, 0xBD92794E, 0x3F089D72)),
    6.0: (29236, 0x0038D490, 0x3D16A4F8, (0xBE03C81C, 0xBCFB0341, 0x3D2FB57B, 0x3F2B009E)),
}


def xorshift_words(count: int) -> np.ndarray:
    state, words = 0x12345678, []
    for _ in range(count):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        words.append(state)
    return np.asarray(words, dtype=np.uint32)


def f32_bits(bits: int) -> float:
    return float(np.asarray(bits, dtype=np.uint32).view(np.float32))


def hadamard(block: int) -> np.ndarray:
    indices = np.arange(block)
    return (1.0 - 2.0 * (np.bitwise_count(indices[:, None] & indices) & 1)) / np.sqrt(block)


def hybrid_spec(
    bits_per_weight: tuple[float, ...], code_scales: tuple[float, ...], *, input_block: int = 128
) -> HybridSpec:
    return HybridSpec(
        quantization_spec=TailBitingTrellisSpec(bits_per_weight, code_scales),
        adapter_spec=None,
        incoherence_spec=PackedHadamardSpec(input_block),
    )


def load(spec: HybridSpec, arrays: dict[str, np.ndarray], *, saved_dtype: str = "float32") -> HybridMatrix:
    # Through the saved format, as a checkpoint loads: a plain matrix for one code, an expert stack for several.
    *stack, rows = arrays["quantized.row_scales"].shape
    template = EmptyInitializer(None, make_test_sharding_config()).weight_matrix(
        rows, arrays["incoherence_signs.input_signs"].shape[-1] * 32, *stack
    )
    saved = {name: jnp.asarray(array) for name, array in arrays.items()}
    metadata = {
        "spec": spec.to_json(),
        "quantized.spec": spec.quantization_spec.to_json(),
        "quantized.dtype": saved_dtype,
    }
    matrix = template.load_exported(ExportResults(saved, metadata))
    assert isinstance(matrix, HybridMatrix) and isinstance(matrix.quantized, TailBitingTrellisMatrix)
    return matrix


def reference_matrix(bits: float, code_scale_bits: int, *, saved_dtype: str = "float32") -> HybridMatrix:
    # A 128 x 128 matrix of 64 copies of the reference tile.
    return load(
        hybrid_spec((bits,), (f32_bits(code_scale_bits),)),
        {
            "quantized.codes": np.tile(xorshift_words(CODES[bits].words), 64),
            "quantized.row_scales": np.full((128,), np.uint16(0x3555).view(np.float16)),
            "incoherence_signs.input_signs": np.zeros((4,), dtype=np.uint32),
            "incoherence_signs.output_signs": np.zeros((4,), dtype=np.uint32),
        },
        saved_dtype=saved_dtype,
    )


@pytest.mark.parametrize("bits", CODES)
def test_tiles_and_weights_match_the_reference_vectors(bits: float) -> None:
    total, check, code_scale_bits, first_weights = REFERENCE_VECTORS[bits]
    tile = xorshift_words(CODES[bits].words)
    code_index = list(CODES).index(bits)
    values = np.asarray(decode_tiles(jnp.asarray(tile[None]), jnp.asarray(code_index, dtype=jnp.uint8)))[0]
    assert values.astype(np.int64).sum() == total
    assert int((np.arange(1, 257, dtype=np.uint64) * values).sum() % 2**32) == check

    # The first row of the matrix starts with the tile's first row.
    weights = np.asarray(reference_matrix(bits, code_scale_bits).quantized.decompress(), dtype=np.float32)
    np.testing.assert_array_equal(weights[0, :4].view(np.uint32), np.asarray(first_weights, dtype=np.uint32))


def test_expert_stack_rotates_exports_and_reloads() -> None:
    bits_per_weight = (1.0, 2.0, 3.5, 5.0, 1.5, 6.0)
    rows, columns = 256, 512
    count, tiles = len(bits_per_weight), (rows // 16) * (columns // 16)
    generator = np.random.default_rng(0)
    spec = hybrid_spec(bits_per_weight, tuple(f32_bits(0x3C99E99B + index) for index in range(count)), input_block=512)
    saved = {
        "quantized.codes": generator.integers(
            2**32, size=sum(tiles * CODES[bits].words for bits in bits_per_weight), dtype=np.uint32
        ),
        "quantized.row_scales": generator.uniform(0.5, 1, size=(count, rows)).astype(np.float16),
        "incoherence_signs.input_signs": generator.integers(2**32, size=(count, columns // 32), dtype=np.uint32),
        "incoherence_signs.output_signs": generator.integers(2**32, size=(count, rows // 32), dtype=np.uint32),
    }
    stack = load(spec, saved)
    config = stack.sharding_config
    decoded = np.asarray(stack.decompress(), dtype=np.float64)

    # W = diag(output_signs) H_out W~ H_in diag(input_signs) with explicit block-diagonal Hadamard matrices.
    rotated = np.asarray(stack.quantized.decompress(), dtype=np.float64)
    input_rotation = np.kron(np.eye(columns // 512), hadamard(512))
    output_rotation = np.kron(np.eye(rows // 128), hadamard(128))
    for expert in range(len(bits_per_weight)):
        input_words, output_words = (saved[f"incoherence_signs.{axis}_signs"][expert] for axis in ("input", "output"))
        input_flags = (input_words[:, None] >> np.arange(32, dtype=np.uint32)) & 1
        output_flags = (output_words[:, None] >> np.arange(32, dtype=np.uint32)) & 1
        reference = output_rotation @ rotated[expert] @ input_rotation
        reference = (1 - 2.0 * output_flags.reshape(-1))[:, None] * reference * (1 - 2.0 * input_flags.reshape(-1))
        np.testing.assert_allclose(decoded[expert], reference, atol=1e-5)

    # Loading a model traces export to list the arrays it expects.
    traced = eqx.filter_eval_shape(lambda matrix: matrix.export().arrays, stack)
    assert set(traced) == set(saved)
    exported = stack.export()
    assert exported.metadata["spec"] == spec.to_json()
    assert set(exported.arrays) == set(saved)
    for name, array in saved.items():
        np.testing.assert_array_equal(exported.arrays[name], array)
        assert traced[name].shape == array.shape
    restored = EmptyInitializer(None, config).weight_matrix(rows, columns, count).load_exported(exported)
    assert isinstance(restored, HybridMatrix)
    np.testing.assert_array_equal(restored.decompress(), decoded.astype(np.float32))

    # Vmapped directly over the sharded expert stack (as MixtureOfExperts runs it).
    vector = jnp.linspace(-1, 1, columns, dtype=jnp.float32)
    keychain = Keychain.init(0, sharding_config=config)
    outputs = jax.jit(jax.vmap(lambda matrix: matrix.dot(vector, keychain=keychain)))(restored)
    np.testing.assert_allclose(outputs, decoded @ np.asarray(vector), atol=1e-4)

    # Mixed output stack (trellis + full-precision) and explicit template dtype on reload.
    trellis = reference_matrix(3.0, 0x3CAB35F1, saved_dtype="bfloat16")
    explicit = EmptyInitializer(jnp.float32, config).weight_matrix(128, 128).load_exported(trellis.export())
    assert isinstance(explicit, HybridMatrix) and explicit.dtype == jnp.float32
    dense = FullPrecisionSpec().compress(jnp.ones((64, 128), dtype=jnp.float32) * 0.1, sharding_config=config)
    parts = (explicit, dense)
    output_stack = OutputStackMatrix(
        OutputStackSpec(tuple(OutputStackPart(part.shape[0], part.spec) for part in parts), has_row_positions=False),
        config,
        is_sharded=True,
        parts=parts,
    )
    probe = jnp.linspace(-1, 1, 128, dtype=jnp.float32)
    np.testing.assert_allclose(
        output_stack.dot(probe, keychain=keychain),
        np.asarray(output_stack.decompress()) @ np.asarray(probe),
        atol=1e-4,
    )
