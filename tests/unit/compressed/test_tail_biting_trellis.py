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

pytestmark = pytest.mark.usefixtures("fake_mesh")

# Reference vectors per code: sum and checksum of the 256 decoded xorshift32 tile values,
# fp32 bits of code_scale, and fp32 bits of the first 4 rotated weights with row scale fp16 0x3555.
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


def load(spec: HybridSpec, arrays: dict[str, np.ndarray]) -> HybridMatrix:
    *stack, rows = arrays["quantized.row_scales"].shape
    *_, input_words = arrays["incoherence_signs.input_signs"].shape
    template = EmptyInitializer(None, make_test_sharding_config()).weight_matrix(rows, input_words * 32, *stack)
    saved = {name: jnp.asarray(array) for name, array in arrays.items()}
    metadata = {
        "spec": spec.to_json(),
        "quantized.spec": spec.quantization_spec.to_json(),
        "quantized.dtype": "float32",
    }
    matrix = template.load_exported(ExportResults(saved, metadata))
    assert isinstance(matrix, HybridMatrix) and isinstance(matrix.quantized, TailBitingTrellisMatrix)
    return matrix


def reference_matrix(bits: float, code_scale_bits: int) -> HybridMatrix:
    code_scale = float(np.uint32(code_scale_bits).view(np.float32))
    return load(
        HybridSpec(TailBitingTrellisSpec((bits,), (code_scale,)), None, PackedHadamardSpec(128)),
        {
            "quantized.codes": np.tile(xorshift_words(CODES[bits].words), 64),
            "quantized.row_scales": np.full((128,), np.uint16(0x3555).view(np.float16)),
            "incoherence_signs.input_signs": np.zeros((4,), dtype=np.uint32),
            "incoherence_signs.output_signs": np.zeros((4,), dtype=np.uint32),
        },
    )


@pytest.mark.parametrize("bits", CODES)
def test_tiles_and_weights_match_the_reference_vectors(bits: float) -> None:
    total, check, code_scale_bits, first_weights = REFERENCE_VECTORS[bits]
    tile = xorshift_words(CODES[bits].words)
    code_index = list(CODES).index(bits)
    values = np.asarray(decode_tiles(jnp.asarray(tile[None]), jnp.asarray(code_index, dtype=jnp.uint8)))[0]
    assert values.astype(np.int64).sum() == total
    assert int((np.arange(1, 257, dtype=np.uint64) * values).sum() % 2**32) == check

    weights = np.asarray(reference_matrix(bits, code_scale_bits).quantized.decompress(), dtype=np.float32)
    np.testing.assert_array_equal(weights[0, :4].view(np.uint32), np.asarray(first_weights, dtype=np.uint32))


def test_expert_stack_rotates_exports_and_reloads() -> None:
    bits_per_weight = (1.0, 2.0, 3.5, 5.0, 1.5, 6.0)
    rows, columns = 256, 512
    count, tiles = len(bits_per_weight), (rows // 16) * (columns // 16)
    generator = np.random.default_rng(0)
    code_scales = tuple(0.02 + 0.01 * index for index in range(count))
    spec = HybridSpec(TailBitingTrellisSpec(bits_per_weight, code_scales), None, PackedHadamardSpec(128))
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

    rotated = np.asarray(stack.quantized.decompress(), dtype=np.float64)
    indices = np.arange(128)
    hadamard = (1.0 - 2.0 * (np.bitwise_count(indices[:, None] & indices) & 1)) / np.sqrt(128)
    input_rotation = np.kron(np.eye(columns // 128), hadamard)
    output_rotation = np.kron(np.eye(rows // 128), hadamard)
    input_signs = 1 - 2.0 * np.unpackbits(
        saved["incoherence_signs.input_signs"].view(np.uint8), axis=-1, bitorder="little"
    )
    output_signs = 1 - 2.0 * np.unpackbits(
        saved["incoherence_signs.output_signs"].view(np.uint8), axis=-1, bitorder="little"
    )
    reference = output_signs[:, :, None] * (output_rotation @ rotated @ input_rotation) * input_signs[:, None, :]
    np.testing.assert_allclose(decoded, reference, atol=1e-5)

    traced = eqx.filter_eval_shape(lambda matrix: matrix.export().arrays, stack)
    exported = stack.export()
    assert exported.metadata["spec"] == spec.to_json()
    assert traced.keys() == exported.arrays.keys() == saved.keys()
    for name, array in saved.items():
        np.testing.assert_array_equal(exported.arrays[name], array)
        assert traced[name].shape == array.shape
    restored = EmptyInitializer(None, config).weight_matrix(rows, columns, count).load_exported(exported)
    assert isinstance(restored, HybridMatrix)
    np.testing.assert_array_equal(restored.decompress(), decoded.astype(np.float32))

    vector = jnp.linspace(-1, 1, columns, dtype=jnp.float32)
    keychain = Keychain.init(0, sharding_config=config)
    outputs = jax.jit(jax.vmap(lambda matrix: matrix.dot(vector, keychain=keychain)))(restored)
    np.testing.assert_allclose(outputs, decoded @ np.asarray(vector), atol=1e-4)

    trellis = reference_matrix(3.0, 0x3CAB35F1).astype(jnp.bfloat16).export()
    assert EmptyInitializer(None, config).weight_matrix(128, 128).load_exported(trellis).dtype == jnp.bfloat16
    explicit = EmptyInitializer(jnp.float32, config).weight_matrix(128, 128).load_exported(trellis)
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
