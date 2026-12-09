import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.compressed.output_stack import OutputStackMatrix, OutputStackPart, OutputStackSpec
from lalamo.compressed.tail_biting_trellis import CODES, TailBitingTrellisMatrix, TailBitingTrellisSpec, decode_tiles
from lalamo.exportable import ExportResults
from lalamo.initializer import EmptyInitializer
from lalamo.module import ForwardPassMode, Keychain
from lalamo.modules.activations import SiLU
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import DenseMLPConfig, MixtureOfExpertsConfig, MLPForwardPassConfig, SoftmaxRouting
from lalamo.utils.sharding import LogicalAxis
from lalamo.weight_matrix import FullPrecisionSpec
from tests.helpers import make_test_sharding_config

pytestmark = [pytest.mark.fast, pytest.mark.usefixtures("fake_mesh")]

# Reference vectors of the format, per code: the sum and the check of the 256 values decoded from the xorshift32 tile,
# the fp32 bits of the code scale, and the fp32 bits of the first 4 rotated weights with row scale fp16 0x3555.
REFERENCE_VECTORS = {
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


def load(
    spec: TailBitingTrellisSpec,
    arrays: dict[str, np.ndarray],
    *,
    is_sharded: bool = True,
    saved_dtype: str = "float32",
) -> TailBitingTrellisMatrix:
    # Through the saved format, as a checkpoint loads: a plain matrix for one code, an expert stack for several.
    *stack, rows = arrays["row_scales"].shape
    template = EmptyInitializer(None, make_test_sharding_config()).weight_matrix(
        rows, arrays["input_signs"].shape[-1] * 32, *stack, is_sharded=is_sharded
    )
    saved = {name: jnp.asarray(array) for name, array in arrays.items()}
    matrix = template.load_exported(ExportResults(saved, {"spec": spec.to_json(), "dtype": saved_dtype}))
    assert isinstance(matrix, TailBitingTrellisMatrix)
    return matrix


def random_saved(
    generator: np.random.Generator,
    rows: int,
    columns: int,
    bits_per_weight: tuple[float, ...],
    *,
    stacked: bool,
) -> tuple[TailBitingTrellisSpec, dict[str, np.ndarray]]:
    count, tiles = len(bits_per_weight), (rows // 16) * (columns // 16)
    stack = (count,) if stacked else ()
    spec = TailBitingTrellisSpec(
        min(4096, columns & -columns),
        128,
        bits_per_weight,
        tuple(f32_bits(0x3C99E99B + index) for index in range(count)),
    )
    return spec, {
        "codes": generator.integers(
            2**32, size=sum(tiles * CODES[bits].words for bits in bits_per_weight), dtype=np.uint32
        ),
        "row_scales": generator.uniform(0.5, 1, size=(*stack, rows)).astype(np.float16),
        "input_signs": generator.integers(2**32, size=(*stack, columns // 32), dtype=np.uint32),
        "output_signs": generator.integers(2**32, size=(*stack, rows // 32), dtype=np.uint32),
    }


@pytest.mark.parametrize("bits", CODES)
def test_tiles_and_weights_match_the_reference_vectors(bits: float) -> None:
    total, check, code_scale_bits, first_weights = REFERENCE_VECTORS[bits]
    tile = xorshift_words(CODES[bits].words)
    code_index = list(CODES).index(bits)
    values = np.asarray(decode_tiles(jnp.asarray(tile[None]), jnp.asarray(code_index, dtype=jnp.uint8)))[0]
    assert values.astype(np.int64).sum() == total
    assert int((np.arange(1, 257, dtype=np.uint64) * values).sum() % 2**32) == check

    # A 128 x 128 matrix of 64 copies of the tile: its first row starts with the tile's first row.
    matrix = load(
        TailBitingTrellisSpec(128, 128, (bits,), (f32_bits(code_scale_bits),)),
        {
            "codes": np.tile(tile, 64),
            "row_scales": np.full((128,), np.uint16(0x3555).view(np.float16)),
            "input_signs": np.zeros((4,), dtype=np.uint32),
            "output_signs": np.zeros((4,), dtype=np.uint32),
        },
    )
    weights = np.asarray(matrix.rotated_weights(), dtype=np.float32)
    np.testing.assert_array_equal(weights[0, :4].view(np.uint32), np.asarray(first_weights, dtype=np.uint32))


def test_expert_stack_rotates_exports_and_reloads() -> None:
    bits_per_weight = (2.0, 3.5, 5.0, 6.0)
    rows, columns = 256, 512
    spec, saved = random_saved(np.random.default_rng(0), rows, columns, bits_per_weight, stacked=True)
    stack = load(spec, saved)
    config = stack.sharding_config
    decoded = np.asarray(stack.decompress(), dtype=np.float64)

    # W = diag(output_signs) H_out W~ H_in diag(input_signs) with explicit block-diagonal Hadamard matrices.
    rotated = np.asarray(stack.rotated_weights(), dtype=np.float64)
    input_rotation = np.kron(np.eye(columns // 512), hadamard(512))
    output_rotation = np.kron(np.eye(rows // 128), hadamard(128))
    for expert in range(len(bits_per_weight)):
        input_flags = (np.asarray(stack.input_signs)[expert][:, None] >> np.arange(32, dtype=np.uint32)) & 1
        output_flags = (np.asarray(stack.output_signs)[expert][:, None] >> np.arange(32, dtype=np.uint32)) & 1
        reference = output_rotation @ rotated[expert] @ input_rotation
        reference = (1 - 2.0 * output_flags.reshape(-1))[:, None] * reference * (1 - 2.0 * input_flags.reshape(-1))
        np.testing.assert_allclose(decoded[expert], reference, atol=1e-5)

    exported = stack.export()
    assert exported.metadata["spec"] == spec.to_json()
    assert set(exported.arrays) == set(saved)
    for name, array in saved.items():
        np.testing.assert_array_equal(exported.arrays[name], array)
    template = EmptyInitializer(None, config).weight_matrix(rows, columns, len(bits_per_weight))
    restored = template.load_exported(exported)
    assert isinstance(restored, TailBitingTrellisMatrix)
    np.testing.assert_array_equal(restored.decompress(), decoded.astype(np.float32))


def test_moe_forward_matches_full_precision() -> None:
    config = make_test_sharding_config()
    generator = np.random.default_rng(1)
    moe_config = MixtureOfExpertsConfig(
        expert_config=DenseMLPConfig(
            LinearConfig(),
            SiLU(),
            has_up_biases=False,
            has_down_biases=False,
            gate_clipping=None,
            up_clipping=None,
        ),
        router_config=LinearConfig(),
        routing_function=SoftmaxRouting(),
        num_routed_experts=4,
        num_active_routed_experts=2,
        router_has_biases=False,
        num_shared_experts=1,
        expert_hidden_dim=128,
        gate_config=LinearConfig(),
    )
    routed_up = load(*random_saved(generator, 256, 256, (2.0, 3.5, 5.0, 6.0), stacked=True))
    routed_down = load(*random_saved(generator, 256, 128, (3.0, 4.0, 2.5, 5.0), stacked=True))
    shared_up = load(*random_saved(generator, 256, 256, (4.0,), stacked=True), is_sharded=False)
    shared_down = load(*random_saved(generator, 256, 128, (4.0,), stacked=True), is_sharded=False)
    router = FullPrecisionSpec().compress(
        jnp.linspace(-0.1, 0.1, 4 * 256, dtype=jnp.float32).reshape(4, 256), sharding_config=config, is_sharded=False
    )
    gate = FullPrecisionSpec().compress(
        jnp.full((1, 256), 0.01, dtype=jnp.float32), sharding_config=config, is_sharded=False
    )
    moe = moe_config.init(EmptyInitializer(jnp.float32, config), 256, 128)
    assert moe.shared_experts is not None and moe.gate is not None
    moe = eqx.tree_at(
        lambda m: (
            m.routed_experts.up_projection.weights,
            m.routed_experts.down_projection.weights,
            m.shared_experts.up_projection.weights,
            m.shared_experts.down_projection.weights,
            m.router.weights,
            m.gate.weights,
        ),
        moe,
        (routed_up, routed_down, shared_up, shared_down, router, gate),
    )
    reference_moe = eqx.tree_at(
        lambda m: (
            m.routed_experts.up_projection.weights,
            m.routed_experts.down_projection.weights,
            m.shared_experts.up_projection.weights,
            m.shared_experts.down_projection.weights,
        ),
        moe,
        (
            routed_up.to_full_precision(),
            routed_down.to_full_precision(),
            shared_up.to_full_precision(),
            shared_down.to_full_precision(),
        ),
    )
    inputs = jax.device_put(
        jnp.linspace(-0.2, 0.2, 4 * 3 * 256, dtype=jnp.float32).reshape(4, 3, 256),
        config.resolve_sharding((LogicalAxis.BATCH, None, None)),
    )
    keychain = Keychain.init(0, sharding_config=config)
    for mode in (ForwardPassMode.SINGLE_TOKEN, ForwardPassMode.MULTI_TOKEN):
        forward_config = MLPForwardPassConfig(mode=mode)
        np.testing.assert_allclose(
            moe(inputs, forward_pass_config=forward_config, keychain=keychain),
            reference_moe(inputs, forward_pass_config=forward_config, keychain=keychain),
            atol=1e-3,
        )


def test_output_stack_and_explicit_dtype() -> None:
    config = make_test_sharding_config()
    trellis = load(*random_saved(np.random.default_rng(2), 128, 256, (3.0,), stacked=False), saved_dtype="bfloat16")
    assert trellis.dtype == jnp.bfloat16
    explicit = EmptyInitializer(jnp.float32, config).weight_matrix(128, 256).load_exported(trellis.export())
    assert isinstance(explicit, TailBitingTrellisMatrix)
    assert explicit.dtype == jnp.float32

    dense = FullPrecisionSpec().compress(
        jnp.linspace(-0.2, 0.2, 64 * 256, dtype=jnp.float32).reshape(64, 256), sharding_config=config
    )
    parts = (explicit, dense)
    stack_spec = OutputStackSpec(
        parts=tuple(OutputStackPart(part.shape[0], part.spec) for part in parts),
        has_row_positions=False,
    )
    stack = OutputStackMatrix(spec=stack_spec, sharding_config=config, is_sharded=True, parts=parts)
    restored = EmptyInitializer(None, config).weight_matrix(192, 256).load_exported(stack.export())
    vector = jnp.linspace(-1, 1, 256, dtype=jnp.float32)
    keychain = Keychain.init(0, sharding_config=config)
    np.testing.assert_allclose(
        restored.dot(vector, keychain=keychain),
        np.asarray(restored.decompress()) @ np.asarray(vector),
        atol=1e-4,
    )
