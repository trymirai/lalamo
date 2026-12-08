import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array, Float

from lalamo.compressed import InterleavedRowsMatrix, InterleavedRowsSpec, IntSpec, MLXSpec, QuantizedSpec
from lalamo.utils.dtype import DType
from lalamo.weight_matrix import Layout, WeightMatrixSpec
from tests.helpers import make_test_sharding_config

pytestmark = pytest.mark.usefixtures("fake_mesh")

ROWS = 40
ROW_DIM = 128
CODE_BYTES = ROW_DIM // 2

ASYMMETRIC_INT = IntSpec(4, 64, is_symmetric=False, layout=Layout.INPUT_OUTPUT)


def _table() -> Float[Array, "row_dim rows"]:
    return jax.random.normal(jax.random.key(0), (ROW_DIM, ROWS), jnp.float32)


@pytest.mark.parametrize(
    ("quantization_spec", "record_bytes"),
    [
        (ASYMMETRIC_INT, CODE_BYTES + 2 * 2 + 1),
        (IntSpec(4, 64, is_symmetric=True, layout=Layout.INPUT_OUTPUT), CODE_BYTES + 2 * 2),
        (MLXSpec(4, 128, layout=Layout.INPUT_OUTPUT), CODE_BYTES + 2 + 2),
        (None, ROW_DIM * 2),
    ],
)
def test_records_round_trip(quantization_spec: QuantizedSpec | None, record_bytes: int) -> None:
    spec = InterleavedRowsSpec(quantization_spec, DType.BFLOAT16)
    matrix = spec.compress(_table(), sharding_config=make_test_sharding_config(), is_sharded=False)

    exported = matrix.export()
    assert set(exported.arrays) == {"records"}
    assert exported.arrays["records"].shape == (ROWS, record_bytes)
    assert WeightMatrixSpec.from_json(exported.metadata["spec"]) == spec

    restored = matrix.load_exported(exported)
    assert jnp.array_equal(restored.decompress(), matrix.decompress())


def test_record_holds_codes_then_scales_then_zero_points() -> None:
    separate = ASYMMETRIC_INT.compress(_table(), sharding_config=make_test_sharding_config(), is_sharded=False)
    separate = separate.astype(jnp.bfloat16)
    records = InterleavedRowsMatrix.of(separate).export().arrays["records"]

    arrays = separate.export().arrays
    scale_bytes = jax.lax.bitcast_convert_type(arrays["scales"], jnp.uint8).reshape(ROWS, -1)
    assert jnp.array_equal(records[:, :CODE_BYTES], arrays["weights"])
    assert jnp.array_equal(records[:, CODE_BYTES : CODE_BYTES + 4], scale_bytes)
    assert jnp.array_equal(records[:, CODE_BYTES + 4 :], arrays["zero_points"])


def test_rejects_output_input_layout() -> None:
    with pytest.raises(ValueError, match="input-output"):
        InterleavedRowsSpec(IntSpec(4, 64, layout=Layout.OUTPUT_INPUT), DType.BFLOAT16)
