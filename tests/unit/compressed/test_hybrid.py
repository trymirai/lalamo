from dataclasses import dataclass, replace
from math import prod

import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array, Float, Int, Key

from lalamo.compressed.hybrid import HybridMatrix, HybridSpec, HybridStorage
from lalamo.compressed.incoherence import (
    HadamardProcessor,
    HadamardSpec,
    IncoherenceProcessingMode,
    KroneckerSpec,
)
from lalamo.compressed.int import IntSpec
from lalamo.compressed.lattice import LatticeSpec
from lalamo.compressed.low_rank import LowRankSpec
from lalamo.compressed.mlx import MLXSpec
from lalamo.compressed.qtip_gaussian import QtipGaussianSpec, TrellisCodebook
from lalamo.kernels.hadamard import hadamard_transform
from lalamo.module import Keychain
from lalamo.preconditioner import Preconditioner
from lalamo.utils.dummy_array import dummy_array
from lalamo.utils.sharding import LogicalAxis, ShardingConfig
from lalamo.weight_matrix import (
    CompressionImplementation,
    FullPrecisionMatrix,
    FullPrecisionSpec,
    Layout,
    WeightMatrixSpec,
)
from tests.common import assert_close
from tests.helpers import make_sharding, make_test_sharding_config


def _weights(output_dim: int = 32, input_dim: int = 64) -> Float[Array, "output_dim input_dim"]:
    shape = (output_dim, input_dim)
    weights = (jnp.arange(prod(shape), dtype=jnp.float32).reshape(shape) - 17) / 19
    return jax.device_put(weights, make_test_sharding_config().resolve_sharding((None, None)))


def _assert_close(result: Float[Array, "*shape"], reference: Float[Array, "*shape"]) -> None:
    assert_close(result=jnp.asarray(jax.device_get(result)), reference=jnp.asarray(jax.device_get(reference)))


def _replicated_vector(values: Float[Array, " channels"]) -> Float[Array, " channels"]:
    sharding = make_test_sharding_config().make_sharding((None,))
    return jax.device_put(values, sharding)


def _hadamard_transform_output_axis(
    weights: Float[Array, "*components out_channels in_channels"],
) -> Float[Array, "*components out_channels in_channels"]:
    transformed = hadamard_transform(jnp.swapaxes(weights, -1, -2), block_size=32)
    return jnp.swapaxes(transformed, -1, -2)


def _process_preconditioner_block(
    block: Float[Array, "channels channels"],
    signs: Int[Array, " channels"],
) -> Float[Array, "channels channels"]:
    block = jax.device_put(block, make_test_sharding_config().make_sharding((None, None)))
    signs = _replicated_vector(signs)
    signed_block = block * signs[..., None] * signs[None, ...]
    transformed_input = hadamard_transform(signed_block, block_size=32)
    return _hadamard_transform_output_axis(transformed_input)


@dataclass(frozen=True)
class _PreconditionerRecordingSpec(WeightMatrixSpec):
    calls: list[Preconditioner | None]

    def compress(
        self,
        weights: Float[Array, "*components out_channels in_channels"],
        *,
        key: Key[Array, ""] | None = None,  # noqa: ARG002
        preconditioner: Preconditioner | None = None,
        implementation: CompressionImplementation = CompressionImplementation.INFERENCE,
        sharding_config: ShardingConfig,
        is_sharded: bool = True,
    ) -> FullPrecisionMatrix:
        self.calls.append(preconditioner)
        return FullPrecisionSpec().compress(
            weights,
            implementation=implementation,
            sharding_config=sharding_config,
            is_sharded=is_sharded,
        )


@pytest.mark.parametrize(
    "incoherence_spec",
    [HadamardSpec(32, IncoherenceProcessingMode.INPUT), HadamardSpec(64), KroneckerSpec(), None],
)
def test_hybrid_spec_roundtrips_json(incoherence_spec: HadamardSpec | KroneckerSpec | None) -> None:
    spec = HybridSpec(
        quantization_spec=FullPrecisionSpec(),
        adapter_spec=LowRankSpec(rank=2),
        incoherence_spec=incoherence_spec,
    )

    restored = WeightMatrixSpec.from_json(spec.to_json())

    assert restored == spec


def test_hybrid_compress_requires_key_when_incoherence_is_enabled() -> None:
    spec = HybridSpec(
        quantization_spec=FullPrecisionSpec(),
        adapter_spec=None,
        incoherence_spec=HadamardSpec(32),
    )

    with pytest.raises(ValueError, match="random incoherence signs"):
        spec.compress(_weights(), sharding_config=make_test_sharding_config())


def test_hybrid_compress_without_incoherence_does_not_require_key() -> None:
    weights = _weights()
    spec = HybridSpec(
        quantization_spec=FullPrecisionSpec(),
        adapter_spec=None,
        incoherence_spec=None,
    )

    matrix = spec.compress(weights, sharding_config=make_test_sharding_config())

    assert isinstance(matrix, HybridMatrix)
    assert matrix.incoherence_signs is None
    _assert_close(result=matrix.decompress(), reference=weights)


def test_hybrid_restores_component_axes_of_stored_input_signs() -> None:
    weights = jax.device_put(
        jnp.stack([_weights(), _weights() + 1]),
        make_test_sharding_config().resolve_sharding((None, None, None)),
    )
    spec = HybridSpec(quantization_spec=FullPrecisionSpec(), adapter_spec=None, incoherence_spec=HadamardSpec(32))
    original = spec.compress(weights, key=jax.random.key(0), sharding_config=make_test_sharding_config())
    template = spec.compress(
        dummy_array(weights.shape, weights.dtype, make_sharding((None, None, None))),
        key=jax.random.key(0),
        sharding_config=make_test_sharding_config(),
    )
    exported = original.export()
    assert exported.arrays["incoherence_signs.input_signs"].shape == (64,)
    assert exported.arrays["incoherence_signs.output_signs"].shape == (2, 32)

    restored = template.load_exported(exported)

    assert isinstance(restored, HybridMatrix)
    assert isinstance(restored.incoherence_signs, HadamardProcessor)
    assert restored.incoherence_signs.input_signs is not None
    assert restored.incoherence_signs.input_signs.shape == (2, 64)
    _assert_close(result=restored.decompress(), reference=original.decompress())


def test_hybrid_incoherence_decompress_restores_original_basis() -> None:
    weights = _weights()
    spec = HybridSpec(
        quantization_spec=FullPrecisionSpec(),
        adapter_spec=None,
        incoherence_spec=HadamardSpec(32),
    )

    matrix = spec.compress(weights, key=jax.random.key(0), sharding_config=make_test_sharding_config())

    assert isinstance(matrix, HybridMatrix)
    assert isinstance(matrix.incoherence_signs, HadamardProcessor)
    input_signs = matrix.incoherence_signs.input_signs
    output_signs = matrix.incoherence_signs.output_signs
    assert input_signs is not None
    assert output_signs is not None
    assert input_signs.shape == (64,)
    assert output_signs.shape == (32,)
    _assert_close(result=matrix.decompress(), reference=weights)


def test_hybrid_input_incoherence_leaves_output_basis_unprocessed() -> None:
    weights = _weights()
    matrix = HybridSpec(
        quantization_spec=FullPrecisionSpec(),
        adapter_spec=None,
        incoherence_spec=HadamardSpec(32, IncoherenceProcessingMode.INPUT),
    ).compress(weights, key=jax.random.key(1), sharding_config=make_test_sharding_config())
    vector = _replicated_vector((jnp.arange(64, dtype=jnp.float32) - 3) / 7)

    assert isinstance(matrix.incoherence_signs, HadamardProcessor)
    input_signs = matrix.incoherence_signs.input_signs
    assert input_signs is not None
    assert matrix.incoherence_signs.output_signs is None
    _assert_close(
        result=matrix.quantized.decompress(),
        reference=hadamard_transform(weights * input_signs, block_size=32),
    )
    _assert_close(
        result=matrix.dot(vector, keychain=Keychain.init(0, sharding_config=make_test_sharding_config())),
        reference=weights @ vector,
    )
    _assert_close(result=matrix.decompress(), reference=weights)


def test_hybrid_output_incoherence_leaves_input_basis_unprocessed() -> None:
    weights = _weights()
    matrix = HybridSpec(
        quantization_spec=FullPrecisionSpec(),
        adapter_spec=None,
        incoherence_spec=HadamardSpec(32, IncoherenceProcessingMode.OUTPUT),
    ).compress(weights, key=jax.random.key(2), sharding_config=make_test_sharding_config())
    vector = _replicated_vector((jnp.arange(64, dtype=jnp.float32) - 3) / 7)

    assert isinstance(matrix.incoherence_signs, HadamardProcessor)
    output_signs = matrix.incoherence_signs.output_signs
    assert matrix.incoherence_signs.input_signs is None
    assert output_signs is not None
    _assert_close(
        result=matrix.quantized.decompress(),
        reference=_hadamard_transform_output_axis(weights * output_signs[..., None]),
    )
    _assert_close(
        result=matrix.dot(vector, keychain=Keychain.init(0, sharding_config=make_test_sharding_config())),
        reference=weights @ vector,
    )
    _assert_close(result=matrix.decompress(), reference=weights)


def test_hybrid_incoherence_gathers_channel_sharded_weights() -> None:
    weights = jax.device_put(_weights(), make_sharding((LogicalAxis.MATRIX, None)))
    spec = HybridSpec(
        quantization_spec=FullPrecisionSpec(),
        adapter_spec=None,
        incoherence_spec=HadamardSpec(32, IncoherenceProcessingMode.OUTPUT),
    )

    matrix = spec.compress(weights, key=jax.random.key(2), sharding_config=make_test_sharding_config())

    _assert_close(result=matrix.decompress(), reference=weights)


def test_hybrid_incoherence_dot_matches_original_weights() -> None:
    weights = _weights()
    matrix = HybridSpec(
        quantization_spec=FullPrecisionSpec(),
        adapter_spec=None,
        incoherence_spec=HadamardSpec(32),
    ).compress(weights, key=jax.random.key(1), sharding_config=make_test_sharding_config())
    vector = _replicated_vector((jnp.arange(64, dtype=jnp.float32) - 3) / 7)

    result = matrix.dot(vector, keychain=Keychain.init(0, sharding_config=make_test_sharding_config()))

    _assert_close(result=result, reference=weights @ vector)


def test_hybrid_transposed_dot_matches_original_weights() -> None:
    weights = _weights()
    matrix = HybridSpec(
        quantization_spec=FullPrecisionSpec(),
        adapter_spec=None,
        incoherence_spec=HadamardSpec(32),
    ).compress(weights, key=jax.random.key(2), sharding_config=make_test_sharding_config())
    vector = _replicated_vector((jnp.arange(32, dtype=jnp.float32) + 5) / 11)

    result = matrix.dot(
        vector, keychain=Keychain.init(1, sharding_config=make_test_sharding_config()), transposed=True
    )

    _assert_close(result=result, reference=weights.T @ vector)


def test_hybrid_transposed_dot_rejects_adapters() -> None:
    weights = _weights()
    matrix = HybridSpec(
        quantization_spec=LowRankSpec(rank=1),
        adapter_spec=FullPrecisionSpec(),
        incoherence_spec=HadamardSpec(32),
    ).compress(weights, key=jax.random.key(2), sharding_config=make_test_sharding_config())
    vector = _replicated_vector((jnp.arange(32, dtype=jnp.float32) + 5) / 11)

    with pytest.raises(TypeError, match="adapters"):
        matrix.dot(vector, keychain=Keychain.init(1, sharding_config=make_test_sharding_config()), transposed=True)


def test_hybrid_adapter_compresses_residual_with_original_input_and_transformed_output_basis() -> None:
    weights = _weights()
    matrix = HybridSpec(
        quantization_spec=LowRankSpec(rank=1),
        adapter_spec=FullPrecisionSpec(),
        incoherence_spec=HadamardSpec(32),
    ).compress(weights, key=jax.random.key(3), sharding_config=make_test_sharding_config())

    assert isinstance(matrix.incoherence_signs, HadamardProcessor)
    assert matrix.adapter is not None
    transformed_weights = matrix.incoherence_signs.process_weights(
        weights,
        make_test_sharding_config(),
    )
    transformed_residual = transformed_weights - matrix.quantized.decompress()
    expected_adapter = matrix.incoherence_signs.unprocess_input_axis(
        transformed_residual,
        make_test_sharding_config(),
    )

    _assert_close(result=matrix.adapter.decompress(), reference=expected_adapter)
    _assert_close(result=matrix.decompress(), reference=weights)


def test_hybrid_adapter_dot_matches_original_weights() -> None:
    weights = _weights()
    matrix = HybridSpec(
        quantization_spec=LowRankSpec(rank=1),
        adapter_spec=FullPrecisionSpec(),
        incoherence_spec=HadamardSpec(32),
    ).compress(weights, key=jax.random.key(4), sharding_config=make_test_sharding_config())
    vector = _replicated_vector((jnp.arange(64, dtype=jnp.float32) - 13) / 17)

    result = matrix.dot(vector, keychain=Keychain.init(2, sharding_config=make_test_sharding_config()))

    _assert_close(result=result, reference=weights @ vector)


def test_hybrid_compress_reuses_preconditioner_for_quantization_and_adapter() -> None:
    quantization_calls: list[Preconditioner | None] = []
    adapter_calls: list[Preconditioner | None] = []
    preconditioner = Preconditioner.init(input_block=jnp.eye(64, dtype=jnp.float32))
    spec = HybridSpec(
        quantization_spec=_PreconditionerRecordingSpec(quantization_calls),
        adapter_spec=_PreconditionerRecordingSpec(adapter_calls),
        incoherence_spec=None,
    )

    spec.compress(_weights(), preconditioner=preconditioner, sharding_config=make_test_sharding_config())

    assert len(quantization_calls) == 1
    assert len(adapter_calls) == 1
    assert quantization_calls[0] is preconditioner
    assert adapter_calls[0] is preconditioner


def test_hybrid_incoherence_adapts_preconditioner_to_adapter_basis() -> None:
    quantization_calls: list[Preconditioner | None] = []
    adapter_calls: list[Preconditioner | None] = []
    input_block = jnp.diag(jnp.linspace(1, 2, 64, dtype=jnp.float32))
    output_block = jnp.diag(jnp.linspace(3, 4, 32, dtype=jnp.float32))
    preconditioner = Preconditioner.init(input_block=input_block, output_block=output_block)
    spec = HybridSpec(
        quantization_spec=_PreconditionerRecordingSpec(quantization_calls),
        adapter_spec=_PreconditionerRecordingSpec(adapter_calls),
        incoherence_spec=HadamardSpec(32),
    )

    matrix = spec.compress(
        _weights(), key=jax.random.key(6), preconditioner=preconditioner, sharding_config=make_test_sharding_config()
    )

    assert isinstance(matrix.incoherence_signs, HadamardProcessor)
    assert len(quantization_calls) == 1
    assert len(adapter_calls) == 1
    quantization_preconditioner = quantization_calls[0]
    adapter_preconditioner = adapter_calls[0]
    assert quantization_preconditioner is not None
    assert adapter_preconditioner is not None
    quantization_input_block = quantization_preconditioner.input_block
    quantization_output_block = quantization_preconditioner.output_block
    adapter_input_block = adapter_preconditioner.input_block
    adapter_output_block = adapter_preconditioner.output_block
    assert quantization_input_block is not None
    assert quantization_output_block is not None
    assert adapter_input_block is not None
    assert adapter_output_block is not None
    input_signs = matrix.incoherence_signs.input_signs
    output_signs = matrix.incoherence_signs.output_signs
    assert input_signs is not None
    assert output_signs is not None
    _assert_close(
        result=quantization_input_block,
        reference=_process_preconditioner_block(input_block, input_signs),
    )
    _assert_close(
        result=quantization_output_block,
        reference=_process_preconditioner_block(output_block, output_signs),
    )
    _assert_close(result=adapter_input_block, reference=input_block)
    _assert_close(
        result=adapter_output_block,
        reference=_process_preconditioner_block(output_block, output_signs),
    )


def test_hybrid_input_incoherence_keeps_output_preconditioner_basis() -> None:
    quantization_calls: list[Preconditioner | None] = []
    input_block = jnp.diag(jnp.linspace(1, 2, 64, dtype=jnp.float32))
    output_block = jnp.diag(jnp.linspace(3, 4, 32, dtype=jnp.float32))
    preconditioner = Preconditioner.init(input_block=input_block, output_block=output_block)
    spec = HybridSpec(
        quantization_spec=_PreconditionerRecordingSpec(quantization_calls),
        adapter_spec=None,
        incoherence_spec=HadamardSpec(32, IncoherenceProcessingMode.INPUT),
    )

    matrix = spec.compress(
        _weights(), key=jax.random.key(7), preconditioner=preconditioner, sharding_config=make_test_sharding_config()
    )

    assert isinstance(matrix.incoherence_signs, HadamardProcessor)
    input_signs = matrix.incoherence_signs.input_signs
    assert input_signs is not None
    assert matrix.incoherence_signs.output_signs is None
    assert len(quantization_calls) == 1
    quantization_preconditioner = quantization_calls[0]
    assert quantization_preconditioner is not None
    quantization_input_block = quantization_preconditioner.input_block
    quantization_output_block = quantization_preconditioner.output_block
    assert quantization_input_block is not None
    assert quantization_output_block is not None
    _assert_close(
        result=quantization_input_block,
        reference=_process_preconditioner_block(input_block, input_signs),
    )
    _assert_close(result=quantization_output_block, reference=output_block)


def test_hybrid_embedding_lookup_rounds_once_like_decompress() -> None:
    config = make_test_sharding_config()
    spec = HybridSpec(
        quantization_spec=MLXSpec(bits=4, group_size=32, layout=Layout.INPUT_OUTPUT),
        adapter_spec=None,
        incoherence_spec=HadamardSpec(32, IncoherenceProcessingMode.OUTPUT),
    )
    matrix = spec.compress(_weights(64, 64).astype(jnp.bfloat16), key=jax.random.key(0), sharding_config=config)
    keychain = Keychain.init(0, sharding_config=config)
    dense = matrix.decompress()

    for index in (0, 5, 63):
        row = matrix.lookup_embedding(jnp.uint32(index), keychain=keychain)
        assert row.dtype == jnp.bfloat16
        assert jnp.array_equal(row, dense[:, index])


@pytest.mark.parametrize(
    "spec",
    [
        QtipGaussianSpec(
            vector_width=4, transition_bits=8, restart_columns=0, codebook=TrellisCodebook(1.0, (0.0, 0.0, 0.0, 0.0))
        ),
        LatticeSpec(Layout.OUTPUT_INPUT),
        HybridSpec(QtipGaussianSpec(4, 8, 0, TrellisCodebook(1.0, (0.0, 0.0, 0.0, 0.0))), None, KroneckerSpec()),
    ],
)
def test_load_only_specs_refuse_to_fit(spec: WeightMatrixSpec) -> None:
    with pytest.raises(NotImplementedError, match="not fitted"):
        spec.compress(_weights(), key=jax.random.key(0), sharding_config=make_test_sharding_config())


def test_hybrid_interleaved_storage_round_trip() -> None:
    config = make_test_sharding_config()
    spec = HybridSpec(
        IntSpec(4, 64, layout=Layout.INPUT_OUTPUT), None, HadamardSpec(32, IncoherenceProcessingMode.OUTPUT)
    )
    split = spec.compress(
        _weights(128, 40).astype(jnp.bfloat16), key=jax.random.key(0), sharding_config=config, is_sharded=False
    )
    packed = replace(split, spec=replace(spec, storage=HybridStorage.INTERLEAVED))
    exported = packed.export()
    assert exported.arrays["quantized.records"].shape == (40, 72)

    restored = replace(packed.load_exported(exported), spec=spec).export()
    reference = split.export()
    assert all(jnp.array_equal(reference.arrays[name], restored.arrays[name]) for name in reference.arrays)
