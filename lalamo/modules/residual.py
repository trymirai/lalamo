from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import einsum, rearrange, repeat
from jaxtyping import Array, Float

from lalamo.initializer import Initializer
from lalamo.module import Keychain, LalamoConfig, LalamoModule, LogicalAxis, field
from lalamo.utils.registry_abc import RegistryABC
from lalamo.weight_matrix import MatmulConfig

from .linear import Linear, LinearConfig
from .normalization import Normalization, NormalizationConfig
from .utils import call_vmapped_twice

__all__ = [
    "AdditiveResidualConfig",
    "AdditiveResidualConnection",
    "AdditiveResidualHead",
    "ConnectionConfig",
    "GatedResidualConfig",
    "GatedResidualConnection",
    "GatedResidualHead",
    "GatedStreamReader",
    "ResidualConfig",
    "ResidualConnectionBase",
    "ResidualHeadBase",
    "WideResidualConfig",
    "WideResidualConnection",
    "WideResidualHead",
    "normalize_streams",
]


def normalize_streams(
    norm: Normalization,
    streams: Float[Array, "batch suffix_tokens streams channels"],
) -> Float[Array, "batch suffix_tokens streams channels"]:
    return eqx.filter_vmap(call_vmapped_twice, in_axes=(0, 2), out_axes=2)(norm, streams)


@dataclass(frozen=True)
class ConnectionConfig(LalamoConfig, RegistryABC):
    pass


@dataclass(frozen=True)
class ResidualConfig(LalamoConfig, RegistryABC):
    @abstractmethod
    def init_connection(
        self,
        initializer: Initializer,
        model_dim: int,
        connection_config: ConnectionConfig | None,
    ) -> "ResidualConnectionBase": ...

    @abstractmethod
    def init_head(self, initializer: Initializer, model_dim: int) -> "ResidualHeadBase": ...


class ResidualConnectionBase[
    ConfigT: ResidualConfig,
    ConnectionConfigT: ConnectionConfig | None,
    StreamT,
    InputT,
](LalamoModule[ConfigT]):
    connection_config: ConnectionConfigT = field(static=True)

    @abstractmethod
    def __call__[AuxT](
        self,
        stream: StreamT,
        sublayer: Callable[[InputT, Keychain], tuple[Float[Array, "batch suffix_tokens channels"], AuxT]],
        matmul_config: MatmulConfig,
        *,
        keychain: Keychain,
    ) -> tuple[StreamT, AuxT]: ...


class ResidualHeadBase[ConfigT: ResidualConfig, StreamT](LalamoModule[ConfigT]):
    @abstractmethod
    def expand(self, embeddings: Float[Array, "batch suffix_tokens channels"]) -> StreamT: ...

    @abstractmethod
    def readout(
        self,
        stream: StreamT,
        matmul_config: MatmulConfig,
        *,
        keychain: Keychain,
    ) -> Float[Array, "batch suffix_tokens channels"]: ...

    def restart(self, stream: StreamT, entry_stream: StreamT) -> StreamT:  # noqa: ARG002
        return stream


@dataclass(frozen=True)
class AdditiveResidualConfig(ResidualConfig):
    def init_connection(
        self,
        initializer: Initializer,
        model_dim: int,  # noqa: ARG002
        connection_config: ConnectionConfig | None,
    ) -> "AdditiveResidualConnection":
        if connection_config is not None:
            raise ValueError(f"Additive residuals take no connection config, got {connection_config}.")
        return AdditiveResidualConnection(
            config=self,
            sharding_config=initializer.sharding_config,
            connection_config=None,
        )

    def init_head(self, initializer: Initializer, model_dim: int) -> "AdditiveResidualHead":  # noqa: ARG002
        return AdditiveResidualHead(config=self, sharding_config=initializer.sharding_config)


class AdditiveResidualConnection(
    ResidualConnectionBase[
        AdditiveResidualConfig,
        None,
        Float[Array, "batch suffix_tokens channels"],
        Float[Array, "batch suffix_tokens channels"],
    ],
):
    def __call__[AuxT](
        self,
        stream: Float[Array, "batch suffix_tokens channels"],
        sublayer: Callable[
            [Float[Array, "batch suffix_tokens channels"], Keychain],
            tuple[Float[Array, "batch suffix_tokens channels"], AuxT],
        ],
        matmul_config: MatmulConfig,  # noqa: ARG002
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, "batch suffix_tokens channels"], AuxT]:
        update, aux = sublayer(stream, keychain)
        updated_stream = stream + update
        assert updated_stream.dtype == stream.dtype
        return updated_stream, aux


class AdditiveResidualHead(ResidualHeadBase[AdditiveResidualConfig, Float[Array, "batch suffix_tokens channels"]]):
    def expand(
        self,
        embeddings: Float[Array, "batch suffix_tokens channels"],
    ) -> Float[Array, "batch suffix_tokens channels"]:
        return embeddings

    def readout(
        self,
        stream: Float[Array, "batch suffix_tokens channels"],
        matmul_config: MatmulConfig,  # noqa: ARG002
        *,
        keychain: Keychain,  # noqa: ARG002
    ) -> Float[Array, "batch suffix_tokens channels"]:
        return stream


@dataclass(frozen=True)
class GatedResidualConfig(ResidualConfig):
    stream_count: int
    low_rank_dim: int
    norm_config: NormalizationConfig
    linear_config: LinearConfig

    def __post_init__(self) -> None:
        if self.stream_count < 1:
            raise ValueError(f"Gated residual requires at least one stream, got {self.stream_count}.")

    def init_reader(self, initializer: Initializer, model_dim: int) -> "GatedStreamReader":
        return GatedStreamReader(
            config=self,
            sharding_config=initializer.sharding_config,
            norm=self.norm_config.init_mixture(initializer, self.stream_count, model_dim),
            down_projection=self.linear_config.init(
                initializer,
                input_dim=self.stream_count * model_dim,
                output_dims=(self.low_rank_dim,),
                has_biases=False,
            ),
            up_projection=self.linear_config.init(
                initializer,
                input_dim=self.low_rank_dim,
                output_dims=(self.stream_count * model_dim,),
                has_biases=False,
            ),
        )

    def init_connection(
        self,
        initializer: Initializer,
        model_dim: int,
        connection_config: ConnectionConfig | None,
    ) -> "GatedResidualConnection":
        if connection_config is not None:
            raise ValueError(f"Gated residuals take no connection config, got {connection_config}.")
        return GatedResidualConnection(
            config=self,
            sharding_config=initializer.sharding_config,
            connection_config=None,
            reader=self.init_reader(initializer, model_dim),
            injection=self.linear_config.init(
                initializer,
                input_dim=self.stream_count * model_dim,
                output_dims=(self.stream_count,),
                has_biases=False,
            ),
        )

    def init_head(self, initializer: Initializer, model_dim: int) -> "GatedResidualHead":
        return GatedResidualHead(
            config=self,
            sharding_config=initializer.sharding_config,
            reader=self.init_reader(initializer, model_dim),
        )


class GatedStreamReader(LalamoModule[GatedResidualConfig]):
    norm: Normalization
    down_projection: Linear
    up_projection: Linear

    def __call__(
        self,
        stream: Float[Array, "batch suffix_tokens streams channels"],
        matmul_config: MatmulConfig,
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, "batch suffix_tokens streams channels"], Float[Array, "batch suffix_tokens channels"]]:
        down_keychain, up_keychain = keychain.split()
        added_sharding_axes = (self.sharding_config.resolve_axis(LogicalAxis.BATCH), None)
        normalized_streams = normalize_streams(self.norm, stream)
        flat_normalized_streams = rearrange(
            normalized_streams, "batch tokens streams channels -> batch tokens (streams channels)"
        )
        (low_rank_mix,) = call_vmapped_twice(
            self.down_projection,
            flat_normalized_streams,
            forward_pass_config=matmul_config,
            keychain=down_keychain,
            added_sharding_axes=added_sharding_axes,
        )
        (flat_mix_logits,) = call_vmapped_twice(
            self.up_projection,
            jax.nn.silu(low_rank_mix / self.config.stream_count),
            forward_pass_config=matmul_config,
            keychain=up_keychain,
            added_sharding_axes=added_sharding_axes,
        )
        mix_weights = rearrange(
            jax.nn.sigmoid(flat_mix_logits),
            "batch tokens (streams channels) -> batch tokens streams channels",
            streams=self.config.stream_count,
        )
        mixed_stream = jnp.mean(mix_weights * normalized_streams, axis=2)
        return normalized_streams, mixed_stream


class GatedResidualConnection(
    ResidualConnectionBase[
        GatedResidualConfig,
        None,
        Float[Array, "batch suffix_tokens streams channels"],
        Float[Array, "batch suffix_tokens channels"],
    ],
):
    reader: GatedStreamReader
    injection: Linear

    def __call__[AuxT](
        self,
        stream: Float[Array, "batch suffix_tokens streams channels"],
        sublayer: Callable[
            [Float[Array, "batch suffix_tokens channels"], Keychain],
            tuple[Float[Array, "batch suffix_tokens channels"], AuxT],
        ],
        matmul_config: MatmulConfig,
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, "batch suffix_tokens streams channels"], AuxT]:
        reader_keychain, injection_keychain, sublayer_keychain = keychain.split(3)
        normalized_streams, mixed_stream = self.reader(stream, matmul_config, keychain=reader_keychain)
        (injection_logits,) = call_vmapped_twice(
            self.injection,
            rearrange(normalized_streams, "batch tokens streams channels -> batch tokens (streams channels)"),
            forward_pass_config=matmul_config,
            keychain=injection_keychain,
            added_sharding_axes=(self.sharding_config.resolve_axis(LogicalAxis.BATCH), None),
        )
        injection_weights = 2 * jax.nn.sigmoid(injection_logits / self.config.stream_count)
        update, aux = sublayer(mixed_stream, sublayer_keychain)
        updated_stream = stream + rearrange(
            injection_weights,
            "batch tokens streams -> batch tokens streams 1",
        ) * rearrange(update, "batch tokens channels -> batch tokens 1 channels")
        assert updated_stream.dtype == stream.dtype
        return updated_stream, aux


class GatedResidualHead(ResidualHeadBase[GatedResidualConfig, Float[Array, "batch suffix_tokens streams channels"]]):
    reader: GatedStreamReader

    def expand(
        self,
        embeddings: Float[Array, "batch suffix_tokens channels"],
    ) -> Float[Array, "batch suffix_tokens streams channels"]:
        return repeat(
            embeddings,
            "batch tokens channels -> batch tokens streams channels",
            streams=self.config.stream_count,
        )

    def readout(
        self,
        stream: Float[Array, "batch suffix_tokens streams channels"],
        matmul_config: MatmulConfig,
        *,
        keychain: Keychain,
    ) -> Float[Array, "batch suffix_tokens channels"]:
        _, mixed_stream = self.reader(stream, matmul_config, keychain=keychain)
        return mixed_stream


@dataclass(frozen=True)
class WideResidualConfig(ResidualConfig):
    stream_count: int
    max_forget: float

    def __post_init__(self) -> None:
        if self.stream_count < 1:
            raise ValueError(f"Wide residuals require at least one stream, got {self.stream_count}.")
        if not 0 <= self.max_forget <= 1:
            raise ValueError(f"max_forget must be between 0 and 1, got {self.max_forget}.")

    def init_head(self, initializer: Initializer, model_dim: int) -> "WideResidualHead":  # noqa: ARG002
        return WideResidualHead(
            config=self,
            sharding_config=initializer.sharding_config,
            read_logits=initializer.zeros((self.stream_count,), dtype=jnp.float32),
        )

    def init_connection(
        self,
        initializer: Initializer,
        model_dim: int,
        connection_config: ConnectionConfig | None,
    ) -> "WideResidualConnection":
        if connection_config is not None:
            raise ValueError(f"Wide residuals take no connection config, got {connection_config}.")
        return WideResidualConnection(
            config=self,
            sharding_config=initializer.sharding_config,
            connection_config=connection_config,
            reader=self.init_head(initializer, model_dim),
            write_logits=initializer.zeros((self.stream_count,), dtype=jnp.float32),
            retention_logits=initializer.zeros((self.stream_count,), dtype=jnp.float32),
        )


class WideResidualHead(ResidualHeadBase[WideResidualConfig, Float[Array, "batch suffix_tokens streams channels"]]):
    read_logits: Float[Array, " streams"]

    def expand(
        self,
        embeddings: Float[Array, "batch suffix_tokens channels"],
    ) -> Float[Array, "batch suffix_tokens streams channels"]:
        return repeat(
            embeddings,
            "batch tokens channels -> batch tokens streams channels",
            streams=self.config.stream_count,
        )

    def readout(
        self,
        stream: Float[Array, "batch suffix_tokens streams channels"],
        matmul_config: MatmulConfig,  # noqa: ARG002
        *,
        keychain: Keychain,  # noqa: ARG002
    ) -> Float[Array, "batch suffix_tokens channels"]:
        weights = jax.nn.sigmoid(self.read_logits)
        mixed = einsum(
            weights, stream.astype(jnp.float32), "streams, batch tokens streams channels -> batch tokens channels"
        )
        return mixed.astype(stream.dtype)


class WideResidualConnection(
    ResidualConnectionBase[
        WideResidualConfig,
        None,
        Float[Array, "batch suffix_tokens streams channels"],
        Float[Array, "batch suffix_tokens channels"],
    ],
):
    reader: WideResidualHead
    write_logits: Float[Array, " streams"]
    retention_logits: Float[Array, " streams"]

    def __call__[AuxT](
        self,
        stream: Float[Array, "batch suffix_tokens streams channels"],
        sublayer: Callable[
            [Float[Array, "batch suffix_tokens channels"], Keychain],
            tuple[Float[Array, "batch suffix_tokens channels"], AuxT],
        ],
        matmul_config: MatmulConfig,
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, "batch suffix_tokens streams channels"], AuxT]:
        inputs = self.reader.readout(stream, matmul_config, keychain=keychain)
        update, aux = sublayer(inputs, keychain)
        keep = 1 - self.config.max_forget * jax.nn.sigmoid(-self.retention_logits)
        gain = 2 * jax.nn.sigmoid(self.write_logits)
        expanded = rearrange(update, "batch tokens channels -> batch tokens 1 channels")
        kept = stream.astype(jnp.float32) * keep[:, None]
        written = expanded.astype(jnp.float32) * gain[:, None]
        return (kept + written).astype(stream.dtype), aux
