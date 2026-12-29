from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from einops import einsum, rearrange, repeat
from jaxtyping import Array, Float

from lalamo.initializer import Initializer
from lalamo.module import Keychain, LalamoModule
from lalamo.weight_matrix import MatmulConfig

from .residual import ConnectionConfig, ResidualConfig, ResidualConnectionBase, ResidualHeadBase

__all__ = ["HyperConnection", "HyperConnectionConfig", "HyperHead"]


@dataclass(frozen=True)
class HyperConnectionConfig(ResidualConfig):
    stream_count: int
    norm_epsilon: float
    gate_epsilon: float
    write_scale: float

    def __post_init__(self) -> None:
        if self.stream_count < 1:
            raise ValueError(f"Hyper-connections require at least one stream, got {self.stream_count}.")

    def init_gates(self, initializer: Initializer, model_dim: int, num_gates: int) -> "StreamGates":
        return StreamGates(
            config=self,
            sharding_config=initializer.sharding_config,
            weights=initializer.zeros(
                (num_gates * self.stream_count, self.stream_count * model_dim), dtype=jnp.float32
            ),
            scales=initializer.zeros((num_gates,), dtype=jnp.float32),
            biases=initializer.zeros((num_gates * self.stream_count,), dtype=jnp.float32),
        )

    def init_connection(
        self, initializer: Initializer, model_dim: int, connection_config: ConnectionConfig | None
    ) -> "HyperConnection":
        if connection_config is not None:
            raise ValueError(f"Hyper-connections take no connection config, got {connection_config}.")
        return HyperConnection(
            config=self,
            sharding_config=initializer.sharding_config,
            connection_config=None,
            gates=self.init_gates(initializer, model_dim, 2),
        )

    def init_head(self, initializer: Initializer, model_dim: int) -> "HyperHead":
        return HyperHead(
            config=self,
            sharding_config=initializer.sharding_config,
            gates=self.init_gates(initializer, model_dim, 1),
        )


class StreamGates(LalamoModule[HyperConnectionConfig]):
    weights: Float[Array, "outputs inputs"]
    scales: Float[Array, " gates"]
    biases: Float[Array, " outputs"]

    def __call__(
        self, stream: Float[Array, "batch tokens streams channels"]
    ) -> tuple[Float[Array, "batch tokens channels"], Float[Array, "writes batch tokens streams"]]:
        streams = stream.astype(jnp.float32)
        flat = rearrange(streams, "batch tokens streams channels -> batch tokens (streams channels)")
        inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(flat), axis=-1, keepdims=True) + self.config.norm_epsilon)
        logits = einsum(flat, self.weights, "batch tokens inputs, outputs inputs -> batch tokens outputs") * inv_rms
        scales = repeat(self.scales, "gates -> (gates streams)", streams=self.config.stream_count)
        logits = logits * scales + self.biases
        gates = rearrange(
            jax.nn.sigmoid(logits),
            "batch tokens (gates streams) -> gates batch tokens streams",
            streams=self.config.stream_count,
        )
        read = gates[0] + self.config.gate_epsilon
        inputs = einsum(read, streams, "batch tokens streams, batch tokens streams channels -> batch tokens channels")
        return inputs.astype(stream.dtype), gates[1:]


class HyperConnection(
    ResidualConnectionBase[
        HyperConnectionConfig,
        None,
        Float[Array, "batch tokens streams channels"],
        Float[Array, "batch tokens channels"],
    ],
):
    gates: StreamGates

    def __call__[AuxT](
        self,
        stream: Float[Array, "batch tokens streams channels"],
        sublayer: Callable[
            [Float[Array, "batch tokens channels"], Keychain], tuple[Float[Array, "batch tokens channels"], AuxT]
        ],
        matmul_config: MatmulConfig,  # noqa: ARG002
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, "batch tokens streams channels"], AuxT]:
        inputs, (write,) = self.gates(stream)
        update, aux = sublayer(inputs, keychain)
        weights = self.config.write_scale * write + self.config.gate_epsilon
        result = stream.astype(jnp.float32) + einsum(
            weights,
            update.astype(jnp.float32),
            "batch tokens streams, batch tokens channels -> batch tokens streams channels",
        )
        return result.astype(stream.dtype), aux


class HyperHead(ResidualHeadBase[HyperConnectionConfig, Float[Array, "batch tokens streams channels"]]):
    gates: StreamGates

    def expand(
        self, embeddings: Float[Array, "batch tokens channels"]
    ) -> Float[Array, "batch tokens streams channels"]:
        return repeat(
            embeddings, "batch tokens channels -> batch tokens streams channels", streams=self.config.stream_count
        )

    def readout(
        self,
        stream: Float[Array, "batch tokens streams channels"],
        matmul_config: MatmulConfig,  # noqa: ARG002
        *,
        keychain: Keychain,  # noqa: ARG002
    ) -> Float[Array, "batch tokens channels"]:
        inputs, _ = self.gates(stream)
        return inputs
