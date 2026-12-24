from dataclasses import dataclass

import jax
import jax.numpy as jnp
from einops import rearrange
from jaxtyping import Array, Float, Int, UInt32

from lalamo.initializer import Initializer
from lalamo.module import Keychain, LogicalAxis
from lalamo.modules.linear import Linear, LinearConfig
from lalamo.modules.speculator import DraftAdapter, DraftAdapterConfig
from lalamo.modules.utils import call_vmapped_twice
from lalamo.utils.sharding import lookup_sharded_indices

__all__ = [
    "CandidateSelector",
    "CandidateSelectorConfig",
]


@dataclass(frozen=True)
class CandidateSelectorConfig(DraftAdapterConfig):
    model_dim: int
    vocab_size: int
    rank: int
    candidate_pool_size: int
    projection_config: LinearConfig

    def __post_init__(self) -> None:
        if not 0 < self.candidate_pool_size <= self.vocab_size:
            raise ValueError(
                f"candidate_pool_size {self.candidate_pool_size} must be in 1..={self.vocab_size}.",
            )

    def validate_draft(
        self,
        *,
        model_dim: int,
        block_size: int,  # noqa: ARG002
        vocab_size: int,
        num_context_taps: int,  # noqa: ARG002
    ) -> None:
        if (self.model_dim, self.vocab_size) != (model_dim, vocab_size):
            raise ValueError(
                f"CandidateSelector expects model_dim={self.model_dim} and vocab_size={self.vocab_size},"
                f" but the draft has {model_dim} and {vocab_size}.",
            )

    def init(self, initializer: Initializer) -> "CandidateSelector":
        return CandidateSelector(
            config=self,
            sharding_config=initializer.sharding_config,
            hidden_projection=self.projection_config.init(
                initializer,
                self.model_dim,
                (self.rank,),
                has_biases=False,
            ),
            predecessor_codebook=initializer.zeros((self.vocab_size, self.rank)),
            successor_codebook=initializer.zeros((self.vocab_size, self.rank)),
        )


class CandidateSelector(DraftAdapter[CandidateSelectorConfig]):
    hidden_projection: Linear
    predecessor_codebook: Float[Array, "vocab rank"]
    successor_codebook: Float[Array, "vocab rank"]

    def select(
        self,
        proposal_features: Float[Array, "batch depth channels"],
        proposal_logits: Float[Array, "batch depth vocab"],
        last_token_ids: Int[Array, " batch"],
        *,
        keychain: Keychain,
    ) -> UInt32[Array, "batch depth"]:
        (projected,) = call_vmapped_twice(
            self.hidden_projection,
            proposal_features,
            keychain=keychain,
            added_sharding_axes=(self.sharding_config.resolve_axis(LogicalAxis.BATCH), None),
        )
        candidate_logits, candidate_ids = jax.lax.top_k(
            proposal_logits.astype(jnp.float32),
            self.config.candidate_pool_size,
        )
        candidate_ids = candidate_ids.astype(jnp.uint32)
        successors = lookup_sharded_indices(self.successor_codebook, candidate_ids).astype(jnp.float32)

        def step(
            previous_ids: UInt32[Array, " batch"],
            position: tuple[
                Float[Array, "batch rank"],
                Float[Array, "batch candidates"],
                UInt32[Array, "batch candidates"],
                Float[Array, "batch candidates rank"],
            ],
        ) -> tuple[UInt32[Array, " batch"], UInt32[Array, " batch"]]:
            hidden, logits, ids, successor_rows = position
            predecessors = lookup_sharded_indices(self.predecessor_codebook, previous_ids)
            queries = predecessors.astype(jnp.float32) * hidden.astype(jnp.float32)
            scores = logits + jnp.einsum("br,bcr->bc", queries, successor_rows)
            winners = jnp.argmax(scores, axis=-1)
            selected_ids = jnp.take_along_axis(ids, winners[:, None], axis=-1)[:, 0]
            return selected_ids, selected_ids

        _, selected = jax.lax.scan(
            step,
            last_token_ids.astype(jnp.uint32),
            jax.tree.map(
                lambda array: rearrange(array, "batch depth ... -> depth batch ..."),
                (projected, candidate_logits, candidate_ids, successors),
            ),
        )
        return rearrange(selected, "depth batch -> batch depth")
