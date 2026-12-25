from dataclasses import dataclass

from jaxtyping import Array, Float

from lalamo.initializer import Initializer
from lalamo.modules.linear import Linear, LinearConfig
from lalamo.modules.speculator import DraftAdapter, DraftAdapterConfig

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
