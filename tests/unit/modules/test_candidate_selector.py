import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.initializer import RandomInitializer
from lalamo.module import Keychain, LogicalAxis
from lalamo.modules.linear import LinearConfig
from lalamo.modules.speculators.candidate_selector import CandidateSelectorConfig
from lalamo.utils.surgery import load_as_at
from tests.helpers import make_test_sharding_config


@pytest.mark.usefixtures("fake_mesh")
def test_select_matches_explicit_reference() -> None:
    batch, depth, model_dim, vocab_size, rank, pool = 2, 5, 8, 32, 4, 6
    sharding_config = make_test_sharding_config()
    config = CandidateSelectorConfig(
        model_dim=model_dim,
        vocab_size=vocab_size,
        rank=rank,
        candidate_pool_size=pool,
        projection_config=LinearConfig(),
    )
    keys = jax.random.split(jax.random.key(1), 4)
    selector = config.init(RandomInitializer(jnp.float32, sharding_config, key=jax.random.key(0)))
    selector = load_as_at(
        lambda module: (module.predecessor_codebook, module.successor_codebook),
        selector,
        tuple(jax.random.normal(key, (vocab_size, rank)) for key in keys[:2]),
    )
    batch_sharding = sharding_config.resolve_sharding((LogicalAxis.BATCH, None, None))
    features = jax.device_put(jax.random.normal(keys[2], (batch, depth, model_dim)), batch_sharding)
    logits = jax.device_put(jax.random.normal(keys[3], (batch, depth, vocab_size)), batch_sharding)
    last_tokens = jax.device_put(jnp.asarray([3, 17]), sharding_config.resolve_sharding((LogicalAxis.BATCH,)))

    selected = selector.select(
        features, logits, last_tokens, keychain=Keychain.init(0, sharding_config=sharding_config)
    )

    features, logits, last_tokens, selected = (np.asarray(a) for a in (features, logits, last_tokens, selected))
    projection = np.asarray(selector.hidden_projection.weights.decompress())
    predecessors, successors = np.asarray(selector.predecessor_codebook), np.asarray(selector.successor_codebook)
    for row in range(batch):
        previous = int(last_tokens[row])
        for position in range(depth):
            hidden = projection @ features[row, position]
            unary = logits[row, position]
            candidates = np.argsort(-unary)[:pool]
            scores = {}
            for candidate in candidates:
                correction = np.sum(predecessors[previous] * hidden * successors[candidate])
                scores[int(candidate)] = unary[candidate] + correction
            previous = max(scores, key=lambda token: scores[token])
            assert int(selected[row, position]) == previous
