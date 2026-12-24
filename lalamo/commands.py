import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import requests
import thefuzz.fuzz
import thefuzz.process
from huggingface_hub import snapshot_download

from lalamo.compressed import HybridSpec, IntSpec
from lalamo.model_import import ModelSpec
from lalamo.model_import.common import (
    DownloadingFileEvent,
    FileSpec,
    FinishedDownloadingFileEvent,
    FinishedInitializingModelEvent,
    InitializingModelEvent,
    StatusEvent,
    import_model,
)
from lalamo.model_import.loaders.confidence_head_loader import load_confidence_head
from lalamo.model_import.loaders.dflash_loader import load_hf_dflash_draft_and_selector
from lalamo.model_import.loaders.weaver_loader import load_weaver
from lalamo.model_import.remote_registry import RegistryModel, RegistryModelFile
from lalamo.modules import DFlashSpeculator, DFlashSpeculatorConfig
from lalamo.utils.dtype import DType
from lalamo.utils.sharding import ShardingConfig
from lalamo.utils.surgery import map_nodes_of_type
from lalamo.weight_matrix import FullPrecisionMatrix, WeightMatrix, WeightMatrixSpec


@dataclass
class PullCallbacks:
    model_spec: RegistryModel
    output_dir: Path
    overwrite: bool

    def started(self) -> None:
        pass

    def output_dir_exists(self) -> None:
        raise RuntimeError(f"{self.output_dir=} already exists, refusing to overwrite!")

    def downloading(self, file_spec: RegistryModelFile) -> None:
        pass

    def finished_downloading(self, file_spec: RegistryModelFile) -> None:
        pass

    def finished(self) -> None:
        pass


def _download_file(url: str, dest_path: Path) -> None:
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)


def _suggest_similar_models(query: str, repo_ids: list[str], limit: int = 3, min_score: int = 70) -> str:
    ranked_matches = thefuzz.process.extract(query, repo_ids, limit=limit, scorer=thefuzz.fuzz.ratio)
    similar_repos = [repo for repo, score in ranked_matches if score >= min_score]
    if not similar_repos:
        return ""
    return "\n\nDid you mean one of these?\n" + "\n".join(f"  - {repo}" for repo in similar_repos)


def pull(
    model_spec: RegistryModel,
    output_dir: Path,
    callbacks_type: Callable[
        [
            RegistryModel,
            Path,
            bool,
        ],
        PullCallbacks,
    ] = PullCallbacks,
    overwrite: bool = False,
) -> None:
    callbacks = callbacks_type(model_spec, output_dir, overwrite)

    if output_dir.exists():
        callbacks.output_dir_exists()

    callbacks.started()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir).resolve()

        for file_spec in model_spec.files:
            callbacks.downloading(file_spec)

            file_path = (temp_path / file_spec.name).resolve()
            if not file_path.is_relative_to(temp_path):
                raise RuntimeError(f"Invalid filename from registry: {file_spec.name!r}.")
            file_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                _download_file(file_spec.url, file_path)
            except requests.RequestException as e:
                raise RuntimeError(f"Failed to download {file_spec.name}: {e}") from e

            callbacks.finished_downloading(file_spec)

        output_dir.mkdir(parents=True, exist_ok=True)
        for file_spec in model_spec.files:
            src = (temp_path / file_spec.name).resolve()
            dst = output_dir / src.relative_to(temp_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))

    callbacks.finished()


@dataclass
class ConversionCallbacks:
    model_spec: ModelSpec
    output_dir: Path
    dtype: DType | None

    def started(self) -> None:
        pass

    def output_dir_exists(self) -> None:
        raise RuntimeError(f"{self.output_dir=} already exists, refusing to overwrite!")

    def downloading(self, file_spec: FileSpec) -> None:
        pass

    def finished_downloading(self, file_spec: FileSpec) -> None:
        pass

    def initializing_model(self) -> None:
        pass

    def finished_initializing_model(self) -> None:
        pass

    def saving_model(self) -> None:
        pass

    def finished_saving_model(self) -> None:
        pass


def convert(
    model_spec: ModelSpec,
    output_dir: Path,
    dtype: DType | None = None,
    callbacks_type: Callable[
        [
            ModelSpec,
            Path,
            DType | None,
        ],
        ConversionCallbacks,
    ] = ConversionCallbacks,
) -> None:
    effective_dtype = dtype or DType.BFLOAT16
    callbacks = callbacks_type(
        model_spec,
        output_dir,
        effective_dtype,
    )

    if output_dir.exists():
        callbacks.output_dir_exists()

    callbacks.started()

    def progress_callback(event: StatusEvent) -> None:
        match event:
            case DownloadingFileEvent(file_spec):
                callbacks.downloading(file_spec)
            case FinishedDownloadingFileEvent(file_spec):
                callbacks.finished_downloading(file_spec)
            case InitializingModelEvent():
                callbacks.initializing_model()
            case FinishedInitializingModelEvent():
                callbacks.finished_initializing_model()

    imported_model = import_model(
        model_spec,
        sharding_config=ShardingConfig.replicated(),
        dtype=effective_dtype.jax_dtype,
        progress_callback=progress_callback,
    )
    callbacks.saving_model()
    imported_model.model.save(output_dir)

    callbacks.finished_saving_model()


def convert_speculator(
    dflash_repo_id: str,
    output_dir: Path,
    weaver_repo_id: str | None = None,
    dtype: DType | None = None,
    *,
    confidence_head_repo_id: str | None = None,
) -> None:
    sharding_config = ShardingConfig.replicated()
    effective_dtype = (dtype or DType.BFLOAT16).jax_dtype

    dflash_path = Path(snapshot_download(dflash_repo_id, allow_patterns=["config.json", "*.safetensors"]))
    draft_model, adapter = load_hf_dflash_draft_and_selector(
        dflash_path,
        sharding_config=sharding_config,
        dtype=effective_dtype,
    )

    if weaver_repo_id is not None:
        weaver_dir = Path(snapshot_download(weaver_repo_id, allow_patterns=["*.pth"]))
        checkpoints = sorted(weaver_dir.rglob("*.pth"))
        if len(checkpoints) != 1:
            found = ", ".join(str(checkpoint.relative_to(weaver_dir)) for checkpoint in checkpoints) or "none"
            raise ValueError(f"Expected exactly one .pth checkpoint in '{weaver_repo_id}', found: {found}.")
        adapter = load_weaver(checkpoints[0], sharding_config, dtype=effective_dtype)

    confidence_head = None
    confidence_head_config = None
    if confidence_head_repo_id is not None:
        confidence_head = load_confidence_head(
            snapshot_download(confidence_head_repo_id, allow_patterns=["config.json", "model.safetensors"]),
            target_model_dim=draft_model.config.model_dim,
            sharding_config=sharding_config,
            dtype=effective_dtype,
        )
        confidence_head_config = confidence_head.config

    speculator = DFlashSpeculator(
        config=DFlashSpeculatorConfig(
            draft_config=draft_model.config,
            adapter_config=adapter.config if adapter is not None else None,
            confidence_head_config=confidence_head_config,
        ),
        sharding_config=sharding_config,
        draft_model=draft_model,
        adapter=adapter,
        confidence_head=confidence_head,
    )
    speculator.save(output_dir)


def quantize_speculator(speculator_dir: Path, output_dir: Path, *, bits: Literal[4, 8], group_size: int) -> None:
    sharding_config = ShardingConfig.replicated()
    spec = HybridSpec(quantization_spec=IntSpec(bits=bits, group_size=group_size), adapter_spec=None)

    def quantize(matrix: WeightMatrix[WeightMatrixSpec]) -> WeightMatrix[WeightMatrixSpec]:
        if not isinstance(matrix, FullPrecisionMatrix):
            raise TypeError(f"Expected a full-precision speculator, found {type(matrix).__name__}.")
        weights = matrix.decompress().astype(jnp.float32)
        return spec.compress(weights, key=jax.random.key(0), sharding_config=sharding_config).astype(matrix.dtype)

    with jax.set_mesh(sharding_config.mesh):
        speculator = DFlashSpeculator.load(speculator_dir, sharding_config)
        replace(
            speculator,
            draft_model=map_nodes_of_type(WeightMatrix, quantize, speculator.draft_model),
            adapter=map_nodes_of_type(WeightMatrix, quantize, speculator.adapter),
        ).save(output_dir)
