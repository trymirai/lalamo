from frozendict import frozendict

from lalamo.model_import.model_configs import HFMistralConfig, NemoChonkConfig
from lalamo.model_import.model_spec import ConfigMap, FileSpec, JSONFieldSpec, LanguageModelSpec
from lalamo.model_import.origins import HuggingFaceOrigin
from lalamo.models.chat_codec import ReasoningConfig, ReasoningEffort, ResponseFormat
from lalamo.models.language_model import GenerationConfig

__all__ = ["MISTRAL_MODELS"]

CODESTRAL_TOKENIZER_REPO = "mistralai/Codestral-22B-v0.1"

CODESTRAL = [
    LanguageModelSpec(
        vendor="Mistral",
        family="Codestral",
        name="Codestral-22B-v0.1",
        size="22B",
        origin=HuggingFaceOrigin(repo="mistralai/Codestral-22B-v0.1"),
        config_type=HFMistralConfig,
        configs=ConfigMap(
            tokenizer_config=FileSpec(repo=CODESTRAL_TOKENIZER_REPO, filename="tokenizer_config.json"),
        ),
    ),
]


DEVSTRAL_TOKENIZER_REPO = "mistralai/Mistral-Small-3.1-24B-Base-2503"
DEVSTRAL_CHAT_REPO = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"

DEVSTRAL = [
    LanguageModelSpec(
        vendor="Mistral",
        family="Devstral",
        name="Devstral-Small-2505",
        size="24B",
        origin=HuggingFaceOrigin(repo="mistralai/Devstral-Small-2505"),
        config_type=HFMistralConfig,
        configs=ConfigMap(
            tokenizer=FileSpec(repo=DEVSTRAL_TOKENIZER_REPO, filename="tokenizer.json"),
            tokenizer_config=FileSpec(repo=DEVSTRAL_TOKENIZER_REPO, filename="tokenizer_config.json"),
            generation_config=FileSpec(repo=DEVSTRAL_TOKENIZER_REPO, filename="generation_config.json"),
            chat_template=JSONFieldSpec(
                FileSpec(repo=DEVSTRAL_CHAT_REPO, filename="chat_template.json"),
                "chat_template",
            ),
            system_prompt=FileSpec("SYSTEM_PROMPT.txt"),
        ),
    ),
]


NEMO_CHONK_TOKENIZER_REPO = "trymirai/NemoChonk-Nano-95B-A7B-Preview-S"

NEMO_CHONK = [
    LanguageModelSpec(
        vendor="Mistral",
        family="NemoChonk",
        name="NemoChonk-Nano-95B-A7B-Preview",
        size="95B",
        origin=HuggingFaceOrigin(repo="mistralai/NemoChonk-Nano-95B-A7B-Preview"),
        config_type=NemoChonkConfig,
        configs=ConfigMap(
            model_config=FileSpec("params.json"),
            tokenizer=FileSpec(repo=NEMO_CHONK_TOKENIZER_REPO, filename="tokenizer.json"),
            tokenizer_config=FileSpec(repo=NEMO_CHONK_TOKENIZER_REPO, filename="tokenizer_config.json"),
            generation_config=GenerationConfig(temperature=1.0, min_p=0.005),
        ),
        response_format=ResponseFormat(
            reasoning_pattern=r"\[THINK\](?P<chain_of_thought>.*?)(?:\[/THINK\]\s*(?P<response>.*))?\Z",
            prefixes=("[THINK]",),
        ),
        reasoning_config=ReasoningConfig(
            default_reasoning_effort=ReasoningEffort.HIGH,
            field_name="reasoning_effort",
            reasoning_effort_to_field_value=frozendict(
                {ReasoningEffort.LOW: "low", ReasoningEffort.HIGH: "high", ReasoningEffort.XHIGH: "max"}
            ),
        ),
    ),
]


MISTRAL_MODELS = CODESTRAL + DEVSTRAL + NEMO_CHONK
