from frozendict import frozendict

from lalamo.model_import.model_configs import HFHyV4FlashConfig
from lalamo.model_import.model_spec import ConfigMap, FileSpec, LanguageModelSpec
from lalamo.model_import.origins import HuggingFaceOrigin
from lalamo.models.chat_codec import ReasoningConfig, ReasoningEffort, ResponseFormat, TaggedToolCalls

__all__ = ["TENCENT_MODELS"]


TENCENT_MODELS = [
    LanguageModelSpec(
        vendor="Tencent",
        family="Hy4.1",
        name="Hy4.1-flash",
        size="220B",
        origin=HuggingFaceOrigin(repo="tencent/Hy4.1-flash"),
        config_type=HFHyV4FlashConfig,
        configs=ConfigMap(chat_template=FileSpec("chat_template.jinja")),
        response_format=ResponseFormat(
            reasoning_pattern=(
                r"<think:opensource>(?P<chain_of_thought>.*?)(?:</think:opensource>\s*(?P<response>.*))?\Z"
            ),
            prefixes=("<think:opensource>", "<think:opensource></think:opensource>"),
            tool_calls=TaggedToolCalls(
                tags=("<tool_calls:opensource>", "</tool_calls:opensource>"),
                function_pattern=r"<tool_call:opensource>\s*([^<\s]+)(.*?)</tool_call:opensource>",
                parameter_pattern=(
                    r"<arg_key:opensource>(.*?)</arg_key:opensource>\s*"
                    r"<arg_value:opensource>(.*?)</arg_value:opensource>"
                ),
            ),
        ),
        reasoning_config=ReasoningConfig(
            default_reasoning_effort=ReasoningEffort.HIGH,
            field_name="reasoning_effort",
            reasoning_effort_to_field_value=frozendict(
                {ReasoningEffort.HIGH: "high", ReasoningEffort.NO_REASONING: "no_think"}
            ),
        ),
    ),
]
