from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import SADecodingConfig


def suggest_spec_config(max_batch_size: int,
                        cap_concurrency: bool = True) -> "SADecodingConfig":
    """
    Suggests a reasonable draft model free speculation scheme.
    Used when the user specifies spec_mode == AUTO.

    For now, we always use an ngram scheme that gets disabled at
    BS>=32, unless ``cap_concurrency`` is False.
    """
    from tensorrt_llm.llmapi.llm_args import SADecodingConfig
    return SADecodingConfig(
        max_draft_len=5 if max_batch_size <= 4 else 3,
        max_matching_ngram_size=3 if max_batch_size <= 4 else 5,
        max_concurrency=32 if cap_concurrency else None,
        enable_global_pool=True,
    )
