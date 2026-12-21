# SPDX-License-Identifier: Apache-2.0
"""Text-only config class for Inkling-2-Mini (model_type `inkling2_loop`); every field is kept as an attribute.
Loaded via `auto_map` (trust_remote_code) so transformers/vLLM versions without inkling2_loop can read the checkpoint."""
from transformers import PretrainedConfig


class Inkling2LoopTextConfig(PretrainedConfig):
    model_type = "inkling2_loop"

    def __init__(self, **kwargs):
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)
