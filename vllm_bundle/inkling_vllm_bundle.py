# SPDX-License-Identifier: MIT
"""vLLM bundle entry for Inkling-2-Mini (EXTRA_MODELS_DIR).
Imported by the plugin when it registers the architecture, i.e. BEFORE vLLM builds the ModelConfig, so this is
also where the HF config class for `model_type = inkling2_loop` is registered (the plugin's transformers has no
inkling2_loop). Re-exports the adapter living in tt-metal at models/demos/inkling/tt/generator_vllm.py."""
from transformers import AutoConfig, PretrainedConfig


class Inkling2LoopTextConfig(PretrainedConfig):
    """Flat text-only view of the Inkling-2-Mini config; every field is kept as an attribute."""
    model_type = "inkling2_loop"

    def __init__(self, **kwargs):
        # vLLM reads these for KV sizing / batches
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)


AutoConfig.register("inkling2_loop", Inkling2LoopTextConfig)
Inkling2LoopTextConfig.register_for_auto_class()

from models.demos.inkling.tt.generator_vllm import InklingForCausalLM  # noqa: E402,F401
