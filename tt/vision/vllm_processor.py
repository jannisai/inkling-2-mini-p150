# SPDX-License-Identifier: MIT
"""vLLM's side of image input (vLLM 0.26): what turns a request's images into the fields the TT runner hands to
`prefill_forward`, and the prompt's one placeholder per image into one per image token.

The local HTTP suite exercises this processor. Host tests cover patch order and pixel values.

    request                  {"type": "image_url", ...} parts in a user or tool message
    chat template            writes  <|content_image|><|unused_200054|><|end_message|>  per image
                             (vLLM must render content parts through the template: --chat-template-content-format
                             openai, which is also what vLLM detects for this template)
    _call_hf_processor       tokenizes that text (the placeholder is one token, 200054) and cuts each image into
                             40x40 patches: pixel_values [sum rows*cols, 40, 40, 3], image_grid_thw [images, 3]
    _get_prompt_updates      each placeholder token -> rows * cols placeholder tokens
    the runner               prefill_forward(..., pixel_values, image_grid_thw, mm_placeholder_offsets,
                             mm_placeholder_lengths, mm_identifiers)

The container's transformers has no Inkling 2 classes, so there is no HF processor behind this one.
"""
import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from transformers.feature_extraction_utils import BatchFeature
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import (BaseDummyInputsBuilder, BaseMultiModalProcessor, BaseProcessingInfo,
                                        PromptReplacement, PromptUpdate)

from . import image as _image

IMAGE_TOKEN = "<|unused_200054|>"
PROMPT_RESERVE = 32                     # tokens left for the rest of the prompt when sizing the stand-in images


class InklingProcessingInfo(BaseProcessingInfo):
    def get_hf_processor(self, **kwargs: object):
        raise NotImplementedError("Inkling 2 images are cut in tt/vision/image.py; there is no HF processor")

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int]:
        # An upper bound for an image of any shape (a 1760 x 1800 image is 44 x 45 = 1,980 tokens; a bound taken
        # from the largest square would be 1,936). The stand-in images below are smaller than this on purpose:
        # they have to leave room for the rest of a prompt.
        return {"image": _image.max_image_tokens(seq_len)}


class InklingDummyInputsBuilder(BaseDummyInputsBuilder[InklingProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return IMAGE_TOKEN * mm_counts.get("image", 0)

    def get_dummy_mm_data(self, seq_len: int, mm_counts: Mapping[str, int], mm_options: Mapping[str, Any]):
        count = mm_counts.get("image", 0)
        rows, cols = _image.largest_grid((int(seq_len) - PROMPT_RESERVE) // max(1, count))
        return {"image": self._get_dummy_images(width=cols * _image.PATCH, height=rows * _image.PATCH,
                                                num_images=count, overrides=mm_options.get("image"))}


class InklingMultiModalProcessor(BaseMultiModalProcessor[InklingProcessingInfo]):
    def _hf_processor_applies_updates(self, prompt_text, mm_items, hf_processor_mm_kwargs, tokenization_kwargs) -> bool:
        return False                                              # the placeholders are expanded by _get_prompt_updates

    def _call_hf_processor(self, prompt: str, mm_data: Mapping[str, object], mm_kwargs: Mapping[str, object],
                           tok_kwargs: Mapping[str, object]) -> BatchFeature:
        tokenizer = self.info.get_tokenizer()
        ids: list[int] = []
        for i, text in enumerate(prompt.split(IMAGE_TOKEN)):      # the placeholder by its id, whatever the tokenizer
            if i:                                                 # makes of its spelling; it stands between the special
                ids.append(_image.IMAGE_TOKEN_ID)                 # tokens <|content_image|> and <|end_message|>
            if text:
                ids.extend(tokenizer.encode(text, add_special_tokens=False))
        data: dict[str, Any] = {"input_ids": [ids]}
        images = mm_data.get("images") or []
        images = list(images) if not isinstance(images, list) else images
        if images:
            # Both the vision encoder and the placeholder spans use the final grid.
            resize = os.getenv("INKLING_RESIZE_LARGE_IMAGES") == "1"
            values, grids = _image.preprocess(_image.prepare_upload(im, resize=resize) for im in images)
            data["pixel_values"] = torch.from_numpy(values)
            data["image_grid_thw"] = torch.tensor([[1, rows, cols] for rows, cols in grids], dtype=torch.int64)
        return BatchFeature(data=data, tensor_type=None)

    def _get_mm_fields_config(self, hf_inputs: BatchFeature,
                              hf_processor_mm_kwargs: Mapping[str, object]) -> Mapping[str, MultiModalFieldConfig]:
        grids = hf_inputs.get("image_grid_thw", torch.empty((0, 3), dtype=torch.int64))
        return dict(pixel_values=MultiModalFieldConfig.flat_from_sizes("image", grids.prod(-1)),
                    image_grid_thw=MultiModalFieldConfig.batched("image"))

    def _get_prompt_updates(self, mm_items: MultiModalDataItems, hf_processor_mm_kwargs: Mapping[str, Any],
                            out_mm_kwargs: MultiModalKwargsItems) -> Sequence[PromptUpdate]:
        token_id = _image.IMAGE_TOKEN_ID

        def replacement(item_idx: int):
            grid = out_mm_kwargs["image"][item_idx]["image_grid_thw"].data
            return [token_id] * int(torch.as_tensor(grid).prod())

        return [PromptReplacement(modality="image", target=[token_id], replacement=replacement)]
