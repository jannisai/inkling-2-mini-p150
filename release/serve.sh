#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

parser="$TT_METAL_HOME/models/demos/inkling/tt/serving_parsers.py"
if [[ -n ${INKLING_DRAFT_CALIBRATION:-} ]]; then
    export INKLING_DRAFT_RANKING=/opt/inkling/fit/ranked.json
else
    export INKLING_DRAFT_RANKING=/tmp/inkling-shortlist.json
    "$PYTHON_ENV_DIR/bin/python" /opt/inkling/shortlist.py \
        /opt/inkling/model/tokenizer.json "$INKLING_DRAFT_RANKING" "$INKLING_DRAFT_VOCAB"
fi
settings=()
if [[ -n ${INKLING_DEFAULT_EFFORT:-} ]]; then
    case "$INKLING_DEFAULT_EFFORT" in
      low|medium|high) ;;
      *) echo "Invalid default reasoning effort" >&2; exit 2 ;;
    esac
    settings+=(--default-chat-template-kwargs "{\"reasoning_effort\":\"$INKLING_DEFAULT_EFFORT\"}")
fi

if [[ "$INKLING_IMAGES" == 1 ]]; then
    # Image offsets refer to the whole request. Chunking happens inside the model.
    profile=(--max-model-len 262144 --max-num-batched-tokens 262144
             --chat-template-content-format openai
             --additional-config '{"tt":{"trace_mode":"decode_only","trace_region_size":805306368}}')
else
    profile=(--max-model-len 1048576 --max-num-batched-tokens 8192 --enable-chunked-prefill
             --additional-config '{"tt":{"trace_mode":"decode_only","trace_region_size":377487360,"prefill_chunk_alignment":8192,"decode_interleave_enabled":true,"decode_interleave_prefill_steps":1,"decode_interleave_decode_steps":1}}')
fi

generation='{"temperature":0.0}'
if [[ "${INKLING_SAMPLE_DEFAULTS:-0}" == 1 ]]; then
    generation='{"temperature":1.0,"top_p":1.0,"top_k":0,"min_p":0.0,"repetition_penalty":1.0}'
fi

exec "$PYTHON_ENV_DIR/bin/vllm" serve /opt/inkling/model \
    --host 0.0.0.0 --port 8100 \
    --served-model-name thinkingmachines/Inkling-2-Mini inkling-2-mini \
    --block-size 64 --max-num-seqs 16 --trust-remote-code \
    --middleware models.demos.inkling.tt.serving_context.InklingParserMiddleware \
    --middleware models.demos.inkling.tt.stream_keepalive.FirstEventKeepAlive \
    --reasoning-parser inkling_mini --reasoning-parser-plugin "$parser" \
    --enable-auto-tool-choice --exclude-tools-when-tool-choice-none \
    --tool-call-parser inkling_mini --tool-parser-plugin "$parser" \
    --no-enable-prefix-caching "${profile[@]}" "${settings[@]}" \
    --override-generation-config "$generation" \
    --speculative-config '{"method":"custom_class","model":"vllm_tt_plugin.model_owned_drafter","num_speculative_tokens":7}'
