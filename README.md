# Inkling-2-Mini on Tenstorrent P150

Serve [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with **over 1 million tokens of context** on a **single 32 GB Blackhole P150**. In the default text profile, one conversation can use the full 1,048,576-token window, or up to 16 concurrent requests can share it.

The server supports tool calling through vLLM's OpenAI-compatible API. It uses custom P150 kernels, a paged KV cache and the model's DSpark draft for speculative decoding. The [vision profile](#serving-profiles) accepts images and supports 262,144 tokens.

## Performance

On one 32 GB P150a with vLLM 0.26.0 and DSpark, the default text profile returned the first token in **1.053 seconds** for an 8K prompt.

| Phase | Context | Clients | Throughput (tok/s) |
| --- | ---: | ---: | ---: |
| Prefill | 8K | 1 | **7,774** |
| Prefill | 128K | 1 | **5,661** |
| Decode | 4K | 1 | **90.7** |
| Decode | 82 tokens | 16 | **450.0** |
| Decode | 4K | 16 | **335.4** |
| Decode | 1,016K | 1 | **30.3** |

[View the full benchmark on LocalMaxxing](https://www.localmaxxing.com/en/inference-benchmarks/cmxxitnf200flmn01z7gnfbud)

Prefill measures input tokens per second. Decode measures total output tokens per second across all clients over a 30-second window.

With 16 clients sending the same 82-token prompt, the median client received **27.9 tok/s**. With **16 different chat prompts**, the server delivered **287.9** and **291.4 tok/s combined** in two separate 30-second tests with reasoning disabled and normal stopping enabled.

<details>
<summary>Full results and test conditions</summary>

On 21 December 2026, the benchmark retained **40 of 45** decode measurements. It discarded five for repeated output, marked *Looped*. A dash marks the 20 combinations that exceeded the shared cache budget.

| Context | Prefill | Decode (1 client) | 2 clients | 4 clients | 8 clients | 16 clients |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short |  | Looped | Looped | 257.8 † | 368.2 | 450.0 |
| 4K | 4,124 | 90.7 | 127.2 | 198.4 | 273.1 | 335.4 |
| 8K | 7,774 |  |  |  |  |  |
| 16K | 6,426 | 87.8 | 123.3 | 173.9 | 235.5 | 303.2 |
| 32K | 6,385 | Looped | 125.4 † | 168.3 | 219.3 | 266.0 |
| 56K | 6,566 | 80.5 | 110.0 | 152.3 | 196.9 | 229.6 |
| 64K | 6,374 | 74.7 | 106.5 | 148.3 | 185.9 | — |
| 120K | 5,675 | 71.8 | 95.2 | 127.1 | 156.7 | — |
| 128K | 5,661 | Looped | 105.9 † | 123.2 | — | — |
| 248K |  | 82.4 † | 72.6 | 88.6 | — | — |
| 256K |  | Looped | 84.0 † | — | — | — |
| 504K |  | 48.3 | 50.7 | — | — | — |
| 512K |  | 43.6 | — | — | — | — |
| 1,016K |  | 30.3 | — | — | — | — |

Prefill uses one client. Each decode column gives total tok/s for the indicated number of clients. Blank cells were outside the test grid. The benchmark flagged possible repetition (†) but retained those rates.

Context sizes are targets. The 1,016K test used 1,020,509 input tokens. The client measures prefill by dividing the number of uncached input tokens by time to first token. Sustained decode starts once all clients are generating and includes reasoning tokens.

**Separate document check**

Across 36 documents from 2K to 32K tokens, median single-client decode was **69.1 tok/s**. The model accepted 22.9% of the tokens DSpark proposed. The first line of every response contained all three requested codes in order. Each response reached the 384-token limit. We scored only the first line.

**Repetition check**

The short and 32K prompts still looped when we allowed normal stopping. With `reasoning_effort` set to `none`, both produced visible replies without a detected loop. The short reply finished naturally and the 32K reply reached the 4,096-token limit. The table keeps the original results.

</details>

## Serving profiles

| Profile | Shared token capacity | Concurrent requests | Input | Prefill chunk |
| --- | ---: | ---: | --- | ---: |
| `text` (default) | 1,048,576 | Up to 16 | Text | 8,192 |
| `vision` | 262,144 | Up to 16 | Text and images | 4,096 |

**Capacity is shared.** Prompt and generated tokens both count. One long conversation can occupy the whole pool. Sixteen requests with 32K tokens each fit in the text pool with room to generate. The runtime caches keys and values during each request. Reuse of common prefixes across requests is disabled.

## What you need

- An x86-64 Linux host with Docker, Python 3.10 or later, Git and curl.
- One free P150 with the [Tenstorrent host software](https://docs.tenstorrent.com/getting-started/README) installed. Check that `tt-smi` sees the card, `/dev/tenstorrent/0` exists and `/dev/hugepages-1G` is mounted.
- Space for the checkpoint (20.2 GB), Docker image (21.4 GB on the test host), compiled kernels (5.2 GB for a cold text run) and build layers. Allow at least 60 GB free for setup.

The test machine used a P150a with 64 GB of host RAM, Ubuntu 26.04 LTS and Docker 29.5.3. The Dockerfile pins the Tenstorrent image by digest. It contains the compiler, TTNN, vLLM and the TT plugin. The host needs no Python packages beyond the standard library.

## Start the server

Review the [model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and the publisher's [acceptable use policy](https://thinkingmachines.ai/model-acceptable-use-policy/) before downloading.

```bash
git clone https://github.com/jannisai/inkling-2-mini-p150.git
cd inkling-2-mini-p150
python3 scripts/download.py
docker build --network=none -t inkling-2-mini-p150:local .
python3 run.py --detach
docker logs -f inkling-2-mini-p150
```

Wait for `Application startup complete`. The first boot compiles device kernels and warms up traces for different prompt sizes. Allow about **10 minutes** for the first text startup on a similar host. Press Ctrl+C to leave the log viewer. Docker keeps the process running and the named volume `inkling-2-mini-p150-jit` stores compiled kernels between launches.

The server listens on **`http://127.0.0.1:8100`**. Keep this unauthenticated endpoint on loopback. For a remote machine, use an SSH tunnel such as `ssh -L 8100:127.0.0.1:8100 user@server`.

```bash
curl -fsS http://127.0.0.1:8100/health
curl -fsS http://127.0.0.1:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Explain a KV cache in two sentences."}],
    "reasoning_effort": "none",
    "temperature": 0,
    "max_tokens": 128
  }'
```

Use `reasoning_effort` to control thinking. The chat template accepts `none`, `minimal`, `low`, `medium`, `high` and `xhigh`. Omission selects high effort. For tool calls, send OpenAI-style `tools` with `tool_choice` set to `auto`. The client decides which calls to execute.

### Bring your own checkpoint directory

`scripts/download.py` downloads five files at the [pinned revision](release/revision), verifies their [SHA-256 digests](release/checkpoint.sha256) and resumes partial transfers. Weights stay outside the image. If you have those files already, skip the download and pass that directory to the launcher. Files must be readable by the container user (UID 1000).

```bash
python3 run.py --weights /path/to/Inkling-2-Mini --check
python3 run.py --weights /path/to/Inkling-2-Mini --detach
```

The check prints the Docker command without starting a server. The launcher mounts the five verified inputs read-only. You can change the host port with `--port` and see all options with `python3 run.py --help`.

### Switch to vision

Run one server at a time on the card. Stop the previous container before switching profiles.

```bash
docker stop -t 60 inkling-2-mini-p150
python3 run.py --profile vision --detach
docker logs -f inkling-2-mini-p150
```

Use an OpenAI-style `image_url` content part with a base64 data URL. The [smoke test](scripts/smoke.py) includes an example. The CPU runs the BF16 vision encoder and the P150 runs the language model. Images use one token per 40 × 40 patch. Oversized images are scaled down to fit the 4,095-token limit per image. The vision scheduler takes complete prompts and the model chunks them internally.

## Verify the installation

With the server running, use the command that matches your profile.

```bash
# Text
python3 scripts/smoke.py --clients 16

# Vision
python3 scripts/smoke.py --clients 16 --images
```

The test checks the model ID, an exact chat reply, a structured tool call and a separate expected reply for each simultaneous request. The image test also checks two distinct inputs.

For text, run the following with the pool otherwise idle. The longer test uses almost the entire pool and can take several minutes.

```bash
python3 scripts/check_context.py --tokens 8192
python3 scripts/check_context.py --tokens 1048544
```

The test builds a document with three independently labelled six-digit codes near 5%, 50% and 95% of the prompt. It checks the input count reported by vLLM and the order of the recovered codes. The largest test leaves 32 tokens for output. Use `--seed` to change the codes.

**P150a release check.** With the original checkpoint and the default seed, the text server recovered all three codes at 8,192, 65,504 and 1,048,544 input tokens. The largest HTTP request took 569 seconds from submission to the complete answer, excluding tokenization. The same process passed the 16-client smoke test before and after the long run. This checks retrieval on one synthetic document.

<details>
<summary>Reproduce the matrix</summary>

Start the [default text server](#start-the-server). In a separate directory, run the same [llm-inference-bench 0.7.7](https://github.com/local-inference-lab/llm-inference-bench/tree/c71ec1f2b34a4f1c8f702f1750ccd70da0e389e2) client. Allow about two hours on an otherwise idle card.

```bash
git clone --branch v0.7.7 --depth 1 https://github.com/local-inference-lab/llm-inference-bench.git
cd llm-inference-bench
python3 -m venv .venv
.venv/bin/python -m pip install httpx==0.28.1 rich==14.2.0 psutil==7.2.2
.venv/bin/python llm_decode_bench.py \
  --host http://127.0.0.1:8100 --model thinkingmachines/Inkling-2-Mini \
  --contexts 0,4k,16k,32k,56k,64k,120k,128k,248k,256k,504k,512k,1016k \
  --prefill-contexts 4k,8k,16k,32k,56k,64k,120k,128k,248k,256k,504k,512k,1016k \
  --concurrency 1,2,4,8,16 --kv-budget 1048576 --max-tokens 8192 \
  --duration 30 --cell-warmup-timeout-seconds 3600 \
  --display-mode plain --output matrix.bench.json --no-resume
```

The client measures prefill through 128K. It reserves 8,192 output tokens per request when checking capacity. Each run adds a new ID to the long prompts, so responses and draft acceptance can vary.

</details>

## Runtime

- [run.py](run.py) selects the shared [P150 settings](release/p150.env) and the [text](release/text.env) or [vision](release/vision.env) profile. [release/serve.sh](release/serve.sh) starts vLLM.
- [tt/generator_vllm.py](tt/generator_vllm.py) connects scheduling, cache allocation, prefill and decode. [tt/model.py](tt/model.py) executes the looped model.
- [tt/kernels](tt/kernels/) contains the device programs and launchers. [Banded attention](tt/kernels/band_sdpa/) uses patched TTNN sources from the pinned base image.
- [tt/weights.py](tt/weights.py) reads the published checkpoint. It converts the experts to Tenstorrent BFP4 on load. The [draft shortlist](release/shortlist.py) comes from the checkpoint tokenizer. The target model verifies proposals against its full vocabulary.

## Development

The container tests use the same Python environment as serving and require no card.

```bash
docker run --rm --network none \
  -v "$PWD:/source:ro" -w /source \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  --entrypoint /home/container_app_user/tt-metal/python_env/bin/python \
  inkling-2-mini-p150:local -m pytest -q -p no:cacheprovider tests
```

To stop the server, run `docker stop -t 60 inkling-2-mini-p150`. For a clean kernel build after changing the toolchain, pass a fresh volume name such as `--cache inkling-jit-v2` when starting the next server.

## License

Original project code is available under the [MIT license](LICENSE). Upstream materials and files with separate license identifiers retain their own terms. See [NOTICE](NOTICE), [third-party licenses](licenses/) and [kernel design references](tt/kernels/SOURCE_NOTES.md). Model weights are obtained directly from the publisher.
