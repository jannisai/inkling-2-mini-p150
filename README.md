# Inkling-2-Mini on Tenstorrent P150

Serve [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with **over 1 million tokens of context** on a **single 32 GB Blackhole P150**. In the default text profile, one conversation can use the full 1,048,576-token window, or up to 16 concurrent requests can share it.

The server supports tool calling through vLLM's OpenAI-compatible API. It uses custom P150 kernels, a paged KV cache and the model's DSpark draft for speculative decoding. The [vision profile](#serving-profiles) accepts images and supports 262,144 tokens.

## Performance

[**LocalMaxxing matrix · 23 December 2026**](https://www.localmaxxing.com/en/inference-benchmarks/cmxzjd344004gmj018xq5lgz1) · [All measurements and commands](BENCHMARK.md) · [CSV](benchmarks/p150-2026-12-23.csv)

One P150a running vLLM 0.26.0 reached **7,626 input tokens/s** at 8K. With a short prompt it generated **96.7 tokens/s** for one client and **327.6 tokens/s** across 16 clients.

| Prompt | Prefill, 1 client | Decode, 1 client | Decode, 16 clients combined |
| --- | ---: | ---: | ---: |
| 82 tokens | — | 96.7 | 327.6 |
| 4K | 4,122 | 87.6 | 300.0 |
| 8K | 7,626 | — | — |
| 16K | 6,427 | 85.0 | 276.5 |
| 56K | 6,200 | 80.1 | 224.1 |
| 128K | 5,536 | 71.3 | Over capacity |
| 1,016K | — | 31.8 | Over capacity |

All rates are tokens per second. A dash means the test omitted that measurement. The longest request had 1,020,508 input tokens and took 545 seconds to the first token. Decode measures a separate 30-second window. All 45 measured decode cells passed the benchmark's loop check with the repetition guard off. Another 20 combinations exceeded the shared token budget.

The run used fitted BFP4 experts and decode projections, a fitted DSpark predictor, low reasoning effort and temperature 1. **The fitted weights are pending release.** The [quick start](#start-the-server) works with the original checkpoint today. Its default settings and performance can differ. The [earlier matrix](https://www.localmaxxing.com/en/inference-benchmarks/cmxxitnf200flmn01z7gnfbud) covers the original checkpoint on [the previous runtime](https://github.com/jannisai/inkling-2-mini-p150/tree/98404efef1023c1c7c08a03968962f19fc5c3c7a).

## Serving profiles

| Profile | Shared token capacity | Concurrent requests | Input | Prefill chunk |
| --- | ---: | ---: | --- | ---: |
| `text` (default) | 1,048,576 | Up to 16 | Text | 8,192 |
| `vision` | 262,144 | Up to 16 | Text and images | 4,096 |

**Capacity is shared.** Prompt and generated tokens both count. One long conversation can occupy the whole pool. Sixteen requests with 32K tokens each fit in the text pool with room to generate. The runtime caches keys and values during each request. Reuse of common prefixes across requests is disabled.

If you already have fitted expert and QKV tensors, see [Loading fitted BFP4 weights](BFP4_PACK.md) for the optional text profile flag.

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

Use `reasoning_effort` to control thinking. The chat template accepts `none`, `minimal`, `low`, `medium`, `high` and `xhigh`. By default the template selects high effort. Use `--default-effort low` to change the server default. For tool calls, send OpenAI-style `tools` with `tool_choice` set to `auto`. The client decides which calls to execute.

### Sample from the full vocabulary

To try the text sampler with the original checkpoint, stop the existing container and start the server with the following options.

```bash
docker stop -t 60 inkling-2-mini-p150
python3 run.py --default-effort low --sample-defaults --sample-target propose \
  --sample-raw fast --sample-pair enable --detach
```

Omit `temperature` in the request or set it to `1`. The example above that sets `temperature` to `0` still requests greedy generation. The server defaults here are `top_p=1`, `top_k=0`, `min_p=0` and no penalties. [Eligible requests](tt/sample_target.py) use speculative decoding. For a single client, DSpark can propose either of its top two candidates. The target model still samples across its full vocabulary. Other sampling settings can take a different path.

This mode leaves repetition filtering off. A response can still repeat, finish without a visible answer or use its token allowance on reasoning. Set the output limit to suit the task. For the fitted weights and the exact matrix command, see [Benchmark setup](BENCHMARK.md#server).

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

For the December 23 measurements, see the [performance tables, launch command and benchmark client](BENCHMARK.md).

## Runtime

- [run.py](run.py) selects the shared [P150 settings](release/p150.env) and the [text](release/text.env) or [vision](release/vision.env) profile. [release/serve.sh](release/serve.sh) starts vLLM.
- [tt/generator_vllm.py](tt/generator_vllm.py) connects scheduling, cache allocation, prefill and decode. [tt/model.py](tt/model.py) executes the looped model.
- [tt/kernels](tt/kernels/) contains the device programs and launchers. [Banded attention](tt/kernels/band_sdpa/) uses patched TTNN sources from the pinned base image.
- [tt/weights.py](tt/weights.py) reads the published checkpoint. It converts the experts to Tenstorrent BFP4 on load. The default [draft shortlist](release/shortlist.py) comes from the checkpoint tokenizer. The [standalone loader](BFP4_PACK.md) also accepts prepacked expert and decode weights and a separate fitted predictor. The target model verifies proposals against its full vocabulary.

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

Original project code is available under the [MIT license](LICENSE). Upstream materials and files with separate license identifiers retain their own terms. See [NOTICE](NOTICE), [third-party licenses](licenses/) and [kernel design references](tt/kernels/SOURCE_NOTES.md). The quick start obtains model weights directly from the publisher.
