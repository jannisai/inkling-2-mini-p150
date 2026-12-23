# Inkling-2-Mini on one P150a

[LocalMaxxing, 23 December 2026](https://www.localmaxxing.com/en/inference-benchmarks/cmxzjd344004gmj018xq5lgz1) · [Download all 73 entries as CSV](benchmarks/p150-2026-12-23.csv)

The server ran vLLM 0.26.0 on a 32 GB Tenstorrent Blackhole P150a. The host ran Ubuntu 26.04 LTS with 64 GB RAM and a Ryzen 9 9950X3D2. One server served up to 16 clients from a shared 1,048,576-token pool. This run used text only.

## Sustained decode

Each number is the combined output rate in tokens per second over a 30-second window. The benchmark includes reasoning tokens. Each client sent one request at a time. A dash means the inputs and the 8,192-token output allowance per client would exceed the shared pool. The short row is the benchmark's zero-context setting, with an 82-token prompt.

| Context | 1 client | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 96.7 | 121.1 | 175.6 | 247.1 | 327.6 |
| 4K | 87.6 | 118.5 | 172.4 | 231.4 | 300.0 |
| 16K | 85.0 | 117.1 | 162.4 | 219.7 | 276.5 |
| 32K | 80.3 | 113.3 | 154.1 | 203.0 | 253.4 |
| 56K | 80.1 | 105.9 | 143.2 | 184.5 | 224.1 |
| 64K | 78.8 | 103.2 | 137.5 | 179.6 | — |
| 120K | 75.2 | 90.4 | 121.4 | 146.0 | — |
| 128K | 71.3 | 92.9 | 118.4 | — | — |
| 248K | 62.2 | 73.7 | 90.0 | — | — |
| 256K | 60.8 | 74.5 | — | — | — |
| 504K | 45.8 | 52.9 | — | — | — |
| 512K | 48.6 | — | — | — | — |
| 1,016K | 31.8 | — | — | — | — |

The benchmark counted 180,909 output tokens in 45 valid measurements. It discarded none for looping. The server ran without a repetition guard. A speed test cannot establish answer accuracy or rule out loops on other prompts. Greedy generation and long reasoning tasks can still repeat.

## Prefill

The client measures prefill on one prompt at a time during warm-up. It divides actual input tokens by elapsed time to the first token. The sustained decode rates above exclude that initial wait. The client measures dedicated prefill rows through 128K. Longer inputs appear in the decode matrix.

| Context | Input tokens | Time to first token | Input tokens/s |
| --- | ---: | ---: | ---: |
| 4K | 4,166 | 1,011 ms | 4,122 |
| 8K | 8,189 | 1,074 ms | 7,626 |
| 16K | 16,234 | 2,526 ms | 6,427 |
| 32K | 32,282 | 5,052 ms | 6,390 |
| 56K | 56,399 | 9,096 ms | 6,200 |
| 64K | 64,424 | 10,105 ms | 6,376 |
| 120K | 120,671 | 21,221 ms | 5,686 |
| 128K | 128,699 | 23,247 ms | 5,536 |

K denotes 1,024 nominal tokens. Tokenization changes the actual length. First-token latency includes HTTP and client timing overhead. Measurements vary with prompt content and draft acceptance.

## Server

The tested runtime came from source snapshot `82476c25268c9b39b809a54250732482cd8ca9b5`. LocalMaxxing records that build identifier. The [file checksums](benchmarks/p150-2026-12-23.sha256) cover the launcher, Docker build inputs, model configuration and runtime source in this repository. From the repository root, verify them with `sha256sum --quiet -c benchmarks/p150-2026-12-23.sha256`.

Reproducing the run requires the standalone P150 weight directory and its fitted predictor. The weights are pending release. [The pack guide](BFP4_PACK.md) describes the layout and verification checks. The [quick start](README.md#start-the-server) downloads the original model and can run independently.

| Component | Setting |
| --- | --- |
| Source checkpoint | [thinkingmachines/Inkling-2-Mini at 5703cc2](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) |
| Experts and decode Q/K/V | Fitted TTNN BFP4_B |
| Decode output projection and LM head | BFP8 |
| DSpark | Fitted predictor and ranked draft vocabulary, two-choice proposals for a single client |
| Prefill and cache | 8,192-row chunks, shared paged KV cache, cross-request prefix reuse disabled |
| Generation | Low effort, temperature 1, top-p 1, top-k disabled, min-p 0, no penalties, no repetition guard |

From the repository root, set `MODEL` to the local directory containing `runtime/`, `native/` and `predictor/`.

```bash
MODEL="$HOME/Inkling-2-Mini-BFP4-BFP8-P150A"
docker build --network=none -t inkling-bfp4-22:clean16 .
python3 run.py --image inkling-bfp4-22:clean16 --profile text \
  --p150-model "$MODEL" --port 8134 --name inkling-22-spair16 --detach \
  --draft-fit "$MODEL/predictor" --default-effort low \
  --sample-target propose --sample-raw fast --sample-pair enable --sample-defaults
docker logs -f inkling-22-spair16
```

Wait for `Application startup complete`. Leave the log viewer with Ctrl+C. Run the client on the same host with the server otherwise idle.

## Client

The run used [llm-inference-bench v0.7.7](https://github.com/local-inference-lab/llm-inference-bench/tree/c71ec1f2b34a4f1c8f702f1750ccd70da0e389e2). LocalMaxxing imported the result with `lmx 0.1.66`. The client ignores EOS during its timed workload. A fresh run may produce different tokens.

```bash
git clone --branch v0.7.7 --depth 1 https://github.com/local-inference-lab/llm-inference-bench.git
cd llm-inference-bench
echo "12ff23289c8d8d4741a261ae2fb95aa3bb9b83e85732d8665011a0d0617f1dbe  llm_decode_bench.py" | sha256sum -c -
python3 -m venv .venv
.venv/bin/python -m pip install httpx==0.28.1 rich==14.2.0 psutil==7.2.2
.venv/bin/python llm_decode_bench.py \
  --host http://127.0.0.1:8134 --model thinkingmachines/Inkling-2-Mini \
  --display-mode plain --output matrix.bench.json --no-resume \
  --contexts 0,4k,16k,32k,56k,64k,120k,128k,248k,256k,504k,512k,1016k \
  --max-tokens 8192 --temperature 1.0 --concurrency 1,2,4,8,16 \
  --prefill-contexts 4k,8k,16k,32k,56k,64k,120k,128k,248k,256k,504k,512k,1016k \
  --duration 30 --kv-budget 1048576 --cell-warmup-timeout-seconds 3600
```

Stop the benchmark server with `docker stop -t 60 inkling-22-spair16`.
