# Loading fitted BFP4 weights on a P150

The text profile supports one conversation of up to **1,048,576 tokens** or up to 16 conversations sharing that budget. The vision profile has a shared limit of 262,144 tokens. Prompt and generated tokens both count.

The original command with `--weights` still performs the standard conversion. Two other loading paths accept weights fitted offline. Use the self-contained directory if you have downloaded a P150 conversion. Use the separate pack if you already have the original checkpoint on disk and want to switch between experiments.

The fitted weights from the [December 23 matrix](BENCHMARK.md) are pending release. The conversion tools below assemble existing fitted tensors. They cannot reconstruct these tensors from the original model alone.

## Start with the self-contained P150 conversion

Use the matching version of the runtime and a full local copy of the model directory. Download the files themselves, including large-file storage objects. A checkout containing pointers or symlinks to an external cache will fail the file checks.

```bash
MODEL="$HOME/Inkling-2-Mini-BFP4-BFP8-P150A"
docker build -t inkling-2-mini-p150:pack .
python3 run.py --image inkling-2-mini-p150:pack --p150-model "$MODEL" --check
python3 run.py --image inkling-2-mini-p150:pack --p150-model "$MODEL"
```

The check reads all the weights and prints the command without opening the card. The server binds to loopback. Once it is ready, run the following from the same checkout in another terminal.

```bash
python3 scripts/smoke.py --clients 16
```

For images, stop the text server first. Add `--profile vision` to the launch command and `--images` to the smoke test. Both profiles use the same model directory.

## What the model contains

| Location | Role |
| --- | --- |
| `runtime/` | The original tokenizer, config, DSpark and a Safetensors shard with all 1,068 non-expert tensors retained byte for byte, including the vision tower and prefill projections. |
| `native/` | The TTNN BFP4_B weights for all 24 layers. Each layer has 128 experts in two tensors plus three decode attention projections. |
| `model.sha256` | Digests of the five runtime files and the native index. The index covers each of the 120 native tensors. |

The expert weights affect both prefill and decode. The text profile also uses the three fitted attention projections per layer during decode. Vision uses the 48 fitted expert tensors and generates its usual BFP8 projections from the retained weights. The head, attention output and prefill projections follow their existing paths. Different rounding can change generated tokens and speculative acceptance.

The Safetensors shard is incomplete by itself. Use this launcher with the full directory. A stock Transformers loader would be missing the experts.

## Sampling without the repetition guard

The [December 23 server command](BENCHMARK.md#server) enables temperature 1, unrestricted vocabulary sampling and DSpark. The draft model proposes tokens and the target model verifies them. A single client can use the two most likely draft choices. The target distribution still includes the whole vocabulary. A request can override the default temperature. The [sampler](tt/sample_target.py) checks eligibility per request.

The sampling path requires the text profile and the repetition guard must be off. The following guard settings are optional for greedy generation.

## Optional text settings

To load the fitted DSpark predictor, add `--draft-fit "$MODEL/predictor"`. The launcher verifies both files in that directory. The fitted ranking selects 32,768 draft tokens. The affine correction has rank 32 and runs at a fixed strength of 0.75. The target still scores the entire 200,058-token vocabulary. The standard tokenizer ranking is available by omitting the option.

`--default-effort low` sets the default thinking effort for requests that omit it. Clients can request a different supported effort using the API's `reasoning_effort` field. The model's template uses high effort when the server and client both omit the setting.

In fixed mode, `--repeat-guard 24` enables **constrained greedy decoding** on the text profile. At each target position the server excludes a continuation that would repeat 24 generated tokens, or create a third copy of a 12-token sequence. It keeps a bounded per-request history of the last 8,192 generated tokens and leaves all special tokens selectable. The prompt never enters this history. A speculative row includes the preceding proposed tokens in its block for that prediction only. The history advances by the accepted prefix. Each row handles up to 12 disallowed next tokens, using recent hits on the matching suffix.

The decoder can select a different word or punctuation mark. This can interfere with requests for verbatim repetition, lists, and repeated code. It cannot guarantee that the same idea will never recur. To disable it, omit the switch or use `--repeat-guard 0`. Values from 16 to 64 set the long sequence length. The short length is half that number rounded down.

When enabled, `--repeat-mode adaptive` keeps separate histories for reasoning, visible answers and tool requests. In this mode, the number supplied to `--repeat-guard` is a threshold. The guard counts duplicate eight-token spans in the last 128 tokens of a block. It leaves the ordinary greedy result alone unless the number of repeated spans reaches that threshold. Then it temporarily constrains shorter continuations. It does this for the next 128 tokens after the last such match. With at least 64 repeated four-token spans, it disallows another copy of a four-token phrase. With 40 to 63 it blocks a second copy of five tokens or a third copy of four. Below 40 it uses seven and five tokens respectively. A new content block ends that temporary restriction. The model still decides when to finish. The default `fixed` mode always uses the specified lengths.

Repeated keys, tests and boilerplate are common in structured output. In adaptive mode, a window that overlaps a triple-backtick code block, a tool call, or a block beginning with `[` or `{` requires all 128 eight-token spans to repeat before recovery starts. Entering one of these regions clears a previous recovery. This is a token heuristic. It does not parse the output or guarantee syntactic validity. The markers use the original Inkling 2 Mini tokenizer.

For example, after building the image, start the adaptive text server with these options.

```bash
python3 run.py --image inkling-2-mini-p150:pack --p150-model "$MODEL" \
    --draft-fit "$MODEL/predictor" --default-effort low --repeat-guard 64 --repeat-mode adaptive
```

These settings are independent. Changing any of them can change the benchmark. Always record the full command. Use the vision profile without the draft fit or repetition guard.

## Verify the files

Use weights and code from a source you trust. The launcher checks the digest of `model.sha256` against `release/p150-model.sha256`, verifies the runtime files and checks the native index. It mounts the weights read-only. The device loader checks each tensor's digest, dtype, layout and dimensions before using it. Startup stops on a missing or incompatible tensor. Look for the number of loaded tensors and the index digest in the log.

For a separate locally built conversion, use `--model-sha256` with the trusted digest of its `model.sha256` file. Simply computing that digest from an unfamiliar download does not establish its origin.

## Assemble from fitted files

These commands are for developers who already have the fitter outputs. They do not collect activations or fit new weights. The expert fitter produces directories named `layer-00` through `layer-23`. The projection fitter produces `00.json` through `23.json` and the corresponding TTNN tensors.

Choose new destinations outside the Docker build context and the source repository. The assembler verifies the input manifests and tensor hashes. It writes independent files to a temporary directory, then renames it into place.

```bash
python3 scripts/build_p150_model.py --weights "$CHECKPOINT" \
    --experts "$EXPERTS" --attention "$ATTENTION" --output "$MODEL"
```

This writes approximately 18.6 GB. It omits the original expert tensors and their scale data because the P150 runtime loads the replacements directly. It also checks each retained tensor against the corresponding bytes in the original checkpoint. Record the reported model digest for the launcher.

For a separate pack alongside the original checkpoint, use the commands below. This form requires around 14.0 GB of additional space. Keep the original checkpoint available.

```bash
PACK="$HOME/inkling-bfp4-pack"
python3 scripts/pack_bfp4.py --experts "$EXPERTS" --attention "$ATTENTION" --output "$PACK"
python3 run.py --image inkling-2-mini-p150:pack --weights "$CHECKPOINT" --bfp4-pack "$PACK" --check
python3 run.py --image inkling-2-mini-p150:pack --weights "$CHECKPOINT" --bfp4-pack "$PACK"
```

## Test the loader without a card

```bash
python3 -m unittest discover -s tests -p test_bfp4_pack.py
python3 -m unittest discover -s tests -p test_release.py
```
