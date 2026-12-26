# SVMini-4B v2

A local 4B model that writes formal proofs for [Rattle](https://github.com/anthropics/rattle) and its proof language AnTT, paired with a recursive hole-search CLI (`svmini prove`) that runs on a CPU.

No teacher model wrote its training data: it was trained from [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`) on open-source Rattle proofs and its own `antt`-accepted answers.

- **Weights (GGUF + LoRA):** [n3f0r228/SVMini-4B-v2](https://huggingface.co/n3f0r228/SVMini-4B-v2) (`3.09 GB` `Q5_K_M-imatrix`, `3.7 GB` CPU RAM)
- **Dataset (4,248 conversations, 0 leaks):** [n3f0r228/SVMini-4B-v2-data](https://huggingface.co/datasets/n3f0r228/SVMini-4B-v2-data)
- **License:** Apache-2.0

## Results

### ProofBench, Track 1 (Exact 1+1 Strict Protocol)

0 checker calls before attempt 1; refused answers get one repair with the first 1,600 characters of `antt` output.

| Model | Attempt 1 | After 1 repair |
| --- | ---: | ---: |
| Qwen3.5-4B Base | 1/100 | 1/100 |
| SVMini-4B v1 | 1/100 | 3/100 |
| GPT-5.6 Luna *(published ProofBench study)* | 26/100 | 35/100 |
| **SVMini-4B v2** | **18/100** | **20/100** |

### ProofBench, Track 2 (Recursive Hole-Search, ≤64 Checks)

Separate protocol with `antt` in the loop and unmasked preceding proofs in the file. Not comparable with Track 1.

| System | Closed | Closed by splitting into sub-holes |
| --- | ---: | ---: |
| **SVMini-4B v2 + `svmini prove`** | **50/100** | **11** |

### Other Frozen Benchmarks

| Benchmark | Qwen3.5-4B Base | SVMini-4B v1 | SVMini-4B v2 |
| --- | ---: | ---: | ---: |
| RattleBench-1000 (1+1, 15 domains) | 28/1000 | 38/1000 | **158/1000** |
| `fwmu/rat-sdk` (standalone `antt`, 1+1) | 0/15 | 1/15 | **0/15** *(+12 need full Rattle build)* |
| Lean 50 (pass@4, Lean 4.36.0) | 6/50 | 24/50 | **28/50** |
| `dev_150` (selection set, 90 scored by `antt`) | 3/90 | 8/90 | **25/90** FP16 / **27/90** `Q5_K_M-imatrix` |

## What Changed From v1

1. **All 32 layers trained (24 Gated DeltaNet + 8 Full Attention):** v1 adapted 7 projections (`128` pairs) and skipped all 5 DeltaNet projections (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`), leaving 75% of the model's mixers untrained. v2 adapts all 12 text projections (`r=32, alpha=64`, `248` LoRA pairs, `0` vision/MTP tensors) and merges in FP32 → FP16 instead of BF16.
2. **Fixed Qwen3.5 chat-template mask:** `svmini/masking.py` renders each conversation once and rejects any sample whose supervised tokens do not decode back to the exact assistant turn. On a controlled rerun of the v1 dataset, tasks making valid tool calls jumped `8/40 → 40/40` (`8 → 80` valid calls), while strict end-to-end plan pass stayed `0/40 → 0/40`.
3. **Recursive hole-search (`svmini prove`):** the model can emit partial proof skeletons containing sub-holes (`?h1`, `?h2`), typechecked by `antt --allow-holes`, with recursive expansion and backtracking.

## Quickstart (CPU)

Requires [llama.cpp](https://github.com/ggml-org/llama.cpp) and the `antt` binary from [anthropics/rattle](https://github.com/anthropics/rattle) at commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`.

```bash
(cd rattle/antt && cargo build --release -p antt -p antt-core)
export SVMINI_ANTT_BIN=$PWD/rattle/antt/target/release/antt
export SVMINI_RATTLE_DIR=$PWD/rattle

pip install git+https://github.com/kartsan03/svmini
hf download n3f0r228/SVMini-4B-v2 SVMini-4B-v2-Q5_K_M-imatrix.gguf --local-dir .
llama-server -m SVMini-4B-v2-Q5_K_M-imatrix.gguf -c 8192 -np 1 &
svmini prove YOUR_FILE.antt
```

## Verify and Reproduce

```bash
# Verify frozen benchmark hashes (14/14)
sha256sum -c benchmarks/FROZEN_BENCHMARKS.sha256

# Run unit tests and repository hygiene checks
make test
make hygiene

# Run strict evaluation and recompute all scores from raw predictions
python3 scripts/eval_vllm.py --backend openai --api-base http://127.0.0.1:8080 --model-label v2 \
  --benchmarks proofbench_strict,dev_150,rattlebench_1000,rat_sdk,lean_50 --out-dir runs/eval/v2
python3 scripts/eval_track2_search.py --api-base http://127.0.0.1:8080 --max-checks 64 \
  --model-label v2_gguf_track2 --out-dir runs/track2
python3 scripts/recompute_scores.py runs/eval --recheck-antt --json-out scores.json
```

## Limitations

- **Strict Track 1 weights:** Track 1 scores (`20/100`, `158/1000`, `0/15`) were measured on the unquantized FP16 merged weights (`v2_f16.gguf`); the frozen `Q5_K_M-imatrix` file (`3f6f29e7...`) was evaluated on `dev_150` (`27/90`) and Track 2 (`50/100`).
- **Two protocols:** Track 2 (`50/100`) uses `antt` during search and sees unmasked preceding proofs; do not compare it with Track 1 or published ProofBench numbers. The 100-task sweep ran `llama-server` with GPU offload (`8.1 GB` RSS) to save time; pure-CPU (`-ngl 0`) memory and speed (`3.724 GB` peak RAM, `7.41 tok/s`) were measured separately, along with pure-CPU `svmini prove` runs (`List-288` closed in `18` checks / `4.0 GB` peak RAM).
- **Batch vs single-task prompts:** `GPT-5.6 Luna` solved all 100 ProofBench tasks in one batch; SVMini-4B solves one masked task at a time within `6144` tokens.
- **`fwmu/rat-sdk`:** `12` of `27` holes require a full Rattle build and are unscored here; standalone `antt` strict score is `0/15`.
- **Pinned versions:** Trained on Rattle `3237c1496bb7` and checked against Lean `4.36.0`.

Full tables, SHA-256 hashes, and notices are in the [model card](https://huggingface.co/n3f0r228/SVMini-4B-v2) and `benchmarks/NOTICE`.
