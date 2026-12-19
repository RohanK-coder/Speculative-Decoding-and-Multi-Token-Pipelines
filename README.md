# Speculative Decoding and Multi-Token Pipelines

A software prototype and architecture study of **speculative decoding** for large language model inference, built for **CECS 530 / Advanced Computer Architecture**.

This project studies speculative decoding as more than a text-generation optimization. It treats the problem as a **pipeline, control, and memory-system design problem**: draft generation, target verification, token commit, rollback, backpressure, and KV-cache management are modeled as interacting stages of a multi-token inference pipeline.

**Now with NVIDIA GPU support:** a CUDA/PyTorch decoding path with a real KV cache, cache rollback on rejection, CUDA-synchronized benchmarking, and a fair cache-enabled baseline. Jump to [GPU Acceleration and KV Cache (CUDA)](#gpu-acceleration-and-kv-cache-cuda).

---

## Reproduction Note

This repository provides two Git branches for different evaluation needs:

- **`demo-48-run-sweep`**  
  A reduced configuration with **48 checks** that completes in **less than 2 minutes** on a typical local machine. This branch is recommended for quick grading, demo walkthroughs, and reproducibility verification.

  [Go to `demo-48-run-sweep` branch](https://github.com/RohanK-coder/Speculative-Decoding-and-Multi-Token-Pipelines/tree/demo-48-run-sweep)

- **`main`**  
  The full configuration with **960 checks** that takes about **20 minutes** on a typical local machine. This branch is intended for more complete evaluation and broader experimental analysis.

  [Go to `main` branch](https://github.com/RohanK-coder/Speculative-Decoding-and-Multi-Token-Pipelines/tree/main)

Both branches include generated outputs and plots so that results can be inspected directly and regenerated from the experiment scripts.

For quick verification, use **`demo-48-run-sweep`**. For extended experiments, use **`main`**.

---

## Quick Start

Use this path first when checking the project locally.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
PYTHONPATH=. python experiments/run_single.py
PYTHONPATH=. pytest -q
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:PYTHONPATH="."

python experiments\run_single.py
pytest -q
```

## 1. Project Summary

In baseline autoregressive decoding, the target model generates **one token at a time**. This creates a sequential dependency chain where latency scales directly with output length and target-model cost.

In speculative decoding, a **smaller draft model** proposes a block of future tokens, and a **larger target model** verifies that block. The system then:

1. commits the **longest accepted prefix**,
2. rolls back any rejected speculative suffix,
3. appends a corrective target token when needed,
4. updates the decoding state and KV-cache model,
5. and repeats until generation finishes.

This repository studies that process from three perspectives:

- **Algorithmic correctness** — only verified tokens are committed.
- **Pipeline architecture** — draft, verify, commit, and rollback stages interact like a multi-token pipeline.
- **Systems tradeoffs** — speedup depends on acceptance rate, draft/target cost ratio, speculation depth, verification cost, rollback overhead, and KV-cache behavior.

Key architecture questions explored in this project include:

- How can speculative decoding break the one-token-at-a-time bottleneck of autoregressive generation?
- When does speculation outperform baseline decoding?
- How do acceptance rate, speculation depth, verification cost, rollback, backpressure, and KV-cache management affect end-to-end speed?
- How can adaptive and hybrid control policies make speculative decoding more robust across different prompts and model families?

---

## 2. Main Contributions

This project includes:

- a **baseline greedy decoder** for reference,
- a **speculative decoder** with configurable speculation depth `k`,
- **rollback-safe state handling**,
- **KV-cache state modeling** (analytical accounting of committed vs speculative cache),
- a **GPU-accelerated decoder with a real KV cache** (PyTorch / CUDA, fp16) that crops the cache on rejection, plus a fair cache-enabled baseline (see [GPU Acceleration and KV Cache](#gpu-acceleration-and-kv-cache-cuda)),
- a **GPU benchmark harness** with CUDA-synchronized timing, warmup, median-of-runs, and output-equivalence checks,
- multiple control policies:
  - fixed,
  - adaptive,
  - hybrid-gated,
  - category-aware,
- a **Streamlit web app** for interactive runs,
- experiment scripts for single runs, comparisons, and grid sweeps,
- generated CSV/JSON result files,
- generated plots for report and presentation use,
- analytical and empirical views of:
  - speedup,
  - acceptance rate,
  - verification bottlenecks,
  - stall rounds,
  - backpressure,
  - wasted draft work,
  - energy proxy,
  - memory and KV-cache overhead.

---

## GPU Acceleration and KV Cache (CUDA)

The original CPU prototype re-ran the full sequence on every model call and modeled the KV cache analytically. This section describes the GPU-accelerated implementation that uses a **real KV cache** and runs on **NVIDIA CUDA** through PyTorch.

### What runs on the GPU

- Models are loaded with `torch_dtype=float16` on `cuda` (`core/models.py`), so weights and activations live in GPU memory and the forward passes run as CUDA kernels (cuBLAS GEMMs, attention, etc.) dispatched by PyTorch.
- Token tensors are created on the model's device, so the decode loop does not copy tokens between host and device.
- Timing is **CUDA-synchronized** (`core/utils.py`): `torch.cuda.synchronize()` runs on entry and exit of every timer, so asynchronous kernel launches are fully counted.
- `bench_gpu.py` reports peak GPU memory (`torch.cuda.max_memory_allocated`) per configuration.

This project uses PyTorch's built-in CUDA kernels. It does not (yet) include hand-written CUDA kernels; see [Roadmap](#gpu-roadmap).

### Real KV cache with rollback (`core/decode_cached.py`)

- Each model keeps a `DynamicCache` (`past_key_values`). Per step only the **new** tokens are fed to the model; keys and values for earlier tokens are read from the cache.
- Per round, the draft model proposes `k` tokens. The target then scores `[pending token(s) + k drafts]` in **one forward pass** using its cached prefix.
- The longest matching prefix is accepted, and the target's own next token is appended (a correction on rejection, or a free **bonus token** when all `k` drafts match).
- Both caches are then **cropped back** to the committed length (`CausalLMWrapper.crop_cache`), which is the rollback step. A "pending token" invariant (each cache covers the committed sequence except its newest tokens) keeps this to one verify pass per round.
- The baseline (`baseline_greedy_decode_cached`) also reuses its KV cache, so speedups are measured against a **fair, cache-enabled baseline**. The no-cache baseline is still available for comparison (`--include_nocache`).

### Correctness

- Greedy speculative output is required to equal target-only greedy output. `tests/test_cached_decode.py` checks this token-for-token across fixed, adaptive and hybrid policies, several speculation depths, high and low draft agreement, EOS handling, and cache lengths after rollback (88 tests in total, run on tiny random models, so no downloads are needed).
- On GPU, all 50 benchmark runs below produced output identical to the cached baseline (fp32).
- In fp16, batched verification can round differently from one-token-at-a-time decoding, so occasional token differences are possible; the benchmark reports an `output_match` column so this is visible rather than assumed.

### Benchmark results (GPU)

Hardware: NVIDIA GeForce GTX 1650 Ti (Turing, 4 GB). Models: `distilgpt2 -> gpt2`, fp32. Settings: 64 new tokens, 5 prompts, 2 warmup runs and the median of 5 timed runs per configuration. Values are averaged over the 5 prompts. Speedup is relative to the cached baseline.

| Method | k | Tokens/s | Speedup vs cached | Acceptance | Rollbacks / run |
|---|---:|---:|---:|---:|---:|
| Baseline, KV cache | - | 98.6 | 1.00 | - | - |
| Baseline, no cache | - | 72.2 | 0.74 | - | - |
| Speculative, fixed | 2 | 97.8 | 0.98 | 0.65 | 12.0 |
| Speculative, fixed | 3 | 93.4 | 0.93 | 0.58 | 14.0 |
| Speculative, fixed | 4 | 81.4 | 0.83 | 0.49 | 14.8 |
| Speculative, fixed | 6 | 68.9 | 0.70 | 0.41 | 14.4 |
| Speculative, hybrid | 2-6 | 85-90 | 0.87-0.93 | 0.25-0.48 | 1.0-2.6 |

Raw data: `outputs/results/gpu_bench.csv`.

### What the results show

- **The KV cache matters:** the cached baseline is about 1.37x faster than recomputing the full sequence each step, even for a 124M-parameter model.
- **No net speedup for this pair on this GPU.** Fixed `k=2` is break-even (0.98x on average, up to 1.11-1.13x on some prompts). Larger `k` lowers acceptance (0.65 to 0.41) and increases rollbacks, which makes it slower.
- **Why:** speculative decoding needs the draft to be much cheaper than the target. `distilgpt2` has 6 layers and `gpt2` has 12, so one draft step costs roughly half a target step. At about 2.3 tokens per round, the expected gain is close to 1x, which matches the measurement. For models this small, decode latency is also dominated by per-layer kernel-launch overhead rather than memory bandwidth, which shrinks the benefit of verifying several tokens per pass.
- **The earlier 3.6x figure in the results summary below came from the original CPU prototype, where the baseline had no KV cache.** It is retained as a record of that experiment, but it should not be read as a speedup over a cache-enabled baseline.
- **Hybrid policy limitation:** once the recent-acceptance average drops below the gate threshold, the policy stops speculating and never re-probes, so it largely behaves like the baseline (about 62 of 64 steps are target-only). Adding a periodic re-probe is planned.
- **Memory limit:** with 4 GB of VRAM, `Qwen2.5-0.5B -> Qwen2.5-1.5B` in fp16 (about 4.1 GB of weights) does not fit and fails with CUDA out-of-memory. Use a smaller pair such as `SmolLM2-135M -> SmolLM2-360M`, or a GPU with more memory.

### Run on a CUDA machine

```bash
# 1. check the GPU and driver
nvidia-smi

# 2. environment (install a CUDA-enabled PyTorch build from pytorch.org if needed)
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install torch
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 3. tests (CPU is enough)
PYTHONPATH=. python -m pytest -q tests

# 4. GPU benchmark: cached baseline vs speculative, plus the old no-cache baseline
PYTHONPATH=. python experiments/bench_gpu.py --draft distilgpt2 --target gpt2 --dtype fp32 --include_nocache

# 5. a pair that fits a 4 GB GPU in fp16
PYTHONPATH=. python experiments/bench_gpu.py \
  --draft HuggingFaceTB/SmolLM2-135M-Instruct --target HuggingFaceTB/SmolLM2-360M-Instruct \
  --dtype fp16 --k 2,3,4,6 --max_new_tokens 64
```

### GPU roadmap

Planned, not yet done:

- Profile a decode run with **Nsight Systems** and the verify pass with **Nsight Compute**: memory-bound vs compute-bound behavior, kernel-launch overhead, and the cost of verifying `k+1` tokens vs one token.
- A latency micro-benchmark: target forward time vs number of new tokens, and draft/target cost ratio `c`, to compare measured speedups with the analytical prediction.
- Fix the hybrid policy with periodic re-probing of speculation.
- Hand-written **CUDA** kernels (tiled GEMM, fused attention) benchmarked against cuBLAS and PyTorch attention.
- Larger draft/target hierarchies and quantized targets on GPUs with more memory.

---

## 3. Repository Layout

The root-level project structure is:

```text
Speculative-Decoding-and-Multi-Token-Pipelines/
├── core/
├── experiments/
│   ├── bench_gpu.py
│   ├── compare_algorithms.py
│   ├── compare_model_families.py
│   ├── export_best_configs.py
│   ├── plot_results.py
│   ├── run_grid.py
│   ├── run_single.py
│   └── validate_correctness.py
├── outputs/
│   ├── logs/
│   ├── plots/
│   └── results/
├── tests/
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

> Note: A local `.venv/` directory may exist on the developer machine, but it is intentionally ignored by Git and should be recreated locally by each user.

### Important files and directories

- `app.py`  
  Streamlit interface for baseline vs speculative decoding, live metrics, and interactive demos.

- `core/`  
  Core model wrappers, baseline decoding, speculative decoding, analysis helpers, metrics, and utilities.

- `core/decode_cached.py`  
  KV-cached baseline and speculative decoders with cache rollback (GPU path).

- `experiments/bench_gpu.py`  
  CUDA benchmark: cached baseline vs speculative decoding, with warmup, median-of-runs, output-match check and peak GPU memory.

- `experiments/run_single.py`  
  Runs one experiment configuration for quick testing.

- `experiments/validate_correctness.py`  
  Validates that speculative decoding only commits verified tokens and handles rollback correctly.

- `experiments/run_grid.py`  
  Batch experiment runner for parameter sweeps.

- `experiments/compare_model_families.py`  
  Compares multiple model families under similar decoding settings.

- `experiments/compare_algorithms.py`  
  Compares baseline and speculative approaches.

- `experiments/export_best_configs.py`  
  Exports best-performing configurations from generated results.

- `experiments/plot_results.py`  
  Generates plots from exported CSV results.

- `outputs/results/`  
  CSV and JSON experiment outputs. These files are included so results can be inspected directly and regenerated.

- `outputs/plots/`  
  Generated figures for the report, slides, and grading review.

- `outputs/logs/`  
  Run logs included when available. New logs may also be produced by future experiment reruns.

- `tests/`  
  Unit and correctness tests for important decoding behavior.

---

## 4. Supported Model Families

The project was designed around small draft/target configurations so that the main workflows can run on local machines.

```python
MODEL_FAMILIES = {
    "gpt2": {
        "draft": "distilgpt2",
        "target": "gpt2",
        "label": "GPT-2 family",
        "recommended_k": 3,
        "recommended_tokens": 32,
        "recommended_mode": "hybrid",
    },
    "tinyllama": {
        "draft": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "target": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "label": "TinyLlama (LLaMA-family)",
        "recommended_k": 2,
        "recommended_tokens": 48,
        "recommended_mode": "hybrid",
    },
    "qwen": {
        "draft": "Qwen/Qwen2.5-1.5B-Instruct",
        "target": "Qwen/Qwen2.5-1.5B-Instruct",
        "label": "Qwen2.5-1.5B-Instruct",
        "recommended_k": 2,
        "recommended_tokens": 48,
        "recommended_mode": "hybrid",
    },
    "smollm2": {
        "draft": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "target": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "label": "SmolLM2 Draft/Target",
        "recommended_k": 3,
        "recommended_tokens": 32,
        "recommended_mode": "hybrid",
    },
    "llama32": {
        "draft": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "target": "meta-llama/Llama-3.2-3B-Instruct",
        "label": "TinyLlama -> Llama-3.2-3B-Instruct",
        "recommended_k": 2,
        "recommended_tokens": 48,
        "recommended_mode": "hybrid",
    },
}
```

On limited hardware, start with **`distilgpt2 -> gpt2`**.

Some larger or gated models may require additional memory, Hugging Face authentication, or license approval.

---

## 5. Environment Setup

### Recommended Python version

Use **Python 3.10–3.12**.

Python 3.13 may work for some parts, but ML package support and `torch` / `torchvision` compatibility can be inconsistent.

### Create and activate a virtual environment

Create a local virtual environment so dependencies are isolated from system-level Python packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows PowerShell, use:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Verify the environment

```bash
python -c "import torch, transformers, streamlit, matplotlib, pandas; print('env ok')"
```

### Environment notes

- Run all commands from the **project root**, the folder that contains `app.py`, `core/`, `experiments/`, and `requirements.txt`.
- Activate `.venv` before running the app or experiments.
- Use `PYTHONPATH=.` when running scripts from the command line.
- Some Hugging Face models may require authentication or license approval.
- `meta-llama/Llama-3.2-3B-Instruct` may require a Hugging Face login and accepted terms.
- On limited hardware, use the `gpt2` family first.

---

## 6. Reproducibility Guide

This section gives a complete workflow for launching the app, running experiments, exporting results, and regenerating plots.

The repository is designed to be **functionally reproducible**. The experiment outputs and plots are included in both branches, and the scripts can regenerate those artifacts from the repository root.

### Step 1 — Choose a branch

For quick verification:

```bash
git checkout demo-48-run-sweep
```

For the full experiment configuration:

```bash
git checkout main
```

Use `demo-48-run-sweep` for fast grading checks and `main` for the complete sweep.

### Step 2 — Activate the virtual environment

Before running anything:

```bash
source .venv/bin/activate
```

If the virtual environment does not exist yet, create it first:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3 — Run the app

Launch the Streamlit dashboard from the project root:

```bash
PYTHONPATH=. streamlit run app.py
```

### Recommended first app run

Use a lightweight setup first:

```text
family: gpt2
mode: hybrid
k: 2 or 3
max new tokens: 32
device: cpu
```

This is the safest first run for correctness and basic performance checks.



### Step 4 — Run one experiment configuration

For a quick test that does not require a large sweep:

```bash
PYTHONPATH=. python experiments/run_single.py --prompt "The future of computer architecture is"
```

Use this when you want one reproducible example for a demo or grading walkthrough.

### Step 5 — Run comparison scripts

Model-family comparison:

```bash
PYTHONPATH=. python experiments/compare_model_families.py --family gpt2 --question "What is speculative decoding?" --max_new_tokens 32 --k 3 --device cpu --mode hybrid
```

Algorithm comparison:

```bash
PYTHONPATH=. python experiments/compare_algorithms.py --prompt "What is speculative decoding?" --max_new_tokens 32 --k 3 --device cpu --mode hybrid
```

These are useful for focused comparisons without running the full grid.

### Step 6 — Run the grid experiment

```bash
PYTHONPATH=. python experiments/run_grid.py
```

This generates structured outputs for multiple combinations of:

- prompts,
- prompt categories,
- speculation depth `k`,
- output length,
- policy mode,
- and speed-ratio cases.

The `demo-48-run-sweep` branch runs a reduced grid for quick reproduction. The `main` branch runs the full grid.

### Step 7 — Inspect / Check exported results

Experiment outputs are stored under:

```text
outputs/results/
outputs/plots/
outputs/logs/
```

Typical result files include:

```text
outputs/results/grid_results.csv
outputs/results/grid_summary.csv
outputs/results/category_summary.csv
outputs/results/grid_results.json
```

These files allow reviewers to inspect the completed experiment results directly. Rerunning the scripts above will reproduce or update the committed artifacts.

### Step 8 — Generate plots

After results are exported, generate figures with:

```bash
PYTHONPATH=. python experiments/plot_results.py
```

Typical plot outputs include:

```text
outputs/plots/speedup_vs_k.png
outputs/plots/acceptance_vs_k.png
outputs/plots/speedup_vs_acceptance.png
outputs/plots/speedup_vs_cost_ratio.png
outputs/plots/energy_per_token_proxy.png
outputs/plots/slowdown_combined_realistic.png
```

### Step 9 — Recommended end-to-end workflow

For the cleanest reproduction path:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
PYTHONPATH=. python experiments/run_single.py
PYTHONPATH=. python experiments/run_grid.py
PYTHONPATH=. python experiments/plot_results.py
```

For a faster workflow, use the `demo-48-run-sweep` branch before running the commands above.

---

### Step 10 — Running Tests

For running tests : 

```bash
PYTHONPATH=. python -m pytest tests
```
Use Python 3.10–3.12.

---

## 7. Included / Expected Outputs and Plot Set

The repository includes generated output files and plots so that the results can be inspected without rerunning every experiment.

### CSV / JSON outputs

The generated CSV / JSON outputs include fields such as:

- prompt,
- category,
- max new tokens,
- mode,
- `k`,
- acceptance rate,
- speedup,
- rollback count,
- baseline fallback steps,
- wasted draft tokens,
- draft time,
- verify time,
- commit time,
- rollback penalty,
- pipeline utilization,
- stall rounds,
- backpressure events,
- verify bottleneck ratio,
- energy proxy,
- KV-cache overhead proxy,
- output match.

### Recommended / Included Plot Set

1. **Speedup vs speculation depth `k`**  
   Shows latency tradeoffs and diminishing returns.

2. **Acceptance rate vs `k`**  
   Shows how deeper speculation affects accepted work.

3. **Speedup vs acceptance rate**  
   Shows the strongest causal relationship behind speculation efficiency.

4. **Speedup vs draft/target cost ratio**  
   Shows why a cheap draft model matters.

5. **Energy-per-token proxy vs `k`**  
   Shows that the fastest setting is not always the most efficient one.

6. **Slowdown analysis plots**  
   Diagnose verification bottlenecks, backpressure, stall rounds, and wasted draft tokens.

---

## 8. Suggested Commands

### App

```bash
source .venv/bin/activate
PYTHONPATH=. streamlit run app.py
```

### Correctness check

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/validate_correctness.py
```

### Single run

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/run_single.py
```

### Model-family comparison

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/compare_model_families.py
```

### Algorithm comparison

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/compare_algorithms.py
```

### Grid sweep

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/run_grid.py
```

### Plot generation

```bash
source .venv/bin/activate
PYTHONPATH=. python experiments/plot_results.py
```

---

## 9. Expected Findings

Across the project, the main expected conclusions are:

- speculative decoding is **not always faster** than baseline,
- **acceptance rate** is the most important performance indicator,
- speculation depth `k` has an **optimal middle range**,
- very large `k` can cause diminishing returns because rollback and verification overhead increase,
- a **cheap draft model** is important for useful speedup,
- adaptive and hybrid control policies improve robustness,
- speedup alone is not enough; memory overhead and energy proxy should also be considered.

In one sentence:

> Speculative decoding outperforms baseline only when accepted speculative work is large enough to amortize verification, rollback, and control overhead.

---

## 10. Results Summary
The table below summarizes representative committed results from the original CPU prototype. In that implementation the baseline re-ran the full sequence on every token (no KV cache), so these speedups are relative to a no-cache baseline. For results against a cache-enabled baseline on an NVIDIA GPU, see [GPU Acceleration and KV Cache (CUDA)](#gpu-acceleration-and-kv-cache-cuda).


| Setup | Mode | k | Max Tokens | Acceptance Rate | Speedup | Rollbacks | Wasted Draft Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| distilgpt2 -> gpt2 | fixed | 2 | 32 | 0.5897 | 1.4 | 9 | 4 |
| distilgpt2 -> gpt2 | adaptive | 3 | 32 | 0.6 | 2.1 | 1 | 5 |
| distilgpt2 -> gpt2 | hybrid | 3 | 32 | 0.4117 | 3.6 | 2 | 9 |



---

## 11. Limitations

- The CPU grid sweep (Sections 6-10) uses the original decoder without a real KV cache; the KV-cached GPU path is benchmarked separately in `experiments/bench_gpu.py`.
- GPU results so far are from a single 4 GB laptop GPU and small models, where speculative decoding is roughly break-even.
- Some larger model families require more memory than a typical laptop provides.
- Gated models may require Hugging Face authentication and accepted license terms.
- CPU-only runs are supported but may be slower for larger sweeps.
- The full grid experiment can be time-consuming on CPU-only systems.


---

## 12. Troubleshooting

### `ModuleNotFoundError: No module named 'core'`

Run scripts from the project root with `PYTHONPATH=.`, for example:

```bash
PYTHONPATH=. python experiments/run_grid.py
```

### `python3.11: command not found`

Use the Python version installed on your system:

```bash
python3 --version
python3 -m venv .venv
```

### `.venv/bin/activate: no such file or directory`

The virtual environment has not been created yet. Run:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### `python: command not found`

Activate the virtual environment first:

```bash
source .venv/bin/activate
```

Then check:

```bash
python --version
```

### Hugging Face model download or authentication issues

Start with `distilgpt2` and `gpt2`. If you later use gated models, make sure your Hugging Face login and accepted terms are configured.

### Plot script cannot find result files

Run the grid experiment first:

```bash
PYTHONPATH=. python experiments/run_grid.py
```

Then regenerate plots:

```bash
PYTHONPATH=. python experiments/plot_results.py
```

Also confirm that result files exist under:

```text
outputs/results/
```

---

## 13. Reproducibility Statement

This repository is designed to be **functionally reproducible**:

- the decoding logic can be rerun,
- correctness checks can be repeated,
- the experiments can be reswept,
- the generated outputs are included,
- the plots are included,
- and the figures can be rebuilt from exported CSV data.

For grading or demo purposes, use the reduced branch:

```bash
git checkout demo-48-run-sweep
```

For complete evaluation, use:

```bash
git checkout main
```

The reduced branch is intended for quick verification. The full branch is intended for broader analysis.

---

## 14. Future Work

Possible extensions include:

- cycle-accurate architectural simulation,
- hardware-assisted rollback,
- explicit queue and backpressure modeling,
- real power and energy measurement,
- broader GPU-backed benchmark sweeps (profiling with Nsight Systems / Nsight Compute, larger GPUs),
- custom CUDA kernels for GEMM and fused attention,
- larger prompt sets,
- stronger draft-target model hierarchies,
- comparison against production inference runtimes.

---

## 15. References / Starting Points

Useful public references and systems related to this project include:

- [1] A. Vaswani et al., “Attention Is All You Need,” in Proc. NeurIPS, 2017.
- [2] N. Shazeer, “Fast Transformer Decoding: One Write-Head Is All You
Need,” arXiv:1911.02150, 2019.
- [3] M. Stern, N. Shazeer, and J. Uszkoreit, “Blockwise Parallel Decoding for
Deep Autoregressive Models,” in Proc. NeurIPS, 2018.
- [4] Y. Leviathan, M. Kalman, and Y. Matias, “Fast Inference from Transformers via Speculative Decoding,” in Proc. ICML, 2023.
- [5] C. Chen et al., “Accelerating Large Language Model Decoding with
Speculative Sampling,” arXiv:2302.01318, 2023.
- [6] X. Miao et al., “SpecInfer: Accelerating Generative Large Language
Model Serving with Tree-based Speculative Inference and Verification,”
in Proc. ASPLOS, 2024.
- [7] J. Zhang et al., “Draft & Verify: Lossless Large Language Model
Acceleration via Self-Speculative Decoding,” in Proc. ACL, 2024.
- [8] T. Cai et al., “MEDUSA: Simple LLM Inference Acceleration Framework
with Multiple Decoding Heads,” in Proc. ICML, 2024.

These references are useful for understanding:

- decoding control flow,
- verification strategy,
- scheduling,
- rollback behavior,
- memory handling,
- runtime design,
- and inference-system tradeoffs.

---

## 16. Authors

- Yanni Rohan Kommathoti
- Nikhil Peravali
- Rajiv Sai Charan Tirumalasetti