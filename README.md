# Qwen3-VL DGX Spark Benchmark

[Blog Link](https://shaunliew.hashnode.dev/running-qwen3-vl-on-dgx-spark-transformers-vs-vllm-vs-sglang)

Inference benchmarks for **Qwen3-VL-8B-Instruct** on NVIDIA DGX Spark across three serving frameworks: HuggingFace Transformers, vLLM, and SGLang. Same model, same dataset, same GPU. Only the serving stack changes. Startup, container pull, and model load are excluded; only post-ready inference is timed.

## Contents

- `baseline.py`: Transformers local GPU inference benchmark
- `vllm_baseline.py`: HTTP client for the vLLM OpenAI-compatible endpoint
- `sglang_baseline.py`: HTTP client for the SGLang OpenAI-compatible endpoint
- `mmmu_data/`: 20-sample MMMU validation subset (one per subject)
- `.env.example`: template for the local model path

## Prerequisites

- NVIDIA DGX Spark (tested on GB10, 128 GB unified memory)
- Docker with NVIDIA GPU support (`nvidia-docker` or Docker Engine >= 19.03)
- The `mmmu_data/` directory populated with MMMU samples (included in repo)
- Qwen3-VL-8B-Instruct weights pre-downloaded to a local cache directory

No host Python install is required. All scripts run inside the NVIDIA PyTorch container.

## Model

**[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)** is an 8-billion-parameter vision-language model. Weights are stored in native **BF16 (bfloat16)**, consuming roughly **17 GB of VRAM**.

| Format | Bits | ~VRAM for 8B | Notes |
|---|---|---|---|
| FP32 | 32 | ~32 GB | Full precision, rarely used for inference |
| FP16 | 16 | ~16 GB | Half precision, older models |
| **BF16** | **16** | **~17 GB** | Same memory as FP16, wider exponent range. The modern LLM standard. |

All three frameworks load the model in BF16 automatically when `dtype="auto"` is set (the default).

## Architecture: Three Containers, One Network

The benchmark uses three Docker containers sharing a single bridge network. The PyTorch container runs all scripts; the vLLM and SGLang containers serve the model over HTTP and are reachable by container name.

| Container | Image | Role | Port |
|---|---|---|---|
| `qwen3vl-dgx` | `nvcr.io/nvidia/pytorch:25.11-py3` | Runs all benchmark scripts | N/A |
| `vllm-server` | `nvcr.io/nvidia/vllm:26.01-py3` | Serves Qwen3-VL via OpenAI-compatible API | 8000 |
| `sglang-server` | `nvcr.io/nvidia/sglang:26.04-py3` | Serves Qwen3-VL via SGLang HTTP API | 30000 |

### Step 1: Create the Docker network

```bash
docker network create qwen3vl-benchmark-net
```

### Step 2: Start the PyTorch container

`sleep infinity` keeps it alive so you can `docker exec` into it any time.

```bash
docker run -d \
  --name qwen3vl-dgx \
  --gpus all \
  --network qwen3vl-benchmark-net \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v /media/shaun/workspace/qwen3vl-dgx-spark-benchmark:/workspace/qwen3vl-dgx-spark-benchmark \
  -v /media/shaun/workspace/model:/root/.cache/huggingface \
  -w /workspace/qwen3vl-dgx-spark-benchmark \
  nvcr.io/nvidia/pytorch:25.11-py3 \
  sleep infinity
```

Flag notes:
- `--gpus all`: exposes the DGX Spark GPU to the container
- `--network qwen3vl-benchmark-net`: joins the shared network
- `--ulimit memlock=-1 --ulimit stack=67108864`: required for CUDA/NCCL pinned memory
- First `-v`: mounts the repo so host edits are immediately visible inside
- Second `-v`: mounts the host HuggingFace cache so the pre-downloaded model snapshot is found
- `-w`: sets the working directory to the repo root

### Step 3: Install Python dependencies

One install covers all three scripts.

```bash
docker exec -it qwen3vl-dgx bash
pip install transformers "accelerate[torch]" python-dotenv requests
```

`transformers` and `accelerate` power `baseline.py`; `requests` is all the vLLM and SGLang clients need. `torch` ships with the NVIDIA PyTorch image.

## Running the Benchmarks

### Transformers Baseline

#### Configure the model path

`baseline.py` reads the local model snapshot path from `.env`. Run inside the PyTorch container:

```bash
docker exec -it qwen3vl-dgx bash
cp .env.example .env
```

Find your snapshot hash:

```bash
ls /root/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/
```

Edit `.env` to set:

```
LOCAL_MODEL_PATH=/root/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/<YOUR_SNAPSHOT_HASH>
```

Pass `--model-source hub` to download from HuggingFace at runtime instead.

#### Run

```bash
./baseline.py
./baseline.py --num-samples 5
./baseline.py --sample-index 3 --num-samples 4
./baseline.py --max-new-tokens 64
./baseline.py --output-file results/transformers_run_001.json
```

### vLLM Endpoint Benchmark

Start the vLLM server on the host, then run the client from inside the PyTorch container. Default endpoint: `http://vllm-server:8000/v1/chat/completions`

#### Start the vLLM server

The `-v` flag mounts the local model cache so vLLM reads the already-downloaded weights.

```bash
docker run -d \
  --name vllm-server \
  --gpus all \
  --network qwen3vl-benchmark-net \
  -p 8000:8000 \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v /media/shaun/workspace/model/hub:/root/.cache/huggingface/hub \
  nvcr.io/nvidia/vllm:26.01-py3 \
  vllm serve "Qwen/Qwen3-VL-8B-Instruct" \
  --gpu-memory-utilization 0.5
```

#### Wait for the server

```bash
until curl -sf http://localhost:8000/health > /dev/null; do
  echo "Waiting for vLLM server..."; sleep 5
done
echo "vLLM server is ready."
```

#### Run

```bash
./vllm_baseline.py
./vllm_baseline.py --endpoint http://vllm-server:8000/v1/chat/completions
./vllm_baseline.py --num-samples 5
./vllm_baseline.py --sample-index 3 --num-samples 4
./vllm_baseline.py --max-new-tokens 64
./vllm_baseline.py --output-file results/vllm_run_001.json
```

### SGLang Endpoint Benchmark

Same pattern as vLLM, using an OpenAI-compatible endpoint on port 30000.

> **⚠️ Use the 26.04 container or newer**
>
> The `26.02-py3` container (SGLang 0.5.8) crashes on Qwen3-VL on Blackwell GPUs with:
> ```
> RuntimeError: GET was unable to find an engine to execute this computation
> ```
> This is a cuDNN bug fixed in SGLang 0.5.10. Always use `nvcr.io/nvidia/sglang:26.04-py3` or newer.

#### Start the SGLang server

The `-v` flag mounts the local model cache so SGLang reads the already-downloaded weights.

```bash
docker run -d \
  --name sglang-server \
  --gpus all \
  --network qwen3vl-benchmark-net \
  -p 30000:30000 \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v /tmp:/tmp \
  -v /media/shaun/workspace/model/hub:/root/.cache/huggingface/hub \
  nvcr.io/nvidia/sglang:26.04-py3 \
  python3 -m sglang.launch_server \
  --model-path "Qwen/Qwen3-VL-8B-Instruct" \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.3 \
  --trust-remote-code \
  --tp 1
```

Flag notes:
- `--mem-fraction-static 0.3`: GPU memory fraction for KV cache. Use `0.3` when sharing the GPU with other containers; `0.5` if running SGLang alone.
- `--tp 1`: single GPU. Increase for multi-GPU tensor parallelism.
- No `--attention-backend` needed. SGLang auto-selects flashinfer.

#### Wait for the server

```bash
until curl -sf http://localhost:30000/health > /dev/null; do
  echo "Waiting for SGLang server..."; sleep 5
done
echo "SGLang server is ready."
```

#### Run

```bash
./sglang_baseline.py
./sglang_baseline.py --endpoint http://sglang-server:30000/v1/chat/completions
./sglang_baseline.py --num-samples 5
./sglang_baseline.py --sample-index 3 --num-samples 4
./sglang_baseline.py --max-new-tokens 64
./sglang_baseline.py --output-file results/sglang_run_001.json
```

## Output

Each script writes a JSON file with the run config, summary metrics, and per-sample results.

```json
{
  "config": {},
  "summary": {
    "framework": "vllm",
    "startup_time_excluded": true,
    "sample_count": 20,
    "success_count": 20,
    "error_count": 0,
    "mean_ttft_seconds": 1.06,
    "median_ttft_seconds": 0.15,
    "p95_ttft_seconds": 2.68,
    "mean_e2e_latency_seconds": 6.98,
    "mean_tpot_seconds": 0.074,
    "aggregate_output_tokens_per_second": 11.71
  },
  "samples": []
}
```

Default result files:

```
results/transformers_baseline_results.json
results/vllm_endpoint_results.json
results/sglang_endpoint_results.json
```

## Metrics Reference

| Metric | Meaning |
|---|---|
| `ttft_seconds` | Wall time from request start to first streamed token |
| `ttst_seconds` | Wall time to second token; exposes decode pipeline warmup |
| `e2e_latency_seconds` | Total wall time from request start to final token |
| `tpot_seconds` | Time per output token after the first: `(e2e - ttft) / (output_tokens - 1)` |
| `output_tokens_per_second` | Decode throughput for a single request |
| `request_throughput_rps` | Completed requests per second across the full run |
| `aggregate_output_tokens_per_second` | Total tokens generated divided by total wall time across all samples |
| `mean` / `median` / `p95` | Average, typical, and 95th-percentile (practical worst-case) values |
| `success_count` / `error_count` | Samples completed successfully vs failed |

## Results

20-sample MMMU subset, DGX Spark GB10, sequential requests, `max_new_tokens=128`. Startup and model load excluded.

| Metric | Transformers | vLLM | SGLang |
|---|---|---|---|
| Total wall time | 1029.1s (~17 min) | 139.7s | 138.5s |
| Aggregate throughput | 1.75 tok/s | 11.71 tok/s | 12.25 tok/s |
| Per-request throughput | 2.05 tok/s | 14.4 tok/s | 14.6 tok/s |
| Mean TTFT | 1.58s | 1.06s | 0.83s |
| Median TTFT | 0.71s | 0.15s | 0.24s |
| p95 TTFT | 7.64s | 2.68s | 3.21s |
| Mean end-to-end latency | 51.4s | 6.98s | 6.92s |
| TPOT (time per output token) | 0.599s | 0.074s | 0.073s |

vLLM and SGLang are ~7x faster than Transformers on throughput and ~8x faster on TPOT. The two serving frameworks are within 5% of each other. Both implement continuous batching and CUDA graph capture; vLLM uses PagedAttention for KV cache management, SGLang builds on the same paged layout but adds RadixAttention for automatic prefix reuse across requests. The Transformers result reflects running with vLLM and SGLang containers active on the same GPU (memory pressure); an isolated Transformers run produces ~9.9 tok/s.

## Which Framework Should I Use?

| Goal | Recommendation |
|---|---|
| Prototyping / single-user | Transformers (zero setup, runs in Python) |
| Production HTTP endpoint | vLLM or SGLang (optimised serving, OpenAI-compatible API) |
| Not sure | Start with Transformers, switch when you need an endpoint |

vLLM and SGLang both expose the same OpenAI-compatible API, so switching between them is a one-line endpoint URL change.
