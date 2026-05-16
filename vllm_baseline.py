#!/usr/bin/env python3
"""HTTP client benchmark for a deployed vLLM OpenAI-compatible endpoint.

vLLM is an inference server that runs the model in a separate Docker container and exposes an OpenAI-compatible HTTP API. This script is a thin client — it sends requests to the running server and records timing metrics. You never load the model in this script.

Start the vLLM server separately (e.g. via the DGX Spark Docker workflow),
then run this script against it:

    ./vllm_baseline.py
    ./vllm_baseline.py --num-samples 5
    ./vllm_baseline.py --endpoint http://vllm-server:8000/v1/chat/completions
"""

import argparse
import base64
import json
import mimetypes
import statistics
import time
from pathlib import Path

import requests


MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
PROMPT = "Describe the image and answer the question briefly."


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    # Default uses the Docker container name "vllm-server" as the hostname.
    # Docker internal DNS resolves container names when both containers share the same bridge network.
    # If running this script outside Docker, replace vllm-server with localhost or the server IP.
    parser.add_argument("--endpoint", default="http://vllm-server:8000/v1/chat/completions")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--dataset-path", type=Path, default=Path("mmmu_data/samples.jsonl"))
    parser.add_argument("--sample-index", type=int, default=0, help="First sample to run (0-based)")
    parser.add_argument("--num-samples", type=int, default=None, help="How many samples to run (default: all)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output-file", type=Path, default=Path("results/vllm_endpoint_results.json"))
    parser.add_argument("--timeout", type=float, default=300, help="Per-request HTTP timeout in seconds")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_samples(path, start, count):
    """Read JSONL and return a list of {id, image, question} dicts."""
    rows = path.read_text(encoding="utf-8").splitlines()
    rows = rows[start:] if count is None else rows[start : start + count]

    samples = []
    for row in rows:
        item = json.loads(row)
        samples.append({
            "id": item["id"],
            # Keep image as a Path so image_data_url() can read the file bytes.
            "image": path.parent / item["image_paths"][0],
            "question": item.get("question", ""),
        })
    return samples


# ---------------------------------------------------------------------------
# Image encoding
# ---------------------------------------------------------------------------

def image_data_url(path):
    """Encode a local image file as a base64 data URL for the API payload.

    vLLM's OpenAI-compatible endpoint accepts images as data URLs:
    "data:<mime_type>;base64,<base64_encoded_bytes>"
    This avoids any need for a separate image hosting server.
    """
    mime_type = mimetypes.guess_type(path)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


# ---------------------------------------------------------------------------
# Request payload builder
# ---------------------------------------------------------------------------

def make_payload(sample, args):
    """Build the OpenAI chat-completion request body for one sample."""
    prompt = f"{PROMPT}\n\nQuestion: {sample['question']}".strip()
    return {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url(sample["image"])},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": args.max_new_tokens,
        "temperature": 0,   # Deterministic output for reproducible benchmarks
        # stream=True enables Server-Sent Events (SSE): the server sends tokens one by one as they are generated.
        # This lets us record TTFT from the first arriving chunk rather than waiting for the full response.
        "stream": True,
        # include_usage tells vLLM to append token-count info to the final stream event.
        # run_sample reads completion_tokens from that event to compute TPOT and TPS.
        # Without this flag, generated_tokens stays None and those metrics won't appear.
        "stream_options": {"include_usage": True},
    }


# ---------------------------------------------------------------------------
# Per-sample inference + timing
# ---------------------------------------------------------------------------

def run_sample(sample, args):
    """Send one request to the vLLM endpoint and return timing metrics.

    Timing scope: from when the HTTP request is sent to when the last byte arrives.
    Docker startup and model loading are intentionally excluded.

    vLLM uses Server-Sent Events (SSE) for streaming. Each streamed line looks like:
        data: {"choices": [{"delta": {"content": "Hello"}}]}
    The final line carries usage stats (token counts) if stream_options.include_usage=True.
    """
    start = time.perf_counter()
    first_token_time = None
    second_token_time = None
    output_parts = []
    generated_tokens = None

    response = requests.post(
        args.endpoint,
        json=make_payload(sample, args),
        stream=True,
        timeout=args.timeout,
    )
    response.raise_for_status()

    # Parse the SSE stream line by line.
    # decode_unicode=True converts bytes to str; without it, startswith("data: ") would fail.
    for line in response.iter_lines(decode_unicode=True):
        # SSE lines that carry data start with "data: "; blank lines are heartbeats.
        if not line or not line.startswith("data: "):
            continue

        data = line.removeprefix("data: ").strip()
        if data == "[DONE]":
            continue  # vLLM sends "[DONE]" as the final sentinel line

        event = json.loads(data)

        # The final event carries token counts (only present because include_usage=True).
        usage = event.get("usage")
        if usage and usage.get("completion_tokens") is not None:
            generated_tokens = usage["completion_tokens"]

        choices = event.get("choices") or []
        if not choices:
            continue  # Some events (e.g. role announcements) have no choices

        # Split into two lines so each guard is readable on its own:
        # delta may be absent or None on non-content events (e.g. finish_reason events).
        delta = choices[0].get("delta") or {}
        text = delta.get("content") or ""
        if not text:
            continue  # Skip events that carry metadata but no generated text

        now = time.perf_counter()
        if first_token_time is None:
            first_token_time = now
        elif second_token_time is None:
            second_token_time = now
        output_parts.append(text)

    end = time.perf_counter()

    ttft = first_token_time - start if first_token_time else None
    ttst = second_token_time - start if second_token_time else None
    e2e = end - start
    # Decode time starts at the first token, so it excludes prefill (image encoding + prompt).
    decode_time = end - first_token_time if first_token_time else e2e
    # TPOT = decode time divided by (tokens - 1); the first token is already captured by TTFT.
    tpot = (
        decode_time / (generated_tokens - 1)
        if generated_tokens is not None and generated_tokens > 1
        else None
    )
    output_tps = (
        generated_tokens / decode_time
        if generated_tokens is not None and decode_time > 0
        else None
    )

    return {
        "sample_id": sample["id"],
        "success": True,
        "error": None,
        "ttft_seconds": round(ttft, 4) if ttft is not None else None,
        "ttst_seconds": round(ttst, 4) if ttst is not None else None,
        "e2e_latency_seconds": round(e2e, 4),
        "tpot_seconds": round(tpot, 4) if tpot is not None else None,
        "output_tokens_per_second": round(output_tps, 4) if output_tps is not None else None,
        "generated_tokens": generated_tokens,
        "output": "".join(output_parts),
    }


# ---------------------------------------------------------------------------
# Aggregated metrics
# ---------------------------------------------------------------------------

def summarize(results, seconds, max_new_tokens):
    """Compute summary statistics over all successful samples."""
    ok = [r for r in results if r["success"]]
    total_tokens = sum(r.get("generated_tokens") or 0 for r in ok)

    # Helper: extract non-None values for a metric key across all successful samples.
    def values(key):
        return [r[key] for r in ok if r.get(key) is not None]

    def mean(vals):
        return round(sum(vals) / len(vals), 4) if vals else None

    def p95(vals):
        if not vals:
            return None
        sorted_vals = sorted(vals)
        # p95: 95% of requests finished faster than this value — a better worst-case estimate than max
        return round(sorted_vals[round((len(sorted_vals) - 1) * 0.95)], 4)

    return {
        "framework": "vllm",
        "mode": "deployed_endpoint",
        "model_id": MODEL_ID,
        "startup_time_excluded": True,
        "sample_count": len(results),
        "success_count": len(ok),
        "error_count": len(results) - len(ok),
        "benchmark_wall_time_seconds": round(seconds, 4),
        "request_throughput_rps": round(len(ok) / seconds, 4) if seconds > 0 else None,
        "aggregate_output_tokens_per_second": round(total_tokens / seconds, 4) if seconds > 0 else None,
        "mean_ttft_seconds": mean(values("ttft_seconds")),
        "median_ttft_seconds": round(statistics.median(values("ttft_seconds")), 4) if values("ttft_seconds") else None,
        "p95_ttft_seconds": p95(values("ttft_seconds")),
        "mean_e2e_latency_seconds": mean(values("e2e_latency_seconds")),
        "median_e2e_latency_seconds": round(statistics.median(values("e2e_latency_seconds")), 4) if values("e2e_latency_seconds") else None,
        "p95_e2e_latency_seconds": p95(values("e2e_latency_seconds")),
        "mean_tpot_seconds": mean(values("tpot_seconds")),
        "mean_output_tokens_per_second_per_request": mean(values("output_tokens_per_second")),
        "total_generated_tokens": total_tokens,
        "max_new_tokens": max_new_tokens,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    samples = load_samples(args.dataset_path, args.sample_index, args.num_samples)

    results = []
    print(f"\nRunning {len(samples)} sample(s) against {args.endpoint}...")
    benchmark_start = time.perf_counter()

    for i, sample in enumerate(samples, start=1):
        print(f"  [{i}/{len(samples)}] {sample['id']}")
        try:
            results.append(run_sample(sample, args))
        except Exception as error:
            results.append({
                "sample_id": sample["id"],
                "success": False,
                "error": f"{type(error).__name__}: {error}",
                "output": None,
            })

    benchmark_seconds = time.perf_counter() - benchmark_start
    summary = summarize(results, benchmark_seconds, args.max_new_tokens)

    # Save config + summary + per-sample results to a JSON file.
    payload = {
        "config": vars(args) | {"dataset_path": str(args.dataset_path), "output_file": str(args.output_file)},
        "summary": summary,
        "samples": results,
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== Summary Metrics ===")
    print(json.dumps(summary, indent=2))
    print(f"\nFull results saved to: {args.output_file}")


if __name__ == "__main__":
    main()
