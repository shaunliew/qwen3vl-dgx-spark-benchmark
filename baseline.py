#!/usr/bin/env python3
"""Transformers baseline benchmark for Qwen3-VL on a tiny MMMU subset.

Run the full dataset:
    ./baseline.py

Run a quick 5-sample test:
    ./baseline.py --num-samples 5

Load the model from HuggingFace Hub instead of a local snapshot:
    ./baseline.py --model-source hub
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

# Heavy imports (torch + transformers) are deferred to main() so that
# running --help doesn't trigger the slow model-library startup.

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
PROMPT = "Describe the image and answer the question briefly."


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-source", choices=["local", "hub"], default="local",
                        help="'local' reads LOCAL_MODEL_PATH from .env; 'hub' downloads from HuggingFace")
    parser.add_argument("--dataset-path", type=Path, default=Path("mmmu_data/samples.jsonl"))
    parser.add_argument("--sample-index", type=int, default=0, help="First sample to run (0-based)")
    parser.add_argument("--num-samples", type=int, default=None, help="How many samples to run (default: all)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output-file", type=Path, default=Path("results/transformers_baseline_results.json"))
    parser.add_argument("--cache-dir", default=os.getenv("HF_HOME", "/root/.cache/huggingface"))
    parser.add_argument("--no-flash-attn", action="store_true", help="Disable flash_attention_2 (fallback to eager)")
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
            # Resolve the image path relative to the JSONL file's parent directory.
            "image": str(path.parent / item["image_paths"][0]),
            "question": item.get("question", ""),
        })
    return samples


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def resolve_model_source(args):
    """Return (model_path_or_id, extra_kwargs) based on --model-source."""
    if args.model_source == "hub":
        # No extra kwargs needed — transformers will download from HuggingFace.
        return MODEL_ID, {}

    # For local snapshots, LOCAL_MODEL_PATH must be set in .env.
    # local_files_only=True prevents any accidental network calls.
    local_path = os.environ["LOCAL_MODEL_PATH"]
    return local_path, {"local_files_only": True}


# ---------------------------------------------------------------------------
# Token-level timing streamer
# ---------------------------------------------------------------------------

def make_token_timer(BaseStreamer):
    """Return a BaseStreamer subclass that timestamps each generated token.

    We define TokenTimer inside this function rather than at module level because BaseStreamer is only importable after transformers loads inside main(). This lazy-import pattern keeps --help instant and avoids the 10-second torch startup penalty.

    We define this class here (rather than at module level) because
    BaseStreamer is only available after transformers is imported inside main().

    How it works:
    - model.generate() calls put() once per generated token batch.
    - We skip the first put() call because Transformers echoes the *input*
      tokens through the streamer before the generated ones arrive.
    - Each subsequent put() records time.perf_counter() so we can compute
      TTFT (time to first token) and decode speed.
    """

    class TokenTimer(BaseStreamer):
        def __init__(self):
            self.skip_prompt = True  # Ignore the echoed input tokens on the first call
            self.token_times = []   # Wall-clock timestamp for each generated token

        def put(self, value):
            if self.skip_prompt:
                self.skip_prompt = False
                return
            # value is a tensor; count how many tokens arrived in this batch
            count = int(value.numel()) if hasattr(value, "numel") else len(value)
            self.token_times.extend([time.perf_counter()] * count)

        def end(self):
            pass  # Required by the BaseStreamer interface; nothing to do here

    return TokenTimer()


# ---------------------------------------------------------------------------
# Message formatting
# ---------------------------------------------------------------------------

def make_messages(sample):
    """Build the chat message list for this image+question sample."""
    prompt = f"{PROMPT}\n\nQuestion: {sample['question']}".strip()
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image"]},
                {"type": "text", "text": prompt},
            ],
        }
    ]


# ---------------------------------------------------------------------------
# Per-sample inference + timing
# ---------------------------------------------------------------------------

def run_sample(sample, model, processor, max_new_tokens, torch, BaseStreamer):
    """Run one inference pass and return timing metrics.

    Timing scope: from right before model.generate() to right after.
    Model load time and container startup are intentionally excluded.
    """
    # Tokenise the chat message (including the image) into model inputs.
    inputs = processor.apply_chat_template(
        make_messages(sample),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    # GPU kernels are asynchronous — cuda.synchronize() ensures all pending GPU
    # work is finished before we start the clock, so timing isn't off by whatever
    # was still running from a previous operation.
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    timer = make_token_timer(BaseStreamer)
    start = time.perf_counter()

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        streamer=timer,  # timer.put() is called for each token batch as it's generated
    )

    # Synchronize again so end time is wall-clock after GPU is fully done.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter()

    # model.generate() returns the full sequence: [prompt tokens] + [generated tokens].
    # We slice off the prompt tokens so we only decode the generated text.
    prompt_len = len(inputs.input_ids[0])
    generated_ids = generated_ids[0][prompt_len:]
    output = processor.decode(generated_ids, skip_special_tokens=True)
    generated_tokens = int(generated_ids.numel())

    # Compute timing metrics from the per-token timestamps recorded by the streamer.
    token_times = timer.token_times
    ttft = token_times[0] - start if token_times else None  # Time to First Token: wall time from request start to first generated token
    ttst = token_times[1] - start if len(token_times) > 1 else None  # Time to Second Token: wall time from request start to second generated token
    e2e = end - start
    # Decode time = from first token to end; excludes prefill (image encoding + prompt processing).
    decode_time = end - token_times[0] if token_times else e2e
    # TPOT = decode time divided by (tokens - 1) because the first token is already counted in TTFT.
    tpot = decode_time / (generated_tokens - 1) if generated_tokens > 1 else None
    output_tps = generated_tokens / decode_time if decode_time > 0 else None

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
        "output": output,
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
        "framework": "transformers",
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
    load_dotenv()  # Load LOCAL_MODEL_PATH from .env
    args = parse_args()

    # Import heavy libraries here so --help is instant (no waiting for torch to load).
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from transformers.generation.streamers import BaseStreamer

    source, extra_kwargs = resolve_model_source(args)
    samples = load_samples(args.dataset_path, args.sample_index, args.num_samples)

    # Load the model in bfloat16 (half-precision) to reduce GPU memory usage.
    # device_map="auto" spreads the model across available GPUs automatically.
    model_kwargs = {
        "torch_dtype": torch.bfloat16,  # bfloat16 = 16-bit brain float: half the memory of float32 with negligible precision loss for inference
        "device_map": "auto",
        "cache_dir": args.cache_dir,
        **extra_kwargs,
    }
    if not args.no_flash_attn:
        # flash_attention_2 is a faster attention implementation; requires compatible GPU.
        model_kwargs["attn_implementation"] = "flash_attention_2"

    print(f"Loading model from: {source}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(source, **model_kwargs)
    processor = AutoProcessor.from_pretrained(source, cache_dir=args.cache_dir, **extra_kwargs)

    results = []
    print(f"\nRunning {len(samples)} sample(s) with Transformers...")
    benchmark_start = time.perf_counter()

    for i, sample in enumerate(samples, start=1):
        print(f"  [{i}/{len(samples)}] {sample['id']}")
        try:
            results.append(run_sample(sample, model, processor, args.max_new_tokens, torch, BaseStreamer))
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
