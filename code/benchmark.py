"""Measure scheduling and cache policies on one TinyLlama model."""

import argparse
import hashlib
import json
import math
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from zoneinfo import ZoneInfo

import torch
import transformers

from compressed_server import Runner
from scheduler import run_burst

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
SEED = 42
SETTINGS = (4, 12, 28)
BUDGET = 64
CHUNK = 64
MAX_NEW_TOKENS = 32
SYSTEMS = (
    ("dense_fcfs", "Dense FCFS", "serial", "none",
     "Run each request to completion with full-precision KV.", "Uncompressed reference."),
    ("sliding_window", "Sliding window", "serial", "window",
     "Keep the newest 64 positions per layer after attention.", "Recency-based KV eviction."),
    ("attention_importance", "Attention importance", "serial", "importance",
     "Keep the newest position and the 63 highest-scoring retained positions per layer.",
     "Heavy-hitter-style eviction with persistent attention scores."),
    ("int8_kv", "INT8 KV", "serial", "quant",
     "Keep every position as INT8 K/V vectors with separate FP32 scales.",
     "Storage quantization with dequantization before decode attention."),
    ("full_prefill", "Full-prefill control", "full-prefill", "none",
     "Run ready decode steps, then dispatch one complete pending prefill.",
     "Decode-first schedule with an indivisible prefill, used to isolate the effect of chunking."),
    ("chunked_prefill", "64-token chunked prefill", "chunked-prefill", "none",
     "Run ready decode steps, then dispatch up to 64 tokens of a pending prefill.",
     "Sarathi-inspired prefill splitting and decode-first interleaving using separate forwards."),
)


def prompt_for(repeats):
    """A synthetic prompt family, with the facts near the beginning."""
    return (
        "Remember these facts: the museum access code is ORCHID-742, and the museum is in Quito. "
        + "Visitors can see paintings, sculptures, and historical objects in the exhibition rooms. " * repeats
        + "Using the facts at the beginning, give the museum access code and city. Answer in one short sentence."
    )


def percentile(values, fraction):
    """Linear interpolation between adjacent ranks."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * fraction
    lower, upper = math.floor(rank), math.ceil(rank)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def summarize(system_id, case_id, rep, clients):
    all_gaps = []
    for client in clients:
        times = client["token_times_ms"]
        gaps = [right - left for left, right in zip(times, times[1:])]
        all_gaps.extend(gaps)
        client.update(
            ttft_ms=times[0] - client["arrival_ms"],
            tbt_ms_p50=median(gaps) if gaps else None,
            tbt_ms_mean=mean(gaps) if gaps else None,
            tbt_ms_p95=percentile(gaps, 0.95),
            tbt_ms_max=max(gaps, default=None),
        )
    ttft = [client["ttft_ms"] for client in clients]
    tbt = [client["tbt_ms_p50"] for client in clients]
    valid_tbt = [value for value in tbt if value is not None]
    prompt_lengths = [client["prompt_tokens"] for client in clients]
    return {
        "system_id": system_id,
        "case_id": case_id,
        "rep": rep,
        "prompt_tokens": max(prompt_lengths),
        "prompt_tokens_samples": prompt_lengths,
        "concurrency": len(clients),
        "arrival_offsets_ms": [client["arrival_ms"] for client in clients],
        "ttft_ms": median(ttft),
        "ttft_ms_p95": percentile(ttft, 0.95),
        "ttft_ms_max": max(ttft),
        "ttft_ms_samples": ttft,
        "tbt_ms_p50": median(valid_tbt) if valid_tbt else None,
        "tbt_ms_mean": mean(all_gaps) if all_gaps else None,
        "tbt_ms_p95": percentile(all_gaps, 0.95),
        "tbt_ms_max": max(all_gaps, default=None),
        "tbt_ms_samples": tbt,
        "tbt_ms_mean_samples": [client["tbt_ms_mean"] for client in clients],
        "tbt_ms_p95_samples": [client["tbt_ms_p95"] for client in clients],
        "kv_bytes": max(client["kv_bytes"] for client in clients),
        "kv_bytes_samples": [client["kv_bytes"] for client in clients],
        "kv_seq_len": max(client["kv_seq_len"] for client in clients),
        "kv_seq_len_samples": [client["kv_seq_len"] for client in clients],
        "new_tokens": sum(client["new_tokens"] for client in clients),
        "clients": clients,
    }


def run_case(runner, system, prompt_repeats):
    return run_burst(
        runner, [prompt_for(count) for count in prompt_repeats], strategy=system[2],
        compression=system[3], budget=BUDGET, max_tokens=MAX_NEW_TOKENS, chunk_size=CHUNK,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/measurements.json"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default=MODEL, help="Hugging Face model ID or local TinyLlama snapshot")
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if args.reps < 2:
        parser.error("at least two measured repetitions per cell are required")

    started = datetime.now(timezone.utc)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    runner = Runner(args.model, args.device)
    actual_lengths = [runner.encode(prompt_for(count)).shape[1] for count in SETTINGS]
    device = torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor() or "CPU"
    model_id = MODEL if args.model == MODEL or "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0" in args.model else args.model
    cases = [("single", (count,), SYSTEMS) for count in SETTINGS]
    cases.append(("mixed", (SETTINGS[0], SETTINGS[-1]), SYSTEMS))
    result = {
        "meta": {
            "name": "Forrest Zhu", "github": "forrzhu",
            "date": started.astimezone(ZoneInfo("America/New_York")).date().isoformat(),
            "title": "Chunked Prefill Benchmark",
            "model": model_id, "device": device,
            "repo_url": "https://github.com/forrzhu/chunked-prefill-benchmark",
        },
        "source": {
            "harness": "code/benchmark.py",
            "json_file": "results/measurements.json",
            "started": started.isoformat(),
            "environment": {
                "python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "device": args.device,
                "device_name": device, "cuda": torch.version.cuda,
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "dtype": str(runner.dtype), "model_argument": args.model,
                "model_revision": getattr(runner.model.config, "_commit_hash", None)
                or (Path(args.model).name if Path(args.model).parent.name == "snapshots" else None),
                "layers": runner.nlayers, "kv_heads": runner.nkv, "head_dim": runner.d,
                "dense_element_bytes": torch.empty((), dtype=runner.dtype).element_size(),
            },
            "source_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (Path(__file__).resolve().with_name(name) for name in (
                    "benchmark.py", "scheduler.py", "compressed_server.py"
                ))
            },
            "workload": {
                "prompt_token_targets": actual_lengths,
                "prompt_repeats": list(SETTINGS),
                "prompts": [prompt_for(count) for count in SETTINGS],
                "prompt_ids_sha256": [
                    hashlib.sha256(json.dumps(runner.encode(prompt_for(count)).tolist()[0]).encode()).hexdigest()
                    for count in SETTINGS
                ],
                "mixed_prompt_tokens": [actual_lengths[0], actual_lengths[-1]],
                "concurrency_grid": [1, 2], "reps_per_cell": args.reps, "warmup_runs": 1,
                "max_new_tokens": MAX_NEW_TOKENS, "cache_budget": BUDGET, "chunk_size": CHUNK,
                "seed": SEED, "template": "TinyLlama apply_chat_template, one user message, add_generation_prompt=True",
                "notes": "Greedy decoding with EOS and role-tag stops. Both mixed clients arrive at time zero; the short request is enqueued first.",
            },
        },
        "systems": [
            {"id": ident, "label": label, "family": "cache" if strategy == "serial" else "scheduling", "strategy": strategy,
             "compression": compression, "description": description, "novelty": novelty}
            for ident, label, strategy, compression, description, novelty in SYSTEMS
        ],
        "runs": [],
        "plot": {"filter": {"concurrency": 1}, "metric": "ttft_ms", "aggregate": "median"},
        "boxplot": {"default_concurrency": 2, "metric": "ttft_ms", "samples_field": "ttft_ms_samples"},
    }

    for case_id, prompt_repeats, systems in cases:
        for system in systems:
            run_case(runner, system, prompt_repeats)
        print(f"Warmed {case_id} {prompt_repeats}: {len(systems)} modes", flush=True)

    for rep in range(args.reps):
        for case_id, prompt_repeats, systems in cases:
            offset = rep % len(systems)
            if len(systems) == 6:
                offset = (2 * rep) % len(systems)
            for system in systems[offset:] + systems[:offset]:
                clients = run_case(runner, system, prompt_repeats)
                row = summarize(system[0], case_id, rep, clients)
                result["runs"].append(row)
                print(f"{case_id:6} {row['prompt_tokens']:3} r{rep} {system[0]:16} "
                      f"TTFT {row['ttft_ms']:.2f} ms · {row['new_tokens']} new tokens", flush=True)
    result["source"]["finished"] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Wrote {len(result['runs'])} measured rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
