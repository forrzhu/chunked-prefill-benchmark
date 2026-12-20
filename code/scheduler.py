"""Run a burst on TinyLlama with serial, full, or chunked prefill scheduling.

Interleaved strategies give each decoding request one step, then run one
prefill work item. The work items are separate model calls on one device.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
import time

import torch

from compressed_server import CompressedCache, Runner


STRATEGIES = ('serial', 'full-prefill', 'chunked-prefill')
COMPRESSIONS = ('none', 'window', 'importance', 'quant')


@dataclass
class Request:
    request_id: int
    ids: torch.Tensor
    cache: CompressedCache
    offset: int = 0
    token: torch.Tensor | None = None
    generated_ids: list[int] = field(default_factory=list)
    token_times_ms: list[float] = field(default_factory=list)
    prefill_events: list[dict] = field(default_factory=list)
    stop_reason: str | None = None

    @property
    def prompt_tokens(self) -> int:
        return self.ids.shape[1]


@torch.inference_mode()
def run_burst(
    runner: Runner,
    prompts: list[str],
    *,
    strategy: str = 'serial',
    compression: str = 'none',
    budget: int = 64,
    max_tokens: int = 32,
    chunk_size: int = 64,
) -> list[dict]:
    """Return traces in request arrival order, with all timestamps in burst-relative ms.

    Requests arrive simultaneously in list order after tokenization. The single
    worker records a token after model execution and host materialization.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f'unknown strategy: {strategy}')
    if strategy != 'serial' and compression != 'none':
        raise ValueError('interleaved strategies require dense KV')
    if max_tokens < 1 or chunk_size < 1 or budget < 1:
        raise ValueError('max_tokens, chunk_size, and budget must be positive')
    if not prompts or any(not prompt.strip() for prompt in prompts):
        raise ValueError('provide one or more nonempty prompts')

    requests = [
        Request(i, runner.encode(prompt), CompressedCache(compression, budget))
        for i, prompt in enumerate(prompts)
    ]
    results = {}
    device = torch.device(runner.device)

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elif device.type == 'mps':
            torch.mps.synchronize()

    synchronize()
    burst_start = time.perf_counter()

    def now_ms():
        return (time.perf_counter() - burst_start) * 1000

    def emit(request, logits):
        request.token = logits.argmax(dim=-1, keepdim=True)
        synchronize()
        token_id = request.token.item()
        request.token_times_ms.append(now_ms())
        request.generated_ids.append(token_id)

        # Preserve the same stop order as the dense reference, including the final emitted token.
        text = runner.tokenizer.decode(request.generated_ids, skip_special_tokens=False)
        if token_id == runner.tokenizer.eos_token_id:
            request.stop_reason = 'eos'
        elif '<|user|>' in text or '<|system|>' in text:
            request.stop_reason = 'role_tag'
        elif len(request.generated_ids) == max_tokens:
            request.stop_reason = 'max_tokens'

        if request.stop_reason is None:
            return

        stats = request.cache.stats()
        # The last selected token never enters a forward pass.
        consumed = request.prompt_tokens + len(request.generated_ids) - 1
        retained = min(consumed, budget) if compression in ('window', 'importance') else consumed
        if stats['retained_tokens'] != [retained] * runner.nlayers:
            raise RuntimeError(f'inconsistent retained KV lengths: {stats["retained_tokens"]}')
        results[request.request_id] = {
            'request_id': request.request_id,
            'arrival_ms': 0.0,
            'prompt_tokens': request.prompt_tokens,
            'generated_ids': request.generated_ids,
            'new_tokens': len(request.generated_ids),
            'stop_reason': request.stop_reason,
            'token_times_ms': request.token_times_ms,
            'prefill_chunks': [event['tokens'] for event in request.prefill_events],
            'prefill_events': request.prefill_events,
            'kv_bytes': stats['cache_total_bytes'],
            'kv_seq_len': retained,
            'final_cache': stats,
        }
        request.cache.layers.clear()

    def prefill(request):
        start_pos = request.offset
        end_pos = request.prompt_tokens
        if strategy == 'chunked-prefill':
            end_pos = min(start_pos + chunk_size, end_pos)
        start_ms = now_ms()
        logits = runner.forward(request.ids[:, start_pos:end_pos], start_pos, request.cache, prefill=True)
        synchronize()
        request.offset = end_pos
        request.prefill_events.append({
            'start_pos': start_pos,
            'tokens': end_pos - start_pos,
            'start_ms': start_ms,
            'end_ms': now_ms(),
        })
        if end_pos == request.prompt_tokens:
            emit(request, logits)

    def decode(request):
        pos = request.prompt_tokens + len(request.generated_ids) - 1
        emit(request, runner.forward(request.token, pos, request.cache))

    if strategy == 'serial':
        for request in requests:
            prefill(request)
            while request.stop_reason is None:
                decode(request)
    else:
        waiting = deque(requests)
        ready = []
        while waiting or ready:
            for request in ready:
                decode(request)
            ready = [request for request in ready if request.stop_reason is None]
            if waiting:
                request = waiting[0]
                prefill(request)
                if request.offset == request.prompt_tokens:
                    waiting.popleft()
                    if request.stop_reason is None:
                        ready.append(request)

    return [results[request.request_id] for request in requests]


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strategy', choices=STRATEGIES, default='serial')
    parser.add_argument('--compression', choices=COMPRESSIONS, default='none')
    parser.add_argument('--prompt', action='append', required=True, help='Repeat for simultaneous clients.')
    parser.add_argument('--chunk-size', type=int, default=64)
    parser.add_argument('--cache-budget', type=int, default=64)
    parser.add_argument('--max-tokens', type=int, default=32)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--model', default='TinyLlama/TinyLlama-1.1B-Chat-v1.0')
    args = parser.parse_args()
    traces = run_burst(
        Runner(args.model, args.device), args.prompt,
        strategy=args.strategy, compression=args.compression, budget=args.cache_budget,
        max_tokens=args.max_tokens, chunk_size=args.chunk_size,
    )
    print(json.dumps(traces, indent=2, allow_nan=False))


if __name__ == '__main__':
    cli()
