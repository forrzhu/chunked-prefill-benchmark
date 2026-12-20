"""Validate the benchmark and recompute metrics from saved traces."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median


SYSTEMS = {
    'dense_fcfs': 'none',
    'sliding_window': 'window',
    'attention_importance': 'importance',
    'int8_kv': 'quant',
    'full_prefill': 'none',
    'chunked_prefill': 'none',
}
PROMPT_LENGTHS = (135, 279, 567)
# SHA-256 of the reference prompts, in length order.
PROMPT_HASHES = [
    '36487cdeddbb068bd96cbdb65a21cb2e3ff316408d55800d4e7c223000a5d215',
    'c4107d6fd29a94bc69de48dbe61ad526be762159d45aa07c96266def1bbde898',
    'b51b1f29c3e3f488aad84a38f0cf599620c8c38dc59635046fd0807dad41d202',
]
CHUNK_SIZE = 64
BUDGET = 64
MAX_NEW_TOKENS = 32
LAYERS, KV_HEADS, HEAD_DIM = 22, 4, 64
MODEL = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'


def require(condition, context, message):
    if not condition:
        raise ValueError(f'{context}: {message}')


def equal(actual, expected, context, name):
    require(actual == expected, context, f'{name} = {actual!r}, expected {expected!r}')


def check_ms(value, context, name):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            context, f'{name} must be a nonnegative finite duration or timestamp')


def close(actual, expected, context, name):
    if expected is None:
        equal(actual, None, context, name)
        return
    check_ms(actual, context, name)
    require(math.isclose(actual, expected, abs_tol=0.001, rel_tol=1e-9), context,
            f'{name} = {actual!r}, expected {expected:.6f} ms')


def p95(samples):
    ordered = sorted(samples)
    rank = 0.95 * (len(ordered) - 1)
    lower, upper = math.floor(rank), math.ceil(rank)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def validate_client(client, prompt_tokens, request_id, system, itemsize, context):
    equal(client['request_id'], request_id, context, 'request_id')
    equal(client['arrival_ms'], 0.0, context, 'arrival_ms')
    equal(client['prompt_tokens'], prompt_tokens, context, 'prompt_tokens')
    ids = client['generated_ids']
    require(1 <= len(ids) <= MAX_NEW_TOKENS, context, 'invalid output token count')
    require(all(type(token) is int and 0 <= token < 32000 for token in ids),
            context, 'invalid TinyLlama token ID')
    equal(client['new_tokens'], len(ids), context, 'new_tokens')
    stop = client['stop_reason']
    require(stop in ('max_tokens', 'eos', 'role_tag'), context, 'invalid stop_reason')
    if stop == 'max_tokens':
        equal(len(ids), MAX_NEW_TOKENS, context, 'token count at max_tokens')
    if stop == 'eos':
        equal(ids[-1], 2, context, 'TinyLlama EOS token')

    token_times = client['token_times_ms']
    equal(len(token_times), len(ids), context, 'number of token timestamps')
    for token_time in token_times:
        check_ms(token_time, context, 'token timestamp')
    gaps = [later - earlier for earlier, later in zip(token_times, token_times[1:])]
    require(all(gap > 0 for gap in gaps), context, 'token timestamps must increase')

    step = CHUNK_SIZE if system == 'chunked_prefill' else prompt_tokens
    chunks = [min(step, prompt_tokens - offset) for offset in range(0, prompt_tokens, step)]
    equal(client['prefill_chunks'], chunks, context, 'prefill_chunks')
    events = client['prefill_events']
    equal(len(events), len(chunks), context, 'number of prefill events')
    previous_end = 0.0
    for offset, (tokens, event) in enumerate(zip(chunks, events)):
        equal(event['start_pos'], offset * step, context, 'prefill start_pos')
        equal(event['tokens'], tokens, context, 'prefill event token count')
        check_ms(event['start_ms'], context, 'prefill start_ms')
        check_ms(event['end_ms'], context, 'prefill end_ms')
        require(previous_end <= event['start_ms'] < event['end_ms'] <= token_times[0],
                context, 'prefill events must finish in order before first token')
        previous_end = event['end_ms']

    compression = SYSTEMS[system]
    # The final predicted token is emitted but is never forwarded into the cache.
    consumed = prompt_tokens + len(ids) - 1
    retained = min(consumed, BUDGET) if compression in ('window', 'importance') else consumed
    vectors = 2 * LAYERS * KV_HEADS * retained
    data_bytes = vectors * HEAD_DIM * (1 if compression == 'quant' else itemsize)
    scales = vectors * 4 if compression == 'quant' else 0
    scores = LAYERS * retained * 4 if compression == 'importance' else 0
    total = data_bytes + scales + scores
    expected_cache = {
        'kv_data_bytes': data_bytes,
        'scale_bytes': scales,
        'auxiliary_bytes': scores,
        'cache_total_bytes': total,
        'storage_bytes': total,
        'retained_tokens': [retained] * LAYERS,
    }
    for key, value in expected_cache.items():
        equal(client['final_cache'][key], value, context, f'final_cache.{key}')
    equal(client['kv_bytes'], total, context, 'kv_bytes')
    equal(client['kv_seq_len'], retained, context, 'kv_seq_len')
    return token_times[0] - client['arrival_ms'], gaps


def validate_mixed_schedule(clients, system, context):
    short, long = clients
    short_times = short['token_times_ms']
    long_events = long['prefill_events']
    first_long = long_events[0]['start_ms']
    if system not in ('full_prefill', 'chunked_prefill'):
        require(first_long >= short_times[-1], context, 'FCFS must finish short before long prefill')
        return

    require(len(short_times) >= 3, context, 'mixed prompt must keep short decoding during long prefill')
    # An iteration decodes each ready request once, then runs one prefill work item.
    for index, event in enumerate(long_events, start=1):
        previous = short_times[min(index, len(short_times) - 1)]
        following = short_times[index + 1] if index + 1 < len(short_times) else math.inf
        require(previous <= event['start_ms'] < event['end_ms'] <= following,
                context, f'long prefill work item {index} must follow its scheduled short decode')
    require(first_long < short_times[-1], context, 'long prefill must overlap the short request lifetime')


def tbt_metrics(gaps):
    return {
        'tbt_ms_p50': median(gaps) if gaps else None,
        'tbt_ms_mean': mean(gaps) if gaps else None,
        'tbt_ms_p95': p95(gaps) if gaps else None,
        'tbt_ms_max': max(gaps, default=None),
    }


def validate_run(run, itemsize, context):
    system = run['system_id']
    prompt_tokens = ((PROMPT_LENGTHS[0], PROMPT_LENGTHS[-1]) if run['case_id'] == 'mixed'
                     else (run['prompt_tokens'],))
    clients = run['clients']
    equal(len(clients), len(prompt_tokens), context, 'client count')
    equal(run['prompt_tokens_samples'], list(prompt_tokens), context, 'prompt_tokens_samples')
    equal(run['arrival_offsets_ms'], [0.0] * len(clients), context, 'arrival_offsets_ms')

    ttfts, pooled_gaps, client_tbt = [], [], []
    for index, (client, prompt_length) in enumerate(zip(clients, prompt_tokens)):
        client_context = f'{context}, client {index}'
        ttft, gaps = validate_client(client, prompt_length, index, system, itemsize, client_context)
        tbt = tbt_metrics(gaps)
        close(client['ttft_ms'], ttft, client_context, 'ttft_ms')
        for key, value in tbt.items():
            close(client[key], value, client_context, key)
        ttfts.append(ttft)
        pooled_gaps.extend(gaps)
        client_tbt.append(tbt)

    if len(clients) == 2:
        validate_mixed_schedule(clients, system, context)

    tbt = tbt_metrics(pooled_gaps)
    client_medians = [metrics['tbt_ms_p50'] for metrics in client_tbt
                      if metrics['tbt_ms_p50'] is not None]
    tbt['tbt_ms_p50'] = median(client_medians) if client_medians else None
    for name, value in {'ttft_ms': median(ttfts), 'ttft_ms_p95': p95(ttfts),
                        'ttft_ms_max': max(ttfts), **tbt}.items():
        close(run[name], value, context, name)
    for name, values in {
        'ttft_ms_samples': ttfts,
        'tbt_ms_samples': [metrics['tbt_ms_p50'] for metrics in client_tbt],
        'tbt_ms_mean_samples': [metrics['tbt_ms_mean'] for metrics in client_tbt],
        'tbt_ms_p95_samples': [metrics['tbt_ms_p95'] for metrics in client_tbt],
    }.items():
        equal(len(run[name]), len(values), context, f'{name} count')
        for index, (sample, expected) in enumerate(zip(run[name], values)):
            close(sample, expected, context, f'{name}[{index}]')

    for key in ('kv_bytes', 'kv_seq_len'):
        samples = [client[key] for client in clients]
        equal(run[f'{key}_samples'], samples, context, f'{key}_samples')
        equal(run[key], max(samples), context, key)
    equal(run['new_tokens'], sum(client['new_tokens'] for client in clients), context, 'new_tokens')


def validate_source(data, reps):
    source = data['source']
    environment = source['environment']
    workload = source['workload']
    for key, expected in {
        'name': 'Forrest Zhu', 'github': 'forrzhu', 'model': MODEL,
    }.items():
        equal(data['meta'][key], expected, 'meta', key)
    for key in ('date', 'device', 'repo_url'):
        require(bool(data['meta'][key]), 'meta', f'{key} must be populated')
    for key, expected in {
        'prompt_token_targets': list(PROMPT_LENGTHS), 'prompt_repeats': [4, 12, 28],
        'mixed_prompt_tokens': [PROMPT_LENGTHS[0], PROMPT_LENGTHS[-1]],
        'concurrency_grid': [1, 2], 'reps_per_cell': reps, 'warmup_runs': 1,
        'max_new_tokens': MAX_NEW_TOKENS, 'cache_budget': BUDGET, 'chunk_size': CHUNK_SIZE, 'seed': 42,
    }.items():
        equal(workload[key], expected, 'workload', key)
    prompt_hashes = [hashlib.sha256(prompt.encode('utf-8')).hexdigest() for prompt in workload['prompts']]
    equal(prompt_hashes, PROMPT_HASHES, 'workload', 'reference prompt hashes')
    ids_hashes = workload['prompt_ids_sha256']
    require(len(ids_hashes) == len(PROMPT_LENGTHS) and all(re.fullmatch(r'[0-9a-f]{64}', value) for value in ids_hashes),
            'workload', 'missing token sequence hashes')
    for key, expected in {'layers': LAYERS, 'kv_heads': KV_HEADS, 'head_dim': HEAD_DIM}.items():
        equal(environment[key], expected, 'environment', key)
    device = environment['device']
    require(device in ('cpu', 'cuda'), 'environment', f'unsupported device {device!r}')
    itemsize = 2 if device == 'cuda' else 4
    equal(environment['dense_element_bytes'], itemsize, 'environment', 'dense_element_bytes')
    equal(environment['dtype'], 'torch.float16' if device == 'cuda' else 'torch.float32',
          'environment', 'dtype')

    hashes = source['source_sha256']
    require(bool(hashes) and all(re.fullmatch(r'[0-9a-f]{64}', value) for value in hashes.values()),
            'source', 'invalid source checksums')
    if 'benchmark.py' in hashes:
        for filename in ('benchmark.py', 'scheduler.py', 'compressed_server.py'):
            current = hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
            equal(hashes[filename], current, 'source', f'SHA-256 {filename}')
    return itemsize


def check_results(data, reps):
    itemsize = validate_source(data, reps)
    equal(Counter(system['id'] for system in data['systems']), Counter(SYSTEMS.keys()),
          'systems', 'system IDs')
    for system in data['systems']:
        ident = system['id']
        equal(system['compression'], SYSTEMS[ident], ident, 'compression')
        require(bool(system['novelty'].strip()), ident, 'novelty must be populated')
    expected = Counter(
        (system, 'single', length, 1, rep)
        for system in SYSTEMS for length in PROMPT_LENGTHS for rep in range(reps)
    )
    expected.update(
        (system, 'mixed', PROMPT_LENGTHS[-1], 2, rep)
        for system in SYSTEMS for rep in range(reps)
    )
    fields = ('system_id', 'case_id', 'prompt_tokens', 'concurrency', 'rep')
    keyed = [(tuple(run[field] for field in fields), run) for run in data['runs']]
    actual = Counter(key for key, _ in keyed)
    require(actual == expected, 'runs', f'incomplete matrix. Missing {expected - actual}. Extra {actual - expected}.')
    for key, run in keyed:
        validate_run(run, itemsize, str(key))

    by_key = dict(keyed)
    comparisons, matching = 0, 0
    for (system, *case), run in keyed:
        if system not in ('full_prefill', 'chunked_prefill'):
            continue
        reference = by_key[('dense_fcfs', *case)]['clients']
        for client, baseline in zip(run['clients'], reference):
            comparisons += 1
            matching += client['generated_ids'] == baseline['generated_ids']
    return len(keyed), matching, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, nargs='?', default=Path(__file__).resolve().parents[1]
                        / 'results/measurements.json')
    parser.add_argument('--reps', type=int, default=3, help='expected measured repetitions per cell')
    args = parser.parse_args()
    if args.reps < 2:
        parser.error('at least two measured repetitions per cell are required')
    try:
        data = json.loads(args.file.read_text(encoding='utf-8'))
        rows, matching, comparisons = check_results(data, args.reps)
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        parser.exit(1, f'Benchmark validation failed: {error}\n')
    print(f'Validated {rows} rows, matched workloads, scheduling traces, latency and cache metrics.')
    print(f'Greedy output parity with dense FCFS: {matching}/{comparisons} matched client sequences.')


if __name__ == '__main__':
    main()
