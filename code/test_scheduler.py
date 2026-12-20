"""Offline scheduler checks with a small, randomly initialized Llama model."""

import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from compressed_server import CompressedCache, Runner
from scheduler import COMPRESSIONS, run_burst


class TestTokenizer:
    eos_token_id = -1

    def apply_chat_template(self, messages, **kwargs):
        return torch.tensor([[int(token) for token in messages[0]['content'].split()]])

    def decode(self, ids, **kwargs):
        return ' '.join(str(token) for token in ids)


def make_runner():
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    runner = Runner.__new__(Runner)
    runner.device, runner.dtype = 'cpu', torch.float32
    runner.tokenizer = TestTokenizer()
    runner.model = LlamaForCausalLM(config).eval()
    runner.nheads, runner.nkv = config.num_attention_heads, config.num_key_value_heads
    runner.d, runner.width = config.head_dim, config.hidden_size
    runner.nlayers = config.num_hidden_layers
    return runner


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.runner = make_runner()
        self.short = '1 2 3 4'
        self.long = '7 8 9 10 11 12 13 14 15 16 17'

    def test_chunked_prefill_preserves_logits_and_cache(self):
        ids = self.runner.encode(self.long)
        dense = CompressedCache('none')
        expected = self.runner.forward(ids, 0, dense, prefill=True)
        for chunk_size in (1, 4, 11):
            with self.subTest(chunk_size=chunk_size):
                chunks = CompressedCache('none')
                for start in range(0, ids.shape[1], chunk_size):
                    actual = self.runner.forward(ids[:, start:start + chunk_size], start, chunks, prefill=True)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                for layer in range(self.runner.nlayers):
                    for actual_tensor, expected_tensor in zip(
                        chunks.read(layer, self.runner.dtype), dense.read(layer, self.runner.dtype),
                    ):
                        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=1e-5, atol=1e-6)
                self.assertEqual(chunks.stats(), dense.stats())

    def test_interleaves_long_prefill_between_short_request_tokens(self):
        prompts = [self.short, self.long]
        serial = run_burst(self.runner, prompts, max_tokens=5)
        full = run_burst(self.runner, prompts, strategy='full-prefill', max_tokens=5)
        chunked = run_burst(self.runner, prompts, strategy='chunked-prefill', max_tokens=5, chunk_size=4)
        self.assertEqual(chunked[1]['prefill_chunks'], [4, 4, 3])
        self.assertEqual([event['start_pos'] for event in chunked[1]['prefill_events']], [0, 4, 8])
        self.assertLess(serial[0]['token_times_ms'][-1], serial[1]['prefill_events'][0]['start_ms'])
        self.assertLess(full[0]['token_times_ms'][1], full[1]['prefill_events'][0]['start_ms'])
        self.assertLess(full[1]['prefill_events'][0]['end_ms'], full[0]['token_times_ms'][2])
        self.assertLess(chunked[1]['prefill_events'][0]['end_ms'], chunked[0]['token_times_ms'][2])
        self.assertLess(chunked[0]['token_times_ms'][2], chunked[1]['prefill_events'][1]['start_ms'])
        for mode in (full, chunked):
            for trace, reference in zip(mode, serial):
                self.assertEqual(trace['generated_ids'], reference['generated_ids'])
                self.assertEqual(trace['kv_bytes'], reference['kv_bytes'])
                self.assertEqual(trace['kv_seq_len'], trace['prompt_tokens'] + 4)
                self.assertEqual(trace['new_tokens'], len(trace['token_times_ms']))

    def test_serial_matches_original_hw1_for_all_modes(self):
        for compression in COMPRESSIONS:
            with self.subTest(compression=compression):
                original = self.runner.generate(self.long, compression, 4, 5)
                trace, = run_burst(self.runner, [self.long], compression=compression, budget=4, max_tokens=5)
                self.assertEqual(trace['generated_ids'], original['generated_ids'])
                self.assertEqual(trace['stop_reason'], original['stop_reason'])
                self.assertEqual(trace['final_cache'], original['final_cache'])

    def test_eos_on_first_token_leaves_only_prompt_in_kv(self):
        trace, = run_burst(self.runner, [self.long], max_tokens=1)
        self.runner.tokenizer.eos_token_id = trace['generated_ids'][0]
        stopped, = run_burst(self.runner, [self.long], strategy='chunked-prefill', chunk_size=4)
        self.assertEqual(stopped['stop_reason'], 'eos')
        self.assertEqual(stopped['new_tokens'], 1)
        self.assertEqual(stopped['kv_seq_len'], stopped['prompt_tokens'])

    def test_rejects_incomplete_or_compressed_prefix(self):
        ids = self.runner.encode(self.long)
        for method in ('none', 'quant'):
            with self.subTest(method=method):
                cache = CompressedCache(method)
                self.runner.forward(ids[:, :4], 0, cache, prefill=True)
                start = 3 if method == 'none' else 4
                with self.assertRaisesRegex(ValueError, 'complete dense prefix'):
                    self.runner.forward(ids[:, start:], start, cache, prefill=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
