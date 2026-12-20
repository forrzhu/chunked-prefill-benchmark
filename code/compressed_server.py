"""TinyLlama inference with configurable KV cache policies.

Cache compression happens after each layer's attention. Prefill uses the full
prompt; eviction decode attends to at most budget+1 entries before trimming.
Quantized caches persist only int8 K/V and float32 scales, never a dense copy.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def tensor_bytes(t):
    return t.numel() * t.element_size()


class CompressedCache:
    def __init__(self, method='none', budget=64):
        if method not in ('none', 'window', 'importance', 'quant'):
            raise ValueError(method)
        if budget < 1:
            raise ValueError('budget must be positive')
        self.method, self.budget, self.layers = method, budget, {}

    @staticmethod
    def quantize(x):
        # One symmetric scale per batch item, KV head, token, and K/V vector.
        scale = (x.float().abs().amax(dim=-1, keepdim=True) / 127).clamp_min(1e-8)
        q = (x.float() / scale).round().clamp(-127, 127).to(torch.int8)
        return q, scale

    def append(self, idx, k, v):
        old = self.layers.get(idx)
        if self.method == 'quant':
            qk, sk = self.quantize(k)
            qv, sv = self.quantize(v)
            new = dict(k=qk, v=qv, sk=sk, sv=sv)
            self.layers[idx] = {n: torch.cat((old[n], t), dim=2) if old else t
                                for n, t in new.items()}
        else:
            self.layers[idx] = dict(
                k=torch.cat((old['k'], k), dim=2) if old else k.clone(),
                v=torch.cat((old['v'], v), dim=2) if old else v.clone())
            if self.method == 'importance':
                extra = torch.zeros(k.shape[2], device=k.device, dtype=torch.float32)
                self.layers[idx]['scores'] = torch.cat((old['scores'], extra)) if old else extra

    def read(self, idx, dtype):
        row = self.layers[idx]
        if self.method == 'quant':
            return ((row['k'].float() * row['sk']).to(dtype),
                    (row['v'].float() * row['sv']).to(dtype))
        return row['k'], row['v']

    def finish_attention(self, idx, weights):
        row = self.layers[idx]
        n = row['k'].shape[2]
        if self.method == 'importance':
            # Share a token selection across KV heads; historical scores survive
            # only for retained tokens. Sum queries, average batch/query heads.
            row['scores'] += weights.float().sum(dim=(0, 1, 2)) / (weights.shape[0] * weights.shape[1])
        if self.method not in ('window', 'importance') or n <= self.budget:
            return
        if self.method == 'window':
            keep = torch.arange(n-self.budget, n, device=row['k'].device)
        else:
            # Protect the newest token; spend the remaining budget on heavy hitters.
            important = torch.topk(row['scores'][:-1], self.budget-1).indices
            keep = torch.cat((important, torch.tensor([n-1], device=important.device))).sort().values
            row['scores'] = row['scores'].index_select(0, keep)
        # index_select creates compact storage; a slice could retain the old allocation.
        row['k'] = row['k'].index_select(2, keep)
        row['v'] = row['v'].index_select(2, keep)

    def stats(self):
        kv = sum(tensor_bytes(r[n]) for r in self.layers.values() for n in ('k','v'))
        scales = sum(tensor_bytes(t) for r in self.layers.values() for n,t in r.items() if n in ('sk','sv'))
        auxiliary = sum(tensor_bytes(t) for r in self.layers.values() for n,t in r.items() if n == 'scores')
        # Check compact underlying storage as well as logical tensor size.
        storage = sum(t.untyped_storage().nbytes() for r in self.layers.values() for t in r.values())
        total = kv + scales + auxiliary
        assert storage == total, (storage, total)
        return dict(kv_data_bytes=kv, scale_bytes=scales, auxiliary_bytes=auxiliary,
                    cache_total_bytes=total, storage_bytes=storage,
                    retained_tokens=[r['k'].shape[2] for r in self.layers.values()])


def synchronize(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


class Runner:
    def __init__(self, model='TinyLlama/TinyLlama-1.1B-Chat-v1.0', device='cuda'):
        self.device = device
        self.dtype = torch.float16 if device.startswith('cuda') else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=self.dtype).to(device).eval()
        c = self.model.config
        self.nheads, self.nkv = c.num_attention_heads, c.num_key_value_heads
        self.d = getattr(c, 'head_dim', c.hidden_size // self.nheads)
        self.width, self.nlayers = c.hidden_size, c.num_hidden_layers

    def encode(self, prompt):
        return self.tokenizer.apply_chat_template([dict(role='user', content=prompt)],
                 add_generation_prompt=True, return_tensors='pt').to(self.device)

    @torch.inference_mode()
    def forward(self, ids, start_pos, cache, prefill=False):
        hidden = self.model.get_input_embeddings()(ids)
        batch, length, _ = hidden.shape
        positions = torch.arange(start_pos, start_pos+length, device=self.device).unsqueeze(0)
        continuation = prefill and start_pos > 0
        mask = None
        if continuation:
            prefix = cache.layers.get(0)
            if cache.method != 'none' or prefix is None or prefix['k'].shape[2] != start_pos:
                raise ValueError('prefill continuation requires the complete dense prefix')
            # Queries in this chunk can attend to the cached prefix and to
            # earlier positions in this chunk, including themselves.
            key_positions = torch.arange(start_pos + length, device=self.device)
            mask = key_positions <= positions.transpose(0, 1)
        elif prefill:
            mask = torch.tril(torch.ones((length, length), device=self.device, dtype=torch.bool))
        for i, layer in enumerate(self.model.model.layers):
            attn, mlp = layer.self_attn, layer.mlp
            x = layer.input_layernorm(hidden)
            q = attn.q_proj(x).view(batch,length,self.nheads,self.d).transpose(1,2)
            k = attn.k_proj(x).view(batch,length,self.nkv,self.d).transpose(1,2)
            v = attn.v_proj(x).view(batch,length,self.nkv,self.d).transpose(1,2)
            cos, sin = self.model.model.rotary_emb(v, positions)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            cache.append(i, k, v)
            # Full-precision prefill for every method; compressed data is used at decode.
            if not prefill or continuation:
                k, v = cache.read(i, self.dtype)
            k = k.repeat_interleave(self.nheads // self.nkv, dim=1)
            v = v.repeat_interleave(self.nheads // self.nkv, dim=1)
            scores = torch.matmul(q, k.transpose(-2,-1)) / math.sqrt(self.d)
            if mask is not None:
                scores = scores.masked_fill(~mask, float('-inf'))
            weights = torch.softmax(scores, dim=-1)
            out = torch.matmul(weights, v).transpose(1,2).contiguous().view(batch,length,self.width)
            hidden = hidden + attn.o_proj(out)
            mid = layer.post_attention_layernorm(hidden)
            hidden = hidden + mlp.down_proj(mlp.act_fn(mlp.gate_proj(mid)) * mlp.up_proj(mid))
            cache.finish_attention(i, weights)
        return self.model.lm_head(self.model.model.norm(hidden))[:, -1, :]

    @torch.inference_mode()
    def generate(self, prompt, method='none', budget=64, max_tokens=32):
        if max_tokens < 1:
            raise ValueError('max_tokens must be positive')
        ids = self.encode(prompt)
        cache = CompressedCache(method, budget)
        synchronize(self.device)
        start = time.perf_counter()
        logits = self.forward(ids, 0, cache, prefill=True)
        token = logits.argmax(dim=-1, keepdim=True)
        synchronize(self.device)
        prefill_ms = (time.perf_counter()-start)*1000
        prefill_stats = cache.stats()
        output = [token.item()]
        times = []
        stop_reason = 'max_tokens'
        while len(output) < max_tokens:
            text = self.tokenizer.decode(output, skip_special_tokens=False)
            if output[-1] == self.tokenizer.eos_token_id:
                stop_reason = 'eos'
                break
            if '<|user|>' in text or '<|system|>' in text:
                stop_reason = 'role_tag'
                break
            # RoPE position is absolute, independent of the compressed cache length.
            absolute_pos = ids.shape[1] + len(output) - 1
            synchronize(self.device)
            start = time.perf_counter()
            logits = self.forward(token, absolute_pos, cache)
            token = logits.argmax(dim=-1, keepdim=True)
            synchronize(self.device)
            times.append((time.perf_counter()-start)*1000)
            output.append(token.item())
        final_text = self.tokenizer.decode(output, skip_special_tokens=False)
        if output[-1] == self.tokenizer.eos_token_id:
            stop_reason = 'eos'
        elif '<|user|>' in final_text or '<|system|>' in final_text:
            stop_reason = 'role_tag'
        final_stats = cache.stats()
        # Last predicted token has not itself been forwarded into the cache.
        logical_len = ids.shape[1] + len(output) - 1
        element_bytes = torch.empty((), dtype=self.dtype).element_size()
        dense = 2 * self.nlayers * self.nkv * logical_len * self.d * element_bytes
        if method == 'none':
            assert final_stats['kv_data_bytes'] == dense
        if method in ('window','importance'):
            assert all(n <= budget for n in final_stats['retained_tokens'])
        return dict(method=method, budget=budget, prompt=prompt, prompt_tokens=ids.shape[1],
                    max_tokens=max_tokens, generated_ids=output,
                    output=self.tokenizer.decode(output, skip_special_tokens=True),
                    generated_tokens=len(output), decode_steps=len(times), stop_reason=stop_reason,
                    prefill_ms=prefill_ms, decode_step_ms=times,
                    decode_ms_per_token=sum(times)/len(times) if times else None,
                    decode_tokens_per_second=1000*len(times)/sum(times) if times else None,
                    dense_equivalent_bytes=dense, prefill_cache=prefill_stats, final_cache=final_stats)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='TinyLlama/TinyLlama-1.1B-Chat-v1.0')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--compression', choices=['none','window','importance','quant'], default='none')
    p.add_argument('--cache-budget', type=int, default=64)
    p.add_argument('--max-tokens', type=int, default=32)
    p.add_argument('--prompt', required=True)
    p.add_argument('--verbose', action='store_true', help='All compression modes already use the manual layer loop')
    p.add_argument('--output-json')
    a = p.parse_args()
    r = Runner(a.model,a.device).generate(a.prompt,a.compression,a.cache_budget,a.max_tokens)
    if a.output_json:
        Path(a.output_json).parent.mkdir(parents=True,exist_ok=True)
        Path(a.output_json).write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))

if __name__ == '__main__':
    cli()
