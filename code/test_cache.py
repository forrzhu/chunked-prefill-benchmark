"""Check cache policies and greedy output on TinyLlama."""
import json
import torch
from compressed_server import CompressedCache, Runner


def cache_tests(device):
    x = torch.arange(8, device=device, dtype=torch.float16).view(1,1,8,1).expand(1,2,8,8).clone()
    weights = torch.ones(1,4,1,8,device=device)
    c = CompressedCache('window',3)
    c.append(0,x,x+1); c.finish_attention(0,weights)
    assert torch.equal(c.read(0,x.dtype)[0],x[:,:,5:])
    assert c.stats()['kv_data_bytes'] == 2*1*2*3*8*2
    c.append(0,x[:,:,:1],x[:,:,:1]); c.finish_attention(0,torch.ones(1,4,1,4,device=device))
    assert c.read(0,x.dtype)[0].shape[2] == 3
    c = CompressedCache('importance',3)
    w = torch.tensor([8.,7.,1.,1.,1.,1.,1.,0.],device=device).view(1,1,1,8)
    c.append(0,x,x); c.finish_attention(0,w)
    assert torch.equal(c.read(0,x.dtype)[0],x[:,:,[0,1,7]])
    c.stats()
    # Second append must retain accumulated scores and force the newest token.
    c.append(0,x[:,:,:1]+10,x[:,:,:1]+10)
    c.finish_attention(0,torch.zeros(1,1,1,4,device=device))
    assert c.layers[0]['k'][0,0,:,0].tolist() == [0.,1.,10.]
    c = CompressedCache('importance',1)
    c.append(0,x,x); c.finish_attention(0,w)
    assert c.layers[0]['k'][0,0,:,0].tolist() == [7.]
    c = CompressedCache('quant')
    torch.manual_seed(42)
    y = torch.randn(1,2,5,64,device=device,dtype=torch.float16)
    c.append(0,y,y)
    reconstructed,_ = c.read(0,y.dtype)
    error = (reconstructed.float()-y.float()).abs()
    assert torch.all(error <= c.layers[0]['sk']/2 + 0.002)
    c.append(0,torch.zeros_like(y[:,:,:1]),torch.zeros_like(y[:,:,:1]))
    assert c.layers[0]['k'].dtype == torch.int8
    assert torch.isfinite(c.read(0,y.dtype)[0]).all()
    stats = c.stats()
    assert stats['cache_total_bytes'] == 2*1*2*6*64 + 2*1*2*6*4
    print('CACHE_UNIT_TESTS_OK',flush=True)


def model_tests(r):
    results=[]
    for prompt in ['Say hello in one short sentence.', 'What is two plus three?']:
        ids=r.encode(prompt)
        cache=CompressedCache('none')
        with torch.inference_mode():
            logits=r.forward(ids,0,cache,True)
            ref=r.model(input_ids=ids,use_cache=True,return_dict=True)
            max_error=(logits-ref.logits[:,-1,:]).abs().max().item()
            assert logits.argmax(-1).item() == ref.logits[:,-1,:].argmax(-1).item()
            assert max_error < 0.2, max_error
            hf_token=ref.logits[:,-1,:].argmax(-1,keepdim=True)
            past=ref.past_key_values
            for j in range(3):
                logits=r.forward(hf_token,ids.shape[1]+j,cache)
                ref=r.model(input_ids=hf_token,past_key_values=past,use_cache=True,return_dict=True)
                past=ref.past_key_values
                assert logits.argmax(-1).item()==ref.logits[:,-1,:].argmax(-1).item()
                hf_token=ref.logits[:,-1,:].argmax(-1,keepdim=True)
        base=r.generate(prompt,'none',4096,6)
        for method in ['window','importance']:
            other=r.generate(prompt,method,4096,6)
            assert base['generated_ids']==other['generated_ids']
        # Force eviction; exercise absolute positions larger than retained length.
        for method in ['window','importance']:
            observed=[]
            original=r.forward
            def capture(ids,start_pos,cache,prefill=False):
                observed.append((start_pos,prefill))
                return original(ids,start_pos,cache,prefill)
            r.forward=capture
            try:
                result=r.generate(prompt,method,2,6)
            finally:
                r.forward=original
            assert observed == [(0,True)]+[(ids.shape[1]+j,False) for j in range(result['decode_steps'])]
            assert result['final_cache']['retained_tokens']==[2]*r.nlayers
        results.append(dict(prompt=prompt,prefill_max_abs_logit_error=max_error,hf_greedy_steps_matched=4))
    print('MODEL_TESTS_OK '+json.dumps(results),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    cache_tests('cuda')
    model_tests(Runner())
