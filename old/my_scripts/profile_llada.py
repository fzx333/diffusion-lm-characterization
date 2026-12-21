import os
import time
import json
import torch
import numpy as np
import torch.nn.functional as F
from datetime import datetime
from transformers import AutoTokenizer, AutoModel

PROFILE_DIR = "/bigtemp/fjy3ws/diffusion_models/LLaDA-8B-Instruct"

def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1
    return num_transfer_tokens


@torch.no_grad()
def generate(model, prompt, attention_mask=None, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, logits_eos_inf=False, confidence_eos_eot_inf=False):
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    if attention_mask is not None:
        attention_mask = torch.cat(
            [attention_mask,
             torch.ones((prompt.shape[0], gen_length), dtype=attention_mask.dtype, device=model.device)],
            dim=-1
        )

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (
            x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id
        )
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            mask_index = (x == mask_id)

            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                if attention_mask is not None:
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0)
                logits = model(x_, attention_mask=attention_mask_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x, attention_mask=attention_mask).logits

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if confidence_eos_eot_inf:
                logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    return x


def sanitize(s: str) -> str:
    # filesystem-safe
    return "".join(c if (c.isalnum() or c in "._-=") else "_" for c in s)


def make_tag(model_id, bsz, in_len, steps, block_len, gen_len, dtype_str):
    # Keep it short but informative
    base = model_id.split("/")[-1]
    tag = f"{base}_b{bsz}_in{in_len}_steps{steps}_blk{block_len}_gen{gen_len}_{dtype_str}"
    return sanitize(tag)


def make_dummy_batch(tokenizer, device, bsz, in_len, mask_id=126336):
    """
    Construct input_ids/attention_mask with exact input length,
    using a neutral non-special token (not EOS/PAD/MASK).
    """

    # Pick a neutral English token
    probe_text = "the"
    probe_ids = tokenizer.encode(probe_text, add_special_tokens=False)

    assert len(probe_ids) > 0, "Tokenizer returned empty encoding"
    filler_id = probe_ids[0]

    # Sanity checks
    special_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.bos_token_id, mask_id}
    assert filler_id not in special_ids, f"Chosen filler token {filler_id} is special!"

    input_ids = torch.full((bsz, in_len), filler_id, dtype=torch.long, device=device)

    attention_mask = torch.ones((bsz, in_len), dtype=torch.long, device=device)

    return input_ids, attention_mask


def profile_one(model, tokenizer, bsz, in_len, steps, block_len, gen_len,
                temperature=0., cfg_scale=0., remasking='low_confidence',
                out_root=PROFILE_DIR):
    device = model.device
    dtype_str = "bf16"

    tag = make_tag(
        model.config._name_or_path if hasattr(model, "config") else "model",
        bsz, in_len, steps, block_len, gen_len, dtype_str
    )

    os.makedirs(out_root, exist_ok=True)
    trace_path = os.path.join(out_root, f"{tag}.trace.json")
    if os.path.exists(trace_path):
        print(f"[SKIP] {tag} (trace already exists)")
        return

    input_ids, attention_mask = make_dummy_batch(tokenizer, device, bsz, in_len)

    # ---- Warmup
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _ = generate(
            model, input_ids, attention_mask,
            steps=steps, gen_length=gen_len, block_length=block_len,
            temperature=temperature, cfg_scale=cfg_scale, remasking=remasking
        )
        torch.cuda.synchronize()

    # ---- Profiler (no TensorBoard handler)
    prof = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
    )

    with prof:
        with torch.profiler.record_function(f"LLADA_GENERATE::{tag}"):
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                t0 = time.time()
                _ = generate(
                    model, input_ids, attention_mask,
                    steps=steps, gen_length=gen_len, block_length=block_len,
                    temperature=temperature, cfg_scale=cfg_scale, remasking=remasking
                )
                torch.cuda.synchronize()
                t1 = time.time()
        prof.step()

    # ---- Export exactly one file with controlled name
    prof.export_chrome_trace(trace_path)

    wall = t1 - t0
    print(f"[DONE] {tag}\nwall={wall:.4f}s\ntrace={trace_path}", flush=True)
    # print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20), flush=True)



def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    device = "cuda"
    model_id = "GSAI-ML/LLaDA-8B-Instruct"

    model = AutoModel.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    ).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    assert tokenizer.pad_token_id != 126336

    # ---- Grid (edit these lists)
    batch_sizes = [1, 2, 4, 8]
    input_lens   = [128, 1024, 2048]
    steps_list   = [1, 2, 128, 1024, 2048]
    gen_lens     = [128, 1024, 2048]
    block_lens   = [128]  # must divide gen_len, and steps % (gen_len/block_len) == 0

    # Optional: skip invalid combos automatically
    for bsz in batch_sizes:
        for in_len in input_lens:
            for steps in steps_list:
                for gen_len in gen_lens:
                    # for block_len in block_lens:
                    block_len = gen_len
                    if gen_len % block_len != 0:
                        print(f"[SKIP] gen_len {gen_len} not divisible by block_len {block_len}")
                        continue
                    num_blocks = gen_len // block_len
                    if steps % num_blocks != 0:
                        print(f"[SKIP] steps {steps} not divisible by num_blocks {num_blocks}")
                        continue
                    if steps > gen_len:
                        print(f"[SKIP] steps {steps} > gen_len {gen_len}")
                        continue
                    
                    print('-' * 50, flush=True)
                    print(f"Profiling {model_id} with bsz={bsz}, in_len={in_len}, steps={steps}, block_len={block_len}, gen_len={gen_len}", flush=True)
                    profile_one(model, tokenizer, bsz, in_len, steps, block_len, gen_len)


if __name__ == "__main__":
    main()
