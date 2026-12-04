import gc
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, StaticCache


def profile_model(model_id="Qwen/Qwen2.5-1.5B-Instruct", prompt_len=256, gen_tokens=64, batch_size=1, use_compile=True):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda")
    model.eval()
    if use_compile:
        model.forward = torch.compile(model.forward, mode="default")

    max_cache_len = prompt_len + gen_tokens + 8
    input_ids = torch.randint(100, 1000, (batch_size, prompt_len), device="cuda", dtype=torch.long)
    past_key_values = StaticCache(config=model.config, max_batch_size=batch_size, max_cache_len=max_cache_len, device="cuda", dtype=torch.float16)
    cache_position = torch.arange(prompt_len, device="cuda", dtype=torch.long)

    with torch.no_grad():
        out = model(input_ids=input_ids, past_key_values=past_key_values, cache_position=cache_position, use_cache=True)
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        for step in range(5):
            pos = torch.tensor([prompt_len + step], device="cuda", dtype=torch.long)
            _ = model(input_ids=next_tok, past_key_values=past_key_values, cache_position=pos, use_cache=True)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        out = model(input_ids=input_ids, past_key_values=past_key_values, cache_position=torch.arange(prompt_len, device="cuda", dtype=torch.long), use_cache=True)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000

        tpot = []
        for step in range(gen_tokens):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pos = torch.tensor([prompt_len + step], device="cuda", dtype=torch.long)
            out = model(input_ids=next_tok, past_key_values=past_key_values, cache_position=pos, use_cache=True)
            torch.cuda.synchronize()
            tpot.append((time.perf_counter() - t0) * 1000)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    num_params = sum(p.numel() for p in model.parameters())
    prefill_ai = (2 * num_params * batch_size * prompt_len) / weight_bytes
    decode_ai = (2 * num_params * batch_size) / weight_bytes
    avg_tpot = float(np.mean(tpot))
    bw_gb_s = (weight_bytes / 1e9) / (avg_tpot / 1000.0)

    print(f"[{model_id} | BS={batch_size} | compile={use_compile}]")
    print(f"  Prefill TTFT: {ttft_ms:.2f} ms (AI: {prefill_ai:.1f} FLOPs/B)")
    print(f"  Decode  TPOT: {avg_tpot:.2f} ms (AI: {decode_ai:.1f} FLOPs/B | BW: {bw_gb_s:.1f} GB/s | {(batch_size*1000)/avg_tpot:.1f} tok/s)")

    del model, past_key_values, out
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    profile_model(batch_size=1, use_compile=False)
    profile_model(batch_size=1, use_compile=True)
    profile_model(batch_size=8, use_compile=True)
