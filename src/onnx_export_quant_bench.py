from collections import Counter
import gc
import os
import time
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)
from peft import LoraConfig, TaskType, get_peft_model
import torch
from transformers import AutoModelForCausalLM


class LogitsOnlyWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits


def run_onnx_pipeline(model_id="Qwen/Qwen2.5-1.5B-Instruct", out_dir="./onnx_artifacts", seq_len=256):
    os.makedirs(out_dir, exist_ok=True)
    fp16_onnx = os.path.join(out_dir, "model_fp16.onnx")
    fused_onnx = os.path.join(out_dir, "model_ort_fused.onnx")
    w4_onnx = os.path.join(out_dir, "model_w4a16.onnx")

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="cuda", attn_implementation="eager", use_kernels=False
    )
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(base_model, lora_cfg).merge_and_unload()
    model.eval()

    dummy_ids = torch.randint(100, 1000, (1, seq_len), device="cuda", dtype=torch.long)
    dummy_mask = torch.ones((1, seq_len), device="cuda", dtype=torch.long)

    with torch.no_grad():
        pt_logits = model(input_ids=dummy_ids, attention_mask=dummy_mask, use_cache=False).logits[:, -1, :].float().cpu().numpy()

    onnx_prog = torch.onnx.export(
        LogitsOnlyWrapper(model).eval(),
        (dummy_ids, dummy_mask),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamo=True,
        optimize=True,
    )
    onnx_prog.save(fp16_onnx)

    ort_inputs = {"input_ids": dummy_ids.cpu().numpy(), "attention_mask": dummy_mask.cpu().numpy()}
    del model, base_model, onnx_prog, dummy_ids, dummy_mask
    gc.collect()
    torch.cuda.empty_cache()

    raw_proto = onnx.load(fp16_onnx, load_external_data=False)
    print(f"Exported ONNX Nodes (Unfused): {len(raw_proto.graph.node)}")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.optimized_model_filepath = fused_onnx
    fp16_sess = ort.InferenceSession(fp16_onnx, sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

    fused_proto = onnx.load(fused_onnx, load_external_data=False)
    print(f"Fused ONNX Nodes (ORT_ENABLE_ALL): {len(fused_proto.graph.node)}")
    print("Top Fused Ops:", Counter(n.op_type for n in fused_proto.graph.node).most_common(6))

    for _ in range(3): out_fp16 = fp16_sess.run(None, ort_inputs)
    t0 = time.perf_counter()
    for _ in range(5): out_fp16 = fp16_sess.run(None, ort_inputs)
    fp16_ms = ((time.perf_counter() - t0) / 5.0) * 1000

    logits_fp16 = out_fp16.pop(0)[:, -1, :].astype(np.float32)
    cos_fp16 = np.dot(pt_logits.flatten(), logits_fp16.flatten()) / (np.linalg.norm(pt_logits) * np.linalg.norm(logits_fp16))
    print(f"[ORT FP16] Prefill ({seq_len} toks): {fp16_ms:.2f} ms | Cosine Sim: {cos_fp16:.6f}")

    del fp16_sess
    if os.path.exists(fused_onnx): os.remove(fused_onnx)
    gc.collect()
    torch.cuda.empty_cache()

    quant = MatMulNBitsQuantizer(model=fp16_onnx, algo_config=DefaultWeightOnlyQuantConfig(block_size=128, is_symmetric=True, accuracy_level=4))
    quant.process()
    quant.model.save_model_to_file(w4_onnx, use_external_data_format=True)
    del quant
    gc.collect()

    w4_opts = ort.SessionOptions()
    w4_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    w4_sess = ort.InferenceSession(w4_onnx, sess_options=w4_opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

    for _ in range(3): out_w4 = w4_sess.run(None, ort_inputs)
    t0 = time.perf_counter()
    for _ in range(5): out_w4 = w4_sess.run(None, ort_inputs)
    w4_ms = ((time.perf_counter() - t0) / 5.0) * 1000

    logits_w4 = out_w4.pop(0)[:, -1, :].astype(np.float32)
    cos_w4 = np.dot(pt_logits.flatten(), logits_w4.flatten()) / (np.linalg.norm(pt_logits) * np.linalg.norm(logits_w4))
    top1_match = int(np.argmax(pt_logits)) == int(np.argmax(logits_w4))
    print(f"[ORT W4A16] Prefill ({seq_len} toks): {w4_ms:.2f} ms | Float32 Cosine Sim: {cos_w4:.6f} | Top-1 Match: {top1_match}")


if __name__ == "__main__":
    run_onnx_pipeline()
