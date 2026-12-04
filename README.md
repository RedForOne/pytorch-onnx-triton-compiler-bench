# Hardware-Aware Inference & Systems Optimization for Multi-Agent LLM Swarms

End-to-end systems profiling, compiler graph optimization (`torch.compile`), ONNX Runtime graph fusion & W4A16 (`MatMulNBits`) quantization, heterogeneous CPU/GPU workload mapping, and custom OpenAI Triton kernel engineering for a 200-agent RAG + RL swarm evaluated on an NVIDIA Tesla T4.

## System Highlights & Benchmark Summary

* **Architecture:** Combines CPU-offloaded RAG embeddings (eliminating VRAM contention), low-rank LoRA multiplexing (99.9% VRAM reduction), swappable PyTorch/ONNX engines, and custom Triton fused kernels.
* **End-to-End Swarm Performance:** Scales to 200 agents in **2.68 minutes** (5.75x faster than baseline), achieving a >1,200x step speedup (`0.53 s` batched) and full output grounding.
* **Compiler & Quantization Wins:** `torch.compile` (Inductor Triton) delivers a **2.76x decode speedup** (`55.5 tok/s`), while ONNX W4A16 (`MatMulNBits`) shrinks model size to **1,093 MB** (2.83x smaller) with high numerical parity (`0.9643` cosine similarity).
* **Custom Triton Kernel:** Fused Residual Add + RMSNorm runs in **291.0 µs**, achieving **230.6 GB/s** (72.1% of Tesla T4 peak bandwidth, a **5.31x speedup** over unfused PyTorch).

## Repository Structure & Quickstart

```text
├── src/
│   ├── triton_fused_rmsnorm.py     # Custom OpenAI Triton fused Residual Add + RMSNorm kernel
│   ├── systems_profiler.py         # Disaggregated TTFT/TPOT, StaticCache & torch.compile profiler
│   └── onnx_export_quant_bench.py  # torch.export -> ONNX graph fusion -> W4A16 parity benchmark
├── requirements.txt
└── README.md
```

```bash
pip install -r requirements.txt
python src/triton_fused_rmsnorm.py
python src/systems_profiler.py
python src/onnx_export_quant_bench.py
```
