import time
import torch
import triton
import triton.language as tl

@triton.jit
def fused_add_rmsnorm_kernel(X_ptr, RES_ptr, Y_ptr, W_ptr, stride_row, N_COLS, eps, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS
    x = tl.load(X_ptr + row_idx * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(RES_ptr + row_idx * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    h = x + res
    tl.store(RES_ptr + row_idx * stride_row + cols, h.to(tl.float16), mask=mask)
    variance = tl.sum(h * h, axis=0) / N_COLS
    rrms = tl.math.rsqrt(variance + eps)
    y = (h * rrms) * w
    tl.store(Y_ptr + row_idx * stride_row + cols, y.to(tl.float16), mask=mask)

def triton_fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    M, N = x.shape
    y = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(N)
    fused_add_rmsnorm_kernel[(M,)](x, residual, y, weight, x.stride(0), N, eps, BLOCK_SIZE=BLOCK_SIZE, num_warps=8)
    return y

def pytorch_unfused_add_rmsnorm(x, residual, weight, eps=1e-6):
    h = x + residual
    variance = h.to(torch.float32).pow(2).mean(-1, keepdim=True)
    y = (h * torch.rsqrt(variance + eps)).to(torch.float16) * weight
    return y, h

if __name__ == "__main__":
    M, N = 2048, 4096
    x = torch.randn((M, N), device="cuda", dtype=torch.float16)
    res_pt = torch.randn((M, N), device="cuda", dtype=torch.float16)
    res_tr = res_pt.clone()
    w = torch.ones((N,), device="cuda", dtype=torch.float16)
    y_pt, _ = pytorch_unfused_add_rmsnorm(x, res_pt.clone(), w)
    y_tr = triton_fused_add_rmsnorm(x, res_tr.clone(), w)
    print(f"Max Abs Error: {torch.max(torch.abs(y_pt - y_tr)).item():.6f}")
    bytes_moved = 8 * M * N
    for _ in range(20):
        pytorch_unfused_add_rmsnorm(x, res_pt, w)
        triton_fused_add_rmsnorm(x, res_tr, w)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200): pytorch_unfused_add_rmsnorm(x, res_pt, w)
    torch.cuda.synchronize()
    pt_us = ((time.perf_counter() - t0) / 200.0) * 1e6
    t0 = time.perf_counter()
    for _ in range(200): triton_fused_add_rmsnorm(x, res_tr, w)
    torch.cuda.synchronize()
    tr_us = ((time.perf_counter() - t0) / 200.0) * 1e6
    print(f"PyTorch: {pt_us:.1f} us ({(bytes_moved/1e9)/(pt_us/1e6):.1f} GB/s)")
    print(f"Triton:  {tr_us:.1f} us ({(bytes_moved/1e9)/(tr_us/1e6):.1f} GB/s) -> {pt_us/tr_us:.2f}x speedup")
