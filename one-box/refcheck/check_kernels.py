#!/usr/bin/env python3
"""check_kernels.py: DeepSeek's tilelang kernels against torch_kernels.py on random inputs in the model's shapes.

Needs a GPU, tilelang 0.1.12 and nvcc, about 3 GB of GPU memory. The first run compiles the kernels.
The quantizers must agree bit for bit. The GEMMs, the attention and the Sinkhorn steps may differ in the last FP32 bits, which shows as
single BF16 steps in a small part of the outputs.
"""

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
BF16, E8, E4, FP4 = torch.bfloat16, torch.float8_e8m0fnu, torch.float8_e4m3fn, torch.float4_e2m1fn_x2


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def steps(x, y):
    """Distance of two BF16 tensors in representable values."""
    ix, iy = (t.contiguous().view(torch.int16).int() for t in (x, y))
    ix, iy = (torch.where(i < 0, -(i & 0x7FFF), i) for i in (ix, iy))
    return (ix - iy).abs()


def bits(x):
    return x.contiguous().view(torch.uint8)


def main(theirs, ours, device):
    torch.set_default_dtype(BF16)  # as generate.py
    gen = torch.Generator(device).manual_seed(0)
    failed = []

    def normal(*shape, spread=1.0):
        x = torch.randn(shape, generator=gen, dtype=torch.float32, device=device)
        return x * torch.exp(spread * torch.randn((*shape[:-1], 1), generator=gen, dtype=torch.float32, device=device))

    def powers(*shape, low, high):
        return (2.0 ** torch.randint(low, high, shape, generator=gen, device=device).float()).to(E8)

    def report(name, ok, text):
        print(f"{'ok  ' if ok else 'FAIL'} {name:28s} {text}", flush=True)
        if not ok:
            failed.append(name)

    def exact(name, a, b):
        wrong = (bits(a) != bits(b)).sum().item()
        report(name, wrong == 0 and a.dtype == b.dtype, f"{wrong} of {bits(a).numel()} bytes differ")

    def close(name, a, b, limit):
        d, noise = steps(a, b), (a.float() - b.float()).abs().max().item()
        share = (d > 0).float().mean().item()
        report(name, share < limit and a.dtype == b.dtype, f"{100 * share:.4f}% of outputs differ, 99.99% within {d.float().flatten()[:10_000_000].quantile(0.9999).item():.0f} BF16 steps, largest difference {noise:.2e} (outputs up to {a.float().abs().max().item():.1f})")

    half = normal(300, 512).to(BF16)
    half[0], half[1, 0], half[2, :32] = 0, 448.0, (torch.arange(32, device=device) - 16) / 4  # all zero, the format's limit, midpoints
    exact("act_quant, dequantized", theirs.act_quant(half.clone(), 32, "ue8m0", E8, True), ours.act_quant(half.clone(), 32, "ue8m0", E8, True))
    exact("fp4_act_quant, index", theirs.fp4_act_quant(half[:, :128].clone(), 32, True), ours.fp4_act_quant(half[:, :128].clone(), 32, True))
    exact("fp4_act_quant, KV", theirs.fp4_act_quant(half.clone(), 16, True, scale_dtype=E4), ours.fp4_act_quant(half.clone(), 16, True, scale_dtype=E4))

    k = 5120
    x = normal(300, k).to(BF16)
    a, a_s = theirs.act_quant(x, 32, "ue8m0", E8)
    a2, a2_s = ours.act_quant(x, 32, "ue8m0", E8)
    exact("act_quant, values", a, a2)
    exact("act_quant, scales", a_s, a2_s)
    w8 = (normal(1280, k, spread=0) * 80).clamp(-448, 448).to(E4)
    s8 = powers(40, k // 32, low=-14, high=-9)
    w4 = torch.randint(0, 256, (2304, k // 2), generator=gen, dtype=torch.uint8, device=device).view(FP4)
    s4 = powers(2304, k // 32, low=-10, high=-6)
    for ours.ACCUM in ("blocks", "dense"):
        close(f"fp8_gemm, {ours.ACCUM}", theirs.fp8_gemm(a, a_s, w8, s8, E8, 32), ours.fp8_gemm(a, a_s, w8, s8, E8, 32), 0.01)
        close(f"fp4_gemm, {ours.ACCUM}", theirs.fp4_gemm(a, a_s, w4, s4, E8, 32), ours.fp4_gemm(a, a_s, w4, s4, E8, 32), 0.01)

    s, h, d, n, topk = 40, 64, 512, 1000, 640
    q, kv, sink = normal(1, s, h, d, spread=0.2).to(BF16), normal(1, n, d, spread=0.2).to(BF16), normal(h)
    idx = torch.rand(s, n, generator=gen, dtype=torch.float32, device=device).argsort(-1)[None, :, :topk].int().contiguous()
    idx[0, 0], idx[0, 1, :200], idx[0, 2, 1::2] = -1, -1, -1
    close("sparse_attn", theirs.sparse_attn(q, kv, sink, idx, d**-0.5), ours.sparse_attn(q, kv, sink, idx, d**-0.5), 0.05)

    args = normal(1, 500, 24), normal(3).abs(), normal(24)
    worst = max((x - y).abs().max().item() for x, y in zip(theirs.hc_split_sinkhorn(*args, 4, 20, 1e-6), ours.hc_split_sinkhorn(*args, 4, 20, 1e-6)))
    report("hc_split_sinkhorn", worst < 2e-6, f"largest difference {worst:.1e}")
    return failed


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    if sys.argv[1:] == ["--self"]:  # no GPU, no tilelang: our kernels against themselves, to test this script
        bad = main(load("a", HERE / "torch_kernels.py"), load("b", HERE / "torch_kernels.py"), "cpu")
    else:
        torch.set_default_device("cuda")
        bad = main(load("a", HERE / "official" / "kernel.py"), load("b", HERE / "torch_kernels.py"), "cuda")
    sys.exit(f"FAILED: {', '.join(bad)}" if bad else 0)
