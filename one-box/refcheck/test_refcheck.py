#!/usr/bin/env python3
"""Tests for torch_kernels.py and refcheck.py. CPU only, no real weights: python test_refcheck.py [WORKDIR]

Needs torch, numpy, sympy, Pillow, tqdm, tokenizers, safetensors, transformers (the last two only here: they load the tiny model the
way DeepSeek's generate.py does). With REFCHECK_META=DIR holding the released checkpoint's tokenizer.json, tokenizer_config.json, the
first bytes of its files (headers.bin, all headers one after the other) and the engine's engram hash json, two more tests run.
"""

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refcheck as rc  # noqa: E402

torch.set_default_dtype(torch.bfloat16)  # as generate.py
M = rc.import_official(HERE / "official", "torch", "dense")
K = sys.modules["kernel"]
BF16, E8, E4, FP4 = torch.bfloat16, torch.float8_e8m0fnu, torch.float8_e4m3fn, torch.float4_e2m1fn_x2
f32 = np.float32
gen = torch.Generator().manual_seed(1)


# ---------------------------------------------------------------- oracles: scalar code, written from kernel.py and the format definitions


def fp8_value(code):
    sign, e, m = -1 if code & 128 else 1, (code >> 3) & 15, code & 7
    return sign * (m / 8 * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


def fp4_value(code):
    sign, e, m = -1 if code & 8 else 1, (code >> 1) & 3, code & 1
    return sign * (m / 2 if e == 0 else (1 + m / 2) * 2.0 ** (e - 1))


FP8_POSITIVE = [(fp8_value(c), c) for c in range(127)]  # code 127 is NaN
FP4_POSITIVE = [(fp4_value(c), c) for c in range(8)]


def nearest(x, table):
    best = min(table, key=lambda vc: (abs(vc[0] - abs(x)), vc[1] & 1))  # ties to the even code
    return math.copysign(best[0], x)


def to_bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    low, bits = bits & 0xFFFF, bits >> 16
    if low > 0x8000 or (low == 0x8000 and bits & 1):
        bits += 1
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def pow2_ceil(x):
    m, e = math.frexp(float(x))
    return 2.0 ** (e - 1 if m == 0.5 else e)


def quant_row(row, block, kind):
    """One row through act_quant / fp4_act_quant -> (dequantized BF16 values, quantized values, scales)."""
    out, q, scales = [], [], []
    for a in range(0, len(row), block):
        g = row[a : a + block]
        amax = max(abs(v) for v in g)
        if kind == "fp8":
            s, table, top = pow2_ceil(f32(max(f32(amax), f32(1e-4))) * f32(1 / 448.0)), FP8_POSITIVE, 448.0
        elif kind == "fp4_e8m0":
            s, table, top = pow2_ceil(f32(max(amax, 6 * 2.0**-126)) * f32(1 / 6.0)), FP4_POSITIVE, 6.0
        else:
            s, table, top = nearest(float(f32(max(amax, 6 * 2**-9)) / f32(6)), FP8_POSITIVE), FP4_POSITIVE, 6.0
        scales.append(s)
        for v in g:
            n = nearest(min(max(float(f32(v) / f32(s)), -top), top), table)
            q.append(n)
            out.append(to_bf16(float(f32(f32(n) * f32(s)))))
    return out, q, scales


def gemm_oracle(a, a_s, b, b_scale):
    """a [M][K], b [N][K] values; a_s[i][k], b_scale(j, k) per 32 columns. Sums as in kernel.py: FP32, block after block."""
    out = np.zeros((len(a), len(b)), f32)
    for i in range(len(a)):
        for j in range(len(b)):
            acc = f32(0)
            for k in range(len(a[0]) // 32):
                part = f32(math.fsum(a[i][c] * b[j][c] for c in range(32 * k, 32 * k + 32)))
                acc = f32(acc + f32(f32(part * f32(a_s[i][k])) * f32(b_scale(j, k))))
            out[i, j] = to_bf16(float(acc))
    return out


def ulps(x, y):
    """Distance of two BF16 tensors in representable values."""
    ix, iy = (t.view(torch.int16).int() for t in (x, y))
    ix, iy = (torch.where(i < 0, -(i & 0x7FFF), i) for i in (ix, iy))
    return (ix - iy).abs()


def random_bf16(*shape, spread=2.0):
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * torch.exp(spread * torch.randn(shape, generator=gen, dtype=torch.float32))).to(BF16)


# ---------------------------------------------------------------- kernels


def test_formats():
    codes = torch.arange(256).to(torch.uint8)
    got = codes.view(E4).float()
    assert all(math.isnan(got[c]) if c & 127 == 127 else got[c].item() == fp8_value(c) for c in range(256))
    both = torch.tensor([[lo | hi << 4] for hi in range(16) for lo in range(16)], dtype=torch.uint8).view(FP4)
    assert K.unpack_fp4(both).tolist() == [[fp4_value(lo), fp4_value(hi)] for hi in range(16) for lo in range(16)]
    import convert  # DeepSeek's own table for the packed experts

    assert list(K.FP4_VALUES) == convert.FP4_TABLE.tolist()


def test_hand_computed():
    def row(*values, n=32):
        return torch.tensor([list(values) + [0.0] * (n - len(values))], dtype=BF16)

    # amax 448 is the top of the format: scale 1. amax 450 needs scale 2: 450/2 = 225 -> 224, 3/2 and 1/2 are exact
    q, s = K.act_quant(row(448, -100, 1.0625, 0.5), 32, "ue8m0", E8)
    assert s.dtype == E8 and s.float().tolist() == [[1.0]] and q.float()[0, :4].tolist() == [448, -96, 1.0, 0.5]  # 100 ties 96/104, 1.0625 ties 1/1.125
    q, s = K.act_quant(row(450, 3, 1), 32, "ue8m0", E8)
    assert s.float().tolist() == [[2.0]] and q.float()[0, :3].tolist() == [224, 1.5, 0.5]
    assert K.act_quant(row(450, 3, 1), 32, "ue8m0", E8, True)[0, :3].tolist() == [448, 3, 1]
    # zeros: amax becomes 1e-4, 1e-4/448 = 2.2e-7, next power of two 2^-22
    assert K.act_quant(row(), 32, "ue8m0", E8)[1].float().tolist() == [[2.0**-22]]
    # two blocks have two scales
    assert K.act_quant(torch.cat([row(448), row(7)], -1), 32, "ue8m0", E8)[1].float().tolist() == [[1.0, 2.0**-6]]
    # index keys and queries: scale 1 at amax 6, 2 above it; every midpoint goes to the even code
    x = row(6, 5, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25, -5, -0.75)
    assert K.fp4_act_quant(x, 32, True)[0, :10].tolist() == [6, 4, 4, 2, 2, 1, 1, 0, -4, -1]
    assert K.fp4_act_quant(row(7, 5, 1), 32, True)[0, :3].tolist() == [8, 4, 1]  # scale 2: 3.5 -> 4, 2.5 -> 2, 0.5
    # compressed KV: groups of 16, scale = amax/6 rounded to E4M3: 7/6 -> 1.125, 7/1.125 = 6.2 -> 6, 1/1.125 = 0.89 -> 1
    x = torch.cat([row(7, 1, n=16), row(6, 1, n=16)], -1)
    assert K.fp4_act_quant(x, 16, True, scale_dtype=E4)[0, [0, 1, 16, 17]].tolist() == [6.75, 1.125, 6, 1]
    assert K.fp4_act_quant(row(2**-9, n=16), 16, True, scale_dtype=E4)[0, 0] == 2**-9  # smallest scale: 2^-9
    # one output: 64 columns, scales 2 and 4 on the activations, 0.5 and 1 on the weights: 32*1*3*2*0.5 + 32*2*(-1)*4*1 = -160
    a = torch.tensor([[1.0] * 32 + [2.0] * 32], dtype=torch.float32).to(E4)
    a_s = torch.tensor([[2.0, 4.0]], dtype=torch.float32).to(E8)
    b = torch.tensor([[3.0] * 32 + [-1.0] * 32], dtype=torch.float32).to(E4)
    b_s = torch.tensor([[0.5, 1.0]], dtype=torch.float32).to(E8)
    packed = torch.tensor([[0x55] * 16 + [0xAA] * 16], dtype=torch.uint8).view(FP4)  # code 5 is 3, code 10 is -1
    for K.ACCUM in ("blocks", "dense"):
        assert K.fp8_gemm(a, a_s, b, b_s, E8, 32).tolist() == [[-160.0]] == K.fp4_gemm(a, a_s, packed, b_s, E8, 32).tolist()
    # attention: equal scores over entries 1 and 2 of three, no sink -> their mean; a row without entries -> 0
    q, kv = torch.zeros(1, 2, 1, 32), torch.zeros(1, 3, 32)
    kv[0, :, 0] = torch.tensor([100.0, 2.0, 4.0])
    idx = torch.tensor([[[-1, 1, 2], [-1, -1, -1]]], dtype=torch.int32)
    o = K.sparse_attn(q, kv, torch.tensor([-1e4], dtype=torch.float32), idx, 1.0)
    assert o[0, :, 0, 0].tolist() == [3.0, 0.0]
    # sink = 0 adds one entry with score 0 and value 0: (2 + 4) / 3
    assert K.sparse_attn(q, kv, torch.tensor([0.0], dtype=torch.float32), idx, 1.0)[0, 0, 0, 0] == 2.0
    # Sinkhorn of zeros: sigmoid(0) = 0.5, a uniform matrix
    pre, post, comb = K.hc_split_sinkhorn(torch.zeros(1, 1, 24, dtype=torch.float32), torch.ones(3, dtype=torch.float32), torch.zeros(24, dtype=torch.float32))
    assert torch.allclose(pre, torch.full_like(pre, 0.5 + 1e-6)) and (post == 1).all() and torch.allclose(comb, torch.full_like(comb, 0.25), atol=1e-5)


def test_quantizers_against_oracle():
    x = random_bf16(40, 64, spread=3.0)
    x[0] = 0
    x[1] *= 2.0**-30
    x[2, 5], x[3, 7], x[4, 1] = 448.0, 6.0, 3 * 2.0**20  # exact powers-of-two multiples of the limits
    x[5:20] = (torch.randint(-60, 61, (15, 64), generator=gen).float() / 8).to(BF16)  # many exact midpoints
    for block, kind, call in (
        (32, "fp8", lambda t: K.act_quant(t, 32, "ue8m0", E8, True)),
        (32, "fp4_e8m0", lambda t: K.fp4_act_quant(t, 32, True)),
        (16, "fp4_e4m3", lambda t: K.fp4_act_quant(t, 16, True, scale_dtype=E4)),
    ):
        want = [quant_row([float(v) for v in r], block, kind)[0] for r in x.tolist()]
        got = call(x.clone())
        assert got.dtype == BF16 and torch.equal(got, torch.tensor(want, dtype=BF16)), kind
    q, s = K.act_quant(x, 32, "ue8m0", E8)
    for i, r in enumerate(x.tolist()):
        _, want_q, want_s = quant_row(r, 32, "fp8")
        assert q[i].float().tolist() == want_q and s[i].float().tolist() == want_s
    y = torch.zeros(3, 4, 96)  # inplace writes through a view, as model.py uses it
    y[..., -64:] = random_bf16(3, 4, 64)
    want = K.act_quant(y[..., -64:].clone(), 32, "ue8m0", E8, True)
    K.act_quant(y[..., -64:], 32, "ue8m0", E8, True)
    assert torch.equal(y[..., -64:], want) and (y[..., :32] == 0).all()


def test_gemm_against_oracle():
    m, n, k = 7, 70, 160
    a, a_s = K.act_quant(random_bf16(m, k), 32, "ue8m0", E8)
    b8 = (torch.randn(n, k, generator=gen, dtype=torch.float32) * 60).to(E4)
    s8 = (2.0 ** torch.randint(-12, -6, (3, k // 32), generator=gen).float()).to(torch.float32).to(E8)
    codes = torch.randint(0, 16, (n, k), generator=gen)
    b4 = (codes[:, 0::2] | codes[:, 1::2] << 4).to(torch.uint8).view(FP4)
    s4 = (2.0 ** torch.randint(-12, -6, (n, k // 32), generator=gen).float()).to(torch.float32).to(E8)
    av, asv = a.float().tolist(), a_s.float().tolist()
    want8 = torch.from_numpy(gemm_oracle(av, asv, b8.float().tolist(), lambda j, c: s8.float()[j // 32, c].item())).to(BF16)
    want4 = torch.from_numpy(gemm_oracle(av, asv, [[fp4_value(c) for c in r] for r in codes.tolist()], lambda j, c: s4.float()[j, c].item())).to(BF16)
    for K.ACCUM in ("blocks", "dense"):
        for name, got, want in (("fp8", K.fp8_gemm(a, a_s, b8, s8, E8, 32), want8), ("fp4", K.fp4_gemm(a, a_s, b4, s4, E8, 32), want4)):
            u = ulps(got, want)
            print(f"    {name}_gemm {K.ACCUM}: {(u > 0).sum()} of {u.numel()} outputs differ, at most {u.max()} BF16 step")
            assert got.dtype == BF16 and got.shape == (m, n) and u.max() <= 1 and (u > 0).float().mean() < 0.005
    K.ACCUM = "dense"
    assert torch.equal(K.fp8_gemm(a.view(1, 7, k), a_s.view(1, 7, -1), b8, s8, E8, 32)[0], K.fp8_gemm(a, a_s, b8, s8, E8, 32))


def test_attention_against_oracle():
    s, h, d, n, topk = 5, 3, 32, 200, 150  # three blocks of 64, the last one partly filled
    q, kv = random_bf16(1, s, h, d, spread=0.3), random_bf16(1, n, d, spread=0.3)
    sink = torch.randn(h, generator=gen, dtype=torch.float32)
    idx = torch.stack([torch.randperm(n, generator=gen)[:topk] for _ in range(s)]).int()[None]
    idx[0, 1, ::3] = -1
    idx[0, 2, :64] = -1  # an empty first block
    idx[0, 3] = -1
    scale = d**-0.5
    got = K.sparse_attn(q, kv, sink, idx, scale)
    want = torch.zeros(s, h, d, dtype=torch.float64)
    for i in range(s):
        for j in range(h):
            acc, total, top = np.zeros(d, f32), f32(0), f32(-1e30)
            qv = q[0, i, j].double().numpy()
            for t in range(0, topk, 64):
                part = [c for c in idx[0, i, t : t + 64].tolist() if c != -1]
                score = [f32(f32(math.fsum(qv * kv[0, c].double().numpy())) * f32(scale)) for c in part]
                new = max([top, *score])
                decay = f32(math.exp(float(top) - float(new)))
                p = [f32(math.exp(float(f32(v - new)))) for v in score]
                total = f32(f32(total * decay) + f32(math.fsum(p)))
                acc = acc * decay + (np.array([to_bf16(v) for v in p]) @ kv[0, part].double().numpy() if part else np.zeros(d)).astype(f32)
                top = new
            total = f32(total + f32(math.exp(min(float(sink[j]) - float(top), 700)) if top > -1e29 else math.inf))
            want[i, j] = torch.tensor([to_bf16(float(v)) for v in (acc / total)], dtype=torch.float64)
    u = ulps(got[0], want.to(BF16))
    close = (got[0].double() - want).abs() <= 1e-6  # sums that nearly cancel: FP32 noise is many BF16 steps of a tiny number
    print(f"    sparse_attn: {(u > 0).sum()} of {u.numel()} outputs differ, at most {u[~close].max() if (~close).any() else 0} BF16 steps beyond 1e-6")
    assert ((u <= 1) | close).all() and (u > 0).float().mean() < 0.02 and (got[0, 3] == 0).all()


def test_sinkhorn_against_oracle():
    mixes = torch.randn(1, 50, 24, generator=gen, dtype=torch.float32) * 3
    scale, base = torch.tensor([0.7, 1.3, 2.0], dtype=torch.float32), torch.randn(24, generator=gen, dtype=torch.float32)
    pre, post, comb = K.hc_split_sinkhorn(mixes, scale, base, 4, 20, 1e-6)
    x, sc, ba, eps = mixes[0].double().numpy(), scale.double().numpy(), base.double().numpy(), 1e-6
    worst = 0.0
    for i in range(50):
        worst = max(worst, max(abs(pre[0, i, j].item() - (1 / (1 + math.exp(-(x[i, j] * sc[0] + ba[j]))) + eps)) for j in range(4)))
        worst = max(worst, max(abs(post[0, i, j].item() - 2 / (1 + math.exp(-(x[i, j + 4] * sc[1] + ba[j + 4])))) for j in range(4)))
        c = np.array([[x[i, 8 + 4 * j + k] * sc[2] + ba[8 + 4 * j + k] for k in range(4)] for j in range(4)])
        c = np.exp(c - c.max(1, keepdims=True))
        c = c / c.sum(1, keepdims=True) + eps
        c = c / (c.sum(0, keepdims=True) + eps)
        for _ in range(19):
            c = c / (c.sum(1, keepdims=True) + eps)
            c = c / (c.sum(0, keepdims=True) + eps)
        worst = max(worst, np.abs(comb[0, i].double().numpy() - c).max())
    print(f"    hc_split_sinkhorn: largest difference {worst:.1e}")
    assert worst < 1e-6 and pre.dtype == post.dtype == comb.dtype == torch.float32


def test_ffn_tap():
    """The second pass gets the batched result, unless its input changed: then the real MoE runs."""

    class Double(torch.nn.Module):
        def forward(self, x, image_mask):
            return 2 * x

    tap, x = rc.FFNTap(Double()), torch.ones(1, 2, 3)
    try:
        tap(x)
        raise AssertionError("the first pass went on")
    except rc.FFNTap.Stop:
        tap.output = -x
    assert torch.equal(tap(x.clone()), -x) and tap.redone == 0
    assert torch.equal(tap(3 * x), 6 * x) and tap.redone == 1


# ---------------------------------------------------------------- a tiny model with every mechanism of the real one

TINY = dict(
    vocab_size=512, dim=64, moe_inter_dim=64, n_layers=10, n_mtp_layers=1, dspark_block_size=2, dspark_noise_token_id=5, dspark_target_layer_ids=[8, 9],
    dspark_markov_rank=32, dspark_n_routed_experts=4, dspark_n_activated_experts=2, n_heads=4, n_routed_experts=12, n_shared_experts=1, n_activated_experts=3,
    score_func="sqrtsoftplus", route_scale=1.5, swiglu_limit=10.0, q_lora_rank=32, head_dim=64, rope_head_dim=32, norm_eps=1e-20, o_groups=2, o_lora_rank=32,
    window_size=32, kv_source_layers=[2, 4, 6], index_source_layers=[2, 4, 6, 8], original_seq_len=65536, rope_theta=10000, rope_factor=16, beta_fast=32, beta_slow=1,
    index_n_heads=4, index_head_dim=64, index_topk=16, candidate_source_layer=6, candidate_topk_blocks=3, candidate_block_size=8, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
    engram_layer_ids=[1, 4], engram_vocab_size=50, engram_max_ngram_size=4, engram_pad_id=2, engram_n_heads=2, engram_head_dim=32, dtype="fp8", expert_dtype="fp4",
    compress_rope_theta=160000, compress_ratios=[0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 0], vision_n_layers=1, vision_dim=32, vision_n_heads=2, vision_inter_dim=32,
)  # fmt: skip
LENGTHS = {"a-long": 100, "a-odd": 33, "b-short": 20, "b-mid": 75, "b-tiny": 3}


def tiny_tokenizer(folder):
    from tokenizers import Tokenizer, models

    words = ["<bos>", "<eos>", "<pad>", "The", " the", "THE", "thé", " ", "\n"]
    words += [w for i in range(300) for w in (f"w{i}", f" W{i}")]
    words = words[:512]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>"))
    tok.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "pad_token": "<pad>", "bos_token": "<bos>", "eos_token": "<eos>"}))


def quantize(w, fp4, rows):
    """FP32 weight -> the checkpoint's bytes and a power-of-two scale per `rows` rows and 32 columns."""
    top, table = (6.0, FP4_POSITIVE) if fp4 else (448.0, None)
    blocks = w.unflatten(0, (-1, rows)).unflatten(-1, (-1, 32))  # [R, rows, C, 32]
    scale = 2.0 ** torch.ceil(torch.log2(blocks.abs().amax((1, 3)) / top))
    x = blocks / scale[:, None, :, None]
    if not fp4:
        return x.flatten(2, 3).flatten(0, 1).to(E4), scale.to(E8)
    values = torch.tensor([v for v, _ in table], dtype=torch.float32)
    code = (x.abs().unsqueeze(-1) - values).abs().argmin(-1) + 8 * (x < 0)
    code = code.flatten(2, 3).flatten(0, 1)
    return (code[:, 0::2] | code[:, 1::2] << 4).to(torch.uint8).view(torch.int8), scale.to(E8)


def make_checkpoint(folder, style="released"):
    """Random weights for every parameter of Transformer(TINY), stored with the dtypes of the released checkpoint."""
    from safetensors.torch import save_file

    folder.mkdir(parents=True)
    tiny_tokenizer(folder)
    cfg = dict(TINY)
    tok = rc.CheckpointTokenizer(folder)
    cfg["engram_compressed_vocab_size"] = M.NgramHashState.__init__.__globals__["build_compressed_token_map"](tok)[1]
    assert cfg["engram_compressed_vocab_size"] < 512
    layout = M.EngramLayout.from_args(M.ModelArgs(**cfg, engram_num_embeddings=(1, 1)))
    cfg["engram_num_embeddings"] = [sum(p for size in layer for p in size) for layer in layout.primes]
    (folder / "config.json").write_text(json.dumps(cfg))
    g = torch.Generator().manual_seed(7)
    model = M.Transformer(M.ModelArgs(**cfg), tok)
    tensors = {}
    for name, p in model.named_parameters():
        shape = (p.size(0), p.size(1) * 2) if p.dtype == FP4 else tuple(p.shape)
        if name.endswith(".scale"):
            continue
        x = torch.randn(shape, generator=g, dtype=torch.float32)
        if name.endswith((".engram.q_weight", ".engram.k_weight")) or "norm" in name:
            x = 1 + 0.1 * x
        elif len(shape) == 2 and "embed" not in name:
            x = x * 1.5 * shape[1] ** -0.5
        if ".ffn.gate.bias" in name:
            x = x * 0.1  # so that the tokens decide, not the bias
        if ".experts." in name or ".shared_experts." in name:
            x = x * 0.6  # FFN and attention outputs of similar size
        if p.dtype in (E4, FP4) or name.endswith("wo_a.weight"):
            tensors[name], tensors[name.removesuffix("weight") + "scale"] = quantize(x, p.dtype == FP4, 1 if p.dtype == FP4 or ".engram.embed." in name else 32)
        else:
            stays = name.endswith(("attn_sink", ".bias", ".bias_vl")) and ".ffn.gate" in name or "hc_" in name or name.endswith("attn_sink")
            tensors[name] = x if stays else x.to(BF16)
    if style == "hf":  # the naming convert.py also understands
        def rename(n):
            if n.startswith(("vision.", "aligner.", "image_", "mtp.")):
                return n
            return "model." + n.replace(".attn.", ".self_attn.").replace(".ffn.", ".mlp.").replace(".gate.bias", ".gate.e_score_correction_bias") if ".gate.bias_vl" not in n else "model." + n.replace(".ffn.", ".mlp.")
        tensors = {rename(n): t for n, t in tensors.items()}
    names, parts = sorted(tensors), 3
    files = {f"model-{i + 1:05d}-of-{parts:05d}.safetensors": names[i::parts] for i in range(parts)}
    for file, keys in files.items():
        save_file({k: tensors[k].contiguous() for k in keys}, folder / file)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: f for f, keys in files.items() for k in keys}}))
    return cfg


def official_model(folder, cfg, work):
    """Exactly generate.py's way: convert.py with --model-parallel 1, Transformer, load_model."""
    import convert
    from safetensors.torch import load_model
    from transformers import AutoTokenizer

    convert.main(str(folder), str(work), 1, "fp4")
    model = M.Transformer(M.ModelArgs(**cfg, max_batch_size=1, max_seq_len=128), AutoTokenizer.from_pretrained(work))
    load_model(model, work / "model0-mp1.safetensors")
    return model


def whole(model, ids):
    """DeepSeek's Transformer.forward with the head asked for every position (its default is the last one only)."""
    x = torch.tensor([ids])
    last = model(x)[1]
    head = model.head.forward
    model.head.forward = lambda h: head(h, full_logits=True)
    try:
        logits = model(x)[1][0]
    finally:
        del model.head.forward
    assert (last[0] - logits[-1]).abs().max() < 1e-5  # a one-row product may add up in another order on the CPU
    return logits


def run_cli(folder, set_file, *extra, ok=0):
    r = subprocess.run([sys.executable, str(HERE / "refcheck.py"), "--ckpt", str(folder), "--set", str(set_file), "--config", str(folder / "config.json"), "--device", "cpu",
                        *([] if "--min-avail-gib" in extra else ["--min-avail-gib", "0.5"]), *map(str, extra)], capture_output=True, text=True)  # fmt: skip
    assert r.returncode == ok, (r.returncode, r.stdout[-2000:], r.stderr[-3000:])
    return r.stdout + r.stderr


def read_logits(folder, name):
    from safetensors.torch import load_file  # not our reader

    return load_file(folder / f"{name}.safetensors")["logits"]


def edit_tensor(folder, edit):
    """Change tensors of a checkpoint folder in place: edit({name: tensor}) on every file."""
    from safetensors.torch import load_file, save_file

    for file in folder.glob("*.safetensors"):
        t = load_file(file)
        if edit(t):
            save_file(t, file)


def test_streaming_runner(work):
    from safetensors.torch import save_file

    ckpt = work / "tiny"
    cfg = make_checkpoint(ckpt)
    g = np.random.default_rng(3)
    seqs = [{"name": n, "group": n[0], "ids": [0] + g.integers(3, 512, k - 1).tolist()} for n, k in LENGTHS.items()]
    set_file = work / "set.json"
    set_file.write_text(json.dumps(seqs))
    model = official_model(ckpt, cfg, work / "converted")

    # reference: one Transformer holding all weights, one forward per sequence. It also shows that the paths are in use
    experts_used = torch.zeros(10, 12, dtype=torch.long)
    for i, layer in enumerate(model.layers):
        layer.ffn.gate.register_forward_hook(lambda _m, _i, out, i=i: experts_used[i].add_(torch.bincount(out[1].flatten(), minlength=12)) is None or None)
    want = {}
    for s in seqs:
        want[s["name"]] = whole(model, s["ids"])
        if s["name"] == "a-long":
            shared = M.shared_attn
            reach = torch.tril(torch.ones(100, 100, dtype=torch.bool))
            picked = (shared.topk_idxs >= 0).sum(-1)[0]
            assert picked[-1] == 16 and shared.topk_idxs.max() >= 100, "compressed positions are not used"
            assert (reach & ~shared.candidates[0]).any() and (reach & shared.candidates[0]).any(), "the candidate filter does nothing"
    assert (experts_used > 0).sum() > 100, "too few experts in use"
    assert all(torch.equal(whole(model, s["ids"]), want[s["name"]]) for s in seqs[:2]), "DeepSeek's model depends on earlier sequences"
    top = torch.cat([w.softmax(-1).amax(-1) for w in want.values()])
    print(f"    tiny model: {sum(p.numel() for p in model.parameters())} stored values, logits std {torch.cat(list(want.values())).std():.2f}, mean top probability {top.mean():.3f}, {(experts_used > 0).sum()}/120 experts used")

    # every parameter the streaming loader fills is bit for bit the one convert.py + load_model gave
    files = rc.open_checkpoint(ckpt)
    runner = rc.Runner(M, M.ModelArgs(**cfg, max_batch_size=1, max_seq_len=128), files, rc.CheckpointTokenizer(ckpt), "cpu")
    loaded = [rc.Sequence(0, s["name"], s["group"], s["ids"]) for s in seqs]
    runner.hash(loaded)
    count = 0
    for i, layer in enumerate(model.layers):
        theirs = dict(layer.named_parameters())
        for name, p in runner.load_layer(i, loaded)[0].named_parameters():
            if not name.startswith("engram.embed."):
                assert p.dtype == theirs[name].dtype and torch.equal(p.view(torch.uint8), theirs[name].view(torch.uint8)), (i, name)
                count += 1
    print(f"    loader: {count} parameters identical to convert.py + load_model")

    # the key test: the streaming runner gives the same bits
    out = work / "stream"
    for s in seqs:
        assert len(s["ids"]) == LENGTHS[s["name"]]
    for mode in ("per-seq", "batched"):
        run_cli(ckpt, set_file, "--save-logits", out / mode, "--moe", mode)
        diff = {n: (read_logits(out / mode, n) - w).abs().max().item() for n, w in want.items()}
        print(f"    --moe {mode}: {'all logits identical' if not any(diff.values()) else f'largest logit difference {max(diff.values()):.3g}'}")
        assert mode == "batched" or not any(diff.values()), diff
    run_cli(ckpt, set_file, "--save-logits", out / "blocks", "--accum", "blocks")
    some = out / "some"
    run_cli(ckpt, set_file, "--save-logits", some, "--moe", "per-seq", "--names", "b-mid,a-odd")
    assert sorted(p.stem for p in some.iterdir()) == ["a-odd", "b-mid"] and all(torch.equal(read_logits(some, n), want[n]) for n in ("a-odd", "b-mid"))

    # resume: stop after layer 5 by way of a checkpoint that lacks layer 6, then finish with the good one
    broken, state = work / "broken", work / "state.pt"
    shutil.copytree(ckpt, broken)
    for p in broken.glob("*.json"):
        if "index" in p.name:
            index = json.loads(p.read_text())
    edit_tensor(broken, lambda t: t.pop("layers.6.attn.attn_sink", None) is not None)
    run_cli(broken, set_file, "--save-logits", out / "resumed", "--moe", "per-seq", "--state", state, "--state-every", 3, ok=1)
    text = run_cli(ckpt, set_file, "--save-logits", out / "resumed", "--moe", "per-seq", "--state", state, "--state-every", 3)
    assert "resuming after layer 5" in text and "layer 6/10" not in text
    assert all(torch.equal(read_logits(out / "resumed", n), w) for n, w in want.items())

    # comparison: our "engine" = DeepSeek's logits -> KL 0
    ours = work / "ours"
    ours.mkdir()
    for s in seqs:
        save_file({"ids": torch.tensor(s["ids"]), "logits": want[s["name"]]}, ours / f"{s['name']}.safetensors")
    text = run_cli(ckpt, set_file, "--ours", ours, "--out", work / "same.json", "--moe", "per-seq")
    groups = json.loads((work / "same.json").read_text())["sets"][str(set_file)]["groups"]
    assert groups["ALL"]["kl"] == 0 and groups["ALL"]["top1"] == 1 and groups["ALL"]["tokens"] == sum(LENGTHS.values()) and set(groups) == {"a", "b", "ALL"}
    print("    " + next(line for line in text.splitlines() if " ALL:" in line))
    run_cli(ckpt, set_file, "--ours", out / "blocks", "--out", work / "noise.json")
    noise = json.loads((work / "noise.json").read_text())["sets"][str(set_file)]["groups"]["ALL"]
    print(f"    rounding alone (--accum dense against blocks): KL {noise['kl']:.2e}, top-1 {100 * noise['top1']:.2f}%, worst KL {noise['kl_max']:.2e}")

    # the numbers, against a separate numpy calculation on disturbed logits
    other = work / "other"
    other.mkdir()
    total = {"kl": 0.0, "top1": 0.0, "nll": 0.0, "nll_ref": 0.0, "worst": 0.0}
    for s in seqs:
        noisy = want[s["name"]] + 0.3 * torch.randn(want[s["name"]].shape, generator=gen, dtype=torch.float32)
        save_file({"ids": torch.tensor(s["ids"]), "logits": noisy}, other / f"{s['name']}.safetensors")
        p, q = (np.exp(x - x.max(1, keepdims=True)) for x in (want[s["name"]].double().numpy(), noisy.double().numpy()))
        p, q = p / p.sum(1, keepdims=True), q / q.sum(1, keepdims=True)
        kl = (p * np.log(p / q)).sum(1)
        at = np.arange(len(kl) - 1)
        total["kl"] += kl.sum()
        total["top1"] += (p.argmax(1) == q.argmax(1)).sum()
        total["nll_ref"] -= np.log(p[at, s["ids"][1:]]).sum()
        total["nll"] -= np.log(q[at, s["ids"][1:]]).sum()
        total["worst"] = max(total["worst"], kl.max())
    run_cli(ckpt, set_file, "--ours", other, "--out", work / "other.json", "--moe", "per-seq")
    got = json.loads((work / "other.json").read_text())["sets"][str(set_file)]["groups"]["ALL"]
    n, n1 = sum(LENGTHS.values()), sum(LENGTHS.values()) - len(LENGTHS)
    for key, value in (("kl", total["kl"] / n), ("top1", total["top1"] / n), ("loss_ref", total["nll_ref"] / n1), ("loss", total["nll"] / n1), ("kl_max", total["worst"])):
        assert math.isclose(got[key], value, rel_tol=1e-9), (key, got[key], value)

    # negative controls: the checkpoint differs from what "our engine" used in one place
    busy = experts_used[5].argsort(descending=True)[:2].tolist()
    expert = "layers.5.ffn.experts.{}."

    def one_weight(t):
        w = t.get(expert.format(busy[0]) + "w1.weight")
        if w is not None:
            w[3, 4] ^= 0b0110  # one FP4 value
        return w is not None

    tables = {}

    def swap_experts(t):  # collect first, the two experts may be in different files
        names = [n for n in t if n.startswith((expert.format(busy[0]), expert.format(busy[1])))]
        for n in names:
            e = int(n.split(".")[4])
            t[n] = tables[n.replace(f"experts.{e}.", f"experts.{busy[0] + busy[1] - e}.")]
        return bool(names)

    def engram_row(t):
        w = t.get("layers.4.engram.embed.weight")
        if w is not None:
            row = int(loaded[0].hashes[50, 1, 3])
            w.view(torch.uint8)[row] ^= 0x80  # change every sign in one row of the second table
        return w is not None

    edit_tensor(ckpt, lambda t: tables.update({n: v.clone() for n, v in t.items() if n.startswith("layers.5.ffn.experts.")}) and False)
    for label, edit in (("one FP4 value of one expert changed", one_weight), ("two experts of layer 5 swapped", swap_experts), ("one Engram row changed", engram_row)):
        bad = work / label.replace(" ", "-")
        shutil.copytree(ckpt, bad)
        edit_tensor(bad, edit)
        run_cli(bad, set_file, "--ours", ours, "--out", bad / "r.json", "--moe", "per-seq")
        r = json.loads((bad / "r.json").read_text())["sets"][str(set_file)]
        v, same = r["groups"]["ALL"], sum(q["identical_logits"] for q in r["sequences"])
        print(f"    {label}: KL {v['kl']:.2e}, top-1 {100 * v['top1']:.2f}%, worst KL {v['kl_max']:.2e}, {same}/5 sequences still identical")
        assert v["kl"] > 0 and same < 5
        if "swapped" in label:
            assert v["kl"] > 10 * noise["kl"]

    # logits for other tokens, and the memory floor
    shutil.copytree(ours, work / "wrong")
    save_file({"ids": torch.tensor([1, 2, 3]), "logits": want["b-tiny"]}, work / "wrong" / "b-tiny.safetensors")
    run_cli(ckpt, set_file, "--ours", work / "wrong", "--out", work / "x.json", ok=1)
    assert "ABORT" in run_cli(ckpt, set_file, "--ours", ours, "--out", work / "x.json", "--min-avail-gib", 100000, ok=3)
    assert not (work / "x.json").exists()


def test_hf_names(work):
    """The same model under transformers-style names (model.layers.N.self_attn..., weight_scale_inv is not used here)."""
    ckpt = work / "hf"
    cfg = make_checkpoint(ckpt, "hf")
    assert any(".self_attn." in n for n in rc.read_header(next(ckpt.glob("*.safetensors")))[0])
    ids = list(range(3, 60))
    (work / "one.json").write_text(json.dumps([{"name": "x", "group": "g", "ids": ids}]))
    model = official_model(ckpt, cfg, work / "hf-converted")
    run_cli(ckpt, work / "one.json", "--save-logits", work / "hf-out", "--moe", "per-seq")
    assert torch.equal(read_logits(work / "hf-out", "x"), whole(model, ids))


# ---------------------------------------------------------------- the released checkpoint's metadata


def test_released_names(work, meta):
    """Files with the released checkpoint's real headers and no data (sparse): every name, dtype and shape must fit the modules."""
    data, at, folder = (meta / "headers.bin").read_bytes(), 0, work / "released"
    folder.mkdir()
    for i in range(1, 49):
        size = struct.unpack("<Q", data[at : at + 8])[0] + 8
        header = json.loads(data[at + 8 : at + size])
        end = max(e["data_offsets"][1] for n, e in header.items() if n != "__metadata__")
        with open(folder / f"model-{i:05d}-of-00048.safetensors", "wb") as f:
            f.write(data[at : at + size])
            f.truncate(size + end)
        at += size
    (folder / "set.json").write_text(json.dumps([{"name": "x", "group": "g", "ids": [0, 1]}]))
    r = subprocess.run([sys.executable, str(HERE / "refcheck.py"), "--ckpt", str(folder), "--set", str(folder / "set.json"), "--dry-run", "--min-avail-gib", "0.5"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.count("parameters fit") == 40, r.stderr[-3000:]
    print("    " + "\n    ".join(r.stdout.splitlines()[:3]))


def test_engram_hashes(meta):
    """DeepSeek's hash with the released tokenizer: our tokenizer stand-in against transformers, and against our engine's tables."""
    from transformers import AutoTokenizer

    args = M.ModelArgs(**json.loads((HERE / "official" / "config.json").read_text()))
    args.max_batch_size, args.max_seq_len = 1, 512
    layout = M.EngramLayout.from_args(args)
    a, b = (M.NgramHashState(args, layout, t) for t in (rc.CheckpointTokenizer(meta), AutoTokenizer.from_pretrained(meta)))
    for (n, x), (_, y) in zip(a.named_buffers(), b.named_buffers(), strict=True):
        assert n == "cache" or torch.equal(x, y), n
    ours = json.loads(next(meta.glob("*engram*.json")).read_text())
    assert a.token_map.tolist() == ours["token_map"] and a.primes.tolist() == ours["primes"] and a.offsets.tolist() == ours["offsets"] and a.multipliers.tolist() == ours["multipliers"]
    ids = ours["check"]["ids"]
    got = a(torch.tensor([ids]), 0)[0]
    assert got.amax((0, 2)).tolist() < list(args.engram_num_embeddings)
    assert got.tolist() == ours["check"]["hashes"], "the engine's hash check"


if __name__ == "__main__":
    work = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="refcheck-"))
    work.mkdir(parents=True, exist_ok=True)
    tests = [(test_formats,), (test_hand_computed,), (test_quantizers_against_oracle,), (test_gemm_against_oracle,), (test_attention_against_oracle,), (test_sinkhorn_against_oracle,), (test_ffn_tap,),
             (test_streaming_runner, work), (test_hf_names, work)]  # fmt: skip
    if os.environ.get("REFCHECK_META"):
        meta = Path(os.environ["REFCHECK_META"])
        tests += [(test_released_names, work, meta), (test_engram_hashes, meta)]
    else:
        print("SKIP test_released_names, test_engram_hashes: REFCHECK_META is not set")
    for test, *params in tests:
        print(test.__name__, flush=True)
        test(*params)
        print("  ok", flush=True)
    print(f"{len(tests)} tests passed")
