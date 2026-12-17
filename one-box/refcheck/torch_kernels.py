"""Plain PyTorch versions of the six functions that DeepSeek's model.py imports from kernel.py.

Same signatures, shapes and dtypes as official/kernel.py, written from its semantics for readability, not speed.
refcheck.py registers this module under the name `kernel`, so official/model.py runs unmodified on top of it.

What is the same as the tilelang kernels: block sizes, scale formulas (FP32 constants included), clamps, round-to-nearest-even
on every cast, where values are cast to BF16 / FP8 / FP4, the online softmax in blocks of 64 with its BF16 attention weights.
What can differ: the last bits of FP32 sums and of multiply-adds (the GPU kernels use tensor cores and fused multiply-add).
Every output is rounded to BF16 afterwards except the Hyper-Connection coefficients, which stay FP32.

ACCUM picks the summation order of the two GEMMs:
  "dense"   one FP32 matrix product over all of K
  "blocks"  one product per 32 columns of K, added up in K order, as kernel.py does
Two runs that differ only in ACCUM show how far rounding alone moves the logits.
"""

import torch

ACCUM = "dense"
BLOCK_BYTES = 2 << 30  # "blocks": most bytes of partial products held at once

FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)  # E2M1, by 4-bit code
_fp4_pairs = {}  # device -> [256, 2]: the two values in a byte, low nibble first


def _f32(value, like):
    return torch.tensor(value, dtype=torch.float32, device=like.device)


def _pow2_ceil(x):
    """kernel.py fast_pow2(fast_log2_ceil(x)): the smallest power of two >= x, from the FP32 bits."""
    bits = x.view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return ((exponent + 127) << 23).view(torch.float32)


def _round_fp4(x):
    """Nearest E2M1 value, ties to the even code, for x in [-6, 6]: steps of 0.5 below 2, 1 below 4, 2 above."""
    a = x.abs()
    step = torch.where(a < 2, _f32(0.5, x), torch.where(a < 4, _f32(1.0, x), _f32(2.0, x)))
    return torch.round(x / step) * step


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    """FP8 E4M3, one scale per `block_size` values. inplace=True writes the dequantized values back to x."""
    assert x.dtype == torch.bfloat16 and x.size(-1) % block_size == 0
    g = x.float().unflatten(-1, (-1, block_size))
    amax = torch.maximum(g.abs().amax(-1, keepdim=True), _f32(1e-4, x))
    s = amax * _f32(1 / 448.0, x)
    if scale_fmt is not None:
        s = _pow2_ceil(s)
    y = (g / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((y.float() * s).to(torch.bfloat16).flatten(-2))
        return x
    return y.flatten(-2), s.squeeze(-1).to(scale_dtype)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    """FP4 E2M1, one scale per `block_size` values: a power of two (E8M0) or the E4M3 value nearest to amax / 6."""
    assert scale_dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    assert x.dtype == torch.bfloat16 and x.size(-1) % block_size == 0
    if not inplace:
        raise NotImplementedError("model.py only calls fp4_act_quant with inplace=True")
    g = x.float().unflatten(-1, (-1, block_size))
    amax = g.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = (torch.maximum(amax, _f32(6 * 2**-9, x)) / 6.0).to(torch.float8_e4m3fn).float()
    else:
        s = _pow2_ceil(torch.maximum(amax, _f32(6 * 2.0**-126, x)) * _f32(1 / 6.0, x))
    y = _round_fp4((g / s).clamp(-6.0, 6.0))
    x.copy_((y * s).to(torch.bfloat16).flatten(-2))
    return x


def unpack_fp4(w):
    """[N, K/2] bytes -> [N, K] FP32 values; the low nibble is the even column."""
    if w.device not in _fp4_pairs:
        pairs = [[FP4_VALUES[b & 15], FP4_VALUES[b >> 4]] for b in range(256)]
        _fp4_pairs[w.device] = torch.tensor(pairs, dtype=torch.float32, device=w.device)
    return torch.nn.functional.embedding(w.view(torch.uint8).int(), _fp4_pairs[w.device]).flatten(-2)


def _matmul(a, w):
    """a [M, K] times w [N, K] transposed. Both are FP32 and already scaled: every scale is a power of two, so scaling the
    factors gives the same bits as scaling the products."""
    if ACCUM == "dense":
        return a @ w.t()
    assert ACCUM == "blocks"
    m, n, blocks = a.size(0), w.size(0), a.size(1) // 32
    a = a.view(m, blocks, 32).transpose(0, 1)
    w = w.view(n, blocks, 32).permute(1, 2, 0)
    total = torch.zeros(m, n, dtype=torch.float32, device=a.device)
    step = max(1, min(32, BLOCK_BYTES // (4 * m * n)))
    for k in range(0, blocks, step):
        for part in torch.bmm(a[k : k + step], w[k : k + step]):
            total += part
    return total


def _scaled_act(a, a_s, block_size):
    assert a.dtype == torch.float8_e4m3fn and a.size(-1) % block_size == 0
    k = a.size(-1)
    return (a.float().view(-1, k // block_size, block_size) * a_s.float().view(-1, k // block_size, 1)).view(-1, k)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    """a [..., K] FP8 with a scale per (row, K block); b [N, K] FP8 with a scale per (N block, K block). BF16 out."""
    n, k = b.shape
    assert b.dtype == torch.float8_e4m3fn and torch.get_default_dtype() == torch.bfloat16
    assert b_s.shape == ((n + block_size - 1) // block_size, k // block_size)
    s = b_s.float().repeat_interleave(block_size, 0)[:n]  # one row of scales per output column
    w = (b.float().view(n, -1, block_size) * s.unsqueeze(-1)).view(n, k)
    return _matmul(_scaled_act(a, a_s, block_size), w).to(torch.bfloat16).view(*a.shape[:-1], n)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    """a [..., K] FP8 as above; b [N, K/2] packed FP4 with a scale per (row of b, 32 columns of K). BF16 out."""
    n, k = b.size(0), a.size(-1)
    assert b.dtype == torch.float4_e2m1fn_x2 and torch.get_default_dtype() == torch.bfloat16
    assert b.size(1) * 2 == k and b_s.shape == (n, k // 32)
    w = (unpack_fp4(b).view(n, -1, 32) * b_s.float().unsqueeze(-1)).view(n, k)
    return _matmul(_scaled_act(a, a_s, act_block_size), w).to(torch.bfloat16).view(*a.shape[:-1], n)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """q [b, s, h, d]; kv [b, n, d], shared by the heads and used as both K and V; topk_idxs [b, s, topk], -1 = no entry;
    attn_sink [h] adds exp(sink) to the softmax denominator. The softmax runs over blocks of 64 entries with a running
    maximum, and each block's weights are cast to BF16 before they multiply V, as in kernel.py."""
    assert q.dtype == kv.dtype == torch.bfloat16 and attn_sink.dtype == torch.float32 and topk_idxs.dtype == torch.int32
    out = torch.empty_like(q)
    for b in range(q.size(0)):
        queries = q[b].float()  # [s, h, d]
        s, h, d = queries.shape
        acc = torch.zeros(s, h, d, dtype=torch.float32, device=q.device)
        total = torch.zeros(s, h, dtype=torch.float32, device=q.device)
        top = torch.full((s, h), -1e30, dtype=torch.float32, device=q.device)
        for t in range(0, topk_idxs.size(2), 64):
            idx = topk_idxs[b, :, t : t + 64].long()  # [s, up to 64]
            used = idx != -1
            vals = kv[b][idx.clamp_min(0)].float().masked_fill_(~used.unsqueeze(-1), 0.0)
            scores = (queries @ vals.transpose(1, 2)).masked_fill_(~used.unsqueeze(1), -torch.inf) * softmax_scale
            new_top = torch.maximum(top, scores.amax(-1))
            decay = torch.exp(top - new_top)
            p = torch.exp(scores - new_top.unsqueeze(-1))
            total = total * decay + p.sum(-1)
            acc = acc * decay.unsqueeze(-1) + p.to(torch.bfloat16).float() @ vals
            top = new_top
        total = total + torch.exp(attn_sink - top)
        out[b] = (acc / total.unsqueeze(-1)).to(torch.bfloat16)
    return out


def _sum(x, dim):
    """The GPU kernel adds four values as (0 + 2) + (1 + 3)."""
    if x.size(dim) != 4:
        return x.sum(dim, keepdim=True)
    a, b, c, d = x.split(1, dim)
    return (a + c) + (b + d)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """mixes [b, s, (2 + hc) * hc] -> pre [b, s, hc], post [b, s, hc], comb [b, s, hc, hc], all FP32."""
    assert mixes.dtype == hc_scale.dtype == hc_base.dtype == torch.float32
    hc = hc_mult
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / _sum(comb, -1) + eps  # softmax over each row
    comb = comb / (_sum(comb, -2) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (_sum(comb, -1) + eps)
        comb = comb / (_sum(comb, -2) + eps)
    return pre, post, comb
