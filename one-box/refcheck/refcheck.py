#!/usr/bin/env python3
"""refcheck.py: run DeepSeek's own model.py for DeepSeek-V4.1-Flash on one GPU, one layer at a time from the official
checkpoint, and compare its next-token logits with logits our engine saved (`ds41-kl make`).

  refcheck.py --ckpt DIR --set set.json --ours kl/ref4 --out result.json [--names a,b] [--backend torch|tilelang]

official/ holds DeepSeek's files, unmodified. Their classes do the maths: Block, Engram, RMSNorm, ParallelEmbedding,
ParallelHead, NgramHashState. This file does what Transformer.forward does around them, with three changes:
  - one layer's weights are in memory at a time; every sequence goes through a layer before the next layer is loaded;
  - the Engram tables stay on disk: only the rows the sequences hash to are read, into a small table with renumbered rows;
  - --moe batched (default) gives the MoE the tokens of all sequences in one call. MoE.forward treats every token on its
    own, so only FP32 summation order can change; --moe per-seq makes the same calls as DeepSeek's loop, but is slower.
DeepSeek's logits are the reference: KL(DeepSeek || ours) in nats per position, as in ds41-kl.
"""

import argparse
import dataclasses
import gc
import hashlib
import importlib
import json
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
SHARED = ("compress_kv", "index_k", "topk_idxs", "candidates")  # the fields of model.py's SharedAttentionRuntime
GIB = 2**30


# ---------------------------------------------------------------- memory guard


def mem_available_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GIB
    raise RuntimeError("no MemAvailable in /proc/meminfo")


class MemGuard(threading.Thread):
    """Ends the process with exit code 3 as soon as MemAvailable drops below the floor."""

    def __init__(self, floor_gib):
        super().__init__(daemon=True)
        self.floor, self.lowest = floor_gib, mem_available_gib()

    def check(self, need_gib=0.0, what=""):
        available = mem_available_gib()
        self.lowest = min(self.lowest, available)
        if available - need_gib < self.floor:
            need = f", {what} needs {need_gib:.1f} GiB" if need_gib else ""
            print(f"[refcheck] ABORT: {available:.1f} GiB MemAvailable{need}, floor {self.floor:.1f} GiB", file=sys.stderr, flush=True)
            sys.stdout.flush()
            os._exit(3)

    def run(self):
        while True:
            self.check()
            time.sleep(0.25)


# ---------------------------------------------------------------- safetensors, without the safetensors package

DTYPES = {
    "F32": torch.float32, "BF16": torch.bfloat16, "I64": torch.int64, "I8": torch.int8,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu,
}  # fmt: skip


def read_header(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


def pread_into(fd, view, offset):
    done = 0
    while done < len(view):
        n = os.preadv(fd, [view[done : done + (1 << 30)]], offset + done)
        assert n > 0, "unexpected end of file"
        done += n


class Files:
    """Tensors of one or more safetensors files, read with pread into fresh CPU memory."""

    def __init__(self, paths, rename=lambda name: name):
        self.entries, self.fds = {}, {}
        for path in paths:
            header, base = read_header(path)
            self.fds[path] = os.open(path, os.O_RDONLY)
            for name, e in header.items():
                start, end = e["data_offsets"]
                assert rename(name) not in self.entries, f"{name} appears twice"
                self.entries[rename(name)] = (self.fds[path], base + start, end - start, e["dtype"], tuple(e["shape"]))

    def close(self):
        for fd in self.fds.values():
            os.close(fd)

    def read(self, name):
        fd, offset, size, dtype, shape = self.entries[name]
        raw = torch.empty(size, dtype=torch.uint8, device="cpu")
        pread_into(fd, memoryview(raw.numpy()), offset)
        os.posix_fadvise(fd, offset, size, os.POSIX_FADV_DONTNEED)  # give the page cache back, the GPU shares this memory
        return raw.view(DTYPES[dtype]).view(shape)

    def read_rows(self, name, rows, pool):
        fd, offset, _, dtype, (count, width) = self.entries[name]
        assert DTYPES[dtype].itemsize == 1 and rows.min() >= 0 and rows.max() < count, (name, rows.min(), rows.max(), count)
        raw = torch.empty(len(rows) * width, dtype=torch.uint8, device="cpu")
        view, rows = memoryview(raw.numpy()), rows.tolist()

        def part(first):
            for i in range(first, min(first + 1024, len(rows))):
                pread_into(fd, view[i * width : (i + 1) * width], offset + rows[i] * width)

        list(pool.map(part, range(0, len(rows), 1024)))
        return raw.view(DTYPES[dtype]).view(len(rows), width)


def write_safetensors(path, tensors):
    names = {v: k for k, v in DTYPES.items()}
    header, at = {}, 0
    for name, t in tensors.items():
        size = t.numel() * t.itemsize
        header[name] = {"dtype": names[t.dtype], "shape": list(t.shape), "data_offsets": [at, at + size]}
        at += size
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for t in tensors.values():
            f.write(memoryview(t.cpu().contiguous().view(-1).view(torch.uint8).numpy()))
    os.replace(tmp, path)


def model_name(name):
    """Hugging Face name -> model.py name, as in convert.py (the released checkpoint already uses the model.py names)."""
    name = name.removeprefix("model.").replace("self_attn", "attn")
    if not name.startswith("vision."):
        name = name.replace("mlp", "ffn")
    return name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")


def open_checkpoint(ckpt):
    index = Path(ckpt, "model.safetensors.index.json")
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else sorted(p.name for p in Path(ckpt).glob("*.safetensors"))
    assert files, f"no safetensors files in {ckpt}"
    return Files([str(Path(ckpt, f)) for f in files], model_name)


# ---------------------------------------------------------------- DeepSeek's code


def import_official(folder, backend, accum):
    """Import official/model.py. Its `from kernel import ...` finds DeepSeek's kernel.py or our PyTorch version."""
    sys.dont_write_bytecode = True  # keep official/ as DeepSeek shipped it
    sys.path.insert(0, str(folder))
    if backend == "torch":
        spec = importlib.util.spec_from_file_location("kernel", HERE / "torch_kernels.py")
        kernel = importlib.util.module_from_spec(spec)
        sys.modules["kernel"] = kernel
        spec.loader.exec_module(kernel)
        kernel.ACCUM = accum
    import model

    assert Path(model.__file__).resolve().parent == Path(folder).resolve(), model.__file__
    return model


class CheckpointTokenizer:
    """The two things engram.py uses of a transformers tokenizer, so that transformers is not needed."""

    def __init__(self, ckpt):
        from tokenizers import Tokenizer

        self.backend_tokenizer = Tokenizer.from_file(str(Path(ckpt, "tokenizer.json")))

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


class FFNTap(nn.Module):
    """Stands in for block.ffn in --moe batched. The first pass over a sequence keeps the MoE's input and stops there; after
    the real MoE has run on the tokens of all sequences, a second pass hands this sequence's part back to Block.forward.
    Should the second pass arrive with another input (a GPU library that is not reproducible), the real MoE runs on that."""

    class Stop(Exception):
        pass

    def __init__(self, moe):
        super().__init__()
        self.moe, self.seen, self.output, self.redone = moe, None, None, 0

    def forward(self, x, image_mask=None):
        assert image_mask is None
        if self.output is None:
            self.seen = x
            raise FFNTap.Stop
        if not torch.equal(x, self.seen):
            self.redone += 1
            return self.moe(x, None)
        return self.output


@dataclasses.dataclass
class Sequence:
    set_index: int
    name: str
    group: str
    ids: list
    h: torch.Tensor | None = None  # [1, s, hc, dim]
    pre_mix: torch.Tensor | None = None  # [1, s, hc]
    shared: dict = dataclasses.field(default_factory=lambda: dict.fromkeys(SHARED))
    hashes: torch.Tensor | None = None  # [s, engram layers, hash columns], on the CPU


class Runner:
    def __init__(self, M, args, ckpt, tokenizer, device, moe="batched", threads=8):
        self.M, self.args, self.ckpt, self.device, self.moe = M, args, ckpt, torch.device(device), moe
        self.pool, self.row_pool, self.redone = ThreadPoolExecutor(threads), ThreadPoolExecutor(32), 0
        # what Transformer.__init__ sets, for one process
        M.world_size, M.rank = 1, 0
        M.default_dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
        self.layout = M.EngramLayout.from_args(args)
        with torch.device(self.device):
            self.hasher = M.NgramHashState(args, self.layout, tokenizer) if self.layout is not None and tokenizer is not None else None

    # -- weights

    def wanted(self, module, prefix):
        """{parameter name: checkpoint names it is made of}; fails if anything is missing or left over under `prefix`."""
        wanted = {}
        for name in (n for n, _ in module.named_parameters()):
            full = prefix + name
            wanted[name] = [full, full.removesuffix("weight") + "scale"] if name.endswith("wo_a.weight") else [full]
        used = {n for names in wanted.values() for n in names}
        have = {n for n in self.ckpt.entries if n.startswith(prefix)} if prefix.startswith("layers.") else used & set(self.ckpt.entries)
        assert used == have, f"{prefix}: missing {sorted(used - have)[:5]}, not used {sorted(have - used)[:5]}"
        return wanted

    def convert(self, name, tensors):
        """What convert.py does to the values: wo_a becomes BF16, I8 expert weights are packed FP4."""
        weight = tensors[0]
        if name.endswith("wo_a.weight"):
            scale = tensors[1]
            out_block, in_block = weight.size(0) // scale.size(0), weight.size(1) // scale.size(1)
            assert (out_block, in_block) in ((32, 32), (128, 128))
            weight = weight.unflatten(0, (-1, out_block)).unflatten(-1, (-1, in_block)).float() * scale[:, None, :, None].float()
            return weight.flatten(2, 3).flatten(0, 1).bfloat16()
        if weight.dtype == torch.int8:
            assert ".experts." in name
            return weight.view(torch.float4_e2m1fn_x2)
        return weight

    def check_fit(self, name, param, dtype, shape):
        ok = dtype == param.dtype or (dtype == torch.bfloat16 and param.dtype == torch.float32)  # model.py keeps some BF16 weights in FP32
        assert ok and shape == param.shape, f"{name}: {dtype} {tuple(shape)} in the checkpoint, {param.dtype} {tuple(param.shape)} in the model"

    def load(self, module, prefix, skip=()):
        params = dict(module.named_parameters())
        wanted = [(n, names) for n, names in self.wanted(module, prefix).items() if n not in skip]
        for i in range(0, len(wanted), 64):  # at most 64 parameters in host memory at once
            chunk = wanted[i : i + 64]
            for (name, _), tensors in zip(chunk, self.pool.map(lambda w: [self.ckpt.read(n) for n in w[1]], chunk)):
                value = self.convert(name, tensors)
                self.check_fit(prefix + name, params[name], value.dtype, value.shape)
                with torch.no_grad():
                    params[name].copy_(value)
        return module

    def build_layer(self, layer_id, layout, device):
        with torch.device(device):
            return self.M.Block(layer_id, self.args, layout)

    def layer_bytes(self, layer_id):
        prefix = f"layers.{layer_id}."
        return sum(e[2] for n, e in self.ckpt.entries.items() if n.startswith(prefix) and ".engram.embed." not in n)

    def load_layer(self, layer_id, seqs):
        """The layer with its weights, and for an Engram layer each sequence's hash ids renumbered into the small table."""
        if self.layout is None or layer_id not in self.layout.layer_ids:
            return self.load(self.build_layer(layer_id, self.layout, self.device), f"layers.{layer_id}."), None
        column = self.layout.layer_ids.index(layer_id)
        ids = [s.hashes[:, column].numpy() for s in seqs]
        rows, renumbered = np.unique(np.concatenate([i.ravel() for i in ids]), return_inverse=True)
        table = {}
        for part in ("weight", "scale"):
            name = f"layers.{layer_id}.engram.embed.{part}"
            assert self.ckpt.entries[name][4][0] == self.layout.num_embeddings[column], f"{name}: rows"
            table[f"engram.embed.{part}"] = self.ckpt.read_rows(name, rows, self.row_pool)
        sizes = list(self.layout.num_embeddings)
        sizes[column] = len(rows)
        layer = self.build_layer(layer_id, dataclasses.replace(self.layout, num_embeddings=tuple(sizes)), self.device)
        self.load(layer, f"layers.{layer_id}.", skip=table)
        params = dict(layer.named_parameters())
        for name, value in table.items():
            self.check_fit(name, params[name], value.dtype, value.shape)
            with torch.no_grad():
                params[name].copy_(value)
        cuts = np.cumsum([i.size for i in ids])[:-1]
        small = [torch.from_numpy(r.reshape(i.shape)).to(self.device)[None] for r, i in zip(np.split(renumbered.ravel(), cuts), ids)]
        return layer, small

    # -- forward

    @torch.inference_mode()
    def embed(self, seqs):
        args = self.args
        with torch.device(self.device):
            embed = self.M.ParallelEmbedding(args.vocab_size, args.dim)
        self.load(embed, "embed.")
        for s in seqs:
            h = embed(torch.tensor([s.ids], device=self.device))
            s.h = h.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
            s.pre_mix = self.M.make_identity_pre_mix(s.h, args.hc_mult)

    @torch.inference_mode()
    def hash(self, seqs):
        if self.hasher is not None:
            for s in seqs:
                s.hashes = self.hasher(torch.tensor([s.ids], device=self.device), 0, None)[0].cpu()

    @torch.inference_mode()
    def run_layer(self, layer, seqs, small_ids):
        shared = self.M.shared_attn
        assert set(vars(shared)) == set(SHARED), "SharedAttentionRuntime has other fields than this script knows"
        fresh = [(m, k, b) for m in layer.modules() for k, b in m._buffers.items() if b is not None and k != "freqs_cis"]

        def block(s):
            """Block.forward with this sequence's shared state and with unused caches, which the sequence then owns."""
            for m, k, b in fresh:
                m._buffers[k] = b.clone()
            for k in SHARED:
                setattr(shared, k, s.shared[k])
            return layer(s.h, 0, s.pre_mix, None)

        def keep(s, result):
            s.h, s.pre_mix = result
            s.shared = {k: getattr(shared, k) for k in SHARED}
            if not torch.isfinite(s.h).all():
                raise RuntimeError(f"{s.name}: non-finite values after layer {layer.layer_id}")

        if layer.engram is not None:
            for s, ids in zip(seqs, small_ids):
                s.h = layer.engram(s.h, ids, None)
        if self.moe == "per-seq":
            for s in seqs:
                keep(s, block(s))
            return
        moe, tap = layer.ffn, FFNTap(layer.ffn)
        layer.ffn = tap
        inputs = []
        for s in seqs:
            tap.seen = tap.output = None
            try:
                block(s)
            except FFNTap.Stop:
                inputs.append(tap.seen)
        assert len(inputs) == len(seqs)
        outputs = moe(torch.cat(inputs, dim=1), None).split([x.size(1) for x in inputs], dim=1)
        for s, x, y in zip(seqs, inputs, outputs):
            tap.seen, tap.output = x, y
            keep(s, block(s))
        layer.ffn = moe
        self.redone += tap.redone

    @torch.inference_mode()
    def collapse(self, layer, seqs):
        for s in seqs:
            s.h, s.pre_mix, s.shared = layer.hc_pre(s.h, s.pre_mix), None, None

    @torch.inference_mode()
    def logits(self, seqs):
        """Yields (sequence, [s, vocab] FP32): Transformer.forward's last lines, but for every position."""
        args = self.args
        with torch.device(self.device):
            norm = self.M.RMSNorm(args.dim, args.norm_eps)
            head = self.M.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
        self.load(norm, "norm.")
        self.load(head, "head.")
        for s in seqs:
            yield s, head(norm(s.h), full_logits=True)[0]


# ---------------------------------------------------------------- comparison, as in ds41-kl


@torch.inference_mode()
def compare(reference, ours, ids):
    """[s, vocab] FP32 logits. KL(reference || ours) per position in nats, top-1 agreement, both losses on the next token."""
    t, kl, same, nll_ref, nll = len(ids), [], 0, 0.0, 0.0
    target = torch.tensor(ids[1:], device=reference.device)
    largest, total = 0.0, 0.0
    for a in range(0, t, 64):
        p, q = (x[a : a + 64].double().log_softmax(-1) for x in (reference, ours))
        kl.append((p.exp() * (p - q)).sum(-1))
        same += (p.argmax(-1) == q.argmax(-1)).sum().item()
        part = target[a : a + 64].unsqueeze(-1)
        nll_ref -= p[: len(part)].gather(1, part).sum().item()
        nll -= q[: len(part)].gather(1, part).sum().item()
        diff = (p - q).abs()
        largest, total = max(largest, diff.max().item()), total + diff.sum().item()
    kl = torch.cat(kl)
    return {
        "tokens": t, "kl": kl.mean().item(), "top1": same / t, "loss_ref": nll_ref / (t - 1), "loss": nll / (t - 1),
        "kl_max": kl.max().item(), "kl_max_at": kl.argmax().item(), "kl_median": kl.median().item(),
        "identical_logits": torch.equal(reference, ours), "logprob_diff_mean": total / reference.numel(), "logprob_diff_max": largest,
        "kl_by_position": [float(f"{v:.3g}") for v in kl.tolist()],
    }  # fmt: skip


def summarise(rows):
    groups = {}
    for r in rows:
        for g in (r["group"], "ALL"):
            groups.setdefault(g, []).append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        n, n1 = sum(r["tokens"] for r in rs), sum(r["tokens"] - 1 for r in rs)
        worst = max(rs, key=lambda r: r["kl_max"])
        positions = [v for r in rs for v in r["kl_by_position"]]
        out[g] = {
            "tokens": n, "kl": sum(r["kl"] * r["tokens"] for r in rs) / n, "top1": sum(r["top1"] * r["tokens"] for r in rs) / n,
            "loss_ref": sum(r["loss_ref"] * (r["tokens"] - 1) for r in rs) / n1, "loss": sum(r["loss"] * (r["tokens"] - 1) for r in rs) / n1,
            "kl_max": worst["kl_max"], "kl_max_at": [worst["name"], worst["kl_max_at"]], "kl_median": float(np.median(positions)),
            "kl_p99": float(np.percentile(positions, 99)),
        }  # fmt: skip
    return out


def print_summary(groups):
    for g, v in groups.items():
        name, at = v["kl_max_at"]
        print(f"[refcheck] {g:>8}: {v['tokens']:>6} tokens, KL {v['kl']:.4f} ({v['kl']:.2e}), top-1 {100 * v['top1']:.2f}%, loss {v['loss']:.4f} "
              f"(reference {v['loss_ref']:.4f}), worst KL {v['kl_max']:.2f} ({name} token {at}), median KL {v['kl_median']:.2e}, p99 {v['kl_p99']:.2e}")  # fmt: skip


# ---------------------------------------------------------------- main


def dry_run(runner, args):
    """Check the checkpoint's names, dtypes and shapes against every module, without reading any weights."""
    for i in range(args.n_layers):
        layer = runner.build_layer(i, runner.layout, "meta")
        params = dict(layer.named_parameters())
        for name, sources in runner.wanted(layer, f"layers.{i}.").items():
            _, _, size, dtype, shape = runner.ckpt.entries[sources[0]]
            dtype = DTYPES[dtype]
            if name.endswith("wo_a.weight"):
                assert dtype == torch.float8_e4m3fn
                dtype = torch.bfloat16
            elif dtype == torch.int8:
                dtype = torch.float4_e2m1fn_x2
            runner.check_fit(f"layers.{i}.{name}", params[name], dtype, shape)
        print(f"[refcheck] layer {i}: {len(params)} parameters fit, {runner.layer_bytes(i) / GIB:.2f} GiB without Engram tables")
    runner.M.precompute_freqs_cis.cache_clear()  # it holds meta tensors now


def load_sequences(a):
    seqs = []
    for k, path in enumerate(a.set):
        seqs += [Sequence(k, s["name"], s["group"], s["ids"]) for s in json.loads(Path(path).read_text())]
    if a.names:
        wanted = a.names.split(",")
        unknown = set(wanted) - {s.name for s in seqs}
        assert not unknown, f"not in the set: {sorted(unknown)}"
        seqs = [s for s in seqs if s.name in wanted]
    assert all(len(s.ids) >= 2 for s in seqs) and len({(s.set_index, s.name) for s in seqs}) == len(seqs) > 0
    return seqs


def our_logits(a, s):
    f = Files([str(Path(a.ours[s.set_index], f"{s.name}.safetensors"))])
    try:
        assert f.read("ids").tolist() == s.ids, f"{s.name}: our logits are for other tokens"
        return f.read("logits")
    finally:
        f.close()


def save_state(path, key, layer, seqs):
    keep = [{"h": s.h, "pre_mix": s.pre_mix, "shared": s.shared} for s in seqs]
    torch.save({"key": key, "layer": layer, "seqs": keep}, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="the official checkpoint (Hugging Face layout)")
    ap.add_argument("--set", nargs="+", required=True, help="one or more set files: [{name, group, ids}]")
    ap.add_argument("--ours", nargs="+", help="one folder of <name>.safetensors per set file (ids, logits)")
    ap.add_argument("--out", help="result file (json)")
    ap.add_argument("--names", help="only these sequences, separated by commas")
    ap.add_argument("--backend", choices=("torch", "tilelang"), default="torch")
    ap.add_argument("--accum", choices=("dense", "blocks"), default="dense", help="summation order of the torch backend's GEMMs")
    ap.add_argument("--moe", choices=("batched", "per-seq"), default="batched")
    ap.add_argument("--save-logits", metavar="DIR", help="write DeepSeek's logits, in the format of --ours")
    ap.add_argument("--state", metavar="FILE", help="save the state here every --state-every layers, and resume from it")
    ap.add_argument("--state-every", type=int, default=5)
    ap.add_argument("--config", default=str(HERE / "official" / "config.json"))
    ap.add_argument("--official", default=str(HERE / "official"), help="folder with DeepSeek's model.py")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-avail-gib", type=float, default=12.0, help="abort when MemAvailable falls below this")
    ap.add_argument("--dry-run", action="store_true", help="only check names, dtypes and shapes against the checkpoint headers")
    a = ap.parse_args(argv)
    assert a.dry_run or (a.out and a.ours and len(a.ours) == len(a.set)) or (a.save_logits and not a.ours), "--out and one --ours folder per --set, or --save-logits alone"

    guard = MemGuard(a.min_avail_gib)
    guard.check()
    guard.start()
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")  # if memory does run out, the kernel takes this process first

    t0 = time.time()
    seqs = load_sequences(a)
    torch.set_default_dtype(torch.bfloat16)  # as generate.py
    torch.backends.cuda.matmul.allow_tf32 = False
    M = import_official(a.official, a.backend, a.accum)
    longest = max(len(s.ids) for s in seqs)
    margs = M.ModelArgs(**json.loads(Path(a.config).read_text()))
    margs.max_batch_size, margs.max_seq_len = 1, (longest + 63) // 64 * 64  # cache sizes only
    ckpt = open_checkpoint(a.ckpt)
    if a.dry_run:
        return dry_run(Runner(M, margs, ckpt, None, "cpu"), margs)
    if a.ours:  # fail now rather than after the last layer
        for s in seqs:
            f = Files([str(Path(a.ours[s.set_index], f"{s.name}.safetensors"))])
            assert f.read("ids").tolist() == s.ids and f.entries["logits"][3:] == ("F32", (len(s.ids), margs.vocab_size)), s.name
            f.close()
    if a.save_logits:
        assert len({s.name for s in seqs}) == len(seqs), "--save-logits needs names that differ between the sets"
        Path(a.save_logits).mkdir(parents=True, exist_ok=True)

    device = torch.device(a.device)
    cuda = device.type == "cuda"
    torch.set_default_device(device)  # as generate.py
    runner = Runner(M, margs, ckpt, CheckpointTokenizer(a.ckpt) if margs.engram_layer_ids else None, device, a.moe)
    runner.hash(seqs)
    code = {f: hashlib.sha256(Path(p, f).read_bytes()).hexdigest()[:16]
            for p, fs in ((a.official, ("model.py", "engram.py", "kernel.py")), (HERE, ("refcheck.py", "torch_kernels.py"))) for f in fs}  # fmt: skip
    key = json.dumps([a.backend, a.accum, a.moe, code, [(s.set_index, s.name, s.ids) for s in seqs], dataclasses.asdict(margs)])
    first = 0
    if a.state and Path(a.state).exists():
        saved = torch.load(a.state, map_location=device, weights_only=True)
        assert saved["key"] == key, f"{a.state} belongs to a run with other sequences, code or options"
        first = saved["layer"]
        for s, kept in zip(seqs, saved["seqs"], strict=True):
            s.h, s.pre_mix, s.shared = kept["h"], kept["pre_mix"], kept["shared"]
        print(f"[refcheck] resuming after layer {first - 1}")
    else:
        runner.embed(seqs)
    print(f"[refcheck] {len(seqs)} sequences, {sum(len(s.ids) for s in seqs)} tokens, backend {a.backend}"
          f"{f' ({a.accum})' if a.backend == 'torch' else ''}, MoE {a.moe}, {time.time() - t0:.1f}s", flush=True)  # fmt: skip

    layers, peak = [], 0.0
    for i in range(first, margs.n_layers):
        guard.check(runner.layer_bytes(i) / GIB + 4, f"layer {i}")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        layer, small_ids = runner.load_layer(i, seqs)
        if cuda:
            torch.cuda.synchronize()
        t2 = time.time()
        runner.run_layer(layer, seqs, small_ids)
        if i == margs.n_layers - 1:
            runner.collapse(layer, seqs)
        if cuda:
            torch.cuda.synchronize()
        t3 = time.time()
        gpu = torch.cuda.max_memory_allocated() / GIB if cuda else 0.0
        del layer, small_ids
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()  # so that MemAvailable counts it for the next layer
        peak = max(peak, gpu)
        layers.append({"layer": i, "load_s": round(t2 - t1, 2), "run_s": round(t3 - t2, 2), "gpu_peak_gib": round(gpu, 2), "mem_available_gib": round(mem_available_gib(), 1)})
        print(f"[refcheck] layer {i + 1}/{margs.n_layers}: load {t2 - t1:.1f}s, run {t3 - t2:.1f}s, GPU peak {gpu:.1f} GiB, MemAvailable {layers[-1]['mem_available_gib']} GiB", flush=True)
        if a.state and (i + 1) % a.state_every == 0 and i + 1 < margs.n_layers:
            save_state(a.state, key, i + 1, seqs)

    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for s, logits in runner.logits(seqs):
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"{s.name}: non-finite logits")
        if a.save_logits:
            write_safetensors(Path(a.save_logits, f"{s.name}.safetensors"), {"ids": torch.tensor(s.ids, device="cpu"), "logits": logits})
        if a.ours:
            rows.append((s.set_index, {"name": s.name, "group": s.group, **compare(logits, our_logits(a, s).to(device), s.ids)}))
        s.h = None
    if cuda:
        peak = max(peak, torch.cuda.max_memory_allocated() / GIB)

    if a.ours:
        sets = {}
        for k, path in enumerate(a.set):
            mine = [r for j, r in rows if j == k]
            if mine:
                print(f"[refcheck] == {path} against {a.ours[k]}")
                sets[path] = {"ours": a.ours[k], "groups": summarise(mine), "sequences": mine}
                print_summary(sets[path]["groups"])
        meta = {"moe_inputs_not_reproduced": runner.redone, "backend": a.backend, "accum": a.accum if a.backend == "torch" else None, "moe": a.moe, "torch": torch.__version__, "code_sha256": code,
                "seconds": round(time.time() - t0, 1), "gpu_peak_gib": round(peak, 2), "lowest_mem_available_gib": round(guard.lowest, 1), "layers": layers}  # fmt: skip
        Path(a.out).write_text(json.dumps({"meta": meta, "sets": sets}, indent=1))
    if runner.redone:
        print(f"[refcheck] note: {runner.redone} second passes did not repeat their MoE input bit for bit")
    print(f"[refcheck] done in {time.time() - t0:.1f}s, GPU peak {peak:.1f} GiB, lowest MemAvailable {guard.lowest:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
