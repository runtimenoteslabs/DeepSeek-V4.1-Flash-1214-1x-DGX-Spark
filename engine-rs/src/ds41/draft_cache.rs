//! DS41_DRAFT_SLOTS=N (one box; 0 / unset: off): the DSpark stages' routed experts (3 x 128, MXFP4) stay on the SSD and the
//! N most used sit in a GPU pool. A draft never waits: an expert without a slot contributes nothing to that draft (the
//! slot kernels skip it) and a background thread reads it for later ones. The main model verifies every draft, so the
//! output can't change; only how many drafts are accepted can. (Idea: STBLarge's technical report, "Draft head that does
//! not wait"; this is an independent implementation.)
//! Store: `<shard_dir>/drafts_mx.bin` + `.json` (`ds41-draft-store`), expert (stage, e) as `[w1|s1|w3|s3|w2|s2]`, the
//! layout of experts_mx.bin.
use super::cfg::Cfg;
use super::load::Checkpoint;
use crate::readahead::{PageBuf, ALIGN, O_DIRECT};
use serde_json::json;
use std::cell::RefCell;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use tch::{Device, Kind, Tensor};

#[repr(C)]
struct CopyDesc { src: u64, slot: i32, pad: i32 }   // shim/ds41_mx.cu ExpertCopyDesc
extern "C" {
    fn ds41_scatter_expert_slots(descs: *const std::ffi::c_void, n: i32, w1: *mut std::ffi::c_void, s1: *mut std::ffi::c_void, w3: *mut std::ffi::c_void,
        s3: *mut std::ffi::c_void, w2: *mut std::ffi::c_void, s2: *mut std::ffi::c_void, bw: usize, bs: usize, st: *mut std::ffi::c_void) -> i32;
    fn rs_current_stream() -> *mut std::ffi::c_void;
}

pub fn slots() -> usize {
    static E: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_DRAFT_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
const BUFS: usize = 3;      // experts being read or waiting to be installed
const DECAY: f32 = 0.995;   // of a use count, per draft

struct Inner {
    slot_of: Vec<i32>, key_of: Vec<i32>,
    score: Vec<f32>,                 // per key, decayed use count
    pending: Vec<bool>,              // per key: handed to the reader
    free: Vec<usize>,                // staging buffers
    bufs: Vec<PageBuf>, desc: PageBuf,
    tx: Option<Sender<(usize, usize)>>, rx: Receiver<(usize, usize)>,
    thread: Option<std::thread::JoinHandle<()>>,
    drafts: u64, picks: u64, missed: u64, installed: u64,
}
pub struct DraftCache {
    dev: Device, ne: usize, stages: usize, bw: usize, bs: usize,
    pool: [Tensor; 6], table: Vec<Tensor>,
    hot: PathBuf,
    /// Per recorded draft graph (batch size): its routing tensors [rows, topk], read back after each replay.
    tops: RefCell<std::collections::HashMap<usize, Vec<Tensor>>>,
    tag: std::cell::Cell<Option<usize>>,
    inner: RefCell<Inner>,
}

impl DraftCache {
    pub fn open(dir: &Path, dev: Device) -> DraftCache {
        let t0 = std::time::Instant::now();
        let p = dir.join("drafts_mx.json");
        let v: serde_json::Value = serde_json::from_reader(std::fs::File::open(&p).unwrap_or_else(|e| panic!("{}: {e} (make it with ds41-draft-store)", p.display()))).unwrap();
        let g = |k: &str| v[k].as_u64().unwrap_or_else(|| panic!("drafts_mx.json: {k}")) as usize;
        let (ne, stages, bw, bs, stride) = (g("n_experts"), g("stages"), g("bw"), g("bs"), g("stride_bytes"));
        let total = ne * stages;
        let n = slots().clamp(1, total);
        let file = std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(dir.join("drafts_mx.bin")).expect("drafts_mx.bin");
        assert_eq!(file.metadata().unwrap().len() as usize, total * stride, "drafts_mx.bin size");
        let e = |b: usize| Tensor::empty([n as i64, b as i64], (Kind::Uint8, dev));
        let pool = [e(bw), e(bs), e(bw), e(bs), e(bw), e(bs)];
        let table: Vec<Tensor> = (0..stages).map(|_| Tensor::full([ne as i64], -1i64, (Kind::Int, dev))).collect();
        let hot = dir.join("draft_hot.bin");
        let mut score = vec![0f32; total];
        if let Ok(b) = std::fs::read(&hot) { if b.len() == total * 4 { for (s, c) in score.iter_mut().zip(b.chunks_exact(4)) { *s = f32::from_le_bytes(c.try_into().unwrap()); } } }
        let (tx, rq) = channel::<(usize, usize)>();
        let (tq, rx) = channel::<(usize, usize)>();
        let mut bufs: Vec<PageBuf> = (0..BUFS).map(|_| PageBuf::new(stride)).collect();
        let ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.as_mut().as_ptr() as usize).collect();
        let thread = std::thread::Builder::new().name("ds41-draft-io".into()).spawn(move || {
            while let Ok((key, buf)) = rq.recv() {
                let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[buf] as *mut u8, stride) };
                let mut off = 0usize;
                while off < stride {
                    let end = (off + (1 << 20)).min(stride);
                    let r = file.read_at(&mut dst[off..end], (key * stride + off) as u64).expect("O_DIRECT draft expert read");
                    assert!(r > 0, "drafts_mx.bin: short read");
                    off += r;
                }
                if tq.send((key, buf)).is_err() { return; }
            }
        }).expect("draft expert reader");
        let c = DraftCache { dev, ne, stages, bw, bs, pool, table, hot, tops: Default::default(), tag: Default::default(),
            inner: RefCell::new(Inner { slot_of: vec![-1; total], key_of: vec![-1; n], score, pending: vec![false; total], free: (0..BUFS).collect(), bufs,
                desc: PageBuf::new(ALIGN), tx: Some(tx), rx, thread: Some(thread), drafts: 0, picks: 0, missed: 0, installed: 0 }) };
        // the most used of earlier runs (else spread over the stages), read before serving
        let mut order: Vec<usize> = (0..total).map(|i| (i % stages) * ne + i / stages).collect();
        { let i = c.inner.borrow(); order.sort_by(|&a, &b| i.score[b].total_cmp(&i.score[a])); }
        for &k in order.iter().take(n) {
            while c.inner.borrow().free.is_empty() { c.install(true); }
            c.request(k);
        }
        while c.inner.borrow().pending.iter().any(|&p| p) { c.install(true); }
        eprintln!("[ds41-draft] {n} of {total} draft experts in memory ({:.2} GiB instead of {:.2}), filled in {:.1}s", (n * 3 * (bw + bs)) as f64 / (1u64 << 30) as f64,
            (total * 3 * (bw + bs)) as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
        c
    }
    pub fn pool_ptrs(&self) -> super::kern::CachePoolPtrs {
        let p = &self.pool;
        super::kern::CachePoolPtrs::Raw([p[0].data_ptr(), p[1].data_ptr(), p[2].data_ptr(), p[3].data_ptr(), p[4].data_ptr(), p[5].data_ptr()])
    }
    pub fn table(&self, stage: usize) -> &Tensor { &self.table[stage] }
    pub fn n_experts(&self) -> i64 { self.ne as i64 }

    fn request(&self, key: usize) -> bool {
        let mut i = self.inner.borrow_mut();
        if i.pending[key] || i.slot_of[key] >= 0 { return true; }
        let Some(b) = i.free.pop() else { return false };
        i.pending[key] = true;
        i.tx.as_ref().unwrap().send((key, b)).expect("draft expert reader gone");
        true
    }
    /// Moves experts that have landed into slots (the least used go) and updates the tables. Runs before a draft is
    /// launched, on its stream; the host waits for the copy (~0.2 ms, the GPU has nothing else queued then).
    pub fn install(&self, wait: bool) {
        let mut i = self.inner.borrow_mut();
        let mut got: Vec<(usize, usize)> = Vec::new();
        if wait { got.push(i.rx.recv().expect("draft expert reader gone")); }
        while let Ok(x) = i.rx.try_recv() { got.push(x); }
        if got.is_empty() { return; }
        let n = got.len();
        let mut dirty = vec![false; self.stages];
        for (j, &(key, buf)) in got.iter().enumerate() {
            let slot = match i.key_of.iter().position(|&k| k < 0) {
                Some(s) => s,
                None => (0..i.key_of.len()).min_by(|&a, &b| i.score[i.key_of[a] as usize].total_cmp(&i.score[i.key_of[b] as usize])).unwrap(),
            };
            let old = i.key_of[slot];
            if old >= 0 { i.slot_of[old as usize] = -1; dirty[old as usize / self.ne] = true; }
            i.key_of[slot] = key as i32;
            i.slot_of[key] = slot as i32;
            i.pending[key] = false;
            dirty[key / self.ne] = true;
            let src = i.bufs[buf].as_mut().as_ptr() as u64;
            unsafe { (i.desc.as_mut().as_mut_ptr() as *mut CopyDesc).add(j).write(CopyDesc { src, slot: slot as i32, pad: 0 }); }
        }
        let p = &self.pool;
        let rc = unsafe { ds41_scatter_expert_slots(i.desc.as_mut().as_ptr().cast(), n as i32, p[0].data_ptr(), p[1].data_ptr(), p[2].data_ptr(), p[3].data_ptr(),
            p[4].data_ptr(), p[5].data_ptr(), self.bw, self.bs, rs_current_stream()) };
        assert_eq!(rc, 0, "draft experts: scatter");
        for s in (0..self.stages).filter(|&s| dirty[s]) {
            let _ = self.table[s].shallow_clone().copy_(&Tensor::from_slice(&i.slot_of[s * self.ne..(s + 1) * self.ne]).to_device(self.dev));
        }
        tch::Cuda::synchronize(0);
        for (_, b) in got { i.free.push(b); }
        i.installed += n as u64;
    }

    /// Around the capture of the draft graph of `b` sequences: its stages' routing tensors are kept (`captured`).
    pub fn capture(&self, b: Option<usize>) { if let Some(b) = b { self.tops.borrow_mut().insert(b, Vec::new()); } self.tag.set(b); }
    pub fn captured(&self, top: &Tensor) { if let Some(b) = self.tag.get() { self.tops.borrow_mut().get_mut(&b).unwrap().push(top.shallow_clone()); } }

    /// After a draft's results were read: counts its picks and asks for the missing experts, most used first.
    pub fn note(&self, b: usize) {
        let tops = self.tops.borrow();
        let t = tops.get(&b).filter(|t| t.len() == self.stages).expect("DS41_DRAFT_SLOTS: the recorded draft graph kept no routing (loading would silently stop)");
        let mut want: Vec<usize> = Vec::new();
        {
            let mut i = self.inner.borrow_mut();
            for s in i.score.iter_mut() { *s *= DECAY; }
            for (s, top) in t.iter().enumerate() {
                for e in Vec::<i64>::try_from(top.to_device(Device::Cpu).view(-1)).unwrap() {
                    let k = s * self.ne + e as usize;
                    i.score[k] += 1.0;
                    i.picks += 1;
                    if i.slot_of[k] < 0 { i.missed += 1; if !want.contains(&k) { want.push(k); } }
                }
            }
            want.sort_by(|&a, &b| i.score[b].total_cmp(&i.score[a]));
            i.drafts += 1;
            if i.drafts % 500 == 0 {
                eprintln!("[ds41-draft] {} drafts: {:.1}% of expert picks in memory, {:.2} loads per draft", i.drafts, 100.0 - 100.0 * i.missed as f64 / i.picks.max(1) as f64, i.installed as f64 / i.drafts as f64);
                let b: Vec<u8> = i.score.iter().flat_map(|s| s.to_le_bytes()).collect();
                let tmp = self.hot.with_extension("tmp");
                if std::fs::write(&tmp, b).is_ok() { let _ = std::fs::rename(&tmp, &self.hot); }
            }
        }
        for k in want { if !self.request(k) { break; } }
    }
}
impl Drop for DraftCache {
    fn drop(&mut self) { let mut i = self.inner.borrow_mut(); i.tx.take(); if let Some(t) = i.thread.take() { let _ = t.join(); } }
}

/// `ds41-draft-store <shard_dir>`: the DSpark stages' packed experts of mtp.safetensors as drafts_mx.bin + .json.
pub fn store(dir: &Path) {
    use std::io::Write;
    let _g = tch::no_grad_guard();
    let c = Cfg::load(dir);
    let ck = Checkpoint::open(dir, Device::Cpu);
    let (ne, stages) = (c.mtp_experts as usize, c.n_mtp as usize);
    let bw = (c.inter * c.dim / 2) as usize;
    let bs = (c.inter * c.dim / 32) as usize;
    let bytes = 3 * (bw + bs);
    let stride = bytes.div_ceil(ALIGN) * ALIGN;
    let tmp = dir.join("drafts_mx.bin.tmp");
    let mut out = std::io::BufWriter::with_capacity(16 << 20, std::fs::File::create(&tmp).expect("create drafts_mx.bin.tmp"));
    for s in 0..stages {
        let g = |n: &str| ck.get(&format!("mtp.{s}.ffn.experts.packed.{n}"), Kind::Uint8);
        let t: Vec<Tensor> = ["w1", "w3", "w2"].iter().flat_map(|w| [super::kern::moe_pack_mx(&g(w)).contiguous(), g(&format!("{w}s")).contiguous()]).collect();
        for (j, x) in t.iter().enumerate() { assert_eq!(x.numel(), ne * if j % 2 == 0 { bw } else { bs }, "mtp.{s}: packed expert size"); }
        for e in 0..ne {
            for (j, x) in t.iter().enumerate() {
                let b = if j % 2 == 0 { bw } else { bs };
                out.write_all(unsafe { std::slice::from_raw_parts((x.data_ptr() as *const u8).add(e * b), b) }).expect("write drafts_mx.bin");
            }
            out.write_all(&vec![0u8; stride - bytes]).expect("write drafts_mx.bin");
        }
        eprintln!("[ds41-draft-store] stage {s} written");
    }
    out.into_inner().expect("flush").sync_all().expect("sync");
    std::fs::rename(&tmp, dir.join("drafts_mx.bin")).expect("rename");
    std::fs::write(dir.join("drafts_mx.json"), serde_json::to_string_pretty(&json!({"n_experts": ne, "stages": stages, "bw": bw, "bs": bs, "stride_bytes": stride, "format": "mx_raw_e8m0_v1"})).unwrap()).unwrap();
    eprintln!("[ds41-draft-store] done: {} experts, {:.2} GB", ne * stages, (ne * stages * stride) as f64 / 1e9);
}
