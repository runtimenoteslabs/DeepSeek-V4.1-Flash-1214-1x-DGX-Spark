// DeepSeek-V4.1-Flash routed experts at 2.0 bpw EXL3 (mcg codebook), whole experts on one box: a config of the shared EXL3
// MoE (moe_exl3.cuh) plus the slot-pool entry the expert cache uses (src/ds41/expert_cache.rs, DS41_EXPERT_EXL3=1).
// 384 experts, top-6, hidden 5120, expert intermediate 2304, SwiGLU with the checkpoint's limit 10 (gate <= 10,
// -10 <= up <= 10). w1 = gate, w3 = up, w2 = down.
// (The config lives here and not in a header: build.rs recompiles every kernel when a header in shim/ changes.)
#include "moe_exl3.cuh"
#include <cuda_fp8.h>

namespace moex {
struct Ds41Moe : GlmMoe
{
    static constexpr int E = 384, TOPK = 6, H = 5120, I = 2304, CBK = 1, KU = 2;
    using XT = float; using WT = float; using IT = int64_t;
    // FP32 pair outputs before the slot sum: first pass, correctness before speed
    static constexpr bool YD16 = false;
    static constexpr const char* GEMV_ENV = "DS41_EXL3_GEMV";
    // separate persistent GEMVs with the same K slices for every row count: a row's value does not depend on the call's rows
    static GemvCfgT gemv_default(int, int) { return {2, 4, 4, 4, 2, 0, 0, 0}; }
};
}

namespace {
using C = moex::Ds41Moe;
constexpr int SLICES = 4;
// one expert matrix in the pool: BW trellis bytes in w*, and suh (inputs) followed by svh (outputs), fp16, in s*
constexpr size_t BW = (size_t) C::H * C::I / 4, SUH_H = C::H * 2, SUH_I = C::I * 2, BS = SUH_H + SUH_I;
constexpr size_t al(size_t n) { return (n + 255) / 256 * 256; }

// MXFP8 (E4M3 + UE8M0 per 32, act_quant_fp8) -> FP32, exact
__global__ void dequant_kernel(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, float* __restrict__ x, long long n)
{
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __nv_fp8_e4m3 v; v.__x = q[i];
    x[i] = (float) v * __uint_as_float((unsigned) s[i >> 5] << 23);
}
// The pointer table of moe_exl3.cuh from the layer's slots. An expert without a slot gets null pointers: a routed expert
// that is not loaded faults at once and never reads another expert's weights.
__global__ void table_kernel(const int32_t* __restrict__ slot_of_e, uint64_t w1, uint64_t s1, uint64_t w3, uint64_t s3, uint64_t w2, uint64_t s2,
                             uint64_t* __restrict__ tab)
{
    const int e = threadIdx.x;
    if (e >= C::E) return;
    const int32_t s = slot_of_e[e];
    const bool on = s >= 0;
    const uint64_t tw = (uint64_t) (on ? s : 0) * BW, ts = (uint64_t) (on ? s : 0) * BS;
    const uint64_t v[9] = {w1 + tw, w3 + tw, w2 + tw, s1 + ts, s3 + ts, s2 + ts, s1 + ts + SUH_H, s3 + ts + SUH_H, s2 + ts + SUH_I};
    for (int k = 0; k < 9; ++k) tab[k * C::E + e] = on ? v[k] : 0;
    tab[9 * C::E + e] = on ? C::KU : 0;
    tab[10 * C::E + e] = C::I;
}
// DS41_EXL3_GAIN: the output scales (svh, fp16) of freshly copied experts times a constant, gate / up and down separately
struct CopyDesc { const void* src; int32_t slot; int32_t pad; };   // expert_cache.rs ExpertCopyDesc
__global__ void gain_kernel(const CopyDesc* __restrict__ d, half* __restrict__ s1, half* __restrict__ s3, half* __restrict__ s2, float gu, float gd)
{
    const size_t o = (size_t) d[blockIdx.x].slot * (BS / 2);
    for (int i = threadIdx.x; i < C::H; i += blockDim.x)
    {
        if (i < C::I)
        {
            half *a = s1 + o + C::H + i, *b = s3 + o + C::H + i;
            *a = __float2half_rn(__half2float(*a) * gu); *b = __float2half_rn(__half2float(*b) * gu);
        }
        half* c = s2 + o + C::I + i;
        *c = __float2half_rn(__half2float(*c) * gd);
    }
}
}  // namespace

extern "C" {
int ds41_exl3_gain(const void* descs, int n, void* s1, void* s3, void* s2, float gu, float gd, cudaStream_t st)
{
    if (n > 0) gain_kernel<<<n, 256, 0, st>>>((const CopyDesc*) descs, (half*) s1, (half*) s3, (half*) s2, gu, gd);
    return (int) cudaGetLastError();
}
// bytes of one matrix in the pool (trellis; suh + svh), checked against the store at load
void ds41_exl3_sizes(size_t* bw, size_t* bs) { *bw = BW; *bs = BS; }
size_t ds41_exl3_ws_bytes(int R) { return al((size_t) R * C::H * 4) + al(11 * C::E * 8) + moex::ws_bytes<C>(R, SLICES); }
// y [R, 5120] FP32 = sum_k rw[r][k] * expert(x[r]) in slot order (+ add), x = xq * 2^(xs - 127); experts from the cache pool.
int ds41_exl3_slot(const void* xq, const void* xs, int R, const int64_t* idx, const float* rw, const void* w1, const void* s1, const void* w3,
                   const void* s3, const void* w2, const void* s2, const int32_t* slot_of_e, const float* add, float* y, void* ws, cudaStream_t st)
{
    if (R < 1) return 1;
    char* p = (char*) ws;
    float* x = (float*) p; p += al((size_t) R * C::H * 4);
    uint64_t* tab = (uint64_t*) p; p += al(11 * C::E * 8);
    const long long n = (long long) R * C::H;
    dequant_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>((const uint8_t*) xq, (const uint8_t*) xs, x, n);
    table_kernel<<<1, C::E, 0, st>>>(slot_of_e, (uint64_t) w1, (uint64_t) s1, (uint64_t) w3, (uint64_t) s3, (uint64_t) w2, (uint64_t) s2, tab);
    return moex::experts<C>(x, C::H, R, idx, rw, tab, add, y, p, SLICES, st, nullptr, 1 << C::KU);
}
}
