// Qwen3 single-token inference. All tensors are contiguous BF16 except offset.
// Keep BF16 rounding points even when the intermediate tensor is eliminated.
using B = unsigned short;
__device__ __forceinline__ float fp(B h) { return __uint_as_float(unsigned(h) << 16); }
__device__ __forceinline__ B bf(float v) {
    B r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
    return r;
}
__device__ __forceinline__ float rnd(float v) { return fp(bf(v)); }
__device__ __forceinline__ float sum_warp(float s) {
    #pragma unroll
    for (int j=1; j<32; j*=2)
        s = __fadd_rn(s, __shfl_down_sync(0xffffffffu,s,j));
    return __shfl_sync(0xffffffffu,s,0);
}
__device__ __forceinline__ float norm(float x, float scale, B w) {
    return rnd(rnd(x*scale)*fp(w));
}

// One block per row. Use four-way vector loads and more reduction lanes
// for small batches; the host verifies each width against the native op.
extern "C" __global__ void add_norm(const B* x, const B* delta, const B* weight,
                                   B* residual, B* out, float eps) {
    __shared__ float part[1024];
    __shared__ float scale;
    int t=threadIdx.x, j=blockIdx.x*1024 + 4*t;
    float r[4];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        r[i]=rnd(fp(x[j+i])+fp(delta[j+i]));
        residual[j+i]=bf(r[i]);
        part[4*t+i]=__fmul_rn(r[i],r[i]);
    }
    __syncthreads();
    int w = gridDim.x>=16 ? 32 : 64;
    float s=0.f;
    if (t<w) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            float a=0.f;
            for (int k=t; k<256; k+=w)
                a=__fadd_rn(a,part[4*k+i]);
            s=__fadd_rn(s,a);
        }
    }
    __syncthreads();
    if (t>=32 && t<w) part[t]=s;
    __syncthreads();
    if (t<32) {
        if (w==64) s=__fadd_rn(s,part[t+32]);
        float v=sum_warp(s);
        if (t==0) scale=rsqrtf(__fadd_rn(v*(1.f/1024),eps));
    }
    __syncthreads();
    #pragma unroll
    for (int i=0; i<4; ++i) out[j+i]=bf(norm(r[i],scale,weight[4*t+i]));
}

// One warp per head. Query heads feed SDPA directly. K and unmodified V
// are stored at the current absolute slot, never rewriting historical KV.
extern "C" __global__ void qk_cache(const B* q, const B* k, const B* v,
    const B* qw, const B* kw, const B* cos_t, const B* sin_t,
    const long long* offset, B* out, B* keys, B* values, int capacity, float eps) {
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32, t=threadIdx.x%32;
    int b=id/24, h=id%24;
    bool isq=h<16;
    int slot=(int)*offset;
    if (unsigned(slot)>=unsigned(capacity)) return;
    int head=isq ? b*16+h : b*8+h-16;
    int dest=isq ? head*128 : (head*capacity+slot)*128;
    const B* src=(isq?q:k)+head*128;
    const B* weight=isq?qw:kw;
    B* dst=(isq?out:keys)+dest;
    float a[4], s=0.f;
    #pragma unroll
    for (int i=0;i<4;++i) {
        int d=t+32*i;
        a[i]=fp(src[d]);
        s=__fadd_rn(s,__fmul_rn(a[i],a[i]));
        if (!isq) values[dest+d]=v[head*128+d];
    }
    float scale=rsqrtf(__fadd_rn(sum_warp(s)*(1.f/128),eps));
    #pragma unroll
    for (int i=0;i<4;++i) a[i]=norm(a[i],scale,weight[t+i*32]);
    #pragma unroll
    for (int i=0;i<4;++i) {
        int d=t+i*32, pos=b*128+d;
        float other=i<2?-a[i+2]:a[i-2];
        dst[d]=bf(rnd(a[i]*fp(cos_t[pos]))+rnd(other*fp(sin_t[pos])));
    }
}

extern "C" __global__ void silu_mul(const B* gate, const B* up, B* out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float z=fp(gate[i]);
    out[i]=bf(rnd(z/(1.f+expf(-z)))*fp(up[i]));
}
