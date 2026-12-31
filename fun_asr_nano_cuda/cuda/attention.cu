// Single-token GQA on the verified Math SDPA layout. BF16 Q,K,V; FP32 arithmetic.
// 80 KV heads, two independent queries per head, 192 cache slots, width 128.
using B = unsigned short;
__device__ __forceinline__ float fp(B v) {return __uint_as_float(unsigned(v)<<16);}
__device__ __forceinline__ B bf(float v) {
    B r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
    return r;
}

// 8 keys per block, 16 partial sums for each query-key pair.
// Do not tree-reduce the partial sums or fold the two scales into one.
extern "C" __global__ void qk(const B* q, const B* k, float* logits, float scale) {
    const int head=blockIdx.x/24, first=(blockIdx.x%24)*8;
    const int t=threadIdx.x, lane=t%16, row=t/16;
    float s0=0.f, s1=0.f;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        int d=lane+j*16;
        float a=__fmul_rn(fp(k[(head*192+first+row)*128+d]),scale);
        float b=__fmul_rn(fp(q[head*256+d]),scale);
        float c=__fmul_rn(fp(q[head*256+128+d]),scale);
        s0=__fmaf_rn(a,b,s0);
        s1=__fmaf_rn(a,c,s1);
    }
    __shared__ float p[16][17];
    p[row][lane]=s0;
    p[row+8][lane]=s1;
    __syncthreads();
    if (t<16) {
        float sum=p[t][0];
        #pragma unroll
        for (int i=1;i<16;++i) sum=__fadd_rn(sum,p[t][i]);
        logits[(2*head+t/8)*192+first+t%8]=sum;
    }
}

// One warp per row. Match PyTorch's persistent softmax (next power of two 256).
// The last two groups of 32 lanes only contribute -inf to max and +0 to sum.
extern "C" __global__ void probabilities(const float* x, const unsigned char* mask, float* p) {
    int row=blockIdx.x*2+threadIdx.x/32, lane=threadIdx.x%32;
    const float neg_inf=__int_as_float(0xff800000u);
    float a[6], peak=neg_inf;
    #pragma unroll
    for (int j=0;j<6;++j) {
        int i=lane+j*32;
        float bias=mask[(row/16)*192+i]?0.f:neg_inf;
        a[j]=__fadd_rn(x[row*192+i],bias);
        peak=fmaxf(peak,a[j]);
    }
    #pragma unroll
    for (int j=16;j>0;j/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,j));
    float sum=0.f;
    #pragma unroll
    for (int j=0;j<6;++j) {
        a[j]=expf(__fsub_rn(a[j],peak));
        sum=__fadd_rn(sum,a[j]);
    }
    #pragma unroll
    for (int j=16;j>0;j/=2) sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,j));
    #pragma unroll
    for (int j=0;j<6;++j)
        p[row*192+lane+j*32]=peak==neg_inf?0.f:__fdiv_rn(a[j],sum);
}

// Four consecutive 48-term dot products, combined from left to right.
extern "C" __global__ void pv(const float* p, const B* v, B* out) {
    int head=blockIdx.x/4, lane=threadIdx.x%32, group=threadIdx.x/32;
    int d=(blockIdx.x%4)*32+lane;
    float a=0.f, b=0.f;
    #pragma unroll
    for (int i=0;i<48;++i) {
        int pos=group*48+i;
        float val=fp(v[(head*192+pos)*128+d]);
        a=__fmaf_rn(p[head*384+pos],val,a);
        b=__fmaf_rn(p[head*384+192+pos],val,b);
    }
    __shared__ float parts[4][64];
    parts[group][lane]=a;
    parts[group][lane+32]=b;
    __syncthreads();
    int t=threadIdx.x;
    if (t<64) {
        float acc=parts[0][t];
        #pragma unroll
        for (int j=1;j<4;++j) acc=__fadd_rn(acc,parts[j][t]);
        int idx=head*256+(t/32)*128+d;
        out[idx]=bf(acc);
    }
}
