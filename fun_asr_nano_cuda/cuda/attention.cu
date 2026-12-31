// Single-token GQA. Each of the 8 KV heads serves two queries of width 128.
// Grid size scales with batch; the stride between heads is the actual KV capacity.
using B = unsigned short;
__device__ __forceinline__ float fp(B v) {return __uint_as_float(unsigned(v)<<16);}
__device__ __forceinline__ B bf(float v) {
    B r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
    return r;
}

// 8 keys per block, 16 partial sums for each query-key pair.
// Do not tree-reduce the partial sums or fold the two scales into one.
extern "C" __global__ void qk(const B* q, const B* k, float* logits, float scale,
                              int cap, int tiles) {
    const int head=blockIdx.x/tiles, first=(blockIdx.x%tiles)*8;
    const int t=threadIdx.x, lane=t%16, row=t/16;
    float s0=0.f, s1=0.f;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        int d=lane+j*16;
        float a=first+row<cap ? __fmul_rn(fp(k[(head*cap+first+row)*128+d]),scale) : 0.f;
        float b=__fmul_rn(fp(q[head*256+d]),scale);
        float c=__fmul_rn(fp(q[head*256+128+d]),scale);
        s0=__fmaf_rn(a,b,s0);
        s1=__fmaf_rn(a,c,s1);
    }
    __shared__ float p[16][17];
    p[row][lane]=s0;
    p[row+8][lane]=s1;
    __syncthreads();
    if (t<16 && first+t%8<cap) {
        float sum=p[t][0];
        #pragma unroll
        for (int i=1;i<16;++i) sum=__fadd_rn(sum,p[t][i]);
        logits[(2*head+t/8)*cap+first+t%8]=sum;
    }
}

// One warp per query row. Only valid slots participate, including for a
// partially populated final tile. The host bounds cap to 16 slots per lane.
extern "C" __global__ void probabilities(const float* x, const unsigned char* mask,
                                         float* p, int cap) {
    int row=blockIdx.x*2+threadIdx.x/32, lane=threadIdx.x%32;
    const float neg_inf=__int_as_float(0xff800000u);
    float a[16], peak=neg_inf;
    #pragma unroll
    for (int j=0;j<16;++j) {
        int i=lane+j*32;
        a[j]=(i<cap && mask[(row/16)*cap+i]) ? x[row*cap+i] : neg_inf;
        peak=fmaxf(peak,a[j]);
    }
    #pragma unroll
    for (int j=16;j>0;j/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,j));
    float sum=0.f;
    #pragma unroll
    for (int j=0;j<16;++j) {
        a[j]=lane+j*32<cap && peak!=neg_inf ? expf(__fsub_rn(a[j],peak)) : 0.f;
        sum=__fadd_rn(sum,a[j]);
    }
    #pragma unroll
    for (int j=16;j>0;j/=2) sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,j));
    #pragma unroll
    for (int j=0;j<16;++j) {
        int i=lane+j*32;
        if (i<cap) p[row*cap+i]=peak==neg_inf?0.f:__fdiv_rn(a[j],sum);
    }
}

// Four contiguous ranges of the current cache, combined from left to right.
extern "C" __global__ void pv(const float* p, const B* v, B* out, int cap) {
    int head=blockIdx.x/4, lane=threadIdx.x%32, group=threadIdx.x/32;
    int d=(blockIdx.x%4)*32+lane;
    float a=0.f, b=0.f;
    int chunk=(cap+3)/4, end=min(cap,(group+1)*chunk);
    #pragma unroll 8
    for (int pos=group*chunk;pos<end;++pos) {
        float val=fp(v[(head*cap+pos)*128+d]);
        a=__fmaf_rn(p[(2*head)*cap+pos],val,a);
        b=__fmaf_rn(p[(2*head+1)*cap+pos],val,b);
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
