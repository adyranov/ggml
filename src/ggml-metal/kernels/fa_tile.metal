#include "dequantize.h"

// Prefill flash attention for GPUs without simdgroup matrices. A threadgroup of FA_TILE_NSG simdgroups
// owns BQ queries of one head, NR = BQ/FA_TILE_NSG per simdgroup. K and V stream through one shared
// tile, NKB = 32*FA_TILE_KL rows at a time:
//   scores: lane j takes the keys j, j + 32, ... and their dot products with the NR queries of its
//           simdgroup, so each query read from threadgroup memory serves FA_TILE_KL keys
//   output: lane j takes W adjacent columns of each 32*W wide column group of those NR output rows
// K and V are staged in column chunks of CK and CV values, so heads up to 576 wide fit. Each stage
// fetches the raw rows of the next one into registers before it computes, which hides the latency
// of the device reads.

#define FA_TILE_NSG 8
#define FA_TILE_KL  2
#define FA_TILE_NT  (FA_TILE_NSG*32)

// FA_TILE_NV K or V values at column e of a row: fetched raw, decoded when staged
#define FA_TILE_NV 8

template<typename b_t> struct fa_tile_kv;

template<> struct fa_tile_kv<half> {
    struct raw { half4 lo, hi; };
    static raw fetch(device const char * row, int e) {
        device const half4 * x = (device const half4 *) row + e/4;
        return raw{x[0], x[1]};
    }
    static void decode(raw x, int e, thread half4 & lo, thread half4 & hi) { lo = x.lo; hi = x.hi; }
};

template<> struct fa_tile_kv<float> {
    struct raw { float4 lo, hi; };
    static raw fetch(device const char * row, int e) {
        device const float4 * x = (device const float4 *) row + e/4;
        return raw{x[0], x[1]};
    }
    static void decode(raw x, int e, thread half4 & lo, thread half4 & hi) { lo = (half4) x.lo; hi = (half4) x.hi; }
};

// the quants of a block start 2 bytes in, so they are read 2 bytes at a time
template<> struct fa_tile_kv<block_q8_0> {
    struct raw { half d; ushort4 q; };
    static raw fetch(device const char * row, int e) {
        device const block_q8_0 * b = (device const block_q8_0 *) row + e/QK8_0;
        device const ushort * qs = (device const ushort *) b->qs + (e%QK8_0)/2;
        return raw{b->d, ushort4(qs[0], qs[1], qs[2], qs[3])};
    }
    static void decode(raw x, int e, thread half4 & lo, thread half4 & hi) {
        const float d = x.d;
        lo = (half4) (float4(as_type<char4>(uint(x.q.x) | (uint(x.q.y) << 16)))*d);
        hi = (half4) (float4(as_type<char4>(uint(x.q.z) | (uint(x.q.w) << 16)))*d);
    }
};

// the first half of a block is in the low nibbles of its 16 bytes, the second half in the high nibbles
template<> struct fa_tile_kv<block_q4_0> {
    struct raw { half d; ushort4 q; };
    static raw fetch(device const char * row, int e) {
        device const block_q4_0 * b = (device const block_q4_0 *) row + e/QK4_0;
        device const ushort * qs = (device const ushort *) b->qs + (e%(QK4_0/2))/2;
        return raw{b->d, ushort4(qs[0], qs[1], qs[2], qs[3])};
    }
    static void decode(raw x, int e, thread half4 & lo, thread half4 & hi) {
        const uchar4 u0 = as_type<uchar4>(uint(x.q.x) | (uint(x.q.y) << 16));
        const uchar4 u1 = as_type<uchar4>(uint(x.q.z) | (uint(x.q.w) << 16));
        const bool   h  = (e%QK4_0) >= QK4_0/2;
        lo = ((h ? half4(u0 >> 4) : half4(u0 & 0x0F)) - 8.0h)*x.d;
        hi = ((h ? half4(u1 >> 4) : half4(u1 & 0x0F)) - 8.0h)*x.d;
    }
};

// rows [ic0, ic0 + NKB) of columns [c0, c0 + C), NP raw values per thread. Rows past ne11 repeat the
// last row: their scores are masked and their probabilities are zero. The reads are unconditional, so
// nothing waits for them before the values are staged. With a row list rl, row j is the cache row
// rl[j]; its -1 padding entries are masked and read row 0
template<typename b_t, short NKB, short C, short NP>
inline void fa_tile_fetch(thread typename fa_tile_kv<b_t>::raw * pf, device const char * base, uint64_t nb, device const int * rl, int ic0, int ne11, short c0, ushort tiitg) {
    constexpr short NC = C/FA_TILE_NV;
    for (short n = 0; n < NP; ++n) {
        const short i = min(tiitg + FA_TILE_NT*n, NKB*NC - 1);
        const int   j = min(ic0 + i/NC, ne11 - 1);
        const int   r = rl ? max(rl[j], 0) : j;
        pf[n] = fa_tile_kv<b_t>::fetch(base + (uint64_t) r*nb, c0 + FA_TILE_NV*(i%NC));
    }
}

template<typename b_t, short NKB, short C, short S, short NP>
inline void fa_tile_store(threadgroup half * dst, thread const typename fa_tile_kv<b_t>::raw * pf, short c0, ushort tiitg) {
    constexpr short NC = C/FA_TILE_NV;
    for (short n = 0; n < NP; ++n) {
        const short i = tiitg + FA_TILE_NT*n;
        if (i < NKB*NC) {
            const short j = i/NC;
            const short c = FA_TILE_NV*(i%NC);
            threadgroup half4 * y = (threadgroup half4 *) (dst + (j*S + c));
            half4 lo, hi;
            fa_tile_kv<b_t>::decode(pf[n], c0 + c, lo, hi);
            y[0] = lo;
            y[1] = hi;
        }
    }
}

// the mask of keys ic0 + 32*kl + lane for the NR queries from iq0, clamped to the last key and query
template<short KL, short NR>
inline void fa_tile_fetch_mask(thread half * mr, device const half * mh, uint64_t nb31, int iq0, int ne01, int ic0, int ne11, ushort tiisg) {
    for (short kl = 0; kl < KL; ++kl) {
        const int ic = min(ic0 + 32*kl + tiisg, ne11 - 1);
        for (short r = 0; r < NR; ++r) {
            mr[kl*NR + r] = *((device const half *) ((device const char *) mh + min(iq0 + r, ne01 - 1)*nb31) + ic);
        }
    }
}

template<short W> struct fa_tile_vec;
template<> struct fa_tile_vec<1> { typedef half  h; typedef float  f; };
template<> struct fa_tile_vec<2> { typedef half2 h; typedef float2 f; };
template<> struct fa_tile_vec<4> { typedef half4 h; typedef float4 f; };

template<short DK, short DV, short BQ, short CK, short CV, typename kv_t>
kernel void kernel_flash_attn_ext_tile(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * rows,       // with args.has_rows: the K/V row list of each q slice (ggml_flash_attn_ext_rows)
        device       char * dst,
        device const char * ibias,
        device const char * ibins,
        constant ggml_metal_kargs_flash_attn_ext_ibias & iargs,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr short KL  = FA_TILE_KL;
    constexpr short NKB = 32*KL;                       // keys per block
    constexpr short W   = CV % 128 == 0 ? 4 : CV % 64 == 0 ? 2 : 1;
    constexpr short NT  = FA_TILE_NT;
    constexpr short NR  = BQ/FA_TILE_NSG;              // queries per simdgroup
    constexpr short NO  = (DV + 32*W - 1)/(32*W);      // column groups per lane
    constexpr short SK  = CK + 4;                      // K row stride: an odd number of 8-byte words, so a column read by 32 lanes hits 32 banks
    constexpr short TL  = NKB*(SK > CV ? SK : CV);
    constexpr short NPK = (NKB*CK/FA_TILE_NV + NT - 1)/NT; // raw values per thread of a K stage
    constexpr short NPV = (NKB*CV/FA_TILE_NV + NT - 1)/NT; // and of a V stage
    constexpr short NP  = NPK > NPV ? NPK : NPV;

    static_assert(BQ % FA_TILE_NSG == 0, "BQ must split over the simdgroups");
    static_assert(DK % CK == 0 && CK % FA_TILE_NV == 0, "K chunks must tile DK by whole raw values");
    static_assert(DV % CV == 0 && CV % FA_TILE_NV == 0 && (CV == DV || CV % (32*W) == 0), "V chunks must tile DV");

    typedef typename fa_tile_vec<W>::h vh_t;
    typedef typename fa_tile_vec<W>::f vf_t;
    typedef typename fa_tile_kv<kv_t>::raw raw_t;

    // declared as vectors, which aligns them for the vector reads
    threadgroup half4 sq4[BQ*DK/4];         // queries, read by all lanes of a simdgroup at once
    threadgroup half4 skv4[TL/4];           // the K chunk, then the V chunk, of the current keys
    threadgroup half4 sp4[BQ*NKB/4];        // probabilities of the current keys, [query][key]
    threadgroup float sany[2*FA_TILE_NSG];  // per simdgroup: any unmasked key in the block, by block parity

    threadgroup half * skv = (threadgroup half *) skv4;
    threadgroup half * sp  = (threadgroup half *) sp4;
    threadgroup half * sq  = (threadgroup half *) sq4;

    // a tile holds the queries of args.nhq heads that share one K/V head, nqt queries per head: row r
    // is query r%nqt of head r/nqt. nqt is a multiple of NR, so a simdgroup holds queries of one head
    const int nqt = BQ/args.nhq;
    const int iq3 = tgpig.z;

    const short r0 = sgitg*NR;

    const int iq1 = (int) tgpig.x*nqt + r0%nqt; // first query of the simdgroup
    const int iq2 = (int) tgpig.y*args.nhq + r0/nqt; // and its head

    const int ik2 = iq2/(args.ne02/args.ne_12_2);
    const int ik3 = iq3/(args.ne03/args.ne_12_3);

    device const char * kh = k + ik2*args.nb12 + ik3*args.nb13;
    device const char * vh = v + ik2*args.nb22 + ik3*args.nb23;

    device const int * rl = args.has_rows ? (device const int *) rows + iq3*args.ne11 : nullptr;

    // the raw K or V values of the next stage
    raw_t pf[NP];

    fa_tile_fetch<kv_t, NKB, CK, NPK>(pf, kh, args.nb11, rl, 0, args.ne11, 0, tiitg);

    // rows past ne01 repeat the last query and are not written. The scores, the mask and the sinks are
    // scaled by log2(e), so the softmax runs on exp2
    for (int i = tiitg; i < BQ*DK/4; i += NT) {
        const int r = i/(DK/4);
        const int c = i%(DK/4);
        const int iq = min((int) tgpig.x*nqt + r%nqt, args.ne01 - 1);
        const int ih = (int) tgpig.y*args.nhq + r/nqt;

        const float4 x = ((device const float4 *) (q + iq*args.nb01 + ih*args.nb02 + iq3*args.nb03))[c];
        ((threadgroup half4 *) sq)[r*(DK/4) + c] = (half4) (x*(args.scale*M_LOG2E_F));
    }

    const bool has_mask  = args.has_mask != 0;
    const bool has_ibias = has_mask && iargs.n_bins > 0;

    // ALiBi scales the mask of head iq2 by its slope; with a logit softcap the scale was divided by it
    float slope = 1.0f;
    if (args.max_bias > 0.0f) {
        const bool lo = iq2 < args.n_head_log2;
        slope = pow(lo ? args.m0 : args.m1, lo ? iq2 + 1 : 2*(iq2 - args.n_head_log2) + 1);
    }
    const bool  has_scap = args.logit_softcap != 0.0f;
    const float scap     = args.logit_softcap*M_LOG2E_F;

    device const half * mh = (device const half *) (mask + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

    // the mask of the current block, fetched one block ahead
    half mr[KL*NR];
    if (has_mask) {
        fa_tile_fetch_mask<KL, NR>(mr, mh, args.nb31, iq1, args.ne01, 0, args.ne11, tiisg);
    }

    float m[NR];
    float l[NR];
    vf_t  o[NR][NO];

    for (short r = 0; r < NR; ++r) {
        m[r] = -FLT_MAX/2;
        l[r] = 0.0f;
        for (short t = 0; t < NO; ++t) {
            o[r][t] = 0.0f;
        }
    }

    for (int ic0 = 0; ic0 < args.ne11; ic0 += NKB) {
        // mask (and indexed bias) of this lane's keys for each query of the simdgroup
        float mv[KL][NR];
        float any = 0.0f;
        for (short kl = 0; kl < KL; ++kl) {
            const int  ic    = ic0 + 32*kl + tiisg;
            const bool ic_ok = ic < args.ne11;
            for (short r = 0; r < NR; ++r) {
                mv[kl][r] = !ic_ok ? -INFINITY : has_mask ? (float) mr[kl*NR + r] : 0.0f;
                if (has_ibias && mv[kl][r] > -INFINITY) {
                    const int64_t iqf = (int64_t) iq3*args.ne01 + min(iq1 + r, args.ne01 - 1);
                    const int     bin = ((device const int *) ibins)[iqf*iargs.ne_bins + ic];
                    mv[kl][r] += ((device const float *) ibias)[(iqf*args.ne02 + iq2)*iargs.n_bins + bin];
                }
                any = max(any, mv[kl][r] > -INFINITY ? 1.0f : 0.0f);
                mv[kl][r] *= slope*M_LOG2E_F;
            }
        }

        if (has_mask) {
            fa_tile_fetch_mask<KL, NR>(mr, mh, args.nb31, iq1, args.ne01, ic0 + NKB, args.ne11, tiisg);
        }

        // skip a block masked for every query of the threadgroup; the decision is uniform. The barrier
        // also orders the K stage below after the reads of the previous block
        threadgroup float * flags = sany + ((ic0/NKB) & 1)*FA_TILE_NSG;
        if (has_mask) {
            any = simd_max(any);
            if (tiisg == 0) {
                flags[sgitg] = any;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_mask) {
            float all = 0.0f;
            for (short s = 0; s < FA_TILE_NSG; ++s) {
                all = max(all, flags[s]);
            }
            if (all == 0.0f) {
                fa_tile_fetch<kv_t, NKB, CK, NPK>(pf, kh, args.nb11, rl, ic0 + NKB, args.ne11, 0, tiitg);
                continue;
            }
        }

        float s[KL][NR];
        for (short kl = 0; kl < KL; ++kl) {
            for (short r = 0; r < NR; ++r) {
                s[kl][r] = 0.0f;
            }
        }

        FOR_UNROLL (short kc = 0; kc < DK; kc += CK) {
            if (kc > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            fa_tile_store<kv_t, NKB, CK, SK, NPK>(skv, pf, kc, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kc + CK < DK) {
                fa_tile_fetch<kv_t, NKB, CK, NPK>(pf, kh, args.nb11, rl, ic0, args.ne11, kc + CK, tiitg);
            } else {
                fa_tile_fetch<kv_t, NKB, CV, NPV>(pf, vh, args.nb21, rl, ic0, args.ne11, 0, tiitg);
            }

            threadgroup const half4 * qr = (threadgroup const half4 *) (sq + (r0*DK + kc));

            // the products of adjacent pairs, summed in float, fuse into dot2 instructions; with dot() over float4
            // values the conversions make the kernel 1.5x slower on GPUs without simdgroup matrices
            for (short d = 0; d < CK/4; ++d) {
                half4 kk[KL];
                for (short kl = 0; kl < KL; ++kl) {
                    kk[kl] = ((threadgroup const half4 *) (skv + ((32*kl + tiisg)*SK)))[d];
                }
                for (short r = 0; r < NR; ++r) {
                    const half4 qq = qr[r*(DK/4) + d];
                    for (short kl = 0; kl < KL; ++kl) {
                        float t = s[kl][r];
                        t = fma(float(qq.y), float(kk[kl].y), fma(float(qq.x), float(kk[kl].x), t));
                        t = fma(float(qq.w), float(kk[kl].w), fma(float(qq.z), float(kk[kl].z), t));
                        s[kl][r] = t;
                    }
                }
            }
        }

        // online softmax over the keys of the block
        for (short r = 0; r < NR; ++r) {
            float xm = -INFINITY;
            for (short kl = 0; kl < KL; ++kl) {
                if (has_scap) {
                    s[kl][r] = scap*precise::tanh(s[kl][r]*(1.0f/M_LOG2E_F));
                }
                s[kl][r] += mv[kl][r];
                xm = max(xm, s[kl][r]);
            }

            const float mn = max(m[r], simd_max(xm));
            const float a  = exp2(m[r] - mn);

            float es = 0.0f;
            for (short kl = 0; kl < KL; ++kl) {
                const float e = exp2(s[kl][r] - mn);
                sp[(r0 + r)*NKB + 32*kl + tiisg] = (half) e;
                es += e;
            }

            l[r] = l[r]*a + simd_sum(es);
            m[r] = mn;
            for (short t = 0; t < NO; ++t) {
                o[r][t] *= a;
            }
        }

        // P*V of the block, accumulated in float: with a dominant key the other probabilities are
        // tiny, and their products would underflow in half while l still counts them
        FOR_UNROLL (short vc = 0; vc < DV; vc += CV) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            fa_tile_store<kv_t, NKB, CV, CV, NPV>(skv, pf, vc, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (vc + CV < DV) {
                fa_tile_fetch<kv_t, NKB, CV, NPV>(pf, vh, args.nb21, rl, ic0, args.ne11, vc + CV, tiitg);
            } else {
                fa_tile_fetch<kv_t, NKB, CK, NPK>(pf, kh, args.nb11, rl, ic0 + NKB, args.ne11, 0, tiitg);
            }

            // the probabilities of four keys per read; each simdgroup reads only its own rows
            threadgroup const half4 * spr = sp4 + r0*(NKB/4);

            for (short j4 = 0; j4 < NKB/4; ++j4) {
                half4 p4[NR];
                for (short r = 0; r < NR; ++r) {
                    p4[r] = spr[r*(NKB/4) + j4];
                }

                FOR_UNROLL (short jj = 0; jj < 4; ++jj) {
                    threadgroup const half * vr = skv + (4*j4 + jj)*CV;

                    // CV is DV or a multiple of 32*W, so the column groups of the chunk cover it exactly
                    FOR_UNROLL (short t = vc/(32*W); t < (vc + CV + 32*W - 1)/(32*W); ++t) {
                        const short cg = W*tiisg + 32*W*t;
                        if (cg < DV) {
                            // index from vr in one step: vr + cg alone may point past the tile
                            const vh_t vv = *((threadgroup const vh_t *) (vr + (cg - vc)));
                            for (short r = 0; r < NR; ++r) {
                                o[r][t] += (float) p4[r][jj]*(vf_t) vv;
                            }
                        }
                    }
                }
            }
        }
    }

    if (args.has_sinks) {
        const float sv = ((device const float *) sinks)[iq2]*M_LOG2E_F;
        for (short r = 0; r < NR; ++r) {
            const float mn = max(m[r], sv);
            const float a  = exp2(m[r] - mn);

            l[r] = l[r]*a + exp2(sv - mn);
            for (short t = 0; t < NO; ++t) {
                o[r][t] *= a;
            }
        }
    }

    // dst: [DV, ne1 (heads), ne2 (queries), ne3] f32
    for (short r = 0; r < NR; ++r) {
        const int iq = iq1 + r;
        if (iq >= args.ne01) {
            break;
        }

        const float inv = l[r] > 0.0f ? 1.0f/l[r] : 0.0f;
        device float * y = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + (uint64_t) iq*args.ne1 + iq2)*DV;

        for (short t = 0; t < NO; ++t) {
            const short cg = W*tiisg + 32*W*t;
            if (cg < DV) {
                *((device vf_t *) (y + cg)) = o[r][t]*inv;
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_tile<128, 128, 32, 128, 128, half>) flash_attn_ext_tile_t;

#define FA_TILE(dk, dv, bq, ck, cv, tn, bt)                                                                              \
template [[host_name("kernel_flash_attn_ext_tile_dk" #dk "_dv" #dv "_" #tn "_bq" #bq)]] kernel flash_attn_ext_tile_t              \
kernel_flash_attn_ext_tile<dk, dv, bq, ck, cv, bt>;

// the heads of every K/V type; quantized heads are a multiple of the block size, 32
#define FA_TILE_Q(tn, bt)                     \
FA_TILE( 32,  32, 32,  32,  32, tn, bt)       \
FA_TILE( 64,  64, 32,  64,  64, tn, bt)       \
FA_TILE( 96,  96, 32,  96,  96, tn, bt)       \
FA_TILE(128, 128, 32,  64,  64, tn, bt)       \
FA_TILE(192, 192, 32,  64, 192, tn, bt)       \
FA_TILE(256, 256, 16, 128, 128, tn, bt)       \
FA_TILE( 96,  64, 32,  96,  64, tn, bt)       \
FA_TILE(128,  96, 32, 128,  96, tn, bt)       \
FA_TILE(192, 128, 32,  64, 128, tn, bt)       \
FA_TILE(320, 256, 32,  64, 128, tn, bt)       \
FA_TILE(576, 512, 32,  96, 128, tn, bt)

FA_TILE_Q(f16,  half)
FA_TILE_Q(q8_0, block_q8_0)
FA_TILE_Q(q4_0, block_q4_0)
FA_TILE_Q(f32,  float)

FA_TILE( 40,  40, 32,  40,  40, f16, half)
FA_TILE( 48,  48, 32,  48,  48, f16, half)
FA_TILE( 72,  72, 32,  72,  72, f16, half)
FA_TILE( 80,  80, 32,  80,  80, f16, half)
FA_TILE(112, 112, 32, 112, 112, f16, half)

FA_TILE( 40,  40, 32,  40,  40, f32, float)
FA_TILE( 48,  48, 32,  48,  48, f32, float)
FA_TILE( 72,  72, 32,  72,  72, f32, float)
FA_TILE( 80,  80, 32,  80,  80, f32, float)
FA_TILE(112, 112, 32, 112, 112, f32, float)
FA_TILE(512, 512, 32, 128, 128, f16, half)
