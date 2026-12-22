#include "common.h"
#include "dequantize.h"

// Shared-memory GEMM for GPUs without simdgroup matrices.
//
// A threadgroup owns a BM x BN block of the output. K is walked in steps of GEMM_SM_BK: every
// step decodes a BM x BK slab of the weights and gathers a BN x BK slab of the activations
// into threadgroup memory (double buffered, one barrier per step), then each thread
// accumulates a TM x TN rectangle of outputs.
//
// Threadgroup memory layout (S is the staging type):
//   weights      half:  wa[m][k] - k contiguous, so a thread reads four k of one row as a vector
//                float: wa[k][m] - m contiguous, so a thread reads its TM rows of one k as a vector
//   activations  xb[n][k]  - k contiguous, so a thread reads four k of one column as a vector

template<
    typename S, short BM, short BN, short TM, short TN,
    typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S>::type &),
    bool KM = true>
struct gemm_sm {
    using S4  = typename value_type_4<S>::type;
    using Q44 = typename value_type_4x4<S>::type;

    enum : short {
        // half staging: adjacent k of a row and a column pair up, which the compiler fuses into dot2 instructions
        DOT = KM && is_same<S, half>::value,
        BK  = GEMM_SM_BK,
        NT  = (BM/TM)*(BN/TN),
        LDA = DOT ? GEMM_SM_BK + GEMM_SM_PAD_B : BM + GEMM_SM_PAD_A,
        LDB = GEMM_SM_BK + GEMM_SM_PAD_B,
        // half slab: row TM*t + i is stored at i*(BM/TM) + t, so the BM/TM threads reading row i of
        // their rectangles hit rows one LDA apart instead of TM*LDA apart, which share banks
        AOFF = DOT ? LDA : TM,         // offset of thread tm's first row: wa + tm*AOFF
        ASTEP = DOT ? (BM/TM)*LDA : 1, // distance between two rows of a thread's rectangle

        // loader units per thread: one unit decodes 16 consecutive k of one row / column
        NA  = (2*BM + (BM/TM)*(BN/TN) - 1)/((BM/TM)*(BN/TN)),
        NB  = (2*BN + (BM/TM)*(BN/TN) - 1)/((BM/TM)*(BN/TN)),

        SZA = DOT ? BM*LDA : GEMM_SM_BK*(BM + GEMM_SM_PAD_A),
        SZB = BN*(GEMM_SM_BK + GEMM_SM_PAD_B),
    };

    struct loader {
        device const block_q * xa[NA];
        device const float   * yb[NB];
        short il;
    };

    struct staged {
        Q44    a[NA];
        float4 b[NB][4];
    };

    // read the next K step of the weights and activations into registers and advance
    static inline void fetch(thread loader & ld, thread staged & rg) {
        FOR_UNROLL (short p = 0; p < NA; p++) {
            dequantize_func(ld.xa[p], ld.il, rg.a[p]);
        }

        FOR_UNROLL (short p = 0; p < NB; p++) {
            FOR_UNROLL (short q = 0; q < 4; q++) {
                rg.b[p][q] = *((device const float4 *) ld.yb[p] + q);
            }
        }

        ld.il = (ld.il + 2 < nl) ? ld.il + 2 : ld.il % 2;

        if (ld.il < 2) {
            FOR_UNROLL (short p = 0; p < NA; p++) {
                ld.xa[p] += (2 + nl - 1)/nl;
            }
        }

        FOR_UNROLL (short p = 0; p < NB; p++) {
            ld.yb[p] += BK;
        }
    }

    static inline void put(threadgroup S * wa, threadgroup S * xb, thread const staged & rg, ushort tiitg) {
        FOR_UNROLL (short p = 0; p < NA; p++) {
            const short row = (tiitg + p*NT) >> 1;
            const short k0  = (tiitg & 1)*16;

            if (row >= BM) {
                break;
            }

            if (DOT) {
                FOR_UNROLL (short q = 0; q < 4; q++) {
                    *(threadgroup S4 *)(wa + ((row % TM)*(BM/TM) + row/TM)*LDA + k0 + 4*q) = rg.a[p][q];
                }
            } else {
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    wa[(k0 + i)*LDA + row] = rg.a[p][i/4][i%4];
                }
            }
        }

        FOR_UNROLL (short p = 0; p < NB; p++) {
            const short col = (tiitg + p*NT) >> 1;
            const short k0  = (tiitg & 1)*16;

            if (col >= BN) {
                break;
            }

            FOR_UNROLL (short q = 0; q < 4; q++) {
                *(threadgroup S4 *)(xb + col*LDB + k0 + 4*q) = S4(rg.b[p][q]);
            }
        }
    }

    static inline void mac(
            threadgroup const S * wa,
            threadgroup const S * xb,
            thread float (&acc)[TM][TN]) {
        FOR_UNROLL (short k4 = 0; k4 < BK; k4 += 4) {
            S4 bv[TN];

            FOR_UNROLL (short j = 0; j < TN; j++) {
                bv[j] = *(threadgroup const S4 *)(xb + j*LDB + k4);
            }

            if (DOT) {
                S4 av[TM];

                FOR_UNROLL (short i = 0; i < TM; i++) {
                    av[i] = *(threadgroup const S4 *)(wa + i*ASTEP + k4);
                }

                FOR_UNROLL (short j = 0; j < TN; j++) {
                    FOR_UNROLL (short i = 0; i < TM; i++) {
                        float t = acc[i][j];
                        t = fma(float(av[i].y), float(bv[j].y), fma(float(av[i].x), float(bv[j].x), t));
                        t = fma(float(av[i].w), float(bv[j].w), fma(float(av[i].z), float(bv[j].z), t));
                        acc[i][j] = t;
                    }
                }

                continue;
            }

            FOR_UNROLL (short kk = 0; kk < 4; kk++) {
                S4 av[TM/4];

                FOR_UNROLL (short i = 0; i < TM/4; i++) {
                    av[i] = *(threadgroup const S4 *)(wa + (k4 + kk)*LDA + 4*i);
                }

                FOR_UNROLL (short j = 0; j < TN; j++) {
                    FOR_UNROLL (short i = 0; i < TM; i++) {
                        acc[i][j] = fma(float(av[i/4][i%4]), float(bv[j][kk]), acc[i][j]);
                    }
                }
            }
        }
    }

    // thread (tm, tn) of the BM/TM x BN/TN thread grid accumulates rows tm*TM.. and columns tn*TN..
    static inline void run(
            thread loader & ld,
            threadgroup char * shmem,
            int K,
            ushort tiitg,
            thread float (&acc)[TM][TN]) {
        threadgroup S * buf = (threadgroup S *) shmem;

        const short tm = tiitg % (BM/TM);
        const short tn = tiitg / (BM/TM);

        FOR_UNROLL (short i = 0; i < TM; i++) {
            FOR_UNROLL (short j = 0; j < TN; j++) {
                acc[i][j] = 0.0f;
            }
        }

        staged rg;

        fetch(ld, rg);

        short ib = 0;

        for (int k = 0; k < K; k += BK) {
            threadgroup S * wa = buf + ib*(SZA + SZB);
            threadgroup S * xb = wa + SZA;

            put(wa, xb, rg, tiitg);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (k + BK < K) {
                fetch(ld, rg);
            }

            mac(wa + tm*AOFF, xb + tn*TN*LDB, acc);

            ib ^= 1;
        }
    }
};

// dense: dst[i1][i0] = sum_k src0[i0][k]*src1[i1][k], src1 is F32 with unit stride along k
template<
    typename S, short BM, short BN, short TM, short TN,
    typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S>::type &)>
kernel void kernel_gemm_sm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    using G = gemm_sm<S, BM, BN, TM, TN, block_q, nl, dequantize_func>;

    // output tile: weight rows [r0, r0 + BM) by activation columns [c0, c0 + BN) of matrix z = i12 + ne12*i13;
    // with nsplit > 1, K chunk s of it, written to matrix tgpig.z = z*nsplit + s of the scratch
    const int ns  = max(args.nsplit, 1);
    const int r0  = tgpig.y*BM;
    const int c0  = tgpig.x*BN;
    const int z   = tgpig.z / ns;
    const int k0  = (tgpig.z % ns)*args.kchunk;
    const int i12 = z % args.ne12;
    const int i13 = z / args.ne12;

    // the weight matrix broadcast to matrix z
    device const char * w0 = src0 + (uint64_t) (i12/args.r2)*args.nb02 + (uint64_t) (i13/args.r3)*args.nb03;

    typename G::loader ld;

    // the thread's first unit of 16 k
    const int u0 = k0/16 + (tiitg & 1);

    ld.il = nl == 1 ? (tiitg & 1) : u0 % nl;

    FOR_UNROLL (short p = 0; p < G::NA; p++) {
        const int row = min(r0 + ((tiitg + p*G::NT) >> 1), args.ne0 - 1);

        ld.xa[p] = (device const block_q *)(w0 + args.nb01*row) + u0/nl;
    }

    FOR_UNROLL (short p = 0; p < G::NB; p++) {
        const int col = min(c0 + ((tiitg + p*G::NT) >> 1), args.ne1 - 1);

        ld.yb[p] = (device const float *)(src1 + args.nb13*i13 + args.nb12*i12 + args.nb11*col) + 16*(tiitg & 1) + k0;
    }

    float acc[TM][TN];

    G::run(ld, shmem, ns > 1 ? args.kchunk : args.ne00, tiitg, acc);

    const short tm = tiitg % (BM/TM);
    const short tn = tiitg / (BM/TM);

    const int m0 = r0 + tm*TM;

    FOR_UNROLL (short j = 0; j < TN; j++) {
        const int col = c0 + tn*TN + j;

        if (col >= args.ne1) {
            continue;
        }

        device float * D = (device float *) dst + (uint64_t) tgpig.z*args.ne1*args.ne0 + (uint64_t) col*args.ne0 + m0;

        if (m0 + TM <= args.ne0) {
            FOR_UNROLL (short i = 0; i < TM/4; i++) {
                *((device float4 *) D + i) = float4(acc[4*i][j], acc[4*i + 1][j], acc[4*i + 2][j], acc[4*i + 3][j]);
            }
        } else {
            FOR_UNROLL (short i = 0; i < TM; i++) {
                if (m0 + i < args.ne0) {
                    D[i] = acc[i][j];
                }
            }
        }
    }
}

kernel void kernel_gemm_sm_reduce(
        constant ggml_metal_kargs_gemm_sm_reduce & args,
        device const char * src,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    const int i = tgpig.x*ntg.x + tiitg;
    const int z = tgpig.y;

    if (i >= args.n4) {
        return;
    }

    device const float4 * s4 = (device const float4 *) src + (uint64_t) z*args.nsplit*args.n4 + i;

    float4 sum = s4[0];
    for (int s = 1; s < args.nsplit; ++s) {
        sum += s4[(uint64_t) s*args.n4];
    }

    ((device float4 *) dst)[(uint64_t) z*args.n4 + i] = sum;
}

// indirect: one threadgroup per (expert tile, BM rows). The prepass lists, per tile, the expert,
// the first of its entries in hids and the number of entries (at most BN)
template<
    typename S, short BM, short BN, short TM, short TN,
    typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S>::type &)>
kernel void kernel_gemm_sm_id(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    // the expert tiles are faster with the m-contiguous weight slab
    using G = gemm_sm<S, BM, BN, TM, TN, block_q, nl, dequantize_func, false>;

    const int tile = tgpig.x;
    const int r0   = tgpig.y*BM;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];
    const int idb = tpe_u32[1 + 3*tile + 1];
    const int nr1 = min((int) tpe_u32[1 + 3*tile + 2], (int) BN);

    typename G::loader ld;

    ld.il = tiitg & 1;

    FOR_UNROLL (short p = 0; p < G::NA; p++) {
        const int row = min(r0 + ((tiitg + p*G::NT) >> 1), args.ne0 - 1);

        ld.xa[p] = (device const block_q *)(src0 + args.nb01*row + im*args.nb02) + (ld.il/nl);
    }

    FOR_UNROLL (short p = 0; p < G::NB; p++) {
        const int col = min((tiitg + p*G::NT) >> 1, nr1 - 1);

        const int id = ids_i32[idb + col];

        const int i11 = (id % args.ne20) % args.ne11;
        const int i12 = id / args.ne20;

        ld.yb[p] = (device const float *)(src1 + args.nb12*i12 + args.nb11*i11) + 16*(tiitg & 1);
    }

    float acc[TM][TN];

    G::run(ld, shmem, args.ne00, tiitg, acc);

    const short tm = tiitg % (BM/TM);
    const short tn = tiitg / (BM/TM);

    const int m0 = r0 + tm*TM;

    FOR_UNROLL (short j = 0; j < TN; j++) {
        const int col = tn*TN + j;

        if (col >= nr1) {
            continue;
        }

        const int id = ids_i32[idb + col];

        device float * D = (device float *) dst + (uint64_t) (id % args.ne20)*args.ne0 + (uint64_t) (id / args.ne20)*args.ne1*args.ne0 + m0;

        if (m0 + TM <= args.ne0) {
            FOR_UNROLL (short i = 0; i < TM/4; i++) {
                *((device float4 *) D + i) = float4(acc[4*i][j], acc[4*i + 1][j], acc[4*i + 2][j], acc[4*i + 3][j]);
            }
        } else {
            FOR_UNROLL (short i = 0; i < TM; i++) {
                if (m0 + i < args.ne0) {
                    D[i] = acc[i][j];
                }
            }
        }
    }
}

typedef decltype(kernel_gemm_sm<half, 64, 64, 8, 4, float4x4, 1, dequantize_f32>)    gemm_sm_t;
typedef decltype(kernel_gemm_sm<half, GEMM_SM_N32_BM, GEMM_SM_N32_BN, GEMM_SM_N32_TM, GEMM_SM_N32_TN, float4x4, 1, dequantize_f32>) gemm_sm_n32_t;
typedef decltype(kernel_gemm_sm_id<half, 64, 32, 8, 4, float4x4, 1, dequantize_f32>) gemm_sm_id_t;
typedef decltype(kernel_gemm_sm_id<half, 128, 16, 8, 2, float4x4, 1, dequantize_f32>) gemm_sm_id16_t;
typedef decltype(kernel_gemm_sm_id<half, 32, 32, 4, 4, float4x4, 1, dequantize_f32>) gemm_sm_id32_t;

#define GEMM_SM_TYPES(X, S, SUF) \
    X(q1_0,    block_q1_0,    8,     dequantize_q1_0,    S, SUF) \
    X(q2_0,    block_q2_0,    4,     dequantize_q2_0,    S, SUF) \
    X(q4_0,    block_q4_0,    2,     dequantize_q4_0,    S, SUF) \
    X(q4_1,    block_q4_1,    2,     dequantize_q4_1,    S, SUF) \
    X(q5_0,    block_q5_0,    2,     dequantize_q5_0,    S, SUF) \
    X(q5_1,    block_q5_1,    2,     dequantize_q5_1,    S, SUF) \
    X(q8_0,    block_q8_0,    2,     dequantize_q8_0_w,  S, SUF) \
    X(mxfp4,   block_mxfp4,   2,     dequantize_mxfp4,   S, SUF) \
    X(iq4_nl,  block_iq4_nl,  2,     dequantize_iq4_nl,  S, SUF) \
    X(q2_K,    block_q2_K,    QK_NL, dequantize_q2_K,    S, SUF) \
    X(q3_K,    block_q3_K,    QK_NL, dequantize_q3_K,    S, SUF) \
    X(q4_K,    block_q4_K,    QK_NL, dequantize_q4_K_w,  S, SUF) \
    X(q5_K,    block_q5_K,    QK_NL, dequantize_q5_K_w,  S, SUF) \
    X(q6_K,    block_q6_K,    QK_NL, dequantize_q6_K,    S, SUF) \
    X(iq4_xs,  block_iq4_xs,  QK_NL, dequantize_iq4_xs,  S, SUF) \
    X(iq2_xxs, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, S, SUF) \
    X(iq2_xs,  block_iq2_xs,  QK_NL, dequantize_iq2_xs,  S, SUF) \
    X(iq2_s,   block_iq2_s,   QK_NL, dequantize_iq2_s,   S, SUF) \
    X(iq3_xxs, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, S, SUF) \
    X(iq3_s,   block_iq3_s,   QK_NL, dequantize_iq3_s,   S, SUF) \
    X(iq1_s,   block_iq1_s,   QK_NL, dequantize_iq1_s,   S, SUF) \
    X(iq1_m,   block_iq1_m,   QK_NL, dequantize_iq1_m,   S, SUF) \
    X(tq1_0,   block_tq1_0,   QK_NL, dequantize_tq1_0,   S, SUF) \
    X(tq2_0,   block_tq2_0,   QK_NL, dequantize_tq2_0,   S, SUF) \
    X(ptq1_0,  block_ptq1_0,  8,     dequantize_ptq1_0,  S, SUF)

#define GEMM_SM_INST(NAME, BLK, NL, DEQ, S, SUF) \
    template [[host_name("kernel_gemm_sm_"    #NAME SUF)]] kernel gemm_sm_t    kernel_gemm_sm   <S, GEMM_SM_BM, GEMM_SM_BN, GEMM_SM_TM, GEMM_SM_TN, BLK, NL, DEQ>; \
    template [[host_name("kernel_gemm_sm_n32_" #NAME SUF)]] kernel gemm_sm_n32_t kernel_gemm_sm<S, GEMM_SM_N32_BM, GEMM_SM_N32_BN, GEMM_SM_N32_TM, GEMM_SM_N32_TN, BLK, NL, DEQ>; \
    template [[host_name("kernel_gemm_sm_id_" #NAME SUF)]] kernel gemm_sm_id_t kernel_gemm_sm_id<S, GEMM_SM_ID_BM, GEMM_SM_ID_BN, GEMM_SM_ID_TM, GEMM_SM_ID_TN, BLK, NL, DEQ>; \
    template [[host_name("kernel_gemm_sm_id16_" #NAME SUF)]] kernel gemm_sm_id16_t kernel_gemm_sm_id<S, GEMM_SM_ID16_BM, GEMM_SM_ID16_BN, GEMM_SM_ID_TM, GEMM_SM_ID16_TN, BLK, NL, DEQ>;

// full precision staging: every type, and the only choice for f32 and bf16 weights
GEMM_SM_TYPES(GEMM_SM_INST, float, "_prec_f32")
template [[host_name("kernel_gemm_sm_id32_mxfp4_prec_f32")]] kernel gemm_sm_id32_t kernel_gemm_sm_id<float, GEMM_SM_ID32_BM, GEMM_SM_ID_BN, GEMM_SM_ID32_TM, GEMM_SM_ID_TN, block_mxfp4, 2, dequantize_mxfp4>;
GEMM_SM_INST(f32,  float4x4,  1, dequantize_f32,  float, "_prec_f32")
GEMM_SM_INST(f16,  half4x4,   1, dequantize_f16,  float, "_prec_f32")
#if defined(GGML_METAL_HAS_BF16)
GEMM_SM_INST(bf16, bfloat4x4, 1, dequantize_bf16, float, "_prec_f32")
#endif

// half staging
GEMM_SM_TYPES(GEMM_SM_INST, half, "")
template [[host_name("kernel_gemm_sm_id32_mxfp4")]] kernel gemm_sm_id32_t kernel_gemm_sm_id<half, GEMM_SM_ID32_BM, GEMM_SM_ID_BN, GEMM_SM_ID32_TM, GEMM_SM_ID_TN, block_mxfp4, 2, dequantize_mxfp4>;
GEMM_SM_INST(f16, half4x4, 1, dequantize_f16, half, "")
