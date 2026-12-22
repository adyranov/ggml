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

// BF16 weights in the half slab: the loader moves their bits unchanged and the inner loop widens them, so
// weights past the half range stay exact while the activations are staged in half as for the other types
template<typename T4> inline float4 gemm_sm_wb(T4 x) { return float4(x); }
#if defined(GGML_METAL_HAS_BF16)
template<> inline float4 gemm_sm_wb<half4>(half4 x) { return float4(as_type<bfloat4>(x)); }

void dequantize_bf16_bits(device const bfloat4x4 * src, short il, thread half4x4 & reg) {
    for (short i = 0; i < 4; i++) {
        reg[i] = as_type<half4>((*src)[i]);
    }
}
#endif

template<
    typename S, short BM, short BN, short TM, short TN,
    typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S>::type &),
    typename T1 = float,
    bool KM = true,
    bool WB = false>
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
        device const T1      * yb[NB];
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
                rg.b[p][q] = float4(*((device const vec<T1, 4> *) ld.yb[p] + q));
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

                if (WB) {
                    FOR_UNROLL (short i = 0; i < TM; i++) {
                        const float4 a = gemm_sm_wb(av[i]);
                        FOR_UNROLL (short j = 0; j < TN; j++) {
                            float t = acc[i][j];
                            t = fma(a.y, float(bv[j].y), fma(a.x, float(bv[j].x), t));
                            t = fma(a.w, float(bv[j].w), fma(a.z, float(bv[j].z), t));
                            acc[i][j] = t;
                        }
                    }

                    continue;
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

// dense: dst[i1][i0] = sum_k src0[i0][k]*src1[i1][k], src1 is T1 with unit stride along k
template<
    typename S, short BM, short BN, short TM, short TN,
    typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S>::type &),
    typename T1 = float,
    bool WB = false>
kernel void kernel_gemm_sm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    using G = gemm_sm<S, BM, BN, TM, TN, block_q, nl, dequantize_func, T1, true, WB>;

    // output tile: weight rows [r0, r0 + BM) by activation columns [c0, c0 + BN) of matrix z = i12 + ne12*i13;
    // with nsplit > 1, K chunk s of it, written to matrix tgpig.z = z*nsplit + s of the scratch
    const int ns  = max(args.nsplit, 1);
    const int r0  = (args.mfast ? tgpig.x : tgpig.y)*BM;
    const int c0  = (args.mfast ? tgpig.y : tgpig.x)*BN;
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

        ld.yb[p] = (device const T1 *)(src1 + args.nb13*i13 + args.nb12*i12 + args.nb11*col) + 16*(tiitg & 1) + k0;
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

        // float4 stores need rows of the result in whole float4
        if (m0 + TM <= args.ne0 && args.ne0 % 4 == 0) {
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
    using G = gemm_sm<S, BM, BN, TM, TN, block_q, nl, dequantize_func, float, false>;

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

// implicit GEMM convolution: dst[n][oc][p] = sum_k patch[n][p][k]*kernel[oc][k] with k = (ic, kd, kh, kw),
// the patches gathered from the input as each K step is staged. kernel: TK, each output channel's K
// values contiguous; input: F32; dst: contiguous. The last K step is zero-padded past K.
// D3 = false compiles the depth terms out for CONV_2D
template<typename S, short BM, short BN, short TM, short TN, typename TK, bool D3>
kernel void kernel_conv_sm(
        constant ggml_metal_kargs_conv_sm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    using G = gemm_sm<S, BM, BN, TM, TN, half4x4, 1, dequantize_f16, TK>;

    const int OHW  = args.OW*args.OH;
    const int NP   = D3 ? OHW*args.OD : OHW;
    const int KHW  = args.KW*args.KH;
    const int KDHW = D3 ? KHW*args.KD : KHW;
    const int K    = KDHW*args.IC;

    const int r0 = tgpig.y*BM;
    const int c0 = tgpig.x*BN;
    const int n  = tgpig.z;

    // this thread stages k0 .. k0 + 15 of every K step
    const short k0 = (tiitg & 1)*16;

    device const char * x = src1 + (uint64_t) n*args.nbx_n;

    int iw0[G::NA];
    int ih0[G::NA];
    int id0[G::NA];

    FOR_UNROLL (short p = 0; p < G::NA; p++) {
        const int row = min(r0 + ((tiitg + p*G::NT) >> 1), NP - 1);
        const int od  = D3 ? row/OHW : 0;
        const int rhw = row - od*OHW;
        const int oh  = rhw/args.OW;

        iw0[p] = (rhw - oh*args.OW)*args.s0 - args.p0;
        ih0[p] = oh*args.s1 - args.p1;
        id0[p] = od*args.s2 - args.p2;
    }

    device const TK * yb[G::NB];

    FOR_UNROLL (short p = 0; p < G::NB; p++) {
        const int col = min(c0 + ((tiitg + p*G::NT) >> 1), args.OC - 1);

        yb[p] = (device const TK *) (src0 + (uint64_t) (n/args.nw)*args.nbw_s + (uint64_t) col*args.nbw_oc) + k0;
    }

    typename G::staged rg;

    // gather the 16 patch values of each unit and read the kernel rows of the K step starting at k
    auto fetch = [&](int k) {
        // one row of taps: the gather steps along the input row and to the next channel
        if (!D3 && args.KH == 1 && args.IH == 1) {
            FOR_UNROLL (short p = 0; p < G::NA; p++) {
                const int kk = k + k0;
                int ic  = kk/args.KW;
                int kw  = kk - ic*args.KW;
                int iiw = iw0[p] + kw*args.d0;

                device const char * xc = x + (uint64_t) ic*args.nbx_c;

                FOR_UNROLL (short i = 0; i < 16; i++) {
                    float v = 0.0f;
                    if (ic < args.IC && iiw >= 0 && iiw < args.IW) {
                        v = *(device const float *) (xc + (uint64_t) iiw*args.nbx_w);
                    }
                    rg.a[p][i/4][i%4] = S(v);

                    iiw += args.d0;
                    if (++kw == args.KW) {
                        kw  = 0;
                        iiw = iw0[p];
                        ic++;
                        xc += args.nbx_c;
                    }
                }
            }
        } else if (args.KW == 3 && args.d0 == 1 && args.nbx_w == sizeof(float)) {
            // three adjacent taps per kernel row: one 3-wide load per row; 16 values span at most 6 rows
            FOR_UNROLL (short p = 0; p < G::NA; p++) {
                const int kk = k + k0;
                int ic = kk/KDHW;
                int r  = kk - ic*KDHW;
                int kd = D3 ? r/KHW : 0;
                r -= kd*KHW;
                int kh = r/3;
                const int kw0 = r - kh*3;
                const int w   = iw0[p];

                float t[6][3];

                FOR_UNROLL (short j = 0; j < 6; j++) {
                    const int iid = id0[p] + kd*args.d2;
                    const int iih = ih0[p] + kh*args.d1;
                    const bool rv = ic < args.IC && iih >= 0 && iih < args.IH && (!D3 || (iid >= 0 && iid < args.ID));

                    device const float * xr = (device const float *) (x + (uint64_t) ic*args.nbx_c +
                            (D3 ? (int64_t) iid*args.nbx_d : 0) + (int64_t) iih*args.nbx_h) + w;

                    if (rv && w >= 0 && w + 2 < args.IW) {
                        const packed_float3 q = *(device const packed_float3 *) xr;
                        t[j][0] = q[0];
                        t[j][1] = q[1];
                        t[j][2] = q[2];
                    } else {
                        FOR_UNROLL (short i = 0; i < 3; i++) {
                            t[j][i] = rv && w + i >= 0 && w + i < args.IW ? xr[i] : 0.0f;
                        }
                    }

                    if (++kh == args.KH) {
                        kh = 0;
                        if (!D3 || ++kd == args.KD) {
                            kd = 0;
                            ic++;
                        }
                    }
                }

                // static indices into t for each phase of the first tap
                switch (kw0) {
                    case 0:  FOR_UNROLL (short i = 0; i < 16; i++) { rg.a[p][i/4][i%4] = S(t[ i     /3][ i     %3]); } break;
                    case 1:  FOR_UNROLL (short i = 0; i < 16; i++) { rg.a[p][i/4][i%4] = S(t[(i + 1)/3][(i + 1)%3]); } break;
                    default: FOR_UNROLL (short i = 0; i < 16; i++) { rg.a[p][i/4][i%4] = S(t[(i + 2)/3][(i + 2)%3]); } break;
                }
            }
        } else
        FOR_UNROLL (short p = 0; p < G::NA; p++) {
            const int kk = k + k0;
            int ic = kk/KDHW;
            int r  = kk - ic*KDHW;
            int kd = D3 ? r/KHW : 0;
            r -= kd*KHW;
            int kh = r/args.KW;
            int kw = r - kh*args.KW;

            // the input row of the current (ic, kd, kh) and whether it lies inside the input
            device const char * xr;
            bool rv;
            auto row = [&]() {
                const int iid = id0[p] + kd*args.d2;
                const int iih = ih0[p] + kh*args.d1;
                rv = ic < args.IC && iih >= 0 && iih < args.IH && (!D3 || (iid >= 0 && iid < args.ID));
                xr = x + (uint64_t) ic*args.nbx_c + (D3 ? (int64_t) iid*args.nbx_d : 0) + (int64_t) iih*args.nbx_h;
            };
            row();
            int iiw = iw0[p] + kw*args.d0;

            FOR_UNROLL (short i = 0; i < 16; i++) {
                float v = 0.0f;
                if (rv && iiw >= 0 && iiw < args.IW) {
                    v = *(device const float *) (xr + (int64_t) iiw*args.nbx_w);
                }
                rg.a[p][i/4][i%4] = S(v);

                iiw += args.d0;
                if (++kw == args.KW) {
                    kw  = 0;
                    iiw = iw0[p];
                    if (++kh == args.KH) {
                        kh = 0;
                        if (!D3 || ++kd == args.KD) {
                            kd = 0;
                            ic++;
                        }
                    }
                    row();
                }
            }
        }

        // the kernel row of an output channel ends at K: the tail reads stop there
        const int nv = K - (k + k0);

        FOR_UNROLL (short p = 0; p < G::NB; p++) {
            if (nv >= 16) {
                FOR_UNROLL (short q = 0; q < 4; q++) {
                    rg.b[p][q] = float4(*((device const vec<TK, 4> *) yb[p] + q));
                }
            } else {
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    rg.b[p][i/4][i%4] = i < nv ? float(yb[p][i]) : 0.0f;
                }
            }
            yb[p] += GEMM_SM_BK;
        }
    };

    threadgroup S * buf = (threadgroup S *) shmem;

    const short tm = tiitg % (BM/TM);
    const short tn = tiitg / (BM/TM);

    float acc[TM][TN];

    FOR_UNROLL (short i = 0; i < TM; i++) {
        FOR_UNROLL (short j = 0; j < TN; j++) {
            acc[i][j] = 0.0f;
        }
    }

    fetch(0);

    short ib = 0;

    for (int k = 0; k < K; k += GEMM_SM_BK) {
        threadgroup S * wa = buf + ib*(G::SZA + G::SZB);
        threadgroup S * xb = wa + G::SZA;

        G::put(wa, xb, rg, tiitg);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k + GEMM_SM_BK < K) {
            fetch(k + GEMM_SM_BK);
        }

        G::mac(wa + tm*G::AOFF, xb + tn*TN*G::LDB, acc);

        ib ^= 1;
    }

    const int m0 = r0 + tm*TM;

    FOR_UNROLL (short j = 0; j < TN; j++) {
        const int col = c0 + tn*TN + j;

        if (col >= args.OC) {
            continue;
        }

        device float * D = (device float *) (dst + (uint64_t) n*args.nbd_n + (uint64_t) col*args.nbd_oc) + m0;

        if (m0 + TM <= NP && NP % 4 == 0) {
            FOR_UNROLL (short i = 0; i < TM/4; i++) {
                *((device float4 *) D + i) = float4(acc[4*i][j], acc[4*i + 1][j], acc[4*i + 2][j], acc[4*i + 3][j]);
            }
        } else {
            FOR_UNROLL (short i = 0; i < TM; i++) {
                if (m0 + i < NP) {
                    D[i] = acc[i][j];
                }
            }
        }
    }
}

typedef decltype(kernel_conv_sm<float, 64, 64, 8, 4, half, false>) conv_sm_t;

#define CONV_SM_INST(DIM, D3, TKN, TK, S, SUF) \
    template [[host_name("kernel_conv_sm_"     DIM "_" TKN SUF)]] kernel conv_sm_t kernel_conv_sm<S, GEMM_SM_BM,     GEMM_SM_BN,     GEMM_SM_TM,     GEMM_SM_TN,     TK, D3>; \
    template [[host_name("kernel_conv_sm_n32_" DIM "_" TKN SUF)]] kernel conv_sm_t kernel_conv_sm<S, GEMM_SM_N32_BM, GEMM_SM_N32_BN, GEMM_SM_N32_TM, GEMM_SM_N32_TN, TK, D3>;

CONV_SM_INST("2d", false, "f16", half,  half,  "")
CONV_SM_INST("2d", false, "f16", half,  float, "_prec_f32")
CONV_SM_INST("2d", false, "f32", float, float, "_prec_f32")
CONV_SM_INST("3d", true,  "f16", half,  half,  "")
CONV_SM_INST("3d", true,  "f16", half,  float, "_prec_f32")
CONV_SM_INST("3d", true,  "f32", float, float, "_prec_f32")

// Winograd F(4x4, 3x3) (Lavin and Gray, 2015) for 3x3 convolutions of stride 1: a 4x4 output tile is
// A^T [U . V] A with U = G g G^T of the 3x3 kernel g and V = B^T d B of the 6x6 input patch d under the tile.
// The 36 positions of U . V, summed over the input channels and depth taps, are 36 implicit GEMMs on
// kernel_conv_sm: V is laid out as one-row images, the depth taps as taps along the row.
// U carries a factor 16 and V its inverse, which keeps V inside the half range for inputs up to ~2^11

// G v of three values
inline void wino_g(float a, float b, float c, thread float * r, short s) {
    const float e = a + c;
    r[0]   = 0.25f*a;
    r[s]   = -(e + b)*(1.0f/6);
    r[2*s] = -(e - b)*(1.0f/6);
    r[3*s] = a*(1.0f/24) + b*(1.0f/12) + c*(1.0f/6);
    r[4*s] = a*(1.0f/24) - b*(1.0f/12) + c*(1.0f/6);
    r[5*s] = c;
}

// B^T v of the six values v[0], v[s], .., v[5s], in place
inline void wino_bt(thread float * v, short s) {
    const float v0 = v[0], v1 = v[s], v2 = v[2*s], v3 = v[3*s], v4 = v[4*s], v5 = v[5*s];
    v[0]   = 4.0f*v0 - 5.0f*v2 + v4;
    v[s]   = v3 + v4 - 4.0f*(v1 + v2);
    v[2*s] = 4.0f*(v1 - v2) - v3 + v4;
    v[3*s] = 2.0f*(v3 - v1) - v2 + v4;
    v[4*s] = 2.0f*(v1 - v3) - v2 + v4;
    v[5*s] = 4.0f*v1 - 5.0f*v3 + v5;
}

// A^T v of the six values v[0], v[s], .., v[5s] into r[0], r[rs], .., r[3rs]
inline void wino_at(thread const float * v, short s, thread float * r, short rs) {
    const float a = v[s] + v[2*s], b = v[s] - v[2*s];
    const float c = v[3*s] + v[4*s], d = v[3*s] - v[4*s];
    r[0]    = v[0] + a + c;
    r[rs]   = b + 2.0f*d;
    r[2*rs] = a + 4.0f*c;
    r[3*rs] = b + 8.0f*d + v[5*s];
}

// U[xi][oc][ic*KD + kd] for output channels oc0 .. oc0 + OCG, xi = 6*row + column of the 6x6 tile
template<typename TK>
kernel void kernel_conv_wino_w(
        constant ggml_metal_kargs_conv_wino & args,
        device const char * src0,
        device       char * dst,
        uint tpig[[thread_position_in_grid]]) {
    const int K = args.IC*args.KD;

    if ((int) tpig >= args.OCG*K) {
        return;
    }

    const int ocl = tpig/K;
    const int r   = tpig - ocl*K;

    device const TK * g = (device const TK *) (src0 + (uint64_t) (args.oc0 + ocl)*args.nbw_oc) + 9*r;

    float t[18];
    float u[36];

    FOR_UNROLL (short j = 0; j < 3; j++) {
        wino_g(16.0f*float(g[j]), 16.0f*float(g[3 + j]), 16.0f*float(g[6 + j]), t + j, 3);
    }

    FOR_UNROLL (short i = 0; i < 6; i++) {
        wino_g(t[3*i], t[3*i + 1], t[3*i + 2], u + 6*i, 1);
    }

    device TK * U = (device TK *) dst + (uint64_t) ocl*K + r;

    FOR_UNROLL (short xi = 0; xi < 36; xi++) {
        U[(uint64_t) xi*args.OCG*K] = TK(u[xi]);
    }
}

typedef decltype(kernel_conv_wino_w<half>) conv_wino_w_t;

template [[host_name("kernel_conv_wino_w_f16")]] kernel conv_wino_w_t kernel_conv_wino_w<half>;
template [[host_name("kernel_conv_wino_w_f32")]] kernel conv_wino_w_t kernel_conv_wino_w<float>;

// V[xi][n][ic][f][tile - t0] for the input frames f, zero outside the input
kernel void kernel_conv_wino_in(
        constant ggml_metal_kargs_conv_wino & args,
        device const char  * src1,
        device       float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    const int tl = tgpig.x*ntg.x + tiitg;
    const int ic = tgpig.y;
    const int n  = tgpig.z/args.ID;
    const int f  = tgpig.z - n*args.ID;

    if (tl >= args.TC) {
        return;
    }

    const int t  = args.t0 + tl;
    const int th = t/args.TW;
    const int h0 = 4*th - args.p1;
    const int w0 = 4*(t - th*args.TW) - args.p0;

    device const char * x = src1 + (uint64_t) n*args.nbx_n + (uint64_t) ic*args.nbx_c + (uint64_t) f*args.nbx_d;

    float d[36];

    FOR_UNROLL (short i = 0; i < 6; i++) {
        const int  ih = h0 + i;
        const bool rv = ih >= 0 && ih < args.IH;

        FOR_UNROLL (short j = 0; j < 6; j++) {
            const int iw = w0 + j;
            d[6*i + j] = rv && iw >= 0 && iw < args.IW ?
                0.0625f*(*(device const float *) (x + (int64_t) ih*args.nbx_h + (int64_t) iw*args.nbx_w)) : 0.0f;
        }
    }

    FOR_UNROLL (short i = 0; i < 6; i++) {
        wino_bt(d + 6*i, 1);
    }

    FOR_UNROLL (short j = 0; j < 6; j++) {
        wino_bt(d + j, 6);
    }

    device float * V = dst + ((uint64_t) (n*args.IC + ic)*args.ID + f)*args.TC + tl;

    const uint64_t sxi = (uint64_t) args.N*args.IC*args.ID*args.TC;

    FOR_UNROLL (short xi = 0; xi < 36; xi++) {
        V[xi*sxi] = d[xi];
    }
}

// dst tiles from the 36 GEMM results M[xi][n][oc - oc0][od][tile - t0]
kernel void kernel_conv_wino_out(
        constant ggml_metal_kargs_conv_wino & args,
        device const float * src,
        device       char  * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    const int tl  = tgpig.x*ntg.x + tiitg;
    const int ocl = tgpig.y;
    const int n   = tgpig.z/args.OD;
    const int od  = tgpig.z - n*args.OD;

    if (tl >= args.TC) {
        return;
    }

    device const float * M = src + ((uint64_t) (n*args.OCG + ocl)*args.OD + od)*args.TC + tl;

    const uint64_t sxi = (uint64_t) args.N*args.OCG*args.OD*args.TC;

    float m[36];

    FOR_UNROLL (short xi = 0; xi < 36; xi++) {
        m[xi] = M[xi*sxi];
    }

    float t[24];
    float y[16];

    FOR_UNROLL (short i = 0; i < 6; i++) {
        wino_at(m + 6*i, 1, t + 4*i, 1);
    }

    FOR_UNROLL (short j = 0; j < 4; j++) {
        wino_at(t + j, 4, y + j, 4);
    }

    const int t1  = args.t0 + tl;
    const int th  = t1/args.TW;
    const int oh0 = 4*th;
    const int ow0 = 4*(t1 - th*args.TW);

    device float * D = (device float *) (dst + (uint64_t) n*args.nbd_n + (uint64_t) (args.oc0 + ocl)*args.nbd_oc) +
        (uint64_t) od*args.OH*args.OW;

    FOR_UNROLL (short i = 0; i < 4; i++) {
        if (oh0 + i >= args.OH) {
            break;
        }

        FOR_UNROLL (short j = 0; j < 4; j++) {
            if (ow0 + j < args.OW) {
                D[(oh0 + i)*args.OW + ow0 + j] = y[4*i + j];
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
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_gemm_sm_bf16")]]     kernel gemm_sm_t     kernel_gemm_sm<half, GEMM_SM_BM,     GEMM_SM_BN,     GEMM_SM_TM,     GEMM_SM_TN,     bfloat4x4, 1, dequantize_bf16_bits, float, true>;
template [[host_name("kernel_gemm_sm_n32_bf16")]] kernel gemm_sm_n32_t kernel_gemm_sm<half, GEMM_SM_N32_BM, GEMM_SM_N32_BN, GEMM_SM_N32_TM, GEMM_SM_N32_TN, bfloat4x4, 1, dequantize_bf16_bits, float, true>;
#endif
template [[host_name("kernel_gemm_sm_id32_mxfp4")]] kernel gemm_sm_id32_t kernel_gemm_sm_id<half, GEMM_SM_ID32_BM, GEMM_SM_ID_BN, GEMM_SM_ID32_TM, GEMM_SM_ID_TN, block_mxfp4, 2, dequantize_mxfp4>;
GEMM_SM_INST(f16, half4x4, 1, dequantize_f16, half, "")

// F16 activations against F16 weights: the im2col convolutions, whose kernel is the second operand
#define GEMM_SM_INST_F16_F16(S, SUF) \
    template [[host_name("kernel_gemm_sm_f16_f16" SUF)]]     kernel gemm_sm_t     kernel_gemm_sm<S, GEMM_SM_BM,     GEMM_SM_BN,     GEMM_SM_TM,     GEMM_SM_TN,     half4x4, 1, dequantize_f16, half>; \
    template [[host_name("kernel_gemm_sm_n32_f16_f16" SUF)]] kernel gemm_sm_n32_t kernel_gemm_sm<S, GEMM_SM_N32_BM, GEMM_SM_N32_BN, GEMM_SM_N32_TM, GEMM_SM_N32_TN, half4x4, 1, dequantize_f16, half>;

GEMM_SM_INST_F16_F16(float, "_prec_f32")
GEMM_SM_INST_F16_F16(half, "")
