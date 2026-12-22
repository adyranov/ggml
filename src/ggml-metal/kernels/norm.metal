#include "common.h"

constant bool FC_norm_use_scale [[function_constant(FC_NORM + 0)]];

// F == 1 : norm (no fuse)
// F == 2 : norm + mul
// F == 3 : norm + mul + add
template <typename T, short F>
kernel void kernel_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    T sumft(0.0f);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumft += x[i00];
    }
    sumf = dot(sumft, T(1.0f));
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf/args.ne00;

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        y[i00] = x[i00] - mean;
        sumf += dot(y[i00], y[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float variance = sumf/args.ne00;

    const float scale = 1.0f/sqrt(variance + args.eps);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (y[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (y[i00]*scale) * args.scale;
            } else {
                y[i00] = (y[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (y[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_norm_fuse_impl<float4, 1>) kernel_norm_fuse_t;

template [[host_name("kernel_norm_f32")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 1>;
template [[host_name("kernel_norm_mul_f32")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 2>;
template [[host_name("kernel_norm_mul_add_f32")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 3>;

template [[host_name("kernel_norm_f32_4")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_norm_mul_f32_4")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_norm_mul_add_f32_4")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 3>;

// F == 1 : rms_norm (no fuse)
// F == 2 : rms_norm + mul
// F == 3 : rms_norm + mul + add
template <typename T, short F>
kernel void kernel_rms_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (x[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (x[i00]*scale) * args.scale;
            } else {
                y[i00] = (x[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (x[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_impl<float4, 1>) kernel_rms_norm_fuse_t;

template [[host_name("kernel_rms_norm_f32")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 1>;
template [[host_name("kernel_rms_norm_mul_f32")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 3>;

template [[host_name("kernel_rms_norm_f32_4")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 3>;

// sum = a + b, dst = rms_norm(sum)*w; a and b in src0 and src1_1, w in src1_0. the sum may take the memory of a or b,
// so the second pass reads it back: each thread reads only the elements it wrote
kernel void kernel_add_rms_norm_mul_f32_4(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        device       char * sum,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const float4 * a = (device const float4 *) (src0   + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);
    device const float4 * b = (device const float4 *) (src1_1 + i03*args.nbf3[2] + i02*args.nbf2[2] + i01*args.nbf1[2]);
    device const float4 * w = (device const float4 *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);

    device float4 * s = (device float4 *) (sum + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    device float4 * y = (device float4 *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        const float4 x = a[i00] + b[i00];
        s[i00] = x;
        sumf += dot(x, x);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        y[i00] = (s[i00]*scale)*w[i00];
    }
}

#if defined(GGML_METAL_HAS_BF16)
// F == 1 : rms_norm (no fuse)
// F == 2 : rms_norm + mul, the mul operand is an F32 norm weight
// F == 3 : rms_norm + mul + add, the add operand is F32 or TA
template <typename TA, short F>
kernel void kernel_rms_norm_fuse_bf16_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const bfloat * x = (device const bfloat *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const float * f0 = (device const float *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const TA * f1 = (device const TA *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        const float v = (float) x[i00];
        sumf += v*v;
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device bfloat * y = (device bfloat *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = bfloat((float) x[i00]*scale);
        }
        if (F == 2) {
            y[i00] = bfloat((float) x[i00]*scale*f0[i00]);
        }
        if (F == 3) {
            y[i00] = bfloat((float) x[i00]*scale*f0[i00] + (float) f1[i00]);
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_bf16_impl<float, 2>) kernel_rms_norm_fuse_bf16_t;

template [[host_name("kernel_rms_norm_bf16")]]              kernel kernel_rms_norm_fuse_bf16_t kernel_rms_norm_fuse_bf16_impl<float, 1>;
template [[host_name("kernel_rms_norm_mul_bf16")]]          kernel kernel_rms_norm_fuse_bf16_t kernel_rms_norm_fuse_bf16_impl<float, 2>;
template [[host_name("kernel_rms_norm_mul_add_bf16_f32")]]  kernel kernel_rms_norm_fuse_bf16_t kernel_rms_norm_fuse_bf16_impl<float, 3>;
template [[host_name("kernel_rms_norm_mul_add_bf16_bf16")]] kernel kernel_rms_norm_fuse_bf16_t kernel_rms_norm_fuse_bf16_impl<bfloat, 3>;
#endif

template <typename T0, typename T>
kernel void kernel_l2_norm_impl(
        constant ggml_metal_kargs_l2_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T0 * x = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T  * y = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f/max(sqrt(sumf), args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = x[i00] * scale;
    }
}

typedef decltype(kernel_l2_norm_impl<float, float>) kernel_l2_norm_t;

template [[host_name("kernel_l2_norm_f32_f32")]]   kernel kernel_l2_norm_t kernel_l2_norm_impl<float,  float>;
template [[host_name("kernel_l2_norm_f32_f32_4")]] kernel kernel_l2_norm_t kernel_l2_norm_impl<float4, float4>;

// the fused row clip: every step rounds as the separate MUL, L2_NORM, SCALE and MUL kernels do
template <typename T>
kernel void kernel_l2_clip_impl(
        constant ggml_metal_kargs_l2_clip & args,
        device const char * src0,
        device const char * w,
        device const char * f,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T * x  = (device const T *) (src0 + i03*args.l2.nb03 + i02*args.l2.nb02 + i01*args.l2.nb01);
    device const T * wr = (device const T *) (w + (i03 % args.new3)*args.nbw3 + (i02 % args.new2)*args.nbw2 + (i01 % args.new1)*args.nbw1);
    device       T * y  = (device       T *) (dst + i03*args.l2.nb3 + i02*args.l2.nb2 + i01*args.l2.nb1);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.l2.ne00; i00 += ntg.x) {
        const T xw = args.has_w ? x[i00]*wr[i00] : x[i00];
        sumf += dot(xw, xw);
    }
    sumf = helper_reduce_sum_norm(sumf, shmem_f32, tpitg.x, ntg.x, tiisg, sgitg);

    const float scale = 1.0f/max(sqrt(sumf), args.l2.eps);
    const float fv    = args.has_f ? *((device const float *) (f + (i03 % args.nef3)*args.nbf3 + (i02 % args.nef2)*args.nbf2)) : 1.0f;

    for (int i00 = tpitg.x; i00 < args.l2.ne00; i00 += ntg.x) {
        const T xw = args.has_w ? x[i00]*wr[i00] : x[i00];
        const T yv = (xw*scale)*args.scale + args.bias;
        y[i00] = args.has_f ? yv*fv : yv;
    }
}

typedef decltype(kernel_l2_clip_impl<float>) kernel_l2_clip_t;

template [[host_name("kernel_l2_clip_f32")]]   kernel kernel_l2_clip_t kernel_l2_clip_impl<float>;
template [[host_name("kernel_l2_clip_f32_4")]] kernel kernel_l2_clip_t kernel_l2_clip_impl<float4>;

// one threadgroup per (query, token): the dot products of the B stack rows and of cur with the query, the softmax over
// the B + 1 rows and the weighted sum; the norm of cur is a scale of its dot product
kernel void kernel_depth_mix_f32(
        constant ggml_metal_kargs_depth_mix & args,
        device const char * stack,
        device const char * cur,
        device const char * query,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr int MAX = DEPTH_MIX_MAX_ROWS;

    const int q   = tgpig.x;
    const int t   = tgpig.y;
    const int B   = args.B;
    const int nth = ntg.x;
    const int nsg = (nth + 31)/32;

    device const float * qv = (device const float *) (query + q*args.query_nb1);
    device const char  * st = stack + t*args.stack_nb2;
    device const float * xc = (device const float *) (cur + t*args.cur_nb2);

    // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur
    float acc[MAX + 2];
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    if (args.vec4) {
        for (int i = tpitg.x; i < args.n/4; i += nth) {
            const float4 qi = ((device const float4 *) qv)[i];
            for (int r = 0; r < B; ++r) {
                acc[r] += dot(((device const float4 *) (st + r*args.stack_nb1))[i], qi);
            }
            const float4 xi = ((device const float4 *) xc)[i];
            acc[MAX]     += dot(xi, qi);
            acc[MAX + 1] += dot(xi, xi);
        }
    } else {
        for (int i = tpitg.x; i < args.n; i += nth) {
            const float qi = qv[i];
            for (int r = 0; r < B; ++r) {
                acc[r] += ((device const float *) (st + r*args.stack_nb1))[i]*qi;
            }
            const float xi = xc[i];
            acc[MAX]     += xi*qi;
            acc[MAX + 1] += xi*xi;
        }
    }

    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = simd_sum(acc[r]);
            if (tiisg == 0) {
                shmem_f32[r*nsg + sgitg] = acc[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
            for (int s = 0; s < nsg; ++s) {
                acc[r] += shmem_f32[r*nsg + s];
            }
        }
    }

    const float sc = args.norm_cur ? rsqrt(acc[MAX + 1]/args.n + args.eps) : 1.0f;

    float mx = args.scale*(sc*acc[MAX]);
    for (int r = 0; r < B; ++r) {
        acc[r] = args.scale*acc[r];
        mx = max(mx, acc[r]);
    }

    float p_cur = exp(args.scale*(sc*acc[MAX]) - mx);
    float sum = p_cur;
    for (int r = 0; r < B; ++r) {
        acc[r] = exp(acc[r] - mx);
        sum += acc[r];
    }

    const float inv = 1.0f/sum;
    for (int r = 0; r < B; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    device float * d = (device float *) dst + (int64_t) t*args.n*args.Q + q;
    if (args.vec4) {
        for (int i = tpitg.x; i < args.n/4; i += nth) {
            float4 o = p_cur*((device const float4 *) xc)[i];
            for (int r = 0; r < B; ++r) {
                o += acc[r]*((device const float4 *) (st + r*args.stack_nb1))[i];
            }
            for (short j = 0; j < 4; ++j) {
                d[(int64_t) (4*i + j)*args.Q] = o[j];
            }
        }
    } else {
        for (int i = tpitg.x; i < args.n; i += nth) {
            float o = 0.0f;
            for (int r = 0; r < B; ++r) {
                o += acc[r]*((device const float *) (st + r*args.stack_nb1))[i];
            }
            o += p_cur*xc[i];
            d[(int64_t) i*args.Q] = o;
        }
    }
}

// loop controller, one threadgroup per (rank row, token): the sums of squares of cur and msg and their dot products with the
// two halves of the row of w_down give the down product of rms_norm([cur; msg])
kernel void kernel_loop_ctrl_down_f32(
        constant ggml_metal_kargs_loop_ctrl & args,
        device const char * cur,
        device const char * msg,
        device const char * wd,
        device       char * gate,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int r   = tgpig.x;
    const int t   = tgpig.y;
    const int nth = ntg.x;
    const int nsg = (nth + 31)/32;

    device const float * xc = (device const float *) (cur + t*args.cur_nb1);
    device const float * xm = (device const float *) (msg + t*args.msg_nb1);
    device const float * wr = (device const float *) (wd  + r*args.wd_nb1);

    // the sums of squares of cur and msg, the dot products of cur and msg with their halves of the row
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = tpitg.x; i < args.n; i += nth) {
        const float c = xc[i];
        const float m = xm[i];
        acc[0] += c*c;
        acc[1] += m*m;
        acc[2] += wr[i]*c;
        acc[3] += wr[args.n + i]*m;
    }

    for (int k = 0; k < 4; ++k) {
        acc[k] = simd_sum(acc[k]);
        if (tiisg == 0) {
            shmem_f32[k*nsg + sgitg] = acc[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < 4; ++k) {
        acc[k] = 0.0f;
        for (int s = 0; s < nsg; ++s) {
            acc[k] += shmem_f32[k*nsg + s];
        }
    }

    if (tpitg.x == 0) {
        ((device float *) (gate + t*args.gate_nb1))[r] = rsqrt(acc[0]/args.n + args.eps)*acc[2] + rsqrt(acc[1]/args.n + args.eps)*acc[3];
    }
}

// loop controller, one simdgroup per (output channel, token): the gain and forget dot products over the rank and
// (cur - tanh(forget)*cur) + tanh(gain)*msg
kernel void kernel_loop_ctrl_up_f32(
        constant ggml_metal_kargs_loop_ctrl & args,
        device const char * cur,
        device const char * msg,
        device const char * gate,
        device const char * wg,
        device const char * wf,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i = tgpig.x*((ntg.x + 31)/32) + sgitg;
    const int t = tgpig.y;

    if (i >= args.n) {
        return;
    }

    device const float * gt  = (device const float *) (gate + t*args.gate_nb1);
    device const float * wgi = (device const float *) (wg + i*args.wg_nb1);
    device const float * wfi = (device const float *) (wf + i*args.wf_nb1);

    float g = 0.0f;
    float f = 0.0f;
    for (int k = tiisg; k < args.rank; k += 32) {
        const float x = gt[k];
        g += wgi[k]*x;
        f += wfi[k]*x;
    }
    g = simd_sum(g);
    f = simd_sum(f);

    if (tiisg == 0) {
        const float c = ((device const float *) (cur + t*args.cur_nb1))[i];
        const float m = ((device const float *) (msg + t*args.msg_nb1))[i];
        ((device float *) (dst + t*args.dst_nb1))[i] = (c - precise::tanh(f)*c) + precise::tanh(g)*m;
    }
}

constant bool FC_group_norm_flat [[function_constant(FC_GROUP_NORM + 0)]];

kernel void kernel_group_norm_f32(
        constant ggml_metal_kargs_group_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float  * buf [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t ne00 = args.ne00;
    const int64_t ne01 = args.ne01;
    const int64_t ne02 = args.ne02;

    const int64_t ngrp = args.ngrp;

    const int64_t i03 = tgpig.z; // batch index
    const int64_t ig  = tgpig.x; // group index

    const int64_t cpg = (ne02 + ngrp - 1)/ngrp;

    const int64_t c0 =  ig*cpg;
    const int64_t c1 = (c0 + cpg < ne02) ? c0 + cpg : ne02;

    const int64_t npf  = ne00*ne01;      // elements per channel
    const int64_t gs   = npf*(c1 - c0);  // elements in this group

    device const char * x03 = src0 + i03*args.nb03 + c0*args.nb02;
    device       char * y03 = dst  + i03*args.nb3  + c0*args.nb2;

    float tmp = 0.0f; // partial sum for thread in warp

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            tmp += x[e];
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            tmp += *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float mean = tmp / gs;
    tmp = 0.0f;

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        device       float * y = (device       float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const float xi = x[e] - mean;
            y[e] = xi;
            tmp += xi*xi;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            const float xi = *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float)) - mean;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) = xi;

            tmp += xi*xi;
        }
    }

    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float variance = tmp / gs;
    const float scale = 1.0f/sqrt(variance + args.eps);

    if (FC_group_norm_flat) {
        device float * y = (device float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            y[e] *= scale;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) *= scale;
        }
    }
}
