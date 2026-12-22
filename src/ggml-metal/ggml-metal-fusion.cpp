#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba != bb) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width and be contiguous rows; the fused nodes stay F32 or, for RMS_NORM, BF16 with an F32
// mul weight and an F32 or BF16 add operand
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    GGML_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = nodes[0]->type;
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) {
            return false;
        }

        if (nodes[j]->op == GGML_OP_MUL) {
            if (src->type != GGML_TYPE_F32) {
                return false;
            }
        } else if (src->type != GGML_TYPE_F32 && src->type != type) {
            return false;
        }

        if (nodes[j]->type != type) {
            return false;
        }
    }

    return true;
}

// ADD + RMS_NORM + MUL: a contiguous f32 sum of two same-shape rows, its norm, and an f32 weight of the row width
static bool ggml_metal_fusion_check_add_norm_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    const ggml_tensor * add  = nodes[0];
    const ggml_tensor * norm = nodes[1];
    const ggml_tensor * mul  = nodes[2];

    // the norm output is elided, the sum is stored
    if (ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1) {
        return false;
    }

    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];

    return add->type == GGML_TYPE_F32 && add->src[0]->type == GGML_TYPE_F32 && add->src[1]->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(add->src[0], add) && ggml_are_same_shape(add->src[1], add) &&
           ggml_is_contiguous(add->src[0]) && ggml_is_contiguous(add->src[1]) && ggml_is_contiguous(add) &&
           ggml_is_contiguous(mul) && mul->type == GGML_TYPE_F32 && add->ne[0] % 4 == 0 &&
           w->type == GGML_TYPE_F32 && w->ne[0] == add->ne[0] && ggml_is_contiguous_rows(w);
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// the post weights scale_out*sigmoid(scale_in*x) of DSV4_HC_POST, from its raw F32 input
static bool ggml_metal_fusion_check_hc_post_gate(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1 || nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    const ggml_tensor * pre  = n_ops == 4 ? nodes[0] : nullptr;
    const ggml_tensor * sig  = nodes[n_ops - 3];
    const ggml_tensor * out  = nodes[n_ops - 2];
    const ggml_tensor * post = nodes[n_ops - 1];

    if (pre && (pre->src[1] || ggml_get_op_params_f32(pre, 1) != 0.0f || sig->src[0] != pre)) {
        return false;
    }

    return ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && sig->src[0]->type == GGML_TYPE_F32 &&
        out->src[0] == sig && !out->src[1] && ggml_get_op_params_f32(out, 1) == 0.0f &&
        post->src[2] == out && post->src[0] != out && post->src[1] != out && post->src[3] != out;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

// sigmoid gating without a selection bias ranks the sigmoid output itself
static const std::vector<ggml_op> ops_topk_moe_signb = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_signb_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_signb_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_signb_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    // the unbiased sigmoid chains have no ADD between the reshape and the argsort
    const bool with_sel_bias = !with_sig || ops_all[2] == GGML_OP_ADD;

    if (with_unary && !with_sel_bias) {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;
    } else if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary && with_sel_bias ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// quantized expert mat-vecs: each threadgroup owns a block of rows and reads src1 in F32
static bool ggml_metal_fusion_mv_id_quant(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// x -> e = exp(scale(clamp(..))) per row -> MUL_MAT_ID(w, x/e) * e
// the mat-vec is linear in its F32 src1, so this equals MUL_MAT_ID(w, x) for any finite e > 0
static bool ggml_metal_fusion_check_moe_amax(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * x     = nodes[0]->src[0];
    const ggml_tensor * clamp = nodes[6];
    const ggml_tensor * s     = nodes[7];
    const ggml_tensor * e     = nodes[8];
    const ggml_tensor * div   = nodes[9];
    const ggml_tensor * mmid  = nodes[10];
    const ggml_tensor * mul   = nodes[11];

    if (ggml_get_unary_op(nodes[0]) != GGML_UNARY_OP_ABS || ggml_get_unary_op(nodes[5]) != GGML_UNARY_OP_CEIL ||
        ggml_get_unary_op(e) != GGML_UNARY_OP_EXP) {
        return false;
    }

    for (int i = 1; i <= 8; ++i) {
        if (nodes[i]->src[0] != nodes[i - 1]) {
            return false;
        }
    }

    if (div->src[0] != x || div->src[1] != e || mmid->src[1] != div || mul->src[0] != mmid || mul->src[1] != e) {
        return false;
    }

    // keep exp() of the clamped range a finite normal float
    const float c0 = ggml_get_op_params_f32(clamp, 0);
    const float c1 = ggml_get_op_params_f32(clamp, 1);
    const float a  = ggml_get_op_params_f32(s, 0);
    const float b  = ggml_get_op_params_f32(s, 1);
    const float lo = std::min(a*c0, a*c1) + b;
    const float hi = std::max(a*c0, a*c1) + b;
    if (!(lo > -87.0f && hi < 88.5f)) {
        return false;
    }

    if (e->ne[0] != 1 || !ggml_metal_fusion_mv_id_quant(mmid->src[0]->type) ||
        x->type != GGML_TYPE_F32 || mmid->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(mmid) || !ggml_is_contiguous(mul) ||
        !ggml_are_same_shape(mmid, mul) || ggml_get_src_scale(mmid, 0) != nullptr) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 11] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 12, fusion->ops.data(), outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (!x->data || !mul->data) {
        return false;
    }

    return !ggml_metal_fusion_overlap(mul, x) && !ggml_metal_fusion_overlap(mul, mmid->src[2]);
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> TRANSPOSE -> CONT, [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, then
// MUL_MAT(CONT, SOFT_MAX) gives [n, Q, T]
static bool ggml_metal_fusion_check_depth_mix(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const int  n        = (int) fusion->ops.size();
    const bool has_norm = nodes[0]->op == GGML_OP_RMS_NORM;
    const int  j        = has_norm ? 1 : 0;
    const bool has_rep  = nodes[j + 2]->op == GGML_OP_REPEAT;

    const ggml_tensor * cc  = nodes[j];
    const ggml_tensor * ct  = nodes[j + 1];
    const ggml_tensor * rep = has_rep ? nodes[j + 2] : nullptr;
    const ggml_tensor * mm1 = nodes[n - 3];
    const ggml_tensor * sm  = nodes[n - 2];
    const ggml_tensor * mm2 = nodes[n - 1];

    if (ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != nodes[0]) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return false;
    }

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? nodes[0]->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];
    const ggml_tensor * tr    = ct->src[0];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->op != GGML_OP_TRANSPOSE || tr->src[0] != cc ||
        mm2->src[0] != ct || mm2->src[1] != sm) {
        return false;
    }
    for (const ggml_tensor * mm : { mm1, mm2 }) {
        if (ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1)) {
            return false;
        }
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : { stack, cur, query, cc, ct, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != ne || mm2->ne[1] != Q || mm2->ne[2] != T || mm2->ne[3] != 1 || !ggml_is_contiguous(mm2)) {
        return false;
    }

    // the TRANSPOSE is a view of the concat, so the subgraph check runs on the raw nodes; other views in the span, of
    // tensors outside the mix, are left out
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    int raw_idxs[GGML_METAL_FUSION_MAX];
    int raw_count = 0;
    for (int k = node_idxs[idx]; k <= node_idxs[idx + n - 1]; ++k) {
        const ggml_tensor * t = gf->nodes[k];
        if (!ggml_op_is_empty(t->op) || t == tr) {
            if (raw_count == (int) ops_all.size() || t->op != ops_all[raw_count]) {
                return false;
            }
            raw_idxs[raw_count++] = k;
        }
    }
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + n - 1] };
    return ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1);
}

// [RMS_NORM(x) -> MUL(w) ->] ROPE [-> VIEW -> SET_ROWS]: x F32 with contiguous rows, w one F32 row for all of them, a normal
// or neox rope, and the rows of the rope stored into an F32 or F16 destination at I64 indices, one per token
static bool ggml_metal_fusion_check_rope(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const int  n        = (int) fusion->ops.size();
    const bool has_norm = nodes[0]->op == GGML_OP_RMS_NORM;
    const bool set_rows = nodes[n - 1]->op == GGML_OP_SET_ROWS;

    const ggml_tensor * rope = nodes[has_norm ? 2 : 0];
    const ggml_tensor * x    = has_norm ? nodes[0]->src[0] : rope->src[0];

    const int rmode = ggml_get_op_params_i32(rope, 2);
    if ((rmode != GGML_ROPE_TYPE_NORMAL && rmode != GGML_ROPE_TYPE_NEOX) || x->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 ||
        x->nb[0] != sizeof(float) || x->ne[3] != 1 || rope->src[1]->type != GGML_TYPE_I32 || rope->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(x, rope) || x->ne[0] % 2 != 0 || ggml_get_op_params_i32(rope, 1) % 2 != 0) {
        return false;
    }

    if (has_norm) {
        const ggml_tensor * norm = nodes[0];
        const ggml_tensor * mul  = nodes[1];
        const ggml_tensor * w    = mul->src[1];
        if (mul->src[0] != norm || rope->src[0] != mul || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            w->type != GGML_TYPE_F32 || w->ne[0] != x->ne[0] || ggml_nrows(w) != 1 || w->nb[0] != sizeof(float)) {
            return false;
        }
        for (int i = 1; i < GGML_MAX_SRC; ++i) {
            if (rope->src[i] == norm || rope->src[i] == mul) {
                return false;
            }
        }
    }

    if (set_rows) {
        const ggml_tensor * sr   = nodes[n - 1];
        const ggml_tensor * view = sr->src[0];
        const ggml_tensor * ids  = sr->src[1];
        if (view->op != GGML_OP_VIEW || view->src[0] != rope || !ggml_is_contiguous(rope) || !ggml_is_contiguous(view) ||
            view->ne[0] != rope->ne[0]*rope->ne[1] || view->ne[1] != rope->ne[2] || view->ne[2] != 1 || view->ne[3] != 1 ||
            (sr->type != GGML_TYPE_F32 && sr->type != GGML_TYPE_F16) || sr->nb[0] != ggml_type_size(sr->type) ||
            sr->ne[0] != view->ne[0] || ids->type != GGML_TYPE_I64 || ids->ne[0] != view->ne[1] || ggml_nrows(ids) != 1) {
            return false;
        }
    }

    // other views in the span, such as the store's destination, are left out of the subgraph check
    const std::vector<ggml_op> & ops_all = fusion->ops_all;
    const ggml_tensor * rview = set_rows ? nodes[n - 1]->src[0] : nullptr;

    int raw_idxs[GGML_METAL_FUSION_MAX];
    int raw_count = 0;
    for (int k = node_idxs[idx]; k <= node_idxs[idx + n - 1]; ++k) {
        const ggml_tensor * t = gf->nodes[k];
        if (!ggml_op_is_empty(t->op) || t == rview) {
            if (raw_count == (int) ops_all.size() || t->op != ops_all[raw_count]) {
                return false;
            }
            raw_idxs[raw_count++] = k;
        }
    }
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + n - 1] };
    return ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1);
}

// relative-position bias: PAD(w, zero rows after it) -> MUL_MAT(., r) -> SUB(s, one value per column)
static bool ggml_metal_fusion_check_rel_bias(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * pad = nodes[0];
    const ggml_tensor * mm  = nodes[1];
    const ggml_tensor * dst = nodes[2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return false;
        }
    }
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3] ||
        dst->ne[0] > INT32_MAX - 1024) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 2] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), outputs, 1)) {
        return false;
    }

    return mode != GGML_METAL_FUSION_FULL ||
        (!ggml_metal_fusion_overlap(w, dst) && !ggml_metal_fusion_overlap(r, dst) && !ggml_metal_fusion_overlap(s, dst));
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down), then MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur)
// and MUL_MAT(gain) -> TANH -> MUL(msg), joined by ADD; the two branches come in graph order or interleaved by the reorder,
// so the nodes are found by their sources
static bool ggml_metal_fusion_check_loop_ctrl(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n = (int) fusion->ops.size();

    const ggml_tensor * cc   = nodes[0];
    const ggml_tensor * norm = nodes[1];
    const ggml_tensor * down = nodes[2];
    const ggml_tensor * dst  = nodes[n - 1];

    // cur and msg come in as [n, 1, T] reshapes, or views of their rows when they are strided views themselves
    const auto rows_of = [](const ggml_tensor * v) -> const ggml_tensor * {
        const ggml_tensor * t = v->src[0];
        if (v->op == GGML_OP_RESHAPE) {
            return t;
        }
        if (v->op != GGML_OP_VIEW || v->data != t->data || v->ne[0] != t->ne[0] || v->ne[1] != 1 || v->ne[2] != t->ne[1] ||
            v->nb[2] != t->nb[1] || t->ne[2] != 1 || t->ne[3] != 1) {
            return nullptr;
        }
        return t;
    };

    if (ggml_get_op_params_i32(cc, 0) != 1 || norm->src[0] != cc || down->src[1] == nullptr ||
        down->src[1]->op != GGML_OP_RESHAPE || down->src[1]->src[0] != norm) {
        return false;
    }

    const ggml_tensor * cur = rows_of(cc->src[0]);
    const ggml_tensor * msg = rows_of(cc->src[1]);
    if (!cur || !msg) {
        return false;
    }
    const ggml_tensor * sub = dst->src[0];
    const ggml_tensor * gm  = dst->src[1];

    if (sub->op != GGML_OP_SUB || gm->op != GGML_OP_MUL || sub->src[0] != cur || gm->src[1] != msg) {
        return false;
    }

    const ggml_tensor * fc = sub->src[1];
    const ggml_tensor * tg = gm->src[0];
    if (fc->op != GGML_OP_MUL || fc->src[1] != cur) {
        return false;
    }
    const ggml_tensor * tf = fc->src[0];

    for (const ggml_tensor * th : { tf, tg }) {
        if (th->op != GGML_OP_UNARY || ggml_get_unary_op(th) != GGML_UNARY_OP_TANH || th->src[0]->op != GGML_OP_MUL_MAT ||
            th->src[0]->src[1] != down) {
            return false;
        }
    }

    const ggml_tensor * mmf = tf->src[0];
    const ggml_tensor * mmg = tg->src[0];

    // the seven nodes between the down product and the ADD are exactly these, in either order
    const ggml_tensor * inner[] = { mmf, mmg, tf, tg, fc, gm, sub };
    for (const ggml_tensor * t : inner) {
        int found = 0;
        for (int j = 3; j < n - 1; ++j) {
            found += nodes[j] == t;
        }
        if (found != 1) {
            return false;
        }
    }

    const ggml_tensor * wd = down->src[0];
    const ggml_tensor * wf = mmf->src[0];
    const ggml_tensor * wg = mmg->src[0];

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    for (const ggml_tensor * t : { cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    if (T > 8 || cur->nb[0] != sizeof(float) || msg->nb[0] != sizeof(float) || !ggml_are_same_shape(cur, msg) || cur->ne[2] != 1 ||
        cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) || !ggml_is_contiguous(down) ||
        down->ne[0] != rank || down->ne[1] != T) {
        return false;
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return false;
    }

    // the subgraph is the non-empty nodes and the RESHAPE of the norm; the views of cur and msg are of outside tensors
    int     raw_idxs[GGML_METAL_FUSION_MAX];
    ggml_op raw_ops [GGML_METAL_FUSION_MAX];
    int     count = 0;
    for (int k = node_idxs[idx]; k <= node_idxs[idx + n - 1]; ++k) {
        const ggml_tensor * t = gf->nodes[k];
        if (!ggml_op_is_empty(t->op) || t == down->src[1]) {
            if (count == GGML_METAL_FUSION_MAX) {
                return false;
            }
            raw_idxs[count] = k;
            raw_ops [count] = t->op;
            count++;
        }
    }
    if (count != n + 1) {
        return false;
    }

    // the down product is written by the first kernel and read by the second, dst may be cur
    const int outputs[2] = { node_idxs[idx + 2], node_idxs[idx + n - 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, count, raw_ops, outputs, 2)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL && (ggml_metal_fusion_overlap(down, dst) || ggml_metal_fusion_overlap(down, cur) ||
        ggml_metal_fusion_overlap(down, msg) ||
        (ggml_metal_fusion_overlap(dst, cur) && dst->data != cur->data) ||
        (ggml_metal_fusion_overlap(dst, msg) && dst->data != msg->data))) {
        return false;
    }

    return true;
}

// short conv: CONCAT(past, cur^T) -> CPY(last K - 1 columns, state cell) -> SSM_CONV -> ADD(cur) -> SCALE [-> ADD(res)]
static bool ggml_metal_fusion_check_short_conv(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n = (int) fusion->ops.size();

    const ggml_tensor * cc   = nodes[0];
    const ggml_tensor * cpy  = nodes[1];
    const ggml_tensor * conv = nodes[2];
    const ggml_tensor * dst  = nodes[n - 1];

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 ||
        past->nb[0] != sizeof(float) || cc->ne[3] != 1 || !ggml_is_contiguous(cc) ||
        xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return false;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    // more tokens take the parallel unfused kernels
    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > 8 || Ts < 1 || Ts > 8 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return false;
    }

    // the state store: the last K - 1 columns of x into a cell of K - 1 floats per channel and one row per seq
    const ggml_tensor * tail = cpy->src[0];
    const ggml_tensor * cell = cpy->src[1];
    if (tail->op != GGML_OP_VIEW || tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) ||
        tail->ne[0] != K1 || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] ||
        cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
        ggml_get_op_params_i32(cpy, 0) != 0) {
        return false;
    }

    // with input-dependent taps, CONT, MUL and ADD per lag follow the conv
    const bool taps = nodes[3]->op == GGML_OP_CONT;
    const int  nt   = taps ? 3*(int) K : 0;
    if (n != 5 + nt && n != 6 + nt) {
        return false;
    }
    const ggml_tensor * add = nodes[3 + nt];
    const ggml_tensor * sc  = nodes[4 + nt];

    const ggml_tensor * w   = conv->src[1];
    const ggml_tensor * out = taps ? nodes[5]->src[0] : add->src[1];
    if (conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != K || w->ne[1] != C ||
        out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S ||
        add->src[0] != cur || sc->src[0] != add || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc)) {
        return false;
    }

    // tap lag of channel c at token t: x[t + K - 1 - lag]*dyn[t][(c/(C/H))*K + lag]
    if (taps) {
        const ggml_tensor * d3  = nodes[4]->src[1]->src[0];
        const ggml_tensor * dyn = d3->src[0];
        if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S || dyn->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dyn) || dyn->ne[0] != K*d3->ne[1] || dyn->ne[1] != Ts*S || C % d3->ne[1] != 0) {
            return false;
        }
        const int64_t H = d3->ne[1];
        for (int lag = 0; lag < K; ++lag) {
            const ggml_tensor * ct   = nodes[3 + 3*lag];
            const ggml_tensor * mul  = nodes[4 + 3*lag];
            const ggml_tensor * tadd = nodes[5 + 3*lag];
            const ggml_tensor * tr   = ct->src[0];
            const ggml_tensor * win  = tr->src[0];
            const ggml_tensor * wr   = mul->src[0];
            const ggml_tensor * tap  = mul->src[1];
            const ggml_tensor * term = tadd->src[1];
            if (tr->op != GGML_OP_TRANSPOSE || win->op != GGML_OP_VIEW || win->view_src != cc ||
                win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C || win->ne[2] != S ||
                win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                wr->op != GGML_OP_RESHAPE || wr->src[0] != ct || wr->ne[0] != C/H || wr->ne[1] != H ||
                tap->op != GGML_OP_VIEW || tap->src[0] != d3 || tap->view_offs != d3->view_offs + (size_t) lag*sizeof(float) ||
                tap->ne[0] != 1 || tap->ne[1] != H || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                term->op != GGML_OP_RESHAPE || term->src[0] != mul || tadd->src[0] != out) {
                return false;
            }
            out = tadd;
        }
        if (add->src[1] != out) {
            return false;
        }
    }

    if (n == 6 + nt) {
        const ggml_tensor * r = dst->src[0] == sc ? dst->src[1] : dst->src[0];
        if ((dst->src[0] != sc && dst->src[1] != sc) || r == sc || r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) ||
            !ggml_are_same_shape(r, sc) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
            return false;
        }
    }

    // the tail VIEW and the RESHAPE of the conv are views of fused nodes, so the subgraph check runs on the raw nodes,
    // without the views of outside tensors: the cell VIEW (raw node 2) of the state and the views of the taps
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    const int raw_count = node_idxs[idx + n - 1] - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int     raw_idxs[GGML_METAL_FUSION_MAX];
    ggml_op raw_ops [GGML_METAL_FUSION_MAX];
    int     n_raw = 0;
    for (int i = 0; i < raw_count; ++i) {
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
        const ggml_tensor * t = gf->nodes[raw_start + i];
        bool outside = ggml_op_is_empty(t->op);
        for (int k = 0; outside && k < raw_count; ++k) {
            outside = t->view_src != gf->nodes[raw_start + k];
        }
        if (!outside) {
            raw_idxs[n_raw] = raw_start + i;
            raw_ops [n_raw] = ops_all[i];
            n_raw++;
        }
    }

    const int outputs[2] = { node_idxs[idx + 1], node_idxs[idx + n - 1] };
    if (gf->nodes[raw_start + 2] != cell || !ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    // a thread stores the state of its channel where it read its past, which needs the same layout
    return past->data != cell->data || (past->nb[1] == (size_t) K1*sizeof(float) && past->nb[2] == cell->nb[1]);
}

// gated short conv: MUL(b, x) -> CONCAT(past, (b*x)^T) -> CPY(last K - 1 columns, state cell) -> SSM_CONV -> MUL(c, conv),
// with b, c and x the three chunks of the in-projection rows
static bool ggml_metal_fusion_check_short_conv_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * bx   = nodes[0];
    const ggml_tensor * cc   = nodes[1];
    const ggml_tensor * cpy  = nodes[2];
    const ggml_tensor * conv = nodes[3];
    const ggml_tensor * dst  = nodes[4];

    const ggml_tensor * b   = bx->src[0];
    const ggml_tensor * x   = bx->src[1];
    const ggml_tensor * bcx = b->view_src;

    if (b->op != GGML_OP_VIEW || x->op != GGML_OP_VIEW || bcx == nullptr || x->view_src != bcx || bcx->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(bcx) || bcx->ne[3] != 1 || bx->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t C  = b->ne[0];
    const int64_t Ts = b->ne[1];
    const int64_t S  = b->ne[2];

    if (bcx->ne[0] != 3*C || bcx->ne[1] != Ts || bcx->ne[2] != S || !ggml_are_same_shape(b, x) ||
        b->view_offs != 0 || x->view_offs != (size_t) 2*C*sizeof(float) ||
        b->nb[1] != bcx->nb[1] || x->nb[1] != bcx->nb[1] || b->nb[2] != bcx->nb[2] || x->nb[2] != bcx->nb[2]) {
        return false;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 ||
        past->nb[0] != sizeof(float) || cc->ne[3] != 1 || !ggml_is_contiguous(cc) ||
        xin->op != GGML_OP_TRANSPOSE || xin->src[0] != bx) {
        return false;
    }

    const int64_t K1 = past->ne[0];
    const int64_t K  = K1 + 1;

    // more tokens take the parallel unfused kernels
    if (K < 2 || K > 8 || Ts < 1 || Ts > 8 || cc->ne[0] != K1 + Ts || cc->ne[1] != C || cc->ne[2] != S ||
        past->ne[1] != C || past->ne[2] != S) {
        return false;
    }

    // the state store: the last K - 1 columns of the conv input into a cell of K - 1 floats per channel and one row per seq
    const ggml_tensor * tail = cpy->src[0];
    const ggml_tensor * cell = cpy->src[1];
    if (tail->op != GGML_OP_VIEW || tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) ||
        tail->ne[0] != K1 || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] ||
        cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
        ggml_get_op_params_i32(cpy, 0) != 0) {
        return false;
    }

    const ggml_tensor * w  = conv->src[1];
    const ggml_tensor * cg = dst->src[0] == conv ? dst->src[1] : dst->src[0];
    if (conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != K || w->ne[1] != C ||
        cg->op != GGML_OP_VIEW || cg->view_src != bcx || cg->view_offs != (size_t) C*sizeof(float) || !ggml_are_same_shape(cg, b) ||
        cg->nb[1] != bcx->nb[1] || cg->nb[2] != bcx->nb[2] || (dst->src[0] != conv && dst->src[1] != conv) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != C || ggml_nelements(dst) != C*Ts*S) {
        return false;
    }

    // the views of fused nodes take part in the subgraph check, the views of outside tensors do not
    const int raw_start = node_idxs[idx];
    const int raw_count = node_idxs[idx + 4] - raw_start + 1;
    if (raw_count > GGML_METAL_FUSION_MAX) {
        return false;
    }

    int     raw_idxs[GGML_METAL_FUSION_MAX];
    ggml_op raw_ops [GGML_METAL_FUSION_MAX];
    int     n_raw = 0;
    for (int i = 0; i < raw_count; ++i) {
        const ggml_tensor * t = gf->nodes[raw_start + i];
        bool outside = ggml_op_is_empty(t->op);
        for (int k = 0; outside && k < raw_count; ++k) {
            outside = t->view_src != gf->nodes[raw_start + k];
        }
        if (!outside) {
            raw_idxs[n_raw] = raw_start + i;
            raw_ops [n_raw] = t->op;
            n_raw++;
        }
    }

    const int outputs[2] = { node_idxs[idx + 2], node_idxs[idx + 4] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    // other threads read the in-projection while a thread writes its outputs; a thread stores the state of its channel
    // where it read its past, which needs the same layout
    return !ggml_metal_fusion_overlap(dst, bcx) && !ggml_metal_fusion_overlap(cell, bcx) && !ggml_metal_fusion_overlap(dst, past) &&
        (past->data != cell->data || (past->nb[1] == (size_t) K1*sizeof(float) && past->nb[2] == cell->nb[1]));
}

// [MUL(x, w)] -> L2_NORM -> SCALE [-> MUL(f)], w one row per channel group, f one value per token
static bool ggml_metal_fusion_check_l2_clip(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const int  n     = (int) fusion->ops.size();
    const bool has_w = nodes[0]->op == GGML_OP_MUL;
    const bool has_f = nodes[n - 1]->op == GGML_OP_MUL;

    const ggml_tensor * l2  = nodes[has_w ? 1 : 0];
    const ggml_tensor * sc  = nodes[has_w ? 2 : 1];
    const ggml_tensor * dst = nodes[n - 1];
    const ggml_tensor * x   = has_w ? nodes[0]->src[0] : l2->src[0];

    for (int j = 0; j < n; ++j) {
        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(x) || l2->src[0] != (has_w ? nodes[0] : x) || sc->src[0] != l2 ||
        !ggml_is_contiguous(dst)) {
        return false;
    }

    const auto can_bcast = [](const ggml_tensor * src, const ggml_tensor * t, int d0) {
        for (int d = d0; d < GGML_MAX_DIMS; ++d) {
            if (src->ne[d] != 1 && src->ne[d] != t->ne[d]) {
                return false;
            }
        }
        return true;
    };

    if (has_w) {
        const ggml_tensor * w = nodes[0]->src[1];
        if (w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) || w->ne[0] != x->ne[0] || !can_bcast(w, x, 1)) {
            return false;
        }
    }

    if (has_f) {
        const ggml_tensor * f = dst->src[1];
        if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !can_bcast(f, dst, 2)) {
            return false;
        }
    }

    return true;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID(gate), MUL, SCALE(up) -> TANH -> SCALE, MUL
static bool ggml_metal_fusion_check_situ(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const ggml_tensor * gate = nodes[0]->src[0];
    const ggml_tensor * up   = nodes[5]->src[0];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nodes[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nodes[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nodes[6]) != GGML_UNARY_OP_TANH ||
        nodes[1]->src[0] != nodes[0] || nodes[2]->src[0] != nodes[1] || nodes[3]->src[0] != gate || !is_mul_of(nodes[4], nodes[2], nodes[3]) ||
        nodes[6]->src[0] != nodes[5] || nodes[7]->src[0] != nodes[6] || !is_mul_of(nodes[8], nodes[4], nodes[7])) {
        return false;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nodes[8]) || !ggml_is_contiguous(nodes[8])) {
        return false;
    }

    for (int j = 0; j < 9; ++j) {
        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    const int outputs[1] = { node_idxs[idx + 8] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 9, fusion->ops.data(), outputs, 1);
}

// gate and up expert mat-vecs over the same input and ids, joined by a split GLU; or the dense gate and up
// mat-vecs of one token
static bool ggml_metal_fusion_check_mul_mat_id_glu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n_ops = (int) fusion->ops.size();

    const ggml_tensor * glu = nodes[n_ops - 1];

    if (glu->src[0] == nullptr || glu->src[1] == nullptr || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }

    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];

    // with biases, each mat-vec output goes through an ADD_ID with the expert ids of the mat-vec
    if (n_ops == 5) {
        if (!((gate == nodes[2] && up == nodes[3]) || (gate == nodes[3] && up == nodes[2]))) {
            return false;
        }

        for (const ggml_tensor * b : { gate, up }) {
            const ggml_tensor * mm = b->src[0];
            if (mm->op != GGML_OP_MUL_MAT_ID || b->src[2] != mm->src[2] || b->type != GGML_TYPE_F32 ||
                b->src[1]->type != GGML_TYPE_F32 || b->src[1]->ne[0] != mm->ne[0] || !ggml_is_contiguous_rows(b->src[1]) ||
                !ggml_are_same_shape(b, mm) || !ggml_is_contiguous(b)) {
                return false;
            }
        }

        gate = gate->src[0];
        up   = up->src[0];
    }

    if (!((gate == nodes[0] && up == nodes[1]) || (gate == nodes[1] && up == nodes[0]))) {
        return false;
    }

    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_SWIGLU:
        case GGML_GLU_OP_GEGLU:
        case GGML_GLU_OP_SWIGLU_OAI:
            break;
        default:
            return false;
    }

    // the fused kernel instantiates the quantized mat-vecs whose threadgroups own a block of rows
    if (!ggml_metal_fusion_mv_id_quant(gate->src[0]->type)) {
        return false;
    }

    const ggml_tensor * wg = gate->src[0];
    const ggml_tensor * wu = up->src[0];

    // the dense form runs the expert kernel with matrix 0 for a single row of src1. a prompt graph narrows to its
    // output rows at the last layer: fusing there would change it against its reserved worst case and force a
    // reallocation, so only graphs that are one row from their first node qualify
    if (gate->op == GGML_OP_MUL_MAT) {
        const ggml_tensor * x = gate->src[1];
        if (x->ne[1] != 1 || gf->nodes[0]->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || wg->ne[2] != 1 || wg->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || ggml_is_transposed(wg) ||
            ggml_get_op_params_i32(gate, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
            ggml_get_op_params_i32(up,   1) == GGML_HINT_SRC0_IS_HADAMARD) {
            return false;
        }
    }

    if (wu->type != wg->type || !ggml_are_same_shape(wg, wu) || !ggml_are_same_stride(wg, wu) ||
        gate->src[1] != up->src[1] || gate->src[2] != up->src[2] ||
        gate->src[1]->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(glu) ||
        !ggml_are_same_shape(gate, glu) || ggml_get_src_scale(gate, 0) != nullptr || ggml_get_src_scale(up, 0) != nullptr) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + n_ops - 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (!gate->data || !up->data || !glu->data) {
        return false;
    }

    // a threadgroup writes its GLU rows while others may still read the input, so they cannot share memory
    const ggml_tensor * x = gate->src[1];
    // with biases the mat-vec outputs are dead before the GLU, so the GLU output may have been given their memory: a
    // thread reads each row element of a mat-vec output before it writes the same element of the GLU, which allows
    // the exact alias and no other overlap
    const auto alias_ok = [glu](const ggml_tensor * t) {
        return !ggml_metal_fusion_overlap(glu, t) ||
            (glu->data == t->data && ggml_are_same_shape(glu, t) && ggml_are_same_stride(glu, t));
    };

    return !ggml_metal_fusion_overlap(glu, x) && !ggml_metal_fusion_overlap(gate, x) && !ggml_metal_fusion_overlap(up, x) &&
        (!gate->src[2] || !ggml_metal_fusion_overlap(glu, gate->src[2])) && alias_ok(gate) && alias_ok(up) && !ggml_metal_fusion_overlap(gate, up);
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_rms_norm_mul = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };

static const std::vector<ggml_op> ops_hc_post_gate     = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
static const std::vector<ggml_op> ops_hc_post_gate_pre = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };
static const std::vector<ggml_op> ops_mul_mat_id_glu = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
static const std::vector<ggml_op> ops_mul_mat_glu    = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
static const std::vector<ggml_op> ops_mul_mat_id_glu_bias = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_ADD_ID, GGML_OP_GLU };
static const std::vector<ggml_op> ops_depth_mix = {
    GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};
static const std::vector<ggml_op> ops_depth_mix_rep = {
    GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};
static const std::vector<ggml_op> ops_depth_mix_nn = {
    GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};
static const std::vector<ggml_op> ops_depth_mix_nn_rep = {
    GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
};
static const std::vector<ggml_op> ops_rel_bias = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
static const std::vector<ggml_op> ops_norm_rope          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
static const std::vector<ggml_op> ops_norm_rope_set_rows = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_rope_set_rows      = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_loop_ctrl = {
    GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
    GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_loop_ctrl_ro = {
    GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_UNARY,
    GGML_OP_MUL, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_short_conv_gated = { GGML_OP_MUL, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_MUL };
static const std::vector<ggml_op> ops_short_conv = {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_short_conv_res = {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE,
    GGML_OP_ADD
};
// the short conv with input-dependent taps, one per lag: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(taps) at lag 0],
// VIEW(taps) -> MUL -> RESHAPE -> ADD
static std::vector<ggml_op> ops_short_conv_taps(int K, bool res) {
    std::vector<ggml_op> ops = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_RESHAPE };
    for (int lag = 0; lag < K; ++lag) {
        ops.insert(ops.end(), { GGML_OP_VIEW, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_RESHAPE });
        if (lag == 0) {
            ops.push_back(GGML_OP_RESHAPE);
        }
        ops.insert(ops.end(), { GGML_OP_VIEW, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ADD });
    }
    ops.insert(ops.end(), { GGML_OP_ADD, GGML_OP_SCALE });
    if (res) {
        ops.push_back(GGML_OP_ADD);
    }
    return ops;
}
static const std::vector<ggml_op> ops_l2_clip     = { GGML_OP_L2_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_l2_clip_w   = { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_l2_clip_f   = { GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_MUL };
static const std::vector<ggml_op> ops_l2_clip_w_f = { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_MUL };
static const std::vector<ggml_op> ops_situ = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE,
    GGML_OP_MUL
};
static const std::vector<ggml_op> ops_moe_amax = {
    GGML_OP_UNARY, GGML_OP_POOL_1D, GGML_OP_SCALE, GGML_OP_LOG, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_CLAMP, GGML_OP_SCALE,
    GGML_OP_UNARY, GGML_OP_DIV, GGML_OP_MUL_MAT_ID, GGML_OP_MUL
};

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_ADD_NORM_MUL, ops_add_rms_norm_mul, {0}, false, ggml_metal_fusion_check_add_norm_mul },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_signb,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_signb_scale,         {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_signb_norm,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_signb_norm_scale,    {1}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },
    { GGML_METAL_FUSION_HC_POST_GATE, ops_hc_post_gate,     {}, true, ggml_metal_fusion_check_hc_post_gate },
    { GGML_METAL_FUSION_HC_POST_GATE, ops_hc_post_gate_pre, {}, true, ggml_metal_fusion_check_hc_post_gate },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },
    { GGML_METAL_FUSION_MUL_MAT_ID_GLU, ops_mul_mat_id_glu, {}, true, ggml_metal_fusion_check_mul_mat_id_glu },
    { GGML_METAL_FUSION_MUL_MAT_ID_GLU, ops_mul_mat_glu,    {}, true, ggml_metal_fusion_check_mul_mat_id_glu },
    { GGML_METAL_FUSION_MUL_MAT_ID_GLU, ops_mul_mat_id_glu_bias, {}, true, ggml_metal_fusion_check_mul_mat_id_glu },
    { GGML_METAL_FUSION_MOE_AMAX,       ops_moe_amax,       {}, true, ggml_metal_fusion_check_moe_amax },
    { GGML_METAL_FUSION_SITU,           ops_situ,           {}, true, ggml_metal_fusion_check_situ },
    { GGML_METAL_FUSION_DEPTH_MIX,      ops_depth_mix,        {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX,      ops_depth_mix_rep,    {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX,      ops_depth_mix_nn,     {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX,      ops_depth_mix_nn_rep, {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_LOOP_CTRL,      ops_loop_ctrl,        {2}, true, ggml_metal_fusion_check_loop_ctrl },
    { GGML_METAL_FUSION_LOOP_CTRL,      ops_loop_ctrl_ro,     {2}, true, ggml_metal_fusion_check_loop_ctrl },
    { GGML_METAL_FUSION_REL_BIAS,       ops_rel_bias,         {}, true, ggml_metal_fusion_check_rel_bias },
    { GGML_METAL_FUSION_ROPE,           ops_norm_rope,          {}, true, ggml_metal_fusion_check_rope },
    { GGML_METAL_FUSION_ROPE,           ops_norm_rope_set_rows, {}, true, ggml_metal_fusion_check_rope },
    { GGML_METAL_FUSION_ROPE,           ops_rope_set_rows,      {}, true, ggml_metal_fusion_check_rope },
    { GGML_METAL_FUSION_SHORT_CONV_GATED, ops_short_conv_gated, {2}, true, ggml_metal_fusion_check_short_conv_gated },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv,     {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_res, {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(2, false), {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(2, true),  {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(3, false), {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(3, true),  {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(4, false), {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(4, true),  {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(5, false), {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(5, true),  {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(6, false), {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(6, true),  {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(7, false), {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(7, true),  {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(8, false), {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_SHORT_CONV,     ops_short_conv_taps(8, true),  {1}, true, ggml_metal_fusion_check_short_conv },
    { GGML_METAL_FUSION_L2_CLIP,        ops_l2_clip,        {}, false, ggml_metal_fusion_check_l2_clip },
    { GGML_METAL_FUSION_L2_CLIP,        ops_l2_clip_w,      {}, false, ggml_metal_fusion_check_l2_clip },
    { GGML_METAL_FUSION_L2_CLIP,        ops_l2_clip_f,      {}, false, ggml_metal_fusion_check_l2_clip },
    { GGML_METAL_FUSION_L2_CLIP,        ops_l2_clip_w_f,    {}, false, ggml_metal_fusion_check_l2_clip },
};

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }

    // the extra outputs are written by the fused kernels before the last node, which must not take their memory
    for (const int out : fusion->outs) {
        int k = 0;
        for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
            ggml_tensor * node = gf->nodes[node_idx + j];
            if (!ggml_op_is_empty(node->op) && k++ == out) {
                add_alloc_dep(user_data, node, gf->nodes[last_node]);
                break;
            }
        }
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if ((int) fusion.ops_all.size() <= best_raw) {
                continue;
            }
            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {
                best = &fusion;
                best_raw = (int) fusion.ops_all.size();
            }
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_CHAIN_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        // the raw span, views included, is capped too: a pattern cut there would be split by the reorder
        if (!fusion || (i_f > 0 && (total + len > GGML_METAL_FUSION_CHAIN_MAX || idxs[i_f + len - 1] - idx + 1 > GGML_METAL_FUSION_CHAIN_MAX))) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
