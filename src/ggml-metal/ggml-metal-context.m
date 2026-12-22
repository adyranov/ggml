#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy;  // for async copies
    ggml_metal_event_t ev_sync; // destination completion signal

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_concurrency;
    bool use_spin_wait;
    bool use_graph_optimize;

    int debug_graph;

    struct ggml_metal_fusion_info * finfo;

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers

    // first node of each extra command buffer, then the end of the graph
    int cb_start[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // buffers to release after async Metal operations complete
    // if Metal released them, it would do so on a Metal-internal thread without an autorelease pool, which could cause leaks
    NSMapTable * buf_refs;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;

    // GGML_METAL_OP_PROFILE: each encoded op runs in its own command buffer and its GPU time is summed per label
    // (=2: labels also carry the matrix shape and the ops of a fused group)
    bool profile;
    bool profile_shapes;
    int  n_prof;
    struct {
        char     label[160];
        double   t;
        uint64_t n;
    } prof[1024];
};

static void ggml_metal_profile_add(ggml_metal_t ctx, const struct ggml_cgraph * gf, int i0, int i1, double t) {
    while (i0 + 1 < i1 && ggml_op_is_empty(gf->nodes[i0]->op)) {
        i0++;
    }

    const struct ggml_tensor * node = gf->nodes[i0];
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];

    int n_fused = 0;
    for (int i = i0; i < i1; i++) {
        n_fused += !ggml_op_is_empty(gf->nodes[i]->op);
    }

    char cols[16] = "";
    if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && src1) {
        const int64_t n = node->op == GGML_OP_MUL_MAT ? src1->ne[1] : src1->ne[2];
        snprintf(cols, sizeof(cols), " n%s", n == 1 ? "1" : n <= 8 ? "2-8" : n <= 64 ? "9-64" : ">64");
    } else if (node->op == GGML_OP_FLASH_ATTN_EXT && src0) {
        const int64_t n = src0->ne[1];
        snprintf(cols, sizeof(cols), " n%s", n == 1 ? "1" : n <= 8 ? "2-8" : n <= 64 ? "9-64" : ">64");
    }

    char shape[96] = "";
    if (ctx->profile_shapes) {
        int len = 0;
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && src0) {
            len += snprintf(shape + len, sizeof(shape) - len, " k%" PRId64 " m%" PRId64, src0->ne[0], src0->ne[1]);
        } else if (node->op == GGML_OP_FLASH_ATTN_EXT && src0 && src1) {
            len += snprintf(shape + len, sizeof(shape) - len, " d%" PRId64 " h%" PRId64 "/%" PRId64 " kv%s",
                    src0->ne[0], src0->ne[2], src1->ne[2], ggml_type_name(src1->type));
        } else if (node->op == GGML_OP_CONV_2D && src0) {
            len += snprintf(shape + len, sizeof(shape) - len, " k%" PRId64 "x%" PRId64 " ic%" PRId64 " oc%" PRId64 " w%" PRId64,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], node->ne[0]);
        } else if (node->op == GGML_OP_CONV_3D && src0) {
            len += snprintf(shape + len, sizeof(shape) - len, " k%" PRId64 "x%" PRId64 "x%" PRId64 " ic%d oc%d %" PRId64 "x%" PRId64 "x%" PRId64,
                    src0->ne[0], src0->ne[1], src0->ne[2], ggml_get_op_params_i32(node, 9), ggml_get_op_params_i32(node, 11),
                    node->ne[0], node->ne[1], node->ne[2]);
        } else if ((node->op == GGML_OP_CPY || node->op == GGML_OP_CONT || node->op == GGML_OP_DUP) && src0) {
            const size_t ts = ggml_type_size(src0->type);
            len += snprintf(shape + len, sizeof(shape) - len, " %" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64 " s%zu,%zu,%zu,%zu",
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], src0->nb[0]/ts, src0->nb[1]/ts, src0->nb[2]/ts, src0->nb[3]/ts);
        }
        for (int i = i0 + 1; i < i1 && len < (int) sizeof(shape) - 1; i++) {
            if (!ggml_op_is_empty(gf->nodes[i]->op)) {
                len += snprintf(shape + len, sizeof(shape) - len, " +%s", ggml_op_desc(gf->nodes[i]));
            }
        }
    }

    char label[160];
    snprintf(label, sizeof(label), "%s %s%s%s%s", ggml_op_desc(node), src0 ? ggml_type_name(src0->type) : "-", cols,
            n_fused > 1 ? " (fused)" : "", shape);

    int k = 0;
    while (k < ctx->n_prof && strcmp(ctx->prof[k].label, label) != 0) {
        k++;
    }
    if (k == ctx->n_prof) {
        if (k == (int) (sizeof(ctx->prof)/sizeof(ctx->prof[0]))) {
            return;
        }
        snprintf(ctx->prof[k].label, sizeof(ctx->prof[k].label), "%s", label);
        ctx->n_prof++;
    }
    ctx->prof[k].t += t;
    ctx->prof[k].n++;
}

static void ggml_metal_profile_print(ggml_metal_t ctx) {
    double total = 0.0;
    for (int k = 0; k < ctx->n_prof; k++) {
        total += ctx->prof[k].t;
    }

    // note: llama tools silence ggml_log, the table goes to stderr
    fprintf(stderr, "\n%s: GPU time per op (%.3f ms in total)\n", __func__, 1e3*total);
    for (int done = 0; done < ctx->n_prof; done++) {
        int best = -1;
        for (int k = 0; k < ctx->n_prof; k++) {
            if (ctx->prof[k].n > 0 && (best < 0 || ctx->prof[k].t > ctx->prof[best].t)) {
                best = k;
            }
        }
        if (best < 0) {
            break;
        }
        fprintf(stderr, "%10.3f ms %5.1f%% %9" PRIu64 " x %8.2f us  %s\n", 1e3*ctx->prof[best].t,
                total > 0 ? 100.0*ctx->prof[best].t/total : 0.0, ctx->prof[best].n,
                1e6*ctx->prof[best].t/ctx->prof[best].n, ctx->prof[best].label);
        ctx->prof[best].n = 0;
    }
}

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

    @autoreleasepool {
#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
        // Show all the Metal device instances in the system
        NSArray * devices = MTLCopyAllDevices();
        for (id<MTLDevice> device in devices) {
            GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
        }
        [devices release]; // since it was created by a *Copy* C method
#endif

        // init context
        ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

        id<MTLDevice> device = ggml_metal_device_get_obj(dev);

        GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

        // TODO: would it be better to have one queue for the backend and one queue for the device?
        //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
        //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
        if (queue == nil) {
            GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
            free(res);
            return NULL;
        }

        res->dev = dev;
        res->lib = ggml_metal_device_get_library(dev);
        if (res->lib == NULL) {
            GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
            GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

            res->lib = ggml_metal_library_init(dev);
            if (res->lib == NULL) {
                GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

                free(res);

                return NULL;
            }
        }

        res->ev_cpy  = ggml_metal_device_event_init(dev);
        res->ev_sync = ggml_metal_device_event_init(dev);

        const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

        snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

        res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

        res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;
        if (res->use_concurrency && !props_dev->has_unified_memory) {
            GGML_LOG_WARN("%s: disabling concurrent dispatch on non-UMA device\n", __func__);
            res->use_concurrency = false;
        }

        // a thread woken from a blocking wait resumes late and on a slow core, and the GPU of a discrete device
        // idles until that thread has encoded the next graph; a unified memory device shares its power budget
        res->use_spin_wait = !props_dev->has_unified_memory;

        {
            const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
            res->debug_graph = val ? atoi(val) : 0;
        }

        res->use_graph_optimize = true;

        if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
            res->use_graph_optimize = false;
        }

        res->finfo = ggml_metal_device_get_fusion_info(dev);
        if (ggml_metal_fusion_info_stats(res->finfo)) {
            ggml_metal_fusion_info_labels_init(res->finfo);
            res->n_cb = 0;
        }

        GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, ggml_metal_fusion_info_enabled(res->finfo) ? "true" : "false");
        GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
        GGML_LOG_INFO("%s: use spin wait      = %s\n", __func__, res->use_spin_wait      ? "true" : "false");
        GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

        res->capture_compute = 0;
        res->capture_started = false;
        res->capture_scope = nil;

        {
            const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
            if (val) {
                res->capture_compute = atoi(val);
            }
        }

        res->has_error = false;

        res->profile        = getenv("GGML_METAL_OP_PROFILE") && atoi(getenv("GGML_METAL_OP_PROFILE")) > 0;
        res->profile_shapes = res->profile && atoi(getenv("GGML_METAL_OP_PROFILE")) >= 2;
        res->n_prof  = 0;

        res->gf = nil;
        res->encode_async = nil;
        for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
            res->cmd_bufs[i].obj = nil;
        }

        res->cmd_bufs_ext = [[NSMutableArray alloc] init];
        res->buf_refs     = [[NSMapTable strongToStrongObjectsMapTable] retain];

        res->cmd_buf_last = nil;

        res->pipelines_ext = ggml_metal_pipelines_init();

        return res;
    }
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
        [ctx->buf_refs release];
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);

        const int n_fusions = ggml_metal_fusion_info_n_fusions(ctx->finfo);
        for (int i = 0; i < n_fusions; i++) {
            const uint64_t count = ggml_metal_fusion_info_count(ctx->finfo, i);
            if (count == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_metal_fusion_info_label(ctx->finfo, i), count);
        }
    }

    if (ctx->profile) {
        ggml_metal_profile_print(ctx);
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);
    ggml_metal_device_event_free(ctx->dev, ctx->ev_sync);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

static void ggml_metal_reap_completed(ggml_metal_t ctx) {
    @autoreleasepool {
        NSUInteger count = 0;
        for (id<MTLCommandBuffer> cmd_buf in ctx->cmd_bufs_ext) {
            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted && status != MTLCommandBufferStatusError) {
                break;
            }
            if (status == MTLCommandBufferStatusError) {
                GGML_LOG_ERROR("%s: error: %s\n", __func__, [[cmd_buf error].localizedDescription UTF8String]);
                ctx->has_error = true;
            }
            if (ctx->cmd_buf_last == cmd_buf) {
                ctx->cmd_buf_last = nil;
            }
            // Event-only users may never synchronize the backend. Release each
            // temporary buffer only after its own transfer has finished.
            [ctx->buf_refs removeObjectForKey:cmd_buf];
            [cmd_buf release];
            ++count;
        }
        [ctx->cmd_bufs_ext removeObjectsInRange:NSMakeRange(0, count)];
    }
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        if (ctx->use_spin_wait) {
            // bounded, so that long prompt batches still sleep
            const uint64_t t_end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + 50*1000*1000;
            while ([ctx->cmd_buf_last status] < MTLCommandBufferStatusCompleted && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < t_end) {
            }
        }
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    ggml_metal_reap_completed(ctx);
}

enum ggml_status ggml_metal_ext_submit(ggml_metal_t ctx, ggml_ext_metal_encode_fn encode, void * user_data) {
    ggml_metal_reap_completed(ctx);
    if (ctx->has_error || !encode) {
        return GGML_STATUS_FAILED;
    }
    if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
        return GGML_STATUS_ABORTED;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) {
            return GGML_STATUS_FAILED;
        }
        enum ggml_status status = encode(command, user_data);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        [command retain];
        [ctx->cmd_bufs_ext addObject:command];
        [command commit];
        ctx->cmd_buf_last = command;
        return GGML_STATUS_SUCCESS;
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_metal_reap_completed(ctx);
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs setObject:buf_src forKey:cmd_buf];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_metal_reap_completed(ctx);
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

        // a no-copy buffer must start on a page boundary: wrap the whole pages around data,
        // which moves by a non-page multiple when the outputs of several ubatches are read back
        const uintptr_t size_page = (uintptr_t) sysconf(_SC_PAGESIZE);
        const uintptr_t beg = (uintptr_t) data & ~(size_page - 1);
        const uintptr_t end = ((uintptr_t) data + size + size_page - 1) & ~(size_page - 1);

        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:(void *) beg
                                                          length:end - beg
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:(uintptr_t) data - beg
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs setObject:buf_dst forKey:cmd_buf];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_metal_reap_completed(ctx_src);
    ggml_metal_reap_completed(ctx_dst);
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandQueue> dst_queue = ggml_metal_device_get_queue(ctx_dst->dev);
        id<MTLCommandBuffer> sync_cmd_buf = [dst_queue commandBuffer];

        ggml_metal_event_encode_signal(ctx_dst->ev_sync, sync_cmd_buf);

        [sync_cmd_buf commit];

        [ctx_dst->cmd_bufs_ext addObject:sync_cmd_buf];
        ctx_dst->cmd_buf_last = sync_cmd_buf;

        [sync_cmd_buf retain];

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        ggml_metal_event_encode_wait(ctx_dst->ev_sync, cmd_buf);
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    ggml_metal_reap_completed(ctx);
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    // number of nodes encoded by the main thread (empirically determined)
    const int n_main = MAX(64, 0.1*gf->n_nodes);

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_main nodes are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                const bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error];

                [descriptor release];

                if (!ok) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", __func__, [[error localizedDescription] UTF8String]);
                    [ctx->capture_scope release];
                    ctx->capture_scope = nil;
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // with one command buffer thread (the default), encode the graph in chunks and commit each chunk as soon as it
        // is encoded, so the GPU runs a chunk while the next one is encoded. the path below lets the GPU wait while the
        // last 90% of the nodes are encoded. the abort callback and the capture keep the path below
        if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture) {
            // the first chunk is small so that the GPU starts early, and each next chunk doubles: encoding a node
            // takes less time than running it, so the GPU does not wait for the next chunk
            int n_nodes_chunk = ctx->profile ? 1 : 32;

            for (int i0 = 0; i0 < gf->n_nodes; ) {
                const int i_first = i0;

                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];

                // the context spans the rest of the graph and the chunk ends after the dispatch that reaches its
                // size, so the fusions are the same as with a single command buffer
                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, gf->n_nodes,
                        ctx->use_concurrency, false, ctx->debug_graph);

                const int n_op = ggml_metal_op_n_nodes(ctx_op);

                int idx = 0;
                while (idx < n_op && idx < n_nodes_chunk) {
                    const int res = ggml_metal_op_encode(ctx_op, idx);
                    idx += res > 0 ? res : 1;
                }

                i0 = idx < n_op ? ggml_metal_op_graph_idx(ctx_op, idx) : gf->n_nodes;

                ggml_metal_op_free(ctx_op);

                [cmd_buf commit];

                if (ctx->profile) {
                    [cmd_buf waitUntilCompleted];
                    ggml_metal_profile_add(ctx, gf, i_first, i0, cmd_buf.GPUEndTime - cmd_buf.GPUStartTime);
                }

                // checked and released by ggml_metal_synchronize
                [ctx->cmd_bufs_ext addObject:cmd_buf];

                ctx->cmd_buf_last = cmd_buf;

                n_nodes_chunk = ctx->profile ? 1 : MIN(2*n_nodes_chunk, 256);
            }

            return GGML_STATUS_SUCCESS;
        }

        // the main thread encodes [0, cb_start[0]) and the extra command buffer i encodes [cb_start[i], cb_start[i + 1])
        // a fusion cannot span two command buffers, so each boundary moves to the end of the fusable group it falls
        // into and the encoders fuse the same nodes as with a single command buffer
        {
            const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);
            const int n_per_cb = n_cb > 0 ? (n_rest + n_cb - 1) / n_cb : 0;

            int i = 0;
            for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
                const int target = MIN(n_main + cb_idx*n_per_cb, gf->n_nodes);
                while (i < target) {
                    i += ggml_metal_fusion_max(gf, i);
                }
                ctx->cb_start[cb_idx] = MIN(i, gf->n_nodes);
            }
            ctx->cb_start[n_cb] = gf->n_nodes;
        }

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            enum ggml_status res = GGML_STATUS_SUCCESS;

            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    res = GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb && res == GGML_STATUS_SUCCESS; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }
                    res = GGML_STATUS_FAILED;
                    break;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    res = GGML_STATUS_ABORTED;
                    break;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            [ctx->capture_scope release];
            ctx->capture_scope = nil;

            ctx->capture_started = false;

            if (res != GGML_STATUS_SUCCESS) {
                return res;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize) {
        // the search costs host time for every node; a serial encoder runs no nodes concurrently and keeps what the
        // reorder gains it with a short look-ahead
        ggml_graph_optimize(gf, ctx->use_concurrency ? 64 : 16);
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    ggml_metal_reap_completed(ctx);
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    ggml_metal_reap_completed(ctx);
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml_metal_fusion_info_stats(ctx->finfo)) {
        n_cb = 0;
    }

    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        int idx_start = 0;
        int idx_end   = ctx->cb_start[0];

        if (cb_idx < n_cb_l) {
            idx_start = ctx->cb_start[cb_idx];
            idx_end   = ctx->cb_start[cb_idx + 1];
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            ctx->finfo,
            idx_start,
            idx_end,
            ctx->use_concurrency,
            ctx->capture_compute == 0,
            ctx->debug_graph);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
