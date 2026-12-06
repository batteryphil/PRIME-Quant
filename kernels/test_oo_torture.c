#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "inkling2_oo_loader.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    int fd;
} fd_ctx_t;

static int64_t posix_read_cb(void *io_ctx, uint64_t offset, void *dst, size_t nbytes) {
    fd_ctx_t *c = (fd_ctx_t *)io_ctx;
    return (int64_t)pread(c->fd, dst, nbytes, (off_t)offset);
}

typedef struct {
    const uint8_t *buf;
    size_t len;
} mem_ctx_t;

static int64_t mem_read_cb(void *io_ctx, uint64_t offset, void *dst, size_t nbytes) {
    mem_ctx_t *mc = (mem_ctx_t *)io_ctx;
    if (offset >= mc->len) return 0;
    size_t avail = mc->len - (size_t)offset;
    size_t n = nbytes < avail ? nbytes : avail;
    memcpy(dst, mc->buf + offset, n);
    return (int64_t)n;
}

static float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v = { ((uint32_t)b) << 16 };
    return v.f;
}

static int run_fault_injection_tests(pqoo_paged_t *valid_p, const uint8_t *hdr_orig, uint64_t file_size) {
    /* 1. Corrupt magic -> rc == -3 */
    uint8_t bad_buf[256];
    memcpy(bad_buf, hdr_orig, PQOO_HEADER_SIZE);
    bad_buf[0] = 'X';
    mem_ctx_t mc = {bad_buf, sizeof(bad_buf)};
    size_t bb = 0, cb = 0;
    int rc_magic = pqoo_paged_query_sizes(mem_read_cb, &mc, sizeof(bad_buf), 16u, 172u, &bb, &cb);
    if (rc_magic != -3) {
        fprintf(stderr, "FAIL bad magic expected -3 got %d\n", rc_magic);
        return -1;
    }

    /* 2. Single-bit header CRC corruption (reserved byte 120) -> rc == -6 */
    memcpy(bad_buf, hdr_orig, PQOO_HEADER_SIZE);
    bad_buf[120] ^= 0x01u;
    int rc_crc = pqoo_paged_query_sizes(mem_read_cb, &mc, file_size, 16u, 172u, &bb, &cb);
    if (rc_crc != -6) {
        fprintf(stderr, "FAIL bad CRC expected -6 got %d\n", rc_crc);
        return -2;
    }

    /* 3. Truncated file_size -> rc < 0 */
    memcpy(bad_buf, hdr_orig, PQOO_HEADER_SIZE);
    int rc_trunc = pqoo_paged_query_sizes(mem_read_cb, &mc, PQOO_HEADER_SIZE + 64u, 16u, 172u, &bb, &cb);
    if (rc_trunc >= 0) {
        fprintf(stderr, "FAIL truncated file_size expected <0 got %d\n", rc_trunc);
        return -3;
    }

    /* 4. Undersized base_ram_cap -> rc == -20 */
    static uint8_t dummy_slab[64];
    static pqoo_paged_t dummy_out;
    int rc_cap = pqoo_mount_paged_ram(
        valid_p->read_fn, valid_p->io_ctx, file_size,
        dummy_slab, 64u, dummy_slab, 64u, 16u, 172u, &dummy_out
    );
    if (rc_cap != -20) {
        fprintf(stderr, "FAIL tiny cap expected -20 got %d\n", rc_cap);
        return -4;
    }

    /* 5. Out-of-bounds queries -> rc < 0 */
    pqoo_expert_view_t ev;
    if (pqoo_get_expert(valid_p, 24u, 0u, &ev) >= 0) {
        fprintf(stderr, "FAIL layer OOB did not fail\n");
        return -5;
    }
    if (pqoo_get_expert(valid_p, 0u, 99u, &ev) >= 0) {
        fprintf(stderr, "FAIL expert OOB did not fail\n");
        return -6;
    }
    float tmp[2304];
    if (pqoo_embed_lookup_p4(&valid_p->base_model, valid_p->base_model.hdr.vocab_size, tmp) >= 0) {
        fprintf(stderr, "FAIL token OOB did not fail\n");
        return -7;
    }

    printf("[TORTURE-C99] Fault-injection 7/7 checks PASSED (bad_magic=%d, bad_crc=%d, trunc=%d, small_cap=%d)\n",
           rc_magic, rc_crc, rc_trunc, rc_cap);
    return 0;
}

static int run_tensor_audit(const pqoo_paged_t *p) {
    const pqoo_model_t *bm = &p->base_model;
    uint32_t nan_inf = 0u;
    uint32_t audited_floats = 0u;
    for (uint32_t i = 0u; i < bm->hdr.n_tensors; ++i) {
        const pqoo_tensor_desc_t *d = &bm->descs[i];
        if ((d->offset & 63ULL) != 0ULL) {
            fprintf(stderr, "FAIL alignment on %s\n", d->name);
            return -1;
        }
        if (d->offset + d->nbytes > p->file_size) {
            fprintf(stderr, "FAIL bounds on %s\n", d->name);
            return -2;
        }
        if (d->offset + d->nbytes > p->base_end_offset) {
            continue; /* disk-backed expert tensor */
        }
        const void *ptr = pqoo_tensor_ptr(bm, d);
        if (d->dtype_code == PQOO_DTYPE_F32) {
            const float *fp = (const float *)ptr;
            size_t n = d->nbytes / 4u;
            for (size_t k = 0; k < n; ++k) {
                if (!isfinite(fp[k])) nan_inf++;
            }
            audited_floats++;
        } else if (d->dtype_code == PQOO_DTYPE_F16) {
            const uint16_t *hp = (const uint16_t *)ptr;
            size_t n = d->nbytes / 2u;
            for (size_t k = 0; k < n; ++k) {
                if (!isfinite(pq_fp16_to_fp32(hp[k]))) nan_inf++;
            }
            audited_floats++;
        } else if (d->dtype_code == PQOO_DTYPE_BF16) {
            const uint16_t *bp = (const uint16_t *)ptr;
            size_t n = d->nbytes / 2u;
            for (size_t k = 0; k < n; ++k) {
                if (!isfinite(bf16_to_f32(bp[k]))) nan_inf++;
            }
            audited_floats++;
        }
    }
    if (nan_inf > 0u) {
        fprintf(stderr, "FAIL found %u NaN/Inf values in resident tensors\n", nan_inf);
        return -3;
    }
    printf("[TORTURE-C99] Tensor audit PASSED: %u/887 64B-aligned descriptors, %u resident float/f16/bf16 tensors verified 0 NaN/Inf\n",
           bm->hdr.n_tensors, audited_floats);
    return 0;
}

static void write_f32_array(FILE *f, const float *a, size_t n) {
    fputc('[', f);
    for (size_t i = 0; i < n; ++i) {
        if (i) fputc(',', f);
        fprintf(f, "%.8g", a[i]);
    }
    fputc(']', f);
}

static int dump_parity_json(pqoo_paged_t *p, const char *json_path) {
    FILE *f = fopen(json_path, "w");
    if (!f) { perror("fopen parity"); return -1; }

    uint32_t tok_ids[6] = {0u, 15u, 220u, 1000u, 49094u, 49100u};
    float emb[2304];

    _Alignas(64) float x_in[3072];
    for (int i = 0; i < 3072; ++i) x_in[i] = sinf(0.01f * (float)i);

    _Alignas(64) int8_t xp2[3072], xp4[3072];
    _Alignas(64) float x_sc[3072 / 32];
    _Alignas(64) int32_t x_sum23[3072 / 32];
    pq_q8_g32_t xq_2304 = {xp2, xp4, x_sc, x_sum23, 2304u};
    pq_quant_x_q8_g32(x_in, 2304u, &xq_2304);

    pqoo_expert_view_t e0, e40;
    if (pqoo_get_expert(p, 0u, 0u, &e0) != 0 || pqoo_get_expert(p, 0u, 40u, &e40) != 0) {
        fclose(f);
        return -2;
    }
    _Alignas(64) float y_e0[2304], y_e40[2304], y_e0_dn[2304], y_o[2304];
    pq_gemv_p2_g32_q8(e0.gu_q, e0.gu_d, &xq_2304, y_e0, 2304u);
    pq_gemv_p2_g32_q8(e40.gu_q, e40.gu_d, &xq_2304, y_e40, 2304u);

    pq_q8_g32_t xq_1152 = {xp2, xp4, x_sc, x_sum23, 1152u};
    pq_quant_x_q8_g32(x_in, 1152u, &xq_1152);
    pq_gemv_p2_g32_q8(e0.dn_q, e0.dn_d, &xq_1152, y_e0_dn, 2304u);

    pq_q8_g32_t xq_3072 = {xp2, xp4, x_sc, x_sum23, 3072u};
    pq_quant_x_q8_g32(x_in, 3072u, &xq_3072);
    const pqoo_tensor_desc_t *oq = pqoo_find_tensor(&p->base_model, "model.language_model.layers.0.self_attn.o_proj.linear.__q");
    const pqoo_tensor_desc_t *od = pqoo_find_tensor(&p->base_model, "model.language_model.layers.0.self_attn.o_proj.linear.__d");
    if (!oq || !od) { fclose(f); return -3; }
    pq_gemv_p4_g32_q8((const uint8_t *)pqoo_tensor_ptr(&p->base_model, oq),
                      (const uint16_t *)pqoo_tensor_ptr(&p->base_model, od),
                      &xq_3072, y_o, 2304u);

    fprintf(f, "{\n  \"embeds\": {\n");
    for (int i = 0; i < 6; ++i) {
        if (pqoo_embed_lookup_p4(&p->base_model, tok_ids[i], emb) != 0) { fclose(f); return -4; }
        fprintf(f, "    \"%u\": ", tok_ids[i]);
        write_f32_array(f, emb, 2304u);
        fprintf(f, "%s\n", (i == 5) ? "" : ",");
    }
    fprintf(f, "  },\n  \"exp0_gu\": ");
    write_f32_array(f, y_e0, 2304u);
    fprintf(f, ",\n  \"exp40_gu\": ");
    write_f32_array(f, y_e40, 2304u);
    fprintf(f, ",\n  \"exp0_dn\": ");
    write_f32_array(f, y_e0_dn, 2304u);
    fprintf(f, ",\n  \"o_proj\": ");
    write_f32_array(f, y_o, 2304u);
    fprintf(f, "\n}\n");
    fclose(f);
    printf("[TORTURE-C99] Exported exact C99 parity vectors -> %s\n", json_path);
    return 0;
}

static int replay_trace_config(
    const char *primebin_path,
    uint32_t pin_per_layer,
    uint32_t n_lru_slots,
    const uint8_t *trace,
    size_t n_events
) {
    int fd = open(primebin_path, O_RDONLY);
    if (fd < 0) { perror("open replay"); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    fd_ctx_t ctx = {fd};

    size_t base_bytes = 0u, cache_bytes = 0u;
    if (pqoo_paged_query_sizes(posix_read_cb, &ctx, (uint64_t)st.st_size, pin_per_layer, n_lru_slots, &base_bytes, &cache_bytes) != 0) {
        close(fd); return -2;
    }
    void *base_ram = NULL, *cache_ram = NULL;
    if (posix_memalign(&base_ram, 64, base_bytes) != 0 || posix_memalign(&cache_ram, 64, cache_bytes) != 0) {
        free(base_ram); free(cache_ram); close(fd); return -3;
    }
    static pqoo_paged_t rp;
    double tb0 = now_ms();
    if (pqoo_mount_paged_ram(posix_read_cb, &ctx, (uint64_t)st.st_size, base_ram, base_bytes, cache_ram, cache_bytes, pin_per_layer, n_lru_slots, &rp) != 0) {
        free(base_ram); free(cache_ram); close(fd); return -4;
    }
    double boot_ms = now_ms() - tb0;

    /* Reset counters after pin warm-up so telemetry measures pure trace replay */
    rp.hits_pinned = 0ULL;
    rp.hits_lru = 0ULL;
    rp.misses = 0ULL;
    rp.bytes_read = 0ULL;

    double tr0 = now_ms();
    for (size_t i = 0; i < n_events; i += 2u) {
        pqoo_expert_view_t ev;
        uint32_t li = (uint32_t)trace[i];
        uint32_t ei = (uint32_t)trace[i + 1u];
        if (pqoo_get_expert(&rp, li, ei, &ev) != 0) {
            fprintf(stderr, "FAIL replay get_expert(%u, %u)\n", li, ei);
            free(base_ram); free(cache_ram); close(fd); return -5;
        }
    }
    double replay_ms = now_ms() - tr0;
    uint64_t total_lookups = rp.hits_pinned + rp.hits_lru + rp.misses;
    double hit_pct = total_lookups ? (100.0 * (double)(rp.hits_pinned + rp.hits_lru) / (double)total_lookups) : 0.0;
    /* Each generated token invokes 48 layer passes * 8 top_k = 384 expert lookups */
    double n_tok_equiv = (double)total_lookups / 384.0;
    double mb_paged_tok = n_tok_equiv > 0.0 ? ((double)rp.bytes_read / (1024.0 * 1024.0)) / n_tok_equiv : 0.0;
    double avg_miss_ms = rp.misses > 0ULL ? (replay_ms / (double)rp.misses) : 0.0;

    printf("[LRU-REPLAY] pin=%2u lru=%3u | total_ram=%.2f MB (%.3f GiB) | boot=%.1f ms | lookups=%llu (~%.1f toks) | pin_hits=%llu lru_hits=%llu misses=%llu (hit=%.2f%%) | io/tok=%.2f MB | replay=%.1f ms (<=%.3f ms/miss)\n",
           pin_per_layer, n_lru_slots,
           (double)(base_bytes + cache_bytes) / (1024.0 * 1024.0),
           (double)(base_bytes + cache_bytes) / (1024.0 * 1024.0 * 1024.0),
           boot_ms,
           (unsigned long long)total_lookups, n_tok_equiv,
           (unsigned long long)rp.hits_pinned, (unsigned long long)rp.hits_lru, (unsigned long long)rp.misses,
           hit_pct, mb_paged_tok, replay_ms, avg_miss_ms);

    free(base_ram);
    free(cache_ram);
    close(fd);
    return 0;
}

static int run_cpu_decode_sim(pqoo_paged_t *p) {
    /* Measure full 1-token matvec budget:
       - 24 unique layers in 48 passes (passes 6..17 run 3x): use exact resident layer weights + pinned experts!
       - Per pass: Q [3072x2304] P4 + K [1024x2304] P4 + V [1024x2304] P4 + O_gate [3072x2304] P4 + O_lin [2304x3072] P4
                   + 8 experts x (GU [2304x2304] P2 + DN [2304x1152] P2)
       - Final lm_head [49152x2304] P4 */
    typedef struct {
        const uint8_t *qq, *kq, *vq, *ogq, *olq;
        const uint16_t *qd, *kd, *vd, *ogd, *old;
        pqoo_expert_view_t exps[8];
    } pass_ptrs_t;

    pass_ptrs_t layers[24];
    for (uint32_t l = 0u; l < 24u; ++l) {
        char nm[128];
        const pqoo_tensor_desc_t *d;
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.q_proj.linear.__q", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].qq = (const uint8_t *)pqoo_tensor_ptr(&p->base_model, d);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.q_proj.linear.__d", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].qd = (const uint16_t *)pqoo_tensor_ptr(&p->base_model, d);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.k_proj.linear.__q", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].kq = (const uint8_t *)pqoo_tensor_ptr(&p->base_model, d);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.k_proj.linear.__d", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].kd = (const uint16_t *)pqoo_tensor_ptr(&p->base_model, d);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.v_proj.linear.__q", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].vq = (const uint8_t *)pqoo_tensor_ptr(&p->base_model, d);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.v_proj.linear.__d", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].vd = (const uint16_t *)pqoo_tensor_ptr(&p->base_model, d);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.o_proj.gate_proj.__q", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].ogq = (const uint8_t *)pqoo_tensor_ptr(&p->base_model, d);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.o_proj.gate_proj.__d", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].ogd = (const uint16_t *)pqoo_tensor_ptr(&p->base_model, d);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.o_proj.linear.__q", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].olq = (const uint8_t *)pqoo_tensor_ptr(&p->base_model, d);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%u.self_attn.o_proj.linear.__d", l);
        d = pqoo_find_tensor(&p->base_model, nm); layers[l].old = (const uint16_t *)pqoo_tensor_ptr(&p->base_model, d);
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (pqoo_get_expert(p, l, k, &layers[l].exps[k]) != 0) return -1;
        }
    }
    const pqoo_tensor_desc_t *lmq_d = pqoo_find_tensor(&p->base_model, "lm_head.__q");
    const pqoo_tensor_desc_t *lmd_d = pqoo_find_tensor(&p->base_model, "lm_head.__d");
    const uint8_t *lm_q = (const uint8_t *)pqoo_tensor_ptr(&p->base_model, lmq_d);
    const uint16_t *lm_d = (const uint16_t *)pqoo_tensor_ptr(&p->base_model, lmd_d);

    /* Exact 48-pass schedule: 0..5, 6..17 (x3), 18..23 */
    uint32_t pass_layer[48];
    int pi = 0;
    for (uint32_t l = 0u; l < 6u; ++l) pass_layer[pi++] = l;
    for (int rep = 0; rep < 3; ++rep) {
        for (uint32_t l = 6u; l < 18u; ++l) pass_layer[pi++] = l;
    }
    for (uint32_t l = 18u; l < 24u; ++l) pass_layer[pi++] = l;

    _Alignas(64) int8_t xp2[3072], xp4[3072];
    _Alignas(64) float x_sc[3072 / 32];
    _Alignas(64) int32_t x_sum23[3072 / 32];
    float x_in[3072];
    for (int i = 0; i < 3072; ++i) x_in[i] = 0.01f * (float)((i % 17) - 8);
    pq_q8_g32_t xq_2304 = {xp2, xp4, x_sc, x_sum23, 2304u};
    pq_q8_g32_t xq_3072 = {xp2, xp4, x_sc, x_sum23, 3072u};
    pq_q8_g32_t xq_1152 = {xp2, xp4, x_sc, x_sum23, 1152u};
    pq_quant_x_q8_g32(x_in, 2304u, &xq_2304);
    pq_quant_x_q8_g32(x_in, 3072u, &xq_3072);
    pq_quant_x_q8_g32(x_in, 1152u, &xq_1152);

    void *y_3072_p = NULL, *y_vocab_p = NULL;
    if (posix_memalign(&y_3072_p, 64, 3072u * sizeof(float)) != 0 ||
        posix_memalign(&y_vocab_p, 64, 49152u * sizeof(float)) != 0) {
        free(y_3072_p); free(y_vocab_p);
        return -2;
    }
    float *y_3072 = (float *)y_3072_p;
    float *y_vocab = (float *)y_vocab_p;

    int thread_counts[3] = {1, 4, 8};
    for (int ti = 0; ti < 3; ++ti) {
        int nt = thread_counts[ti];
#ifdef _OPENMP
        omp_set_num_threads(nt);
#endif
        /* Warmup 1 pass */
        pq_gemv_p4_g32_q8(layers[0].qq, layers[0].qd, &xq_2304, y_3072, 3072u);

        int iters = (nt == 1) ? 2 : 3;
        double t0 = now_ms();
        double attn_ms = 0.0, moe_ms = 0.0, lm_ms = 0.0;
        for (int it = 0; it < iters; ++it) {
            for (int p_step = 0; p_step < 48; ++p_step) {
                const pass_ptrs_t *L = &layers[pass_layer[p_step]];
                double ta = now_ms();
                pq_gemv_p4_g32_q8(L->qq, L->qd, &xq_2304, y_3072, 3072u);
                pq_gemv_p4_g32_q8(L->kq, L->kd, &xq_2304, y_3072, 1024u);
                pq_gemv_p4_g32_q8(L->vq, L->vd, &xq_2304, y_3072, 1024u);
                pq_gemv_p4_g32_q8(L->ogq, L->ogd, &xq_2304, y_3072, 3072u);
                pq_gemv_p4_g32_q8(L->olq, L->old, &xq_3072, y_3072, 2304u);
                double tm0 = now_ms();
                attn_ms += tm0 - ta;
                for (int k = 0; k < 8; ++k) {
                    pq_gemv_p2_g32_q8(L->exps[k].gu_q, L->exps[k].gu_d, &xq_2304, y_3072, 2304u);
                    pq_gemv_p2_g32_q8(L->exps[k].dn_q, L->exps[k].dn_d, &xq_1152, y_3072, 2304u);
                }
                moe_ms += now_ms() - tm0;
            }
            double tl = now_ms();
            pq_gemv_p4_g32_q8(lm_q, lm_d, &xq_2304, y_vocab, 49152u);
            lm_ms += now_ms() - tl;
        }
        double tot_ms = (now_ms() - t0) / (double)iters;
        printf("[CPU-SIM] threads=%d | token_matvec=%.1f ms (%.2f tok/s) [attn_48p=%.1f ms, moe_384e=%.1f ms, lm_head_48k=%.1f ms]\n",
               nt, tot_ms, 1000.0 / tot_ms, attn_ms / iters, moe_ms / iters, lm_ms / iters);
    }
    free(y_3072);
    free(y_vocab);
    return 0;
}

int main(int argc, char **argv) {
    const char *primebin_path = "/data/prime_quant_models/inkling2_oo_2gb/inkling2_mini_oo_48e.primebin";
    const char *parity_path = NULL;
    const char *trace_path = NULL;
    int bench_cpu = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--primebin") == 0 && i + 1 < argc) primebin_path = argv[++i];
        else if (strcmp(argv[i], "--dump-parity") == 0 && i + 1 < argc) parity_path = argv[++i];
        else if (strcmp(argv[i], "--replay-trace") == 0 && i + 1 < argc) trace_path = argv[++i];
        else if (strcmp(argv[i], "--bench-cpu") == 0) bench_cpu = 1;
    }

    int fd = open(primebin_path, O_RDONLY);
    if (fd < 0) { perror("open primebin"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return 1; }
    fd_ctx_t fctx = {fd};

    uint8_t hdr_buf[PQOO_HEADER_SIZE];
    if (pread(fd, hdr_buf, PQOO_HEADER_SIZE, 0) != PQOO_HEADER_SIZE) { close(fd); return 1; }

    size_t base_bytes = 0u, cache_bytes = 0u;
    if (pqoo_paged_query_sizes(posix_read_cb, &fctx, (uint64_t)st.st_size, 16u, 172u, &base_bytes, &cache_bytes) != 0) {
        close(fd); return 2;
    }
    void *base_ram = NULL, *cache_ram = NULL;
    if (posix_memalign(&base_ram, 64, base_bytes) != 0 || posix_memalign(&cache_ram, 64, cache_bytes) != 0) {
        free(base_ram); free(cache_ram); close(fd); return 3;
    }
    static pqoo_paged_t p;
    if (pqoo_mount_paged_ram(posix_read_cb, &fctx, (uint64_t)st.st_size, base_ram, base_bytes, cache_ram, cache_bytes, 16u, 172u, &p) != 0) {
        free(base_ram); free(cache_ram); close(fd); return 4;
    }

    if (run_fault_injection_tests(&p, hdr_buf, (uint64_t)st.st_size) != 0) return 5;
    if (run_tensor_audit(&p) != 0) return 6;
    if (parity_path && dump_parity_json(&p, parity_path) != 0) return 7;
    if (bench_cpu && run_cpu_decode_sim(&p) != 0) return 8;

    free(base_ram);
    free(cache_ram);
    close(fd);

    if (trace_path) {
        FILE *tf = fopen(trace_path, "rb");
        if (!tf) { perror("fopen trace"); return 9; }
        fseek(tf, 0, SEEK_END);
        long tsz = ftell(tf);
        fseek(tf, 0, SEEK_SET);
        if (tsz <= 0 || (tsz & 1L) != 0) { fprintf(stderr, "Bad trace size %ld\n", tsz); fclose(tf); return 10; }
        uint8_t *tbuf = (uint8_t *)malloc((size_t)tsz);
        if (!tbuf || fread(tbuf, 1, (size_t)tsz, tf) != (size_t)tsz) { free(tbuf); fclose(tf); return 11; }
        fclose(tf);

        uint32_t pins[3] = {12u, 16u, 20u};
        uint32_t lrus[3] = {128u, 172u, 140u};
        for (int c = 0; c < 3; ++c) {
            if (replay_trace_config(primebin_path, pins[c], lrus[c], tbuf, (size_t)tsz) != 0) {
                free(tbuf); return 12 + c;
            }
        }
        free(tbuf);
    }

    return 0;
}
