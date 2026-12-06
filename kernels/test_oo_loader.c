#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "inkling2_oo_loader.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int64_t posix_read_cb(void *io_ctx, uint64_t offset, void *dst, size_t nbytes) {
    int fd = *(int *)io_ctx;
    return (int64_t)pread(fd, dst, nbytes, (off_t)offset);
}

int main(int argc, char **argv) {
    const char *path = (argc >= 2) ? argv[1]
        : "/data/prime_quant_models/inkling2_oo_2gb/inkling2_mini_oo_48e.primebin";
    uint32_t pin_per_layer = (argc >= 3) ? (uint32_t)atoi(argv[2]) : 16u;
    uint32_t n_lru_slots   = (argc >= 4) ? (uint32_t)atoi(argv[3]) : 172u;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        perror("fstat");
        close(fd);
        return 1;
    }

    size_t base_bytes = 0u, cache_bytes = 0u;
    int rc = pqoo_paged_query_sizes(
        posix_read_cb, &fd, (uint64_t)st.st_size,
        pin_per_layer, n_lru_slots, &base_bytes, &cache_bytes
    );
    if (rc != 0) {
        fprintf(stderr, "pqoo_paged_query_sizes failed: rc=%d\n", rc);
        close(fd);
        return 2;
    }

    double file_mb = (double)st.st_size / (1024.0 * 1024.0);
    double total_ram_mb = (double)(base_bytes + cache_bytes) / (1024.0 * 1024.0);
    if (total_ram_mb > 1900.0) {
        fprintf(stderr, "FAIL: total_ram_mb=%.2f exceeds 1900.0 MB QEMU RAM ceiling!\n", total_ram_mb);
        close(fd);
        return 3;
    }

    void *base_ram = NULL;
    void *cache_ram = NULL;
    if (posix_memalign(&base_ram, 64, base_bytes) != 0 ||
        posix_memalign(&cache_ram, 64, cache_bytes > 0u ? cache_bytes : 64u) != 0) {
        fprintf(stderr, "FAIL: posix_memalign failed\n");
        free(base_ram);
        free(cache_ram);
        close(fd);
        return 1;
    }

    static pqoo_paged_t p;
    double tm0 = now_ms();
    rc = pqoo_mount_paged_ram(
        posix_read_cb, &fd, (uint64_t)st.st_size,
        base_ram, base_bytes, cache_ram, cache_bytes,
        pin_per_layer, n_lru_slots, &p
    );
    double mount_ms = now_ms() - tm0;
    if (rc != 0) {
        fprintf(stderr, "pqoo_mount_paged_ram failed: rc=%d\n", rc);
        free(base_ram);
        free(cache_ram);
        close(fd);
        return 4;
    }

    printf("[OO-C99] Mounted %s: disk=%.2f MB (%.3f GiB), total_ram=%.2f MB (%.3f GiB) [base=%.1f MB, cache=%.1f MB, pin=%u/L, lru=%u], tensors=%u, vocab=%u, layers=%u, top_k=%u, boot=%.1f ms\n",
           path,
           file_mb, file_mb / 1024.0,
           total_ram_mb, total_ram_mb / 1024.0,
           (double)base_bytes / (1024.0 * 1024.0),
           (double)cache_bytes / (1024.0 * 1024.0),
           pin_per_layer, n_lru_slots,
           p.base_model.hdr.n_tensors, p.base_model.hdr.vocab_size,
           p.base_model.hdr.n_layers, p.base_model.hdr.top_k, mount_ms);

    /* 1. Verify P4 embed lookup on resident base RAM */
    float x_emb[2304];
    if (pqoo_embed_lookup_p4(&p.base_model, 0u, x_emb) != 0) {
        fprintf(stderr, "FAIL: pqoo_embed_lookup_p4 failed\n");
        return 5;
    }
    double emb_l2 = 0.0;
    for (int i = 0; i < 2304; ++i) emb_l2 += (double)x_emb[i] * (double)x_emb[i];
    if (!(emb_l2 > 0.0) || !isfinite(emb_l2)) {
        fprintf(stderr, "FAIL: non-finite/zero emb0 norm\n");
        return 5;
    }

    /* 2. Verify pinned hit, cold pread miss latency, and subsequent LRU hit */
    pqoo_expert_view_t ev_hot, ev_cold1, ev_cold2;
    if (pqoo_get_expert(&p, 0u, 0u, &ev_hot) != 0 || p.misses != 0ULL || p.hits_pinned != 1ULL) {
        fprintf(stderr, "FAIL: pinned expert lookup failed\n");
        return 6;
    }
    uint32_t cold_e = (p.layers[0].n_experts > 40u) ? 40u : (p.layers[0].n_experts - 1u);
    double tc0 = now_ms();
    rc = pqoo_get_expert(&p, 0u, cold_e, &ev_cold1);
    double cold_pread_ms = now_ms() - tc0;
    if (rc != 0 || p.misses != 1ULL) {
        fprintf(stderr, "FAIL: cold expert pread lookup failed rc=%d misses=%llu\n", rc, (unsigned long long)p.misses);
        return 7;
    }
    if (pqoo_get_expert(&p, 0u, cold_e, &ev_cold2) != 0 || p.misses != 1ULL || p.hits_lru != 1ULL || ev_cold1.gu_q != ev_cold2.gu_q) {
        fprintf(stderr, "FAIL: LRU cache hit check failed\n");
        return 8;
    }

    /* 3. Run Q8_G32 SIMD matvec on paged (0, cold_e) expert [2304x2304] (P2_G32) and resident O_proj [2304x3072] (P4_G32) */
    const pqoo_tensor_desc_t *oq = pqoo_find_tensor(&p.base_model, "model.language_model.layers.0.self_attn.o_proj.linear.__q");
    const pqoo_tensor_desc_t *od = pqoo_find_tensor(&p.base_model, "model.language_model.layers.0.self_attn.o_proj.linear.__d");
    if (!oq || !od) {
        fprintf(stderr, "FAIL: missing O_proj tensors\n");
        return 9;
    }

    _Alignas(64) int8_t  xp2[3072];
    _Alignas(64) int8_t  xp4[3072];
    _Alignas(64) float   x_sc[3072 / 32];
    _Alignas(64) int32_t x_sum23[3072 / 32];
    float   x_attn[3072];
    for (int i = 0; i < 3072; ++i) x_attn[i] = (i < 2304) ? x_emb[i] : 0.01f * (float)(i & 15);

    pq_q8_g32_t xq_2304 = {xp2, xp4, x_sc, x_sum23, 2304u};
    pq_quant_x_q8_g32(x_attn, 2304u, &xq_2304);

    _Alignas(64) float y_exp[2304];
    int n_runs = 200;
    double t0 = now_ms();
    for (int r = 0; r < n_runs; ++r) {
        pq_gemv_p2_g32_q8(ev_cold2.gu_q, ev_cold2.gu_d, &xq_2304, y_exp, 2304u);
    }
    double ms_p2 = (now_ms() - t0) / (double)n_runs;

    pq_q8_g32_t xq_3072 = {xp2, xp4, x_sc, x_sum23, 3072u};
    pq_quant_x_q8_g32(x_attn, 3072u, &xq_3072);

    _Alignas(64) float y_oproj[2304];
    const uint8_t  *o_q = (const uint8_t *)pqoo_tensor_ptr(&p.base_model, oq);
    const uint16_t *o_d = (const uint16_t *)pqoo_tensor_ptr(&p.base_model, od);
    double t1 = now_ms();
    for (int r = 0; r < n_runs; ++r) {
        pq_gemv_p4_g32_q8(o_q, o_d, &xq_3072, y_oproj, 2304u);
    }
    double ms_p4 = (now_ms() - t1) / (double)n_runs;

    printf("[OO-C99] emb0_norm=%.5f | cold_e=%u pread=%.3f ms (lru_hits=%llu, misses=%llu) | P2_G32 Expert [2304x2304]=%.3f ms (y[0]=%.4f) | P4_G32 O_proj [2304x3072]=%.3f ms (y[0]=%.4f)\n",
           sqrt(emb_l2), cold_e, cold_pread_ms,
           (unsigned long long)p.hits_lru, (unsigned long long)p.misses,
           ms_p2, y_exp[0], ms_p4, y_oproj[0]);

    free(base_ram);
    free(cache_ram);
    close(fd);
    return 0;
}
