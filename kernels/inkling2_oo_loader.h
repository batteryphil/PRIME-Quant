/*
 * Copyright (c) 2026 Philip Bartsch (batteryphil).
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 *
 * Freestanding C99 Loader for `Inkling-2-Mini-OO-2GB` (`.primebin`, <= 1.90 GB)
 * ==============================================================================
 * Zero dynamic allocation required: point `pqoo_mount()` at an `mmap()` region or
 * physical RAM buffer inside Operating Organism (e.g. inside a 4 GB QEMU VM) and
 * run SIMD CPU matvecs directly through `prime_simd_cpu.h` (`AVX-512BW` / `AVX2` / `NEON`).
 */

#ifndef INKLING2_OO_LOADER_H
#define INKLING2_OO_LOADER_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "prime_simd_cpu.h"

#define PQOO_MAGIC "PQOO0001"
#define PQOO_VERSION 1u
#define PQOO_HEADER_SIZE 128u
#define PQOO_DESC_SIZE 144u
#define PQOO_MAX_LAYERS 24u
#define PQOO_MAX_LRU_SLOTS 1024u

enum {
    PQOO_DTYPE_U8   = 0u,
    PQOO_DTYPE_F16  = 1u,
    PQOO_DTYPE_BF16 = 2u,
    PQOO_DTYPE_F32  = 3u
};

enum {
    PQOO_FMT_RAW = 0u,
    PQOO_FMT_P2  = 1u,
    PQOO_FMT_P4  = 2u
};

#pragma pack(push, 1)
typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t hidden_size;
    uint32_t n_layers;
    uint32_t vocab_size;
    uint32_t top_k;
    uint32_t core_start;
    uint32_t core_end;
    uint32_t num_passes;
    uint32_t n_tensors;
    uint64_t vocab_table_offset;
    uint64_t tensor_dir_offset;
    uint64_t data_offset;
    uint16_t experts_per_layer[PQOO_MAX_LAYERS];
    uint32_t reserved;
    uint32_t header_crc32;
} pqoo_header_t;

typedef struct {
    char     name[96];
    uint32_t dtype_code;
    uint32_t ndim;
    uint32_t shape[4];
    uint32_t fmt_code;
    uint32_t group_size;
    uint64_t offset;
    uint64_t nbytes;
} pqoo_tensor_desc_t;
#pragma pack(pop)

typedef struct {
    const uint8_t            *base;
    size_t                    size_bytes;
    pqoo_header_t             hdr;
    const int32_t            *vocab_keep_ids;
    const pqoo_tensor_desc_t *descs;
} pqoo_model_t;

static inline uint32_t pqoo_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static inline int pqoo_mount(const void *buf, size_t size_bytes, pqoo_model_t *out) {
    if (!buf || !out || size_bytes < PQOO_HEADER_SIZE) return -1;
    const uint8_t *raw = (const uint8_t *)buf;
    if (memcmp(raw, PQOO_MAGIC, 8) != 0) return -2;

    pqoo_header_t hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    if (hdr.version != PQOO_VERSION || hdr.header_bytes != PQOO_HEADER_SIZE) return -3;
    if (hdr.n_layers == 0 || hdr.n_layers > PQOO_MAX_LAYERS) return -4;

    uint32_t calc_crc = pqoo_crc32_ieee(raw, 124u);
    if (calc_crc != hdr.header_crc32) return -5;

    uint64_t need_vocab = hdr.vocab_table_offset + (uint64_t)hdr.vocab_size * 4ULL;
    uint64_t need_dir   = hdr.tensor_dir_offset + (uint64_t)hdr.n_tensors * (uint64_t)PQOO_DESC_SIZE;
    if (need_vocab > size_bytes || need_dir > size_bytes || hdr.data_offset > size_bytes) return -6;

    const pqoo_tensor_desc_t *descs = (const pqoo_tensor_desc_t *)(raw + hdr.tensor_dir_offset);
    for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
        if ((descs[i].offset & 63ULL) != 0ULL) return -7;
        if (descs[i].offset + descs[i].nbytes > size_bytes) return -8;
    }

    out->base = raw;
    out->size_bytes = size_bytes;
    out->hdr = hdr;
    out->vocab_keep_ids = (const int32_t *)(raw + hdr.vocab_table_offset);
    out->descs = descs;
    return 0;
}

static inline const pqoo_tensor_desc_t *pqoo_find_tensor(const pqoo_model_t *m, const char *name) {
    if (!m || !name) return NULL;
    for (uint32_t i = 0; i < m->hdr.n_tensors; ++i) {
        if (strncmp(m->descs[i].name, name, sizeof(m->descs[i].name)) == 0) {
            return &m->descs[i];
        }
    }
    return NULL;
}

static inline const void *pqoo_tensor_ptr(const pqoo_model_t *m, const pqoo_tensor_desc_t *d) {
    return (m && d) ? (const void *)(m->base + d->offset) : NULL;
}

/* Dequantize a single P4_G32 embedding token row [H] into `out_f32[H]`. */
static inline int pqoo_embed_lookup_p4(
    const pqoo_model_t *m,
    uint32_t new_token_id,
    float *out_f32
) {
    if (!m || !out_f32 || new_token_id >= m->hdr.vocab_size) return -1;
    const pqoo_tensor_desc_t *dq = pqoo_find_tensor(m, "model.language_model.embed_tokens.__q");
    const pqoo_tensor_desc_t *dd = pqoo_find_tensor(m, "model.language_model.embed_tokens.__d");
    if (!dq || !dd) return -2;

    const uint32_t H = m->hdr.hidden_size;
    const uint32_t pack_cols = H / 2u;
    const uint32_t n_groups = H / 32u;
    const uint8_t  *q_row = ((const uint8_t *)pqoo_tensor_ptr(m, dq)) + (size_t)new_token_id * pack_cols;
    const uint16_t *d_row = ((const uint16_t *)pqoo_tensor_ptr(m, dd)) + (size_t)new_token_id * n_groups;

    for (uint32_t g = 0; g < n_groups; ++g) {
        float sc = pq_fp16_to_fp32(d_row[g]);
        const uint8_t *qg = q_row + g * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            uint8_t byte = qg[i];
            out_f32[g * 32u + i * 2u + 0u] = (float)PQ_P4_LUT[byte & 0x0Fu] * sc;
            out_f32[g * 32u + i * 2u + 1u] = (float)PQ_P4_LUT[(byte >> 4) & 0x0Fu] * sc;
        }
    }
    return 0;
}

/* ============================================================================
 * Freestanding Zero-Malloc Expert LRU Pager (`<= 1.85 GB` RAM for 48E model)
 * ============================================================================
 * Keeps header + vocab + directory + all non-expert tensors (~525 MB) + top-K
 * pinned hot experts (~911 MB for 16/layer) resident in RAM, while paging rare
 * tail experts through a caller-supplied `pqoo_read_fn` (pread / virtio-blk).
 */

typedef int64_t (*pqoo_read_fn)(void *io_ctx, uint64_t offset, void *dst, size_t nbytes);

typedef struct {
    const uint8_t  *gu_q;
    const uint16_t *gu_d;
    const uint8_t  *dn_q;
    const uint16_t *dn_d;
} pqoo_expert_view_t;

typedef struct {
    uint64_t gu_q_off, gu_d_off, dn_q_off, dn_d_off;
    size_t   gu_q_stride, gu_d_stride, dn_q_stride, dn_d_stride;
    size_t   gu_q_in_slot, gu_d_in_slot, dn_q_in_slot, dn_d_in_slot;
    size_t   slot_bytes;
    uint32_t n_experts;
} pqoo_layer_exp_t;

typedef struct {
    pqoo_model_t     base_model;
    pqoo_read_fn     read_fn;
    void            *io_ctx;
    uint64_t         file_size;
    uint64_t         base_end_offset;
    pqoo_layer_exp_t layers[PQOO_MAX_LAYERS];
    uint32_t         pin_per_layer;
    uint32_t         n_lru_slots;
    size_t           max_slot_bytes;
    uint8_t         *pin_slab;
    size_t           pin_layer_off[PQOO_MAX_LAYERS];
    uint8_t         *lru_slab;
    uint16_t         lru_layer[PQOO_MAX_LRU_SLOTS];
    uint16_t         lru_exp[PQOO_MAX_LRU_SLOTS];
    uint64_t         lru_stamp[PQOO_MAX_LRU_SLOTS];
    uint64_t         clock_tick;
    uint64_t         hits_pinned;
    uint64_t         hits_lru;
    uint64_t         misses;
    uint64_t         bytes_read;
} pqoo_paged_t;

static inline size_t pqoo_align64(size_t v) {
    return (v + (size_t)63u) & ~(size_t)63u;
}

static inline int pqoo_read_exact(pqoo_read_fn rfn, void *ctx, uint64_t off, void *dst, size_t nbytes) {
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0u;
    while (got < nbytes) {
        int64_t n = rfn(ctx, off + (uint64_t)got, p + got, nbytes - got);
        if (n <= 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

static inline int pqoo_parse_expert_desc(const char *name, uint32_t *out_layer, uint32_t *out_kind) {
    const char *p = strstr(name, "layers.");
    if (!p) return 0;
    p += 7;
    uint32_t li = 0u;
    int any = 0;
    while (*p >= '0' && *p <= '9') {
        li = li * 10u + (uint32_t)(*p - '0');
        any = 1;
        p++;
    }
    if (!any || li >= PQOO_MAX_LAYERS) return 0;
    const char *exp_tag = strstr(p, ".mlp.experts.");
    if (!exp_tag) return 0;
    exp_tag += 13;
    if (strcmp(exp_tag, "__gu_q") == 0) { *out_layer = li; *out_kind = 1u; return 1; }
    if (strcmp(exp_tag, "__gu_d") == 0) { *out_layer = li; *out_kind = 2u; return 1; }
    if (strcmp(exp_tag, "__dn_q") == 0) { *out_layer = li; *out_kind = 3u; return 1; }
    if (strcmp(exp_tag, "__dn_d") == 0) { *out_layer = li; *out_kind = 4u; return 1; }
    return 0;
}

static inline int pqoo_inspect_paged_layout(
    pqoo_read_fn rfn,
    void *io_ctx,
    uint64_t file_size,
    uint32_t pin_per_layer,
    uint32_t n_lru_slots,
    pqoo_header_t *out_hdr,
    uint64_t *out_base_end,
    pqoo_layer_exp_t layers[PQOO_MAX_LAYERS],
    size_t pin_layer_off[PQOO_MAX_LAYERS],
    size_t *out_max_slot,
    size_t *out_base_bytes,
    size_t *out_cache_bytes
) {
    if (!rfn || file_size < PQOO_HEADER_SIZE || n_lru_slots > PQOO_MAX_LRU_SLOTS) return -1;
    uint8_t hbuf[PQOO_HEADER_SIZE];
    if (pqoo_read_exact(rfn, io_ctx, 0ULL, hbuf, PQOO_HEADER_SIZE) != 0) return -2;
    if (memcmp(hbuf, PQOO_MAGIC, 8) != 0) return -3;

    pqoo_header_t hdr;
    memcpy(&hdr, hbuf, sizeof(hdr));
    if (hdr.version != PQOO_VERSION || hdr.header_bytes != PQOO_HEADER_SIZE) return -4;
    if (hdr.n_layers == 0u || hdr.n_layers > PQOO_MAX_LAYERS) return -5;
    if (pqoo_crc32_ieee(hbuf, 124u) != hdr.header_crc32) return -6;

    uint64_t need_vocab = hdr.vocab_table_offset + (uint64_t)hdr.vocab_size * 4ULL;
    uint64_t need_dir   = hdr.tensor_dir_offset + (uint64_t)hdr.n_tensors * (uint64_t)PQOO_DESC_SIZE;
    if (need_vocab > file_size || need_dir > file_size || hdr.data_offset > file_size) return -7;

    memset(layers, 0, sizeof(pqoo_layer_exp_t) * PQOO_MAX_LAYERS);
    uint64_t base_end = hdr.data_offset;
    pqoo_tensor_desc_t batch[16];
    uint32_t idx = 0u;
    while (idx < hdr.n_tensors) {
        uint32_t cnt = hdr.n_tensors - idx;
        if (cnt > 16u) cnt = 16u;
        size_t chunk_bytes = (size_t)cnt * (size_t)PQOO_DESC_SIZE;
        if (chunk_bytes > sizeof(batch)) return -8;
        uint64_t off = hdr.tensor_dir_offset + (uint64_t)idx * (uint64_t)PQOO_DESC_SIZE;
        if (pqoo_read_exact(rfn, io_ctx, off, batch, chunk_bytes) != 0) return -8;
        for (uint32_t j = 0u; j < cnt; ++j) {
            const pqoo_tensor_desc_t *d = &batch[j];
            if ((d->offset & 63ULL) != 0ULL) return -9;
            if (d->offset + d->nbytes > file_size) return -10;
            uint32_t li = 0u, kind = 0u;
            if (pqoo_parse_expert_desc(d->name, &li, &kind)) {
                if (d->shape[0] == 0u) return -11;
                size_t stride = (size_t)(d->nbytes / (uint64_t)d->shape[0]);
                layers[li].n_experts = d->shape[0];
                if (kind == 1u) { layers[li].gu_q_off = d->offset; layers[li].gu_q_stride = stride; }
                else if (kind == 2u) { layers[li].gu_d_off = d->offset; layers[li].gu_d_stride = stride; }
                else if (kind == 3u) { layers[li].dn_q_off = d->offset; layers[li].dn_q_stride = stride; }
                else if (kind == 4u) { layers[li].dn_d_off = d->offset; layers[li].dn_d_stride = stride; }
            } else {
                uint64_t end_p = d->offset + d->nbytes;
                if (end_p > base_end) base_end = end_p;
            }
        }
        idx += cnt;
    }

    size_t max_slot = 0u;
    size_t pin_total = 0u;
    for (uint32_t l = 0u; l < hdr.n_layers; ++l) {
        pqoo_layer_exp_t *L = &layers[l];
        if (!L->gu_q_stride || !L->gu_d_stride || !L->dn_q_stride || !L->dn_d_stride) return -12;
        L->gu_q_in_slot = 0u;
        L->gu_d_in_slot = pqoo_align64(L->gu_q_in_slot + L->gu_q_stride);
        L->dn_q_in_slot = pqoo_align64(L->gu_d_in_slot + L->gu_d_stride);
        L->dn_d_in_slot = pqoo_align64(L->dn_q_in_slot + L->dn_q_stride);
        L->slot_bytes   = pqoo_align64(L->dn_d_in_slot + L->dn_d_stride);
        if (L->slot_bytes > max_slot) max_slot = L->slot_bytes;
        uint32_t pin_l = (pin_per_layer < L->n_experts) ? pin_per_layer : L->n_experts;
        pin_layer_off[l] = pin_total;
        pin_total += (size_t)pin_l * L->slot_bytes;
    }

    size_t base_aligned = (size_t)pqoo_align64((size_t)base_end);
    size_t cache_total = pin_total + (size_t)n_lru_slots * max_slot;

    if (out_hdr) *out_hdr = hdr;
    if (out_base_end) *out_base_end = base_end;
    if (out_max_slot) *out_max_slot = max_slot;
    if (out_base_bytes) *out_base_bytes = base_aligned;
    if (out_cache_bytes) *out_cache_bytes = cache_total;
    return 0;
}

static inline int pqoo_paged_query_sizes(
    pqoo_read_fn rfn,
    void *io_ctx,
    uint64_t file_size,
    uint32_t pin_per_layer,
    uint32_t n_lru_slots,
    size_t *out_base_bytes,
    size_t *out_cache_bytes
) {
    pqoo_layer_exp_t layers[PQOO_MAX_LAYERS];
    size_t pin_off[PQOO_MAX_LAYERS];
    return pqoo_inspect_paged_layout(
        rfn, io_ctx, file_size, pin_per_layer, n_lru_slots,
        NULL, NULL, layers, pin_off, NULL, out_base_bytes, out_cache_bytes
    );
}

static inline int pqoo_read_expert_into_slot(
    pqoo_read_fn rfn,
    void *io_ctx,
    const pqoo_layer_exp_t *L,
    uint32_t expert_id,
    uint8_t *slot,
    size_t *out_bytes_read
) {
    uint64_t e = (uint64_t)expert_id;
    if (pqoo_read_exact(rfn, io_ctx, L->gu_q_off + e * L->gu_q_stride, slot + L->gu_q_in_slot, L->gu_q_stride) != 0) return -1;
    if (pqoo_read_exact(rfn, io_ctx, L->gu_d_off + e * L->gu_d_stride, slot + L->gu_d_in_slot, L->gu_d_stride) != 0) return -2;
    if (pqoo_read_exact(rfn, io_ctx, L->dn_q_off + e * L->dn_q_stride, slot + L->dn_q_in_slot, L->dn_q_stride) != 0) return -3;
    if (pqoo_read_exact(rfn, io_ctx, L->dn_d_off + e * L->dn_d_stride, slot + L->dn_d_in_slot, L->dn_d_stride) != 0) return -4;
    if (out_bytes_read) {
        *out_bytes_read = L->gu_q_stride + L->gu_d_stride + L->dn_q_stride + L->dn_d_stride;
    }
    return 0;
}

static inline pqoo_expert_view_t pqoo_slot_to_view(const pqoo_layer_exp_t *L, const uint8_t *slot) {
    pqoo_expert_view_t v;
    v.gu_q = (const uint8_t *)(slot + L->gu_q_in_slot);
    v.gu_d = (const uint16_t *)(slot + L->gu_d_in_slot);
    v.dn_q = (const uint8_t *)(slot + L->dn_q_in_slot);
    v.dn_d = (const uint16_t *)(slot + L->dn_d_in_slot);
    return v;
}

static inline int pqoo_mount_paged_ram(
    pqoo_read_fn rfn,
    void *io_ctx,
    uint64_t file_size,
    void *base_ram,
    size_t base_ram_cap,
    void *cache_ram,
    size_t cache_ram_cap,
    uint32_t pin_per_layer,
    uint32_t n_lru_slots,
    pqoo_paged_t *out
) {
    if (!out || !base_ram || (!cache_ram && cache_ram_cap > 0u)) return -1;
    memset(out, 0, sizeof(*out));
    size_t need_base = 0u, need_cache = 0u;
    int rc = pqoo_inspect_paged_layout(
        rfn, io_ctx, file_size, pin_per_layer, n_lru_slots,
        &out->base_model.hdr, &out->base_end_offset, out->layers, out->pin_layer_off,
        &out->max_slot_bytes, &need_base, &need_cache
    );
    if (rc != 0) return rc;
    if (base_ram_cap < need_base || cache_ram_cap < need_cache) return -20;

    if (pqoo_read_exact(rfn, io_ctx, 0ULL, base_ram, (size_t)out->base_end_offset) != 0) return -21;
    out->base_model.base = (const uint8_t *)base_ram;
    out->base_model.size_bytes = (size_t)out->base_end_offset;
    out->base_model.vocab_keep_ids = (const int32_t *)(out->base_model.base + out->base_model.hdr.vocab_table_offset);
    out->base_model.descs = (const pqoo_tensor_desc_t *)(out->base_model.base + out->base_model.hdr.tensor_dir_offset);

    out->read_fn = rfn;
    out->io_ctx = io_ctx;
    out->file_size = file_size;
    out->pin_per_layer = pin_per_layer;
    out->n_lru_slots = n_lru_slots;

    size_t pin_total = need_cache - (size_t)n_lru_slots * out->max_slot_bytes;
    out->pin_slab = (uint8_t *)cache_ram;
    out->lru_slab = out->pin_slab + pin_total;

    for (uint32_t l = 0u; l < out->base_model.hdr.n_layers; ++l) {
        const pqoo_layer_exp_t *L = &out->layers[l];
        uint32_t pin_l = (pin_per_layer < L->n_experts) ? pin_per_layer : L->n_experts;
        for (uint32_t e = 0u; e < pin_l; ++e) {
            uint8_t *slot = out->pin_slab + out->pin_layer_off[l] + (size_t)e * L->slot_bytes;
            size_t nb = 0u;
            if (pqoo_read_expert_into_slot(rfn, io_ctx, L, e, slot, &nb) != 0) return -22;
            out->bytes_read += (uint64_t)nb;
        }
    }
    return 0;
}

static inline int pqoo_get_expert(
    pqoo_paged_t *p,
    uint32_t layer,
    uint32_t expert_id,
    pqoo_expert_view_t *out
) {
    if (!p || !out || layer >= p->base_model.hdr.n_layers) return -1;
    const pqoo_layer_exp_t *L = &p->layers[layer];
    if (expert_id >= L->n_experts) return -2;

    if (expert_id < p->pin_per_layer) {
        p->hits_pinned++;
        *out = pqoo_slot_to_view(L, p->pin_slab + p->pin_layer_off[layer] + (size_t)expert_id * L->slot_bytes);
        return 0;
    }

    for (uint32_t s = 0u; s < p->n_lru_slots; ++s) {
        if (p->lru_stamp[s] != 0ULL && p->lru_layer[s] == (uint16_t)layer && p->lru_exp[s] == (uint16_t)expert_id) {
            p->lru_stamp[s] = ++p->clock_tick;
            p->hits_lru++;
            *out = pqoo_slot_to_view(L, p->lru_slab + (size_t)s * p->max_slot_bytes);
            return 0;
        }
    }

    if (p->n_lru_slots == 0u) return -3;
    uint32_t victim = 0u;
    uint64_t best_stamp = p->lru_stamp[0];
    for (uint32_t s = 1u; s < p->n_lru_slots; ++s) {
        if (p->lru_stamp[s] < best_stamp) {
            best_stamp = p->lru_stamp[s];
            victim = s;
            if (best_stamp == 0ULL) break;
        }
    }

    uint8_t *slot = p->lru_slab + (size_t)victim * p->max_slot_bytes;
    size_t nb = 0u;
    if (pqoo_read_expert_into_slot(p->read_fn, p->io_ctx, L, expert_id, slot, &nb) != 0) return -4;
    p->lru_layer[victim] = (uint16_t)layer;
    p->lru_exp[victim] = (uint16_t)expert_id;
    p->lru_stamp[victim] = ++p->clock_tick;
    p->misses++;
    p->bytes_read += (uint64_t)nb;
    *out = pqoo_slot_to_view(L, slot);
    return 0;
}

#endif /* INKLING2_OO_LOADER_H */
