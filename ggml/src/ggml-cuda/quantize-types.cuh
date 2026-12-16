#pragma once

#include "common.cuh"

#include <climits>

template <ggml_type type>
struct ggml_cuda_type_traits;

template<>
struct ggml_cuda_type_traits<GGML_TYPE_F16> {
    static constexpr int qk = 1;
    static constexpr int qr = 1;
    static constexpr int bs = sizeof(ggml_half);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q1_0> {
    static constexpr int qk = QK1_0;
    static constexpr int qr = QR1_0;
    static constexpr int qi = QI1_0;
    static constexpr int bs = sizeof(block_q1_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_0> {
    static constexpr int qk = QK2_0;
    static constexpr int qr = QR2_0;
    static constexpr int qi = QI2_0;
    static constexpr int bs = sizeof(block_q2_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_0> {
    static constexpr int qk = QK4_0;
    static constexpr int qr = QR4_0;
    static constexpr int qi = QI4_0;
    static constexpr int bs = sizeof(block_q4_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_1> {
    static constexpr int qk = QK4_1;
    static constexpr int qr = QR4_1;
    static constexpr int qi = QI4_1;
    static constexpr int bs = sizeof(block_q4_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_0> {
    static constexpr int qk = QK5_0;
    static constexpr int qr = QR5_0;
    static constexpr int qi = QI5_0;
    static constexpr int bs = sizeof(block_q5_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_1> {
    static constexpr int qk = QK5_1;
    static constexpr int qr = QR5_1;
    static constexpr int qi = QI5_1;
    static constexpr int bs = sizeof(block_q5_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q8_0> {
    static constexpr int qk = QK8_0;
    static constexpr int qr = QR8_0;
    static constexpr int qi = QI8_0;
    static constexpr int bs = sizeof(block_q8_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_MXFP4> {
    static constexpr int qk = QK_MXFP4;
    static constexpr int qr = QR_MXFP4;
    static constexpr int qi = QI_MXFP4;
    static constexpr int bs = sizeof(block_mxfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_NVFP4> {
    static constexpr int qk = QK_NVFP4;
    static constexpr int qr = QR_NVFP4;
    static constexpr int qi = QI_NVFP4;
    static constexpr int bs = sizeof(block_nvfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_K;
    static constexpr int qi = QI2_K;
    static constexpr int bs = sizeof(block_q2_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q3_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_K;
    static constexpr int qi = QI3_K;
    static constexpr int bs = sizeof(block_q3_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_K;
    static constexpr int qi = QI4_K;
    static constexpr int bs = sizeof(block_q4_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR5_K;
    static constexpr int qi = QI5_K;
    static constexpr int bs = sizeof(block_q5_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q6_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR6_K;
    static constexpr int qi = QI6_K;
    static constexpr int bs = sizeof(block_q6_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XXS;
    static constexpr int qi = QI2_XXS;
    static constexpr int bs = sizeof(block_iq2_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XS;
    static constexpr int qi = QI2_XS;
    static constexpr int bs = sizeof(block_iq2_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_S;
    static constexpr int qi = QI2_S;
    static constexpr int bs = sizeof(block_iq2_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_XXS;
    static constexpr int qi = QI3_XXS;
    static constexpr int bs = sizeof(block_iq3_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_S;
    static constexpr int qi = QI1_S;
    static constexpr int bs = sizeof(block_iq1_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_M> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_M;
    static constexpr int qi = QI1_M;
    static constexpr int bs = sizeof(block_iq1_m);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_NL> {
    static constexpr int qk = QK4_NL;
    static constexpr int qr = QR4_NL;
    static constexpr int qi = QI4_NL;
    static constexpr int bs = sizeof(block_iq4_nl);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_XS;
    static constexpr int qi = QI4_XS;
    static constexpr int bs = sizeof(block_iq4_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_S;
    static constexpr int qi = QI3_S;
    static constexpr int bs = sizeof(block_iq3_s);
};

enum mmq_q8_1_ds_layout {
    MMQ_Q8_1_DS_LAYOUT_D4,
    MMQ_Q8_1_DS_LAYOUT_DS4,
    MMQ_Q8_1_DS_LAYOUT_D2S6,
};

static constexpr int QK8_1_MMQ  = 4*QK8_1;
static constexpr int QK_FP4_MMQ = 2*QK8_1_MMQ;

struct block_q8_1_mmq {
    // The y float data is converted to a data layout that can simply be copied to shared memory as a contiguous block.
    // The y float data is first grouped as blocks of 128 values.
    // These blocks are then treated as individual data values and transposed.
    //
    // To avoid shared memory bank conflicts each block is padded with 16 bytes.
    // This padding is also used to store block scales/partial sums.
    // The scales multiplied with the quantized data are equal to the unquantized values.
    // The partial sums are obtained by summing up a subgroup of the contained values (prior to quantization)
    //     and are only needed for performance reasons.
    //
    // The exact data stored depends on the x data type.
    union {
        float d4[4];    // 1 32 bit scale per 32 values, stored as d0,d1,d2,d3
        half2 ds4[4];   // 1 16 bit scale + 1 16 bit partial sum per 32 values, stored as d0,s0,d1,s1,d2,s2,d3,s3
        half  d2s6[8];  // 1 16 bit scale per 64 values + 1 16 bit partial sum per 16 values for the first 96 values,
                        //     stored as d0,d1,s1,s2,s3,s4,s5
    };
    int8_t qs[QK8_1_MMQ];
};

// this struct is used for fp4 data types (currently only used for Blackwell)
// mxfp4 has block size 32, each int32 of d4 contains 2 e8m0 scales in the lower 16 bits
// nvfp4 has block size 16, each int32 of d4 contains 4 ue4m3 scales
struct block_fp4_mmq {
    uint32_t d4[4];
    int8_t   qs[QK_FP4_MMQ / 2];
};

static_assert(sizeof(block_q8_1_mmq) == QK8_1_MMQ + 4*sizeof(half2), "Unexpected block_q8_1_mmq size");
static_assert(sizeof(block_q8_1_mmq) == 4*sizeof(block_q8_1),      "Unexpected block_q8_1_mmq size");
static_assert(sizeof(block_fp4_mmq)  == sizeof(block_q8_1_mmq),    "Unexpected block_fp4_mmq size");

// Blackwell 128x4 (512-byte atom, 32x4x4 swizzled) scale factor offset.
static __host__ __device__ __forceinline__ int64_t ggml_cuda_blockscaled_scale_offset(
        int row, int scale_block, int scale_blocks_padded) {
    const int inner_k = scale_block & 3;
    const int inner_m = (row & 127) >> 5;
    const int outer_m = row & 31;
    const int k_tile  = scale_block >> 2;
    const int m_tile  = row >> 7;
    return (int64_t(m_tile) * (scale_blocks_padded >> 2) + k_tile) * 512 +
        (outer_m << 4) + (inner_m << 2) + inner_k;
}

static __host__ __device__ __forceinline__ uint32_t ggml_cuda_fp4_compact_nibbles_4(uint32_t x) {
    x &= 0x0F0F0F0Fu;
    x = (x | (x >> 4)) & 0x00FF00FFu;
    x = (x | (x >> 8)) & 0x0000FFFFu;
    return x;
}

static __host__ __device__ __forceinline__ uint32_t ggml_cuda_fp4_expand_nibbles_4(uint32_t u16) {
    u16 &= 0x0000FFFFu;
    u16 = (u16 | (u16 << 8)) & 0x00FF00FFu;
    u16 = (u16 | (u16 << 4)) & 0x0F0F0F0Fu;
    return u16;
}

// Convert 16 FP4 elements (8 bytes) between ggml split-8 order (j, j+8) and linear order (2j, 2j+1).
static __host__ __device__ __forceinline__ void ggml_cuda_nvfp4_ggml_to_linear_subblock(
        const uint8_t * src, uint8_t * dst) {
    uint32_t s_lo, s_hi;
    memcpy(&s_lo, src + 0, sizeof(uint32_t));
    memcpy(&s_hi, src + 4, sizeof(uint32_t));
    const uint32_t lin_lo = ggml_cuda_fp4_compact_nibbles_4(s_lo) | (ggml_cuda_fp4_compact_nibbles_4(s_hi) << 16);
    const uint32_t lin_hi = ggml_cuda_fp4_compact_nibbles_4(s_lo >> 4) | (ggml_cuda_fp4_compact_nibbles_4(s_hi >> 4) << 16);
    memcpy(dst + 0, &lin_lo, sizeof(uint32_t));
    memcpy(dst + 4, &lin_hi, sizeof(uint32_t));
}

static __host__ __device__ __forceinline__ void ggml_cuda_nvfp4_linear_to_ggml_subblock(
        const uint8_t * src, uint8_t * dst) {
    uint32_t lin_lo, lin_hi;
    memcpy(&lin_lo, src + 0, sizeof(uint32_t));
    memcpy(&lin_hi, src + 4, sizeof(uint32_t));
    const uint32_t s_lo = ggml_cuda_fp4_expand_nibbles_4(lin_lo) | (ggml_cuda_fp4_expand_nibbles_4(lin_hi) << 4);
    const uint32_t s_hi = ggml_cuda_fp4_expand_nibbles_4(lin_lo >> 16) | (ggml_cuda_fp4_expand_nibbles_4(lin_hi >> 16) << 4);
    memcpy(dst + 0, &s_lo, sizeof(uint32_t));
    memcpy(dst + 4, &s_hi, sizeof(uint32_t));
}

// Convert 32 FP4 elements (16 bytes) between ggml split-16 order (j, j+16) and linear order (2j, 2j+1).
static __host__ __device__ __forceinline__ void ggml_cuda_mxfp4_ggml_to_linear_block(
        const uint8_t * src, uint8_t * dst) {
    uint32_t s0, s1, s2, s3;
    memcpy(&s0, src +  0, sizeof(uint32_t));
    memcpy(&s1, src +  4, sizeof(uint32_t));
    memcpy(&s2, src +  8, sizeof(uint32_t));
    memcpy(&s3, src + 12, sizeof(uint32_t));
    const uint32_t lin0 = ggml_cuda_fp4_compact_nibbles_4(s0) | (ggml_cuda_fp4_compact_nibbles_4(s1) << 16);
    const uint32_t lin1 = ggml_cuda_fp4_compact_nibbles_4(s2) | (ggml_cuda_fp4_compact_nibbles_4(s3) << 16);
    const uint32_t lin2 = ggml_cuda_fp4_compact_nibbles_4(s0 >> 4) | (ggml_cuda_fp4_compact_nibbles_4(s1 >> 4) << 16);
    const uint32_t lin3 = ggml_cuda_fp4_compact_nibbles_4(s2 >> 4) | (ggml_cuda_fp4_compact_nibbles_4(s3 >> 4) << 16);
    memcpy(dst +  0, &lin0, sizeof(uint32_t));
    memcpy(dst +  4, &lin1, sizeof(uint32_t));
    memcpy(dst +  8, &lin2, sizeof(uint32_t));
    memcpy(dst + 12, &lin3, sizeof(uint32_t));
}

static __host__ __device__ __forceinline__ void ggml_cuda_mxfp4_linear_to_ggml_block(
        const uint8_t * src, uint8_t * dst) {
    uint32_t lin0, lin1, lin2, lin3;
    memcpy(&lin0, src +  0, sizeof(uint32_t));
    memcpy(&lin1, src +  4, sizeof(uint32_t));
    memcpy(&lin2, src +  8, sizeof(uint32_t));
    memcpy(&lin3, src + 12, sizeof(uint32_t));
    const uint32_t s0 = ggml_cuda_fp4_expand_nibbles_4(lin0) | (ggml_cuda_fp4_expand_nibbles_4(lin2) << 4);
    const uint32_t s1 = ggml_cuda_fp4_expand_nibbles_4(lin0 >> 16) | (ggml_cuda_fp4_expand_nibbles_4(lin2 >> 16) << 4);
    const uint32_t s2 = ggml_cuda_fp4_expand_nibbles_4(lin1) | (ggml_cuda_fp4_expand_nibbles_4(lin3) << 4);
    const uint32_t s3 = ggml_cuda_fp4_expand_nibbles_4(lin1 >> 16) | (ggml_cuda_fp4_expand_nibbles_4(lin3 >> 16) << 4);
    memcpy(dst +  0, &s0, sizeof(uint32_t));
    memcpy(dst +  4, &s1, sizeof(uint32_t));
    memcpy(dst +  8, &s2, sizeof(uint32_t));
    memcpy(dst + 12, &s3, sizeof(uint32_t));
}

// Expert-major (2D slice self-contained) layout: each slice holds 128B-aligned values followed by 128x4 tiled scales.
struct ggml_cuda_blockscaled_layout {
    ggml_type       type                = GGML_TYPE_COUNT;
    const char *    values              = nullptr;
    const uint8_t * scales              = nullptr;
    int             k                   = 0;
    int             k_padded            = 0;
    int             rows                = 0;
    int             slices              = 0;
    int             first_slice         = 0;
    int             k_blocks            = 0;
    int             scale_blocks_padded = 0;
    size_t          row_bytes_values    = 0;
    size_t          offset_scales_slice = 0;
    size_t          slice_stride        = 0;
    size_t          size_allocation     = 0;
    bool            has_padding         = false;

    __host__ __device__ const uint8_t * slice_values(int slice) const {
        return reinterpret_cast<const uint8_t *>(values) + size_t(slice) * slice_stride;
    }

    __host__ __device__ const uint8_t * slice_scales(int slice) const {
        return scales + size_t(slice) * slice_stride;
    }
};

static inline bool ggml_cuda_blockscaled_layout_init(
        const ggml_tensor * tensor, ggml_cuda_blockscaled_layout & layout) {
    const ggml_tensor * root = ggml_cuda_repack_root(tensor);
    if (!tensor || !root) {
        return false;
    }

    int group_size = 0;
    if (root->type == GGML_TYPE_NVFP4) {
        group_size = QK_NVFP4_SUB;
    } else if (root->type == GGML_TYPE_MXFP4) {
        group_size = QK_MXFP4;
    } else {
        return false;
    }

    const int64_t blck_size = ggml_blck_size(root->type);
    if (root->ne[3] != 1 || root->ne[2] < 1 || root->ne[2] > 4096 ||
        root->ne[0] <= 0 || root->ne[0] > INT_MAX - MATRIX_ROW_PADDING || root->ne[0] % blck_size != 0 ||
        root->ne[1] <= 0 || root->ne[1] > INT_MAX - 128 || !ggml_is_contiguous(root)) {
        return false;
    }

    int first_slice = 0;
    int slices      = int(root->ne[2]);
    if (tensor != root) {
        if (!ggml_cuda_is_repacked(root) || tensor->type != root->type ||
            tensor->ne[0] != root->ne[0] || tensor->ne[1] != root->ne[1] ||
            tensor->ne[2] < 1 || tensor->ne[3] != 1 ||
            tensor->nb[0] != root->nb[0] || tensor->nb[1] != root->nb[1] ||
            (tensor->ne[2] > 1 && tensor->nb[2] != root->nb[2]) || root->nb[2] == 0) {
            return false;
        }

        size_t total_offs = 0;
        for (const ggml_tensor * cur = tensor; cur && cur->view_src; cur = cur->view_src) {
            if (cur->view_offs > SIZE_MAX - total_offs) {
                return false;
            }
            total_offs += cur->view_offs;
        }
        if (total_offs == 0 && tensor->data != nullptr && root->data != nullptr) {
            const uintptr_t data_addr = reinterpret_cast<uintptr_t>(tensor->data);
            const uintptr_t root_addr = reinterpret_cast<uintptr_t>(root->data);
            if (data_addr < root_addr) {
                return false;
            }
            total_offs = size_t(data_addr - root_addr);
        }
        if (total_offs > ggml_nbytes(root) || total_offs % root->nb[2] != 0) {
            return false;
        }
        const size_t slice_idx = total_offs / root->nb[2];
        if (slice_idx > size_t(root->ne[2]) || size_t(tensor->ne[2]) > size_t(root->ne[2]) - slice_idx) {
            return false;
        }
        first_slice = int(slice_idx);
        slices      = int(tensor->ne[2]);
    }

    const int k                   = int(root->ne[0]);
    const int k_padded            = GGML_PAD(k, 256);
    const int rows                = int(root->ne[1]);
    const int rows_padded         = GGML_PAD(rows, 128);
    const int k_blocks            = k / int(blck_size);
    const int scale_blocks_padded = k_padded / group_size;

    const size_t row_bytes_values = size_t(k_padded) / 2;
    if (row_bytes_values == 0 || size_t(rows) > (SIZE_MAX - 256) / row_bytes_values) {
        return false;
    }
    const size_t size_values_slice   = size_t(rows) * row_bytes_values;
    const size_t offset_scales_slice = GGML_PAD(size_values_slice, size_t(128));

    if (size_t(rows_padded) > (SIZE_MAX - 256) / size_t(scale_blocks_padded)) {
        return false;
    }
    const size_t size_scales_slice = size_t(rows_padded) * size_t(scale_blocks_padded);
    if (size_scales_slice > SIZE_MAX - 256 - offset_scales_slice) {
        return false;
    }
    const size_t slice_stride = GGML_PAD(offset_scales_slice + size_scales_slice, size_t(128));
    if (slice_stride > SIZE_MAX / size_t(slices)) {
        return false;
    }

    layout.type                = root->type;
    layout.k                   = k;
    layout.k_padded            = k_padded;
    layout.rows                = rows;
    layout.slices              = slices;
    layout.first_slice         = first_slice;
    layout.k_blocks            = k_blocks;
    layout.scale_blocks_padded = scale_blocks_padded;
    layout.row_bytes_values    = row_bytes_values;
    layout.offset_scales_slice = offset_scales_slice;
    layout.slice_stride        = slice_stride;
    layout.size_allocation     = size_t(slices) * slice_stride;
    layout.has_padding         = k_padded != k || rows_padded != rows ||
        offset_scales_slice != size_values_slice || slice_stride != offset_scales_slice + size_scales_slice;
    if (root->data != nullptr) {
        const uint8_t * base = static_cast<const uint8_t *>(root->data) + size_t(first_slice) * slice_stride;
        layout.values = reinterpret_cast<const char *>(base);
        layout.scales = base + offset_scales_slice;
    }
    return true;
}
