// FlashMap CUDA kernels — bucketed cuckoo hashing
//
// Replaces Robin Hood hashing. Architecture:
//   BUCKET_SIZE=4: 4 slots per bucket, 128 bytes per bucket (2 GPU cache lines).
//   Two independent hash functions:
//     h1 = bytes[0..8] as little-endian u64 (identity, zero-compute)
//     h2 = bytes[8..16] as little-endian u64 (independent bits for crypto keys)
//   num_buckets = capacity / BUCKET_SIZE (always power of 2)
//
// SoA memory layout (Struct of Arrays for coalesced GPU access):
//   keys:   capacity * key_size bytes
//   flags:  capacity * sizeof(u32)  (EMPTY=0, OCCUPIED=1, RESERVED=2)
//   values: capacity * value_size bytes
//
// Stash: 1024-entry overflow for cuckoo eviction chains that exceed MAX_BOUNCES.
//   d_stash_keys:   STASH_SIZE * key_size bytes
//   d_stash_values: STASH_SIZE * value_size bytes
//   d_stash_flags:  STASH_SIZE * sizeof(u32) (same flag encoding)
//   d_stash_count:  1 * sizeof(u32) (atomicAdd counter)
//
// Insert (1 thread per key):
//   Try bucket h1(key) % num_buckets — scan 4 slots, CAS EMPTY->RESERVED, write, set OCCUPIED.
//   Try bucket h2(key) % num_buckets — same.
//   Both full: evict from bucket1 slot (tid % 4), displaced key tries alternate bucket.
//   Max MAX_BOUNCES bounces. On exhaustion: write to stash via atomicAdd.
//
// Lookup (1 warp per key, warp-cooperative):
//   Lane 0 computes h1, h2, broadcasts both bucket base indices.
//   Lanes 0-3 check bucket1, lanes 4-7 check bucket2 (8 total active lanes).
//   __ballot_sync for match detection. Then linear stash scan if no match.
//   O(1) constant time.
//
// Remove: check both buckets + stash, CAS OCCUPIED->EMPTY (no tombstones needed).
//
// Flags: EMPTY=0, OCCUPIED=1, RESERVED=2 (no probe distance needed).

#define FLAG_EMPTY     0u
#define FLAG_OCCUPIED  1u
#define FLAG_RESERVED  2u

#define BUCKET_SIZE    4u
#define MAX_BOUNCES    10u
#define STASH_SIZE     1024u

#define FM_MAX_KV_SIZE 256u
#define WARP_SIZE 32u
#define FULL_WARP_MASK 0xFFFFFFFFu

// ============================================================================
// Hash functions
// ============================================================================

// h1: bytes[0..8] as little-endian u64 — identity hash, zero compute.
__device__ __forceinline__ unsigned long long fm_h1(
    const unsigned char* key, unsigned int key_size
) {
    unsigned long long h = 0;
    unsigned int n = key_size < 8u ? key_size : 8u;
    for (unsigned int i = 0; i < n; i++)
        h |= ((unsigned long long)key[i]) << (i * 8);
    return h;
}

// h2: bytes[8..16] as little-endian u64 — second independent hash.
__device__ __forceinline__ unsigned long long fm_h2(
    const unsigned char* key, unsigned int key_size
) {
    if (key_size <= 8u) {
        return fm_h1(key, key_size) ^ 0x9e3779b97f4a7c15ULL;
    }
    unsigned long long h = 0;
    unsigned int end = key_size < 16u ? key_size : 16u;
    for (unsigned int i = 8u; i < end; i++)
        h |= ((unsigned long long)key[i]) << ((i - 8u) * 8);
    return h;
}

// ============================================================================
// Key comparison
// ============================================================================

__device__ __forceinline__ bool fm_keys_equal(
    const unsigned char* a, const unsigned char* b, unsigned int key_size
) {
    if (key_size % 16 == 0) {
        const uint4* a16 = (const uint4*)a;
        const uint4* b16 = (const uint4*)b;
        for (unsigned int i = 0; i < key_size / 16; i++) {
            uint4 va = a16[i], vb = b16[i];
            if (va.x != vb.x || va.y != vb.y || va.z != vb.z || va.w != vb.w)
                return false;
        }
        return true;
    }
    if (key_size >= 8 && key_size % 8 == 0) {
        const unsigned long long* a8 = (const unsigned long long*)a;
        const unsigned long long* b8 = (const unsigned long long*)b;
        for (unsigned int i = 0; i < key_size / 8; i++) {
            if (a8[i] != b8[i]) return false;
        }
        return true;
    }
    if (key_size >= 4 && key_size % 4 == 0) {
        const unsigned int* a4 = (const unsigned int*)a;
        const unsigned int* b4 = (const unsigned int*)b;
        for (unsigned int i = 0; i < key_size / 4; i++) {
            if (a4[i] != b4[i]) return false;
        }
        return true;
    }
    for (unsigned int i = 0; i < key_size; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

// ============================================================================
// Copy helpers
// ============================================================================

__device__ __forceinline__ void fm_copy(
    unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ src,
    unsigned int n
) {
    if (n % 16 == 0) {
        for (unsigned int i = 0; i < n / 16; i++)
            ((uint4*)dst)[i] = ((const uint4*)src)[i];
    } else if (n % 4 == 0) {
        for (unsigned int i = 0; i < n / 4; i++)
            ((unsigned int*)dst)[i] = ((const unsigned int*)src)[i];
    } else {
        for (unsigned int i = 0; i < n; i++)
            dst[i] = src[i];
    }
}

__device__ __forceinline__ void fm_copy_ldg(
    unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ src,
    unsigned int n
) {
    if (n % 16 == 0) {
        for (unsigned int i = 0; i < n / 16; i++)
            ((uint4*)dst)[i] = __ldg(&((const uint4*)src)[i]);
    } else if (n % 4 == 0) {
        for (unsigned int i = 0; i < n / 4; i++)
            ((unsigned int*)dst)[i] = __ldg(&((const unsigned int*)src)[i]);
    } else {
        for (unsigned int i = 0; i < n; i++)
            dst[i] = __ldg(&src[i]);
    }
}

// ============================================================================
// Conditional compilation
// ============================================================================

#if !defined(COMPILE_INSERT) && !defined(COMPILE_QUERY)
#define COMPILE_INSERT
#define COMPILE_QUERY
#endif

// ============================================================================
#ifdef COMPILE_INSERT
// ============================================================================

extern "C" __global__ void flashmap_bulk_insert(
    unsigned char*       __restrict__ keys,
    unsigned int*        __restrict__ flags,
    unsigned char*       __restrict__ values,
    unsigned char*       __restrict__ stash_keys,
    unsigned int*        __restrict__ stash_flags,
    unsigned char*       __restrict__ stash_values,
    unsigned int*        __restrict__ stash_count,
    const unsigned char* __restrict__ in_keys,
    const unsigned char* __restrict__ in_values,
    unsigned long long num_buckets_mask,
    unsigned int key_size,
    unsigned int value_size,
    unsigned int num_ops,
    unsigned int* __restrict__ num_inserted
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_ops) return;

    unsigned char cur_key[FM_MAX_KV_SIZE];
    unsigned char cur_val[FM_MAX_KV_SIZE];
    fm_copy(cur_key, in_keys + (unsigned long long)tid * key_size, key_size);
    fm_copy(cur_val, in_values + (unsigned long long)tid * value_size, value_size);

    unsigned int bounces = 0u;

    for (;;) {
        unsigned long long h1 = fm_h1(cur_key, key_size) & num_buckets_mask;
        unsigned long long h2 = fm_h2(cur_key, key_size) & num_buckets_mask;
        if (h1 == h2) h2 = (h1 + 1u) & num_buckets_mask;

        // Try bucket1 (h1), then bucket2 (h2)
        for (unsigned int bsel = 0u; bsel < 2u; bsel++) {
            unsigned long long bucket_idx = (bsel == 0u) ? h1 : h2;
            unsigned long long base = bucket_idx * BUCKET_SIZE;

            for (unsigned int s = 0u; s < BUCKET_SIZE; s++) {
                unsigned long long slot = base + s;
                unsigned int f = flags[slot];

                if (f == FLAG_OCCUPIED) {
                    if (fm_keys_equal(keys + slot * key_size, cur_key, key_size)) {
                        fm_copy(values + slot * value_size, cur_val, value_size);
                        return;
                    }
                    continue;
                }

                if (f == FLAG_EMPTY) {
                    unsigned int old = atomicCAS(&flags[slot], FLAG_EMPTY, FLAG_RESERVED);
                    if (old == FLAG_EMPTY) {
                        fm_copy(keys + slot * key_size, cur_key, key_size);
                        fm_copy(values + slot * value_size, cur_val, value_size);
                        __threadfence();
                        flags[slot] = FLAG_OCCUPIED;
                        atomicAdd(num_inserted, 1u);
                        return;
                    }
                    // CAS failed — re-read and check
                    f = flags[slot];
                    if (f == FLAG_OCCUPIED &&
                        fm_keys_equal(keys + slot * key_size, cur_key, key_size)) {
                        fm_copy(values + slot * value_size, cur_val, value_size);
                        return;
                    }
                    continue;
                }
                // FLAG_RESERVED: skip
            }
        }

        // Both buckets full — evict from bucket1 at slot (tid % BUCKET_SIZE)
        if (bounces >= MAX_BOUNCES) {
            unsigned int stash_idx = atomicAdd(stash_count, 1u);
            if (stash_idx < STASH_SIZE) {
                unsigned int old = atomicCAS(&stash_flags[stash_idx], FLAG_EMPTY, FLAG_RESERVED);
                if (old == FLAG_EMPTY) {
                    fm_copy(stash_keys + (unsigned long long)stash_idx * key_size, cur_key, key_size);
                    fm_copy(stash_values + (unsigned long long)stash_idx * value_size, cur_val, value_size);
                    __threadfence();
                    stash_flags[stash_idx] = FLAG_OCCUPIED;
                    atomicAdd(num_inserted, 1u);
                }
            }
            return;
        }

        bounces++;

        // Evict from bucket1 at (tid % BUCKET_SIZE)
        unsigned long long evict_h1 = fm_h1(cur_key, key_size) & num_buckets_mask;
        unsigned long long evict_h2 = fm_h2(cur_key, key_size) & num_buckets_mask;
        if (evict_h1 == evict_h2) evict_h2 = (evict_h1 + 1u) & num_buckets_mask;

        unsigned long long evict_slot = evict_h1 * BUCKET_SIZE + (tid % BUCKET_SIZE);

        unsigned int old = atomicCAS(&flags[evict_slot], FLAG_OCCUPIED, FLAG_RESERVED);
        if (old != FLAG_OCCUPIED) {
            bounces--;
            continue;
        }

        unsigned char evict_key[FM_MAX_KV_SIZE];
        unsigned char evict_val[FM_MAX_KV_SIZE];
        fm_copy(evict_key, keys + evict_slot * key_size, key_size);
        fm_copy(evict_val, values + evict_slot * value_size, value_size);

        fm_copy(keys + evict_slot * key_size, cur_key, key_size);
        fm_copy(values + evict_slot * value_size, cur_val, value_size);
        __threadfence();
        flags[evict_slot] = FLAG_OCCUPIED;

        fm_copy(cur_key, evict_key, key_size);
        fm_copy(cur_val, evict_val, value_size);
        // Loop: displaced key will try both its buckets next iteration
    }
}

extern "C" __global__ void flashmap_clear(
    unsigned int* __restrict__ flags,
    unsigned long long capacity
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= capacity) return;
    flags[tid] = FLAG_EMPTY;
}

extern "C" __global__ void flashmap_clear_stash(
    unsigned int* __restrict__ stash_flags,
    unsigned int* __restrict__ stash_count
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= STASH_SIZE) return;
    stash_flags[tid] = FLAG_EMPTY;
    if (tid == 0) *stash_count = 0u;
}

extern "C" __global__ void flashmap_count(
    const unsigned int* __restrict__ flags,
    unsigned long long capacity,
    unsigned int* __restrict__ count
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= capacity) return;
    if (flags[tid] == FLAG_OCCUPIED)
        atomicAdd(count, 1u);
}

#endif // COMPILE_INSERT

// ============================================================================
#ifdef COMPILE_QUERY
// ============================================================================

extern "C" __global__ void flashmap_bulk_get(
    const unsigned char* __restrict__ keys,
    const unsigned int*  __restrict__ flags,
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ stash_keys,
    const unsigned int*  __restrict__ stash_flags,
    const unsigned char* __restrict__ stash_values,
    const unsigned int*  __restrict__ stash_count,
    const unsigned char* __restrict__ query_keys,
    unsigned char*       __restrict__ out_values,
    unsigned char*       __restrict__ out_found,
    unsigned long long num_buckets_mask,
    unsigned int key_size,
    unsigned int value_size,
    unsigned int num_queries
) {
    unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int warp_id = global_tid / WARP_SIZE;
    unsigned int lane = global_tid % WARP_SIZE;

    if (warp_id >= num_queries) return;

    const unsigned char* qk = query_keys + (unsigned long long)warp_id * key_size;

    unsigned long long base1 = 0, base2 = 0;
    if (lane == 0) {
        unsigned long long h1 = fm_h1(qk, key_size) & num_buckets_mask;
        unsigned long long h2 = fm_h2(qk, key_size) & num_buckets_mask;
        if (h1 == h2) h2 = (h1 + 1u) & num_buckets_mask;
        base1 = h1 * BUCKET_SIZE;
        base2 = h2 * BUCKET_SIZE;
    }
    base1 = __shfl_sync(FULL_WARP_MASK, base1, 0);
    base2 = __shfl_sync(FULL_WARP_MASK, base2, 0);

    unsigned int is_match = 0u;
    unsigned long long my_slot = 0;

    if (lane < BUCKET_SIZE) {
        my_slot = base1 + lane;
        unsigned int f = __ldg(&flags[my_slot]);
        if (f == FLAG_OCCUPIED) {
            is_match = fm_keys_equal(keys + my_slot * key_size, qk, key_size) ? 1u : 0u;
        }
    } else if (lane < 2u * BUCKET_SIZE) {
        my_slot = base2 + (lane - BUCKET_SIZE);
        unsigned int f = __ldg(&flags[my_slot]);
        if (f == FLAG_OCCUPIED) {
            is_match = fm_keys_equal(keys + my_slot * key_size, qk, key_size) ? 1u : 0u;
        }
    }

    unsigned int match_mask = __ballot_sync(FULL_WARP_MASK, is_match);

    if (match_mask != 0u) {
        unsigned int winner = __ffs(match_mask) - 1;
        if (lane == winner) {
            fm_copy_ldg(
                out_values + (unsigned long long)warp_id * value_size,
                values + my_slot * value_size,
                value_size
            );
            out_found[warp_id] = 1;
        }
        return;
    }

    // Stash scan
    unsigned int n_stash = __ldg(stash_count);
    if (n_stash > STASH_SIZE) n_stash = STASH_SIZE;

    for (unsigned int si = lane; si < n_stash; si += WARP_SIZE) {
        unsigned int f = __ldg(&stash_flags[si]);
        if (f == FLAG_OCCUPIED) {
            if (fm_keys_equal(stash_keys + (unsigned long long)si * key_size, qk, key_size)) {
                fm_copy_ldg(
                    out_values + (unsigned long long)warp_id * value_size,
                    stash_values + (unsigned long long)si * value_size,
                    value_size
                );
                out_found[warp_id] = 1;
                return;
            }
        }
    }

    if (lane == 0) {
        out_found[warp_id] = 0;
    }
}

extern "C" __global__ void flashmap_bulk_get_values_only(
    const unsigned char* __restrict__ keys,
    const unsigned int*  __restrict__ flags,
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ stash_keys,
    const unsigned int*  __restrict__ stash_flags,
    const unsigned char* __restrict__ stash_values,
    const unsigned int*  __restrict__ stash_count,
    const unsigned char* __restrict__ query_keys,
    unsigned char*       __restrict__ out_values,
    unsigned long long num_buckets_mask,
    unsigned int key_size,
    unsigned int value_size,
    unsigned int num_queries
) {
    unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int warp_id = global_tid / WARP_SIZE;
    unsigned int lane = global_tid % WARP_SIZE;

    if (warp_id >= num_queries) return;

    const unsigned char* qk = query_keys + (unsigned long long)warp_id * key_size;

    unsigned long long base1 = 0, base2 = 0;
    if (lane == 0) {
        unsigned long long h1 = fm_h1(qk, key_size) & num_buckets_mask;
        unsigned long long h2 = fm_h2(qk, key_size) & num_buckets_mask;
        if (h1 == h2) h2 = (h1 + 1u) & num_buckets_mask;
        base1 = h1 * BUCKET_SIZE;
        base2 = h2 * BUCKET_SIZE;
    }
    base1 = __shfl_sync(FULL_WARP_MASK, base1, 0);
    base2 = __shfl_sync(FULL_WARP_MASK, base2, 0);

    unsigned int is_match = 0u;
    unsigned long long my_slot = 0;

    if (lane < BUCKET_SIZE) {
        my_slot = base1 + lane;
        unsigned int f = __ldg(&flags[my_slot]);
        if (f == FLAG_OCCUPIED) {
            is_match = fm_keys_equal(keys + my_slot * key_size, qk, key_size) ? 1u : 0u;
        }
    } else if (lane < 2u * BUCKET_SIZE) {
        my_slot = base2 + (lane - BUCKET_SIZE);
        unsigned int f = __ldg(&flags[my_slot]);
        if (f == FLAG_OCCUPIED) {
            is_match = fm_keys_equal(keys + my_slot * key_size, qk, key_size) ? 1u : 0u;
        }
    }

    unsigned int match_mask = __ballot_sync(FULL_WARP_MASK, is_match);

    if (match_mask != 0u) {
        unsigned int winner = __ffs(match_mask) - 1;
        if (lane == winner) {
            fm_copy_ldg(
                out_values + (unsigned long long)warp_id * value_size,
                values + my_slot * value_size,
                value_size
            );
        }
        return;
    }

    unsigned int n_stash = __ldg(stash_count);
    if (n_stash > STASH_SIZE) n_stash = STASH_SIZE;

    for (unsigned int si = lane; si < n_stash; si += WARP_SIZE) {
        unsigned int f = __ldg(&stash_flags[si]);
        if (f == FLAG_OCCUPIED) {
            if (fm_keys_equal(stash_keys + (unsigned long long)si * key_size, qk, key_size)) {
                fm_copy_ldg(
                    out_values + (unsigned long long)warp_id * value_size,
                    stash_values + (unsigned long long)si * value_size,
                    value_size
                );
                return;
            }
        }
    }
}

extern "C" __global__ void flashmap_bulk_remove(
    const unsigned char* __restrict__ keys,
    unsigned int*        __restrict__ flags,
    unsigned char*       __restrict__ stash_keys,
    unsigned int*        __restrict__ stash_flags,
    const unsigned char* __restrict__ query_keys,
    const unsigned int*  __restrict__ stash_count,
    unsigned long long num_buckets_mask,
    unsigned int key_size,
    unsigned int num_ops,
    unsigned int* __restrict__ num_removed
) {
    unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int warp_id = global_tid / WARP_SIZE;
    unsigned int lane = global_tid % WARP_SIZE;

    if (warp_id >= num_ops) return;

    const unsigned char* qk = query_keys + (unsigned long long)warp_id * key_size;

    unsigned long long base1 = 0, base2 = 0;
    if (lane == 0) {
        unsigned long long h1 = fm_h1(qk, key_size) & num_buckets_mask;
        unsigned long long h2 = fm_h2(qk, key_size) & num_buckets_mask;
        if (h1 == h2) h2 = (h1 + 1u) & num_buckets_mask;
        base1 = h1 * BUCKET_SIZE;
        base2 = h2 * BUCKET_SIZE;
    }
    base1 = __shfl_sync(FULL_WARP_MASK, base1, 0);
    base2 = __shfl_sync(FULL_WARP_MASK, base2, 0);

    unsigned int is_match = 0u;
    unsigned long long my_slot = 0;

    if (lane < BUCKET_SIZE) {
        my_slot = base1 + lane;
        unsigned int f = flags[my_slot];
        if (f == FLAG_OCCUPIED) {
            is_match = fm_keys_equal(keys + my_slot * key_size, qk, key_size) ? 1u : 0u;
        }
    } else if (lane < 2u * BUCKET_SIZE) {
        my_slot = base2 + (lane - BUCKET_SIZE);
        unsigned int f = flags[my_slot];
        if (f == FLAG_OCCUPIED) {
            is_match = fm_keys_equal(keys + my_slot * key_size, qk, key_size) ? 1u : 0u;
        }
    }

    unsigned int match_mask = __ballot_sync(FULL_WARP_MASK, is_match);

    if (match_mask != 0u) {
        unsigned int winner = __ffs(match_mask) - 1;
        if (lane == winner) {
            unsigned int old = atomicCAS(&flags[my_slot], FLAG_OCCUPIED, FLAG_EMPTY);
            if (old == FLAG_OCCUPIED) {
                atomicAdd(num_removed, 1u);
            }
        }
        return;
    }

    unsigned int n_stash = __ldg(stash_count);
    if (n_stash > STASH_SIZE) n_stash = STASH_SIZE;

    for (unsigned int si = lane; si < n_stash; si += WARP_SIZE) {
        unsigned int f = stash_flags[si];
        if (f == FLAG_OCCUPIED) {
            if (fm_keys_equal(stash_keys + (unsigned long long)si * key_size, qk, key_size)) {
                unsigned int old = atomicCAS(&stash_flags[si], FLAG_OCCUPIED, FLAG_EMPTY);
                if (old == FLAG_OCCUPIED) {
                    atomicAdd(num_removed, 1u);
                }
                return;
            }
        }
    }
}

#endif // COMPILE_QUERY
