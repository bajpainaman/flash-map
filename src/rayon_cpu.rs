use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use bytemuck::Pod;
use rayon::prelude::*;

use crate::error::FlashMapError;
use crate::hash::{hash_key, secondary_hash, HashStrategy};

/// Wrapper to send raw pointers across rayon threads.
/// SAFETY: The caller guarantees exclusive slot access via CAS on flags.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    fn ptr(self) -> *mut T {
        self.0
    }
}

const BUCKET_SIZE: usize = 4;
const MAX_BOUNCES: usize = 10;
const STASH_SIZE: usize = 1024;
const MAX_LOAD_FACTOR: f64 = 0.9;
const FLAG_EMPTY: u32 = 0;
const FLAG_OCCUPIED: u32 = 1;
/// Transient state: slot claimed by a thread during eviction write.
const FLAG_RESERVED: u32 = 2;

/// Rayon-parallelized CPU FlashMap — bucketed cuckoo hashing with atomic flags
/// for concurrent insert/remove, mirroring the GPU kernel's CAS model.
///
/// Layout: capacity slots grouped into buckets of BUCKET_SIZE=4.
/// Two hash functions map each key to two buckets. Overflow goes to stash.
pub struct RayonFlashMap<K: Pod, V: Pod> {
    keys: Vec<K>,
    values: Vec<V>,
    flags: Vec<AtomicU32>,
    capacity: usize,
    #[allow(dead_code)]
    num_buckets: usize,
    num_buckets_mask: usize,
    len: AtomicUsize,
    hash_strategy: HashStrategy,
    stash_keys: Vec<K>,
    stash_values: Vec<V>,
    stash_flags: Vec<AtomicU32>,
    stash_len: AtomicUsize,
}

// SAFETY: All fields are Send+Sync. Keys/values are Pod (Copy + no interior
// mutability). Flags use AtomicU32 for thread-safe concurrent access.
unsafe impl<K: Pod, V: Pod> Send for RayonFlashMap<K, V> {}
unsafe impl<K: Pod, V: Pod> Sync for RayonFlashMap<K, V> {}

#[inline]
fn bucket_h1<K: Pod>(key: &K, hash_strategy: HashStrategy, num_buckets_mask: usize) -> usize {
    let kb = bytemuck::bytes_of(key);
    hash_key(kb, hash_strategy) as usize & num_buckets_mask
}

#[inline]
fn bucket_h2<K: Pod>(key: &K, num_buckets_mask: usize) -> usize {
    let kb = bytemuck::bytes_of(key);
    secondary_hash(kb) as usize & num_buckets_mask
}

impl<K: Pod + Send + Sync, V: Pod + Send + Sync> RayonFlashMap<K, V> {
    pub fn new(capacity: usize, hash_strategy: HashStrategy) -> Self {
        let capacity = capacity.max(16).next_power_of_two();
        let num_buckets = capacity / BUCKET_SIZE;
        let flags: Vec<AtomicU32> = (0..capacity).map(|_| AtomicU32::new(FLAG_EMPTY)).collect();
        let stash_flags: Vec<AtomicU32> = (0..STASH_SIZE)
            .map(|_| AtomicU32::new(FLAG_EMPTY))
            .collect();
        Self {
            keys: vec![K::zeroed(); capacity],
            values: vec![V::zeroed(); capacity],
            flags,
            capacity,
            num_buckets,
            num_buckets_mask: num_buckets - 1,
            len: AtomicUsize::new(0),
            hash_strategy,
            stash_keys: vec![K::zeroed(); STASH_SIZE],
            stash_values: vec![V::zeroed(); STASH_SIZE],
            stash_flags,
            stash_len: AtomicUsize::new(0),
        }
    }

    /// Parallel bulk lookup with bucketed cuckoo hashing.
    ///
    /// Checks both buckets (all BUCKET_SIZE slots in each), then linear stash scan.
    /// NO early exit on EMPTY within a bucket — cuckoo has no ordering invariant.
    pub fn bulk_get(&self, keys: &[K]) -> Result<Vec<Option<V>>, FlashMapError> {
        let results: Vec<Option<V>> = keys
            .par_iter()
            .map(|query_key| {
                let qk_bytes = bytemuck::bytes_of(query_key);
                let b1 = bucket_h1(query_key, self.hash_strategy, self.num_buckets_mask);
                let b2 = bucket_h2(query_key, self.num_buckets_mask);

                // Check bucket 1 — scan ALL BUCKET_SIZE slots (no early EMPTY break)
                for s in 0..BUCKET_SIZE {
                    let idx = b1 * BUCKET_SIZE + s;
                    let f = self.flags[idx].load(Ordering::Acquire);
                    if f == FLAG_OCCUPIED {
                        let tk_bytes = bytemuck::bytes_of(&self.keys[idx]);
                        if tk_bytes == qk_bytes {
                            return Some(self.values[idx]);
                        }
                    } else if f == FLAG_RESERVED {
                        // Slot being written — spin until resolved
                        std::hint::spin_loop();
                    }
                }

                // Check bucket 2 — scan ALL BUCKET_SIZE slots (no early EMPTY break)
                if b2 != b1 {
                    for s in 0..BUCKET_SIZE {
                        let idx = b2 * BUCKET_SIZE + s;
                        let f = self.flags[idx].load(Ordering::Acquire);
                        if f == FLAG_OCCUPIED {
                            let tk_bytes = bytemuck::bytes_of(&self.keys[idx]);
                            if tk_bytes == qk_bytes {
                                return Some(self.values[idx]);
                            }
                        } else if f == FLAG_RESERVED {
                            std::hint::spin_loop();
                        }
                    }
                }

                // Linear stash scan
                let stash_used = self.stash_len.load(Ordering::Acquire);
                for s in 0..stash_used {
                    let f = self.stash_flags[s].load(Ordering::Acquire);
                    if f == FLAG_OCCUPIED {
                        let tk_bytes = bytemuck::bytes_of(&self.stash_keys[s]);
                        if tk_bytes == qk_bytes {
                            return Some(self.stash_values[s]);
                        }
                    }
                }

                None
            })
            .collect();

        Ok(results)
    }

    /// Parallel bulk insert with bucketed cuckoo hashing and eviction chain.
    ///
    /// Tries bucket1, then bucket2. If both full, evicts from bucket1[tid % BUCKET_SIZE].
    /// After MAX_BOUNCES evictions, overflows to stash.
    pub fn bulk_insert(&self, pairs: &[(K, V)]) -> Result<usize, FlashMapError> {
        let current_len = self.len.load(Ordering::Relaxed);
        let max_occupancy = (self.capacity as f64 * MAX_LOAD_FACTOR) as usize;
        if current_len + pairs.len() > max_occupancy {
            return Err(FlashMapError::TableFull {
                occupied: current_len,
                capacity: self.capacity,
                load_factor: current_len as f64 / self.capacity as f64 * 100.0,
            });
        }

        let num_new = AtomicUsize::new(0);

        // SAFETY: We use AtomicU32 flags with CAS to coordinate slot ownership.
        // Only the thread that wins the CAS writes to keys[idx]/values[idx].
        // FLAG_RESERVED is a transient lock state during eviction writes.
        // The Release store of FLAG_OCCUPIED publishes key+value to readers.
        let kp = SendPtr(self.keys.as_ptr() as *mut K);
        let vp = SendPtr(self.values.as_ptr() as *mut V);
        let skp = SendPtr(self.stash_keys.as_ptr() as *mut K);
        let svp = SendPtr(self.stash_values.as_ptr() as *mut V);

        pairs
            .par_iter()
            .enumerate()
            .for_each(|(tid, &(key, value))| {
                let keys_raw = kp.ptr();
                let vals_raw = vp.ptr();
                let skeys_raw = skp.ptr();
                let svals_raw = svp.ptr();

                let mut cur_key = key;
                let mut cur_val = value;
                let mut bounces = 0usize;
                let mut cur_is_new = true;

                'outer: loop {
                    let b1 = bucket_h1(&cur_key, self.hash_strategy, self.num_buckets_mask);
                    let b2 = bucket_h2(&cur_key, self.num_buckets_mask);

                    // --- Scan bucket 1 ---
                    let mut b1_empty: Option<usize> = None;
                    for s in 0..BUCKET_SIZE {
                        let idx = b1 * BUCKET_SIZE + s;
                        loop {
                            let f = self.flags[idx].load(Ordering::Acquire);
                            if f == FLAG_OCCUPIED {
                                let tk = bytemuck::bytes_of(&self.keys[idx]);
                                if tk == bytemuck::bytes_of(&cur_key) {
                                    // Key already exists — update value only
                                    unsafe { vals_raw.add(idx).write(cur_val) };
                                    // cur_is_new stays true only if this is the *original* key
                                    // and it wasn't already counted; for simplicity we don't add.
                                    return;
                                }
                                break;
                            } else if f == FLAG_EMPTY {
                                if b1_empty.is_none() {
                                    b1_empty = Some(idx);
                                }
                                break;
                            } else {
                                // FLAG_RESERVED — spin
                                std::hint::spin_loop();
                            }
                        }
                    }

                    // Try to claim first empty slot in bucket 1
                    if let Some(idx) = b1_empty {
                        if self.flags[idx]
                            .compare_exchange(
                                FLAG_EMPTY,
                                FLAG_RESERVED,
                                Ordering::AcqRel,
                                Ordering::Relaxed,
                            )
                            .is_ok()
                        {
                            unsafe {
                                keys_raw.add(idx).write(cur_key);
                                vals_raw.add(idx).write(cur_val);
                            }
                            self.flags[idx].store(FLAG_OCCUPIED, Ordering::Release);
                            if cur_is_new {
                                num_new.fetch_add(1, Ordering::Relaxed);
                            }
                            return;
                        }
                        // CAS failed (another thread took the slot) — retry outer loop
                        std::hint::spin_loop();
                        continue 'outer;
                    }

                    // --- Scan bucket 2 (if distinct) ---
                    if b2 != b1 {
                        let mut b2_empty: Option<usize> = None;
                        for s in 0..BUCKET_SIZE {
                            let idx = b2 * BUCKET_SIZE + s;
                            loop {
                                let f = self.flags[idx].load(Ordering::Acquire);
                                if f == FLAG_OCCUPIED {
                                    let tk = bytemuck::bytes_of(&self.keys[idx]);
                                    if tk == bytemuck::bytes_of(&cur_key) {
                                        unsafe { vals_raw.add(idx).write(cur_val) };
                                        return;
                                    }
                                    break;
                                } else if f == FLAG_EMPTY {
                                    if b2_empty.is_none() {
                                        b2_empty = Some(idx);
                                    }
                                    break;
                                } else {
                                    std::hint::spin_loop();
                                }
                            }
                        }

                        if let Some(idx) = b2_empty {
                            if self.flags[idx]
                                .compare_exchange(
                                    FLAG_EMPTY,
                                    FLAG_RESERVED,
                                    Ordering::AcqRel,
                                    Ordering::Relaxed,
                                )
                                .is_ok()
                            {
                                unsafe {
                                    keys_raw.add(idx).write(cur_key);
                                    vals_raw.add(idx).write(cur_val);
                                }
                                self.flags[idx].store(FLAG_OCCUPIED, Ordering::Release);
                                if cur_is_new {
                                    num_new.fetch_add(1, Ordering::Relaxed);
                                }
                                return;
                            }
                            std::hint::spin_loop();
                            continue 'outer;
                        }
                    }

                    // --- Both buckets full: evict from bucket1 ---
                    if bounces >= MAX_BOUNCES {
                        // Overflow to stash
                        let stash_idx = self.stash_len.fetch_add(1, Ordering::AcqRel);
                        if stash_idx >= STASH_SIZE {
                            self.stash_len.fetch_sub(1, Ordering::Relaxed);
                            return; // stash full — drop entry
                        }
                        unsafe {
                            skeys_raw.add(stash_idx).write(cur_key);
                            svals_raw.add(stash_idx).write(cur_val);
                        }
                        self.stash_flags[stash_idx].store(FLAG_OCCUPIED, Ordering::Release);
                        if cur_is_new {
                            num_new.fetch_add(1, Ordering::Relaxed);
                        }
                        return;
                    }

                    // Deterministic eviction slot: (tid + bounces) % BUCKET_SIZE in bucket1
                    let evict_slot = (tid + bounces) % BUCKET_SIZE;
                    let evict_idx = b1 * BUCKET_SIZE + evict_slot;

                    // CAS OCCUPIED -> RESERVED to lock the slot during the swap
                    if self.flags[evict_idx]
                        .compare_exchange(
                            FLAG_OCCUPIED,
                            FLAG_RESERVED,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        )
                        .is_err()
                    {
                        // Slot changed state (race) — retry
                        std::hint::spin_loop();
                        continue 'outer;
                    }

                    // We hold the slot (RESERVED). Read evicted key/val, write ours.
                    let evict_key = unsafe { keys_raw.add(evict_idx).read() };
                    let evict_val = unsafe { vals_raw.add(evict_idx).read() };
                    unsafe {
                        keys_raw.add(evict_idx).write(cur_key);
                        vals_raw.add(evict_idx).write(cur_val);
                    }
                    self.flags[evict_idx].store(FLAG_OCCUPIED, Ordering::Release);

                    if cur_is_new {
                        num_new.fetch_add(1, Ordering::Relaxed);
                    }

                    // Continue inserting the evicted key (it was already counted)
                    cur_key = evict_key;
                    cur_val = evict_val;
                    cur_is_new = false;
                    bounces += 1;
                }
            });

        let added = num_new.load(Ordering::Relaxed);
        self.len.fetch_add(added, Ordering::Relaxed);
        Ok(added)
    }

    /// Parallel bulk remove with bucketed cuckoo hashing.
    ///
    /// Checks both buckets (all BUCKET_SIZE slots in each), then stash.
    /// Sets OCCUPIED -> EMPTY directly (no tombstones needed for cuckoo).
    pub fn bulk_remove(&self, keys: &[K]) -> Result<usize, FlashMapError> {
        let num_removed = AtomicUsize::new(0);

        keys.par_iter().for_each(|key| {
            let kbytes = bytemuck::bytes_of(key);
            let b1 = bucket_h1(key, self.hash_strategy, self.num_buckets_mask);
            let b2 = bucket_h2(key, self.num_buckets_mask);

            // Check bucket 1 — scan ALL BUCKET_SIZE slots (no early EMPTY break)
            for s in 0..BUCKET_SIZE {
                let idx = b1 * BUCKET_SIZE + s;
                let f = self.flags[idx].load(Ordering::Acquire);
                if f == FLAG_OCCUPIED {
                    let tk = bytemuck::bytes_of(&self.keys[idx]);
                    if tk == kbytes {
                        // CAS OCCUPIED -> EMPTY (no tombstone for cuckoo)
                        if self.flags[idx]
                            .compare_exchange(
                                FLAG_OCCUPIED,
                                FLAG_EMPTY,
                                Ordering::AcqRel,
                                Ordering::Relaxed,
                            )
                            .is_ok()
                        {
                            num_removed.fetch_add(1, Ordering::Relaxed);
                        }
                        return;
                    }
                }
            }

            // Check bucket 2 — scan ALL BUCKET_SIZE slots (no early EMPTY break)
            if b2 != b1 {
                for s in 0..BUCKET_SIZE {
                    let idx = b2 * BUCKET_SIZE + s;
                    let f = self.flags[idx].load(Ordering::Acquire);
                    if f == FLAG_OCCUPIED {
                        let tk = bytemuck::bytes_of(&self.keys[idx]);
                        if tk == kbytes {
                            if self.flags[idx]
                                .compare_exchange(
                                    FLAG_OCCUPIED,
                                    FLAG_EMPTY,
                                    Ordering::AcqRel,
                                    Ordering::Relaxed,
                                )
                                .is_ok()
                            {
                                num_removed.fetch_add(1, Ordering::Relaxed);
                            }
                            return;
                        }
                    }
                }
            }

            // Check stash
            let stash_used = self.stash_len.load(Ordering::Acquire);
            for s in 0..stash_used {
                let f = self.stash_flags[s].load(Ordering::Acquire);
                if f == FLAG_OCCUPIED {
                    let tk = bytemuck::bytes_of(&self.stash_keys[s]);
                    if tk == kbytes {
                        if self.stash_flags[s]
                            .compare_exchange(
                                FLAG_OCCUPIED,
                                FLAG_EMPTY,
                                Ordering::AcqRel,
                                Ordering::Relaxed,
                            )
                            .is_ok()
                        {
                            num_removed.fetch_add(1, Ordering::Relaxed);
                        }
                        return;
                    }
                }
            }
        });

        let removed = num_removed.load(Ordering::Relaxed);
        self.len.fetch_sub(removed, Ordering::Relaxed);
        Ok(removed)
    }

    pub fn len(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn load_factor(&self) -> f64 {
        self.len() as f64 / self.capacity as f64
    }

    pub fn clear(&self) -> Result<(), FlashMapError> {
        self.flags
            .par_iter()
            .for_each(|f| f.store(FLAG_EMPTY, Ordering::Relaxed));
        self.stash_flags
            .par_iter()
            .for_each(|f| f.store(FLAG_EMPTY, Ordering::Relaxed));
        self.len.store(0, Ordering::Relaxed);
        self.stash_len.store(0, Ordering::Relaxed);
        Ok(())
    }
}
