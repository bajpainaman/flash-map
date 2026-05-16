use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use bytemuck::Pod;
use cudarc::driver::{CudaDevice, CudaSlice, DeviceRepr, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::compile_ptx;

use crate::error::FlashMapError;
use crate::hash::HashStrategy;

const CUDA_KERNEL_SOURCE: &str = include_str!("kernels.cu");
const MODULE_INSERT: &str = "flashmap_insert";
const MODULE_QUERY: &str = "flashmap_query";
const THREADS_PER_BLOCK: u32 = 256;
const WARP_SIZE: u32 = 32;
const MAX_LOAD_FACTOR: f64 = 0.9;
const BUCKET_SIZE: usize = 4;
const STASH_SIZE: usize = 1024;

const INSERT_KERNELS: &[&str] = &[
    "flashmap_bulk_insert",
    "flashmap_clear",
    "flashmap_clear_stash",
    "flashmap_count",
];

const QUERY_KERNELS: &[&str] = &[
    "flashmap_bulk_get",
    "flashmap_bulk_get_values_only",
    "flashmap_bulk_remove",
];

// ============================================================================
// Raw kernel parameter helpers
//
// cudarc's LaunchAsync<(T0, T1, ...)> is implemented for tuples up to arity 12.
// Our cuckoo kernels have 14+ parameters (main table + 4 stash buffers + scalars).
// We use the &mut Vec<*mut c_void> overload which has no arity limit.
//
// SAFETY: Each `as_kernel_param()` pointer is valid for the duration of the
// kernel launch. All slice/scalar storage lives in the enclosing stack frame.
// ============================================================================

/// Build a raw kernel parameter vector from DeviceRepr values.
///
/// Each arg is stored by its `as_kernel_param()` pointer. The vec is passed
/// to `func.launch(cfg, &mut params)`.
macro_rules! kernel_params {
    ($($arg:expr),* $(,)?) => {{
        let mut params: Vec<*mut ::std::ffi::c_void> = Vec::new();
        $(params.push(($arg).as_kernel_param());)*
        params
    }};
}

/// GPU-backed FlashMap using CUDA kernels for bulk operations.
/// Uses bucketed cuckoo hashing: BUCKET_SIZE=4, two hash functions, stash overflow.
pub struct GpuFlashMap<K: Pod, V: Pod> {
    device: Arc<CudaDevice>,
    d_keys: CudaSlice<u8>,
    d_flags: CudaSlice<u32>,
    d_values: CudaSlice<u8>,
    // Stash buffers for cuckoo overflow
    d_stash_keys: CudaSlice<u8>,
    d_stash_flags: CudaSlice<u32>,
    d_stash_values: CudaSlice<u8>,
    d_stash_count: CudaSlice<u32>,
    capacity: usize,
    num_buckets: usize,
    num_buckets_mask: u64,
    len: AtomicUsize,
    _marker: PhantomData<(K, V)>,
}

impl<K: Pod, V: Pod> GpuFlashMap<K, V> {
    pub fn new(
        capacity: usize,
        _hash_strategy: HashStrategy,
        device_id: usize,
    ) -> Result<Self, FlashMapError> {
        if capacity == 0 {
            return Err(FlashMapError::ZeroCapacity);
        }
        let capacity = capacity.next_power_of_two();
        let device =
            CudaDevice::new(device_id).map_err(|e| FlashMapError::CudaInit(e.to_string()))?;
        Self::new_with_device(capacity, device)
    }

    /// Create a GpuFlashMap sharing an existing CUDA device context.
    ///
    /// Allows the FlashMap and Ed25519 verifier to share the same CUDA context
    /// so CudaSlice buffers produced by the verifier can be consumed directly
    /// by FlashMap device-resident APIs without going through host memory.
    pub fn from_device(capacity: usize, device: Arc<CudaDevice>) -> Result<Self, FlashMapError> {
        if capacity == 0 {
            return Err(FlashMapError::ZeroCapacity);
        }
        let capacity = capacity.next_power_of_two();
        Self::new_with_device(capacity, device)
    }

    fn new_with_device(capacity: usize, device: Arc<CudaDevice>) -> Result<Self, FlashMapError> {
        let num_buckets = capacity / BUCKET_SIZE;
        let num_buckets_mask = (num_buckets - 1) as u64;
        let key_size = std::mem::size_of::<K>();
        let value_size = std::mem::size_of::<V>();

        // Compile insert and query kernels as separate PTX modules.
        // Isolates register allocation so warp-coop intrinsics in query kernels
        // don't cause register spill in the insert kernel's local arrays.
        let insert_src = format!("#define COMPILE_INSERT\n{CUDA_KERNEL_SOURCE}");
        let query_src = format!("#define COMPILE_QUERY\n{CUDA_KERNEL_SOURCE}");

        let ptx_insert = compile_ptx(&insert_src)
            .map_err(|e| FlashMapError::CudaInit(format!("PTX compile (insert): {e}")))?;
        let ptx_query = compile_ptx(&query_src)
            .map_err(|e| FlashMapError::CudaInit(format!("PTX compile (query): {e}")))?;

        device
            .load_ptx(ptx_insert, MODULE_INSERT, INSERT_KERNELS)
            .map_err(|e| FlashMapError::CudaInit(format!("module load (insert): {e}")))?;
        device
            .load_ptx(ptx_query, MODULE_QUERY, QUERY_KERNELS)
            .map_err(|e| FlashMapError::CudaInit(format!("module load (query): {e}")))?;

        // SoA device buffers — zeroed (all flags = EMPTY = 0)
        let d_keys: CudaSlice<u8> = device
            .alloc_zeros(capacity * key_size)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let d_flags: CudaSlice<u32> = device
            .alloc_zeros(capacity)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let d_values: CudaSlice<u8> = device
            .alloc_zeros(capacity * value_size)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        // Stash buffers (~128KB total for typical key/value sizes)
        let d_stash_keys: CudaSlice<u8> = device
            .alloc_zeros(STASH_SIZE * key_size)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let d_stash_flags: CudaSlice<u32> = device
            .alloc_zeros(STASH_SIZE)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let d_stash_values: CudaSlice<u8> = device
            .alloc_zeros(STASH_SIZE * value_size)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let d_stash_count: CudaSlice<u32> = device
            .alloc_zeros(1)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        Ok(Self {
            device,
            d_keys,
            d_flags,
            d_values,
            d_stash_keys,
            d_stash_flags,
            d_stash_values,
            d_stash_count,
            capacity,
            num_buckets,
            num_buckets_mask,
            len: AtomicUsize::new(0),
            _marker: PhantomData,
        })
    }

    // =====================================================================
    // Host-facing API (H↔D transfers per call)
    // =====================================================================

    pub fn bulk_get(&self, keys: &[K]) -> Result<Vec<Option<V>>, FlashMapError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }

        let key_size = std::mem::size_of::<K>();
        let value_size = std::mem::size_of::<V>();
        let n = keys.len();

        let key_bytes: &[u8] = bytemuck::cast_slice(keys);
        let d_query = self
            .device
            .htod_copy(key_bytes.to_vec())
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;

        let mut d_out_vals: CudaSlice<u8> = self
            .device
            .alloc_zeros(n * value_size)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let mut d_out_found: CudaSlice<u8> = self
            .device
            .alloc_zeros(n)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let func = self
            .device
            .get_func(MODULE_QUERY, "flashmap_bulk_get")
            .ok_or_else(|| FlashMapError::KernelLaunch("flashmap_bulk_get not found".into()))?;

        let total_threads = n as u32 * WARP_SIZE;
        let grid = (
            (total_threads + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
            1,
            1,
        );
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        // kernel signature: keys, flags, values, stash_keys, stash_flags,
        //   stash_values, stash_count, query_keys, out_vals, out_found,
        //   num_buckets_mask, key_size, value_size, num_queries
        let mut ksize = key_size as u32;
        let mut vsize = value_size as u32;
        let mut nq = n as u32;
        let mut nmask = self.num_buckets_mask;
        let mut params = kernel_params![
            &self.d_keys,
            &self.d_flags,
            &self.d_values,
            &self.d_stash_keys,
            &self.d_stash_flags,
            &self.d_stash_values,
            &self.d_stash_count,
            &d_query,
            &mut d_out_vals,
            &mut d_out_found,
            &mut nmask,
            &mut ksize,
            &mut vsize,
            &mut nq,
        ];

        unsafe {
            func.launch(cfg, &mut params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        let out_bytes = self
            .device
            .dtoh_sync_copy(&d_out_vals)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;
        let out_found = self
            .device
            .dtoh_sync_copy(&d_out_found)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;

        let result = out_bytes
            .chunks_exact(value_size)
            .zip(out_found.iter())
            .map(|(chunk, &found)| {
                if found != 0 {
                    Some(bytemuck::pod_read_unaligned(chunk))
                } else {
                    None
                }
            })
            .collect();

        Ok(result)
    }

    pub fn bulk_insert(&mut self, pairs: &[(K, V)]) -> Result<usize, FlashMapError> {
        if pairs.is_empty() {
            return Ok(0);
        }

        let current_len = self.len.load(Ordering::Relaxed);
        let max_occupancy = (self.capacity as f64 * MAX_LOAD_FACTOR) as usize;
        if current_len + pairs.len() > max_occupancy {
            return Err(FlashMapError::TableFull {
                occupied: current_len,
                capacity: self.capacity,
                load_factor: current_len as f64 / self.capacity as f64 * 100.0,
            });
        }

        let key_size = std::mem::size_of::<K>();
        let value_size = std::mem::size_of::<V>();
        let n = pairs.len();

        let mut key_bytes = Vec::with_capacity(n * key_size);
        let mut val_bytes = Vec::with_capacity(n * value_size);
        for (k, v) in pairs {
            key_bytes.extend_from_slice(bytemuck::bytes_of(k));
            val_bytes.extend_from_slice(bytemuck::bytes_of(v));
        }

        let d_in_keys = self
            .device
            .htod_copy(key_bytes)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;
        let d_in_vals = self
            .device
            .htod_copy(val_bytes)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;

        let mut d_count: CudaSlice<u32> = self
            .device
            .alloc_zeros(1)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let func = self
            .device
            .get_func(MODULE_INSERT, "flashmap_bulk_insert")
            .ok_or_else(|| FlashMapError::KernelLaunch("flashmap_bulk_insert not found".into()))?;

        let grid = ((n as u32 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, 1, 1);
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        // kernel signature: keys, flags, values, stash_keys, stash_flags,
        //   stash_values, stash_count, in_keys, in_vals,
        //   num_buckets_mask, key_size, value_size, num_ops, num_inserted
        let mut ksize = key_size as u32;
        let mut vsize = value_size as u32;
        let mut nops = n as u32;
        let mut nmask = self.num_buckets_mask;
        let mut params = kernel_params![
            &mut self.d_keys,
            &mut self.d_flags,
            &mut self.d_values,
            &mut self.d_stash_keys,
            &mut self.d_stash_flags,
            &mut self.d_stash_values,
            &mut self.d_stash_count,
            &d_in_keys,
            &d_in_vals,
            &mut nmask,
            &mut ksize,
            &mut vsize,
            &mut nops,
            &mut d_count,
        ];

        unsafe {
            func.launch(cfg, &mut params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        let count_vec = self
            .device
            .dtoh_sync_copy(&d_count)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;
        let num_new = count_vec[0] as usize;

        // Check for stash overflow
        let stash_vec = self
            .device
            .dtoh_sync_copy(&self.d_stash_count)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;
        if stash_vec[0] as usize > STASH_SIZE {
            return Err(FlashMapError::StashFull {
                stash_size: STASH_SIZE,
            });
        }

        self.len.fetch_add(num_new, Ordering::Relaxed);
        Ok(num_new)
    }

    pub fn bulk_remove(&mut self, keys: &[K]) -> Result<usize, FlashMapError> {
        if keys.is_empty() {
            return Ok(0);
        }

        let key_size = std::mem::size_of::<K>();
        let n = keys.len();

        let key_bytes: &[u8] = bytemuck::cast_slice(keys);
        let d_query = self
            .device
            .htod_copy(key_bytes.to_vec())
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;

        let mut d_count: CudaSlice<u32> = self
            .device
            .alloc_zeros(1)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let func = self
            .device
            .get_func(MODULE_QUERY, "flashmap_bulk_remove")
            .ok_or_else(|| FlashMapError::KernelLaunch("flashmap_bulk_remove not found".into()))?;

        let total_threads = n as u32 * WARP_SIZE;
        let grid = (
            (total_threads + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
            1,
            1,
        );
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        // kernel signature: keys, flags, stash_keys, stash_flags, query_keys,
        //   stash_count, num_buckets_mask, key_size, num_ops, num_removed
        let mut ksize = key_size as u32;
        let mut nops = n as u32;
        let mut nmask = self.num_buckets_mask;
        let mut params = kernel_params![
            &self.d_keys,
            &mut self.d_flags,
            &mut self.d_stash_keys,
            &mut self.d_stash_flags,
            &d_query,
            &self.d_stash_count,
            &mut nmask,
            &mut ksize,
            &mut nops,
            &mut d_count,
        ];

        unsafe {
            func.launch(cfg, &mut params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        let count_vec = self
            .device
            .dtoh_sync_copy(&d_count)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;
        let num_removed = count_vec[0] as usize;

        self.len.fetch_sub(num_removed, Ordering::Relaxed);
        Ok(num_removed)
    }

    pub fn len(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn load_factor(&self) -> f64 {
        self.len() as f64 / self.capacity as f64
    }

    pub fn clear(&mut self) -> Result<(), FlashMapError> {
        // Clear main table flags
        let func = self
            .device
            .get_func(MODULE_INSERT, "flashmap_clear")
            .ok_or_else(|| FlashMapError::KernelLaunch("flashmap_clear not found".into()))?;

        let grid = (
            (self.capacity as u32 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
            1,
            1,
        );
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut cap = self.capacity as u64;
        let mut params = kernel_params![&mut self.d_flags, &mut cap];
        unsafe {
            func.launch(cfg, &mut params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        // Clear stash
        let stash_func = self
            .device
            .get_func(MODULE_INSERT, "flashmap_clear_stash")
            .ok_or_else(|| FlashMapError::KernelLaunch("flashmap_clear_stash not found".into()))?;

        let stash_grid = (
            (STASH_SIZE as u32 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
            1,
            1,
        );
        let stash_cfg = LaunchConfig {
            grid_dim: stash_grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut stash_params = kernel_params![&mut self.d_stash_flags, &mut self.d_stash_count];
        unsafe {
            stash_func
                .launch(stash_cfg, &mut stash_params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        self.len.store(0, Ordering::Relaxed);
        Ok(())
    }

    // =====================================================================
    // Device-resident API — zero-copy operations for on-GPU pipelines
    // =====================================================================

    /// Reference to the underlying CUDA device.
    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.device
    }

    /// Transfer host keys to a device buffer (H→D).
    pub fn upload_keys(&self, keys: &[K]) -> Result<CudaSlice<u8>, FlashMapError> {
        let key_bytes: &[u8] = bytemuck::cast_slice(keys);
        self.device
            .htod_copy(key_bytes.to_vec())
            .map_err(|e| FlashMapError::Transfer(e.to_string()))
    }

    /// Transfer host values to a device buffer (H→D).
    pub fn upload_values(&self, values: &[V]) -> Result<CudaSlice<u8>, FlashMapError> {
        let val_bytes: &[u8] = bytemuck::cast_slice(values);
        self.device
            .htod_copy(val_bytes.to_vec())
            .map_err(|e| FlashMapError::Transfer(e.to_string()))
    }

    /// Allocate a zeroed device buffer of `n` bytes.
    pub fn alloc_device(&self, n: usize) -> Result<CudaSlice<u8>, FlashMapError> {
        self.device
            .alloc_zeros(n)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))
    }

    /// Download a device buffer to host memory (D→H).
    pub fn download(&self, d_buf: &CudaSlice<u8>) -> Result<Vec<u8>, FlashMapError> {
        self.device
            .dtoh_sync_copy(d_buf)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))
    }

    /// Device-to-device bulk lookup. Keys already on GPU, results stay on GPU.
    ///
    /// Returns `(d_values, d_found)`:
    /// - `d_values`: `count * size_of::<V>()` bytes
    /// - `d_found`: `count` bytes (1 = found, 0 = miss)
    pub fn bulk_get_device(
        &self,
        d_query_keys: &CudaSlice<u8>,
        count: usize,
    ) -> Result<(CudaSlice<u8>, CudaSlice<u8>), FlashMapError> {
        if count == 0 {
            return Ok((self.alloc_device(0)?, self.alloc_device(0)?));
        }

        let key_size = std::mem::size_of::<K>();
        let value_size = std::mem::size_of::<V>();

        let mut d_out_vals: CudaSlice<u8> = self
            .device
            .alloc_zeros(count * value_size)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let mut d_out_found: CudaSlice<u8> = self
            .device
            .alloc_zeros(count)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let func = self
            .device
            .get_func(MODULE_QUERY, "flashmap_bulk_get")
            .ok_or_else(|| FlashMapError::KernelLaunch("flashmap_bulk_get not found".into()))?;

        let total_threads = count as u32 * WARP_SIZE;
        let grid = (
            (total_threads + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
            1,
            1,
        );
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut ksize = key_size as u32;
        let mut vsize = value_size as u32;
        let mut nq = count as u32;
        let mut nmask = self.num_buckets_mask;
        let mut params = kernel_params![
            &self.d_keys,
            &self.d_flags,
            &self.d_values,
            &self.d_stash_keys,
            &self.d_stash_flags,
            &self.d_stash_values,
            &self.d_stash_count,
            d_query_keys,
            &mut d_out_vals,
            &mut d_out_found,
            &mut nmask,
            &mut ksize,
            &mut vsize,
            &mut nq,
        ];

        unsafe {
            func.launch(cfg, &mut params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        Ok((d_out_vals, d_out_found))
    }

    /// Device-to-device values-only lookup. No found mask allocated.
    pub fn bulk_get_values_device(
        &self,
        d_query_keys: &CudaSlice<u8>,
        count: usize,
    ) -> Result<CudaSlice<u8>, FlashMapError> {
        if count == 0 {
            return self.alloc_device(0);
        }

        let key_size = std::mem::size_of::<K>();
        let value_size = std::mem::size_of::<V>();

        let mut d_out_vals: CudaSlice<u8> = self
            .device
            .alloc_zeros(count * value_size)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let func = self
            .device
            .get_func(MODULE_QUERY, "flashmap_bulk_get_values_only")
            .ok_or_else(|| {
                FlashMapError::KernelLaunch("flashmap_bulk_get_values_only not found".into())
            })?;

        let total_threads = count as u32 * WARP_SIZE;
        let grid = (
            (total_threads + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
            1,
            1,
        );
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut ksize = key_size as u32;
        let mut vsize = value_size as u32;
        let mut nq = count as u32;
        let mut nmask = self.num_buckets_mask;
        let mut params = kernel_params![
            &self.d_keys,
            &self.d_flags,
            &self.d_values,
            &self.d_stash_keys,
            &self.d_stash_flags,
            &self.d_stash_values,
            &self.d_stash_count,
            d_query_keys,
            &mut d_out_vals,
            &mut nmask,
            &mut ksize,
            &mut vsize,
            &mut nq,
        ];

        unsafe {
            func.launch(cfg, &mut params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        Ok(d_out_vals)
    }

    /// Device-to-device bulk insert. Keys and values already on GPU.
    ///
    /// Returns the number of new insertions (4-byte D→H readback).
    pub fn bulk_insert_device(
        &mut self,
        d_in_keys: &CudaSlice<u8>,
        d_in_vals: &CudaSlice<u8>,
        count: usize,
    ) -> Result<usize, FlashMapError> {
        if count == 0 {
            return Ok(0);
        }

        let current_len = self.len.load(Ordering::Relaxed);
        let max_occupancy = (self.capacity as f64 * MAX_LOAD_FACTOR) as usize;
        if current_len + count > max_occupancy {
            return Err(FlashMapError::TableFull {
                occupied: current_len,
                capacity: self.capacity,
                load_factor: current_len as f64 / self.capacity as f64 * 100.0,
            });
        }

        let key_size = std::mem::size_of::<K>();
        let value_size = std::mem::size_of::<V>();

        let mut d_count: CudaSlice<u32> = self
            .device
            .alloc_zeros(1)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let func = self
            .device
            .get_func(MODULE_INSERT, "flashmap_bulk_insert")
            .ok_or_else(|| FlashMapError::KernelLaunch("flashmap_bulk_insert not found".into()))?;

        let grid = (
            (count as u32 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
            1,
            1,
        );
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut ksize = key_size as u32;
        let mut vsize = value_size as u32;
        let mut nops = count as u32;
        let mut nmask = self.num_buckets_mask;
        let mut params = kernel_params![
            &mut self.d_keys,
            &mut self.d_flags,
            &mut self.d_values,
            &mut self.d_stash_keys,
            &mut self.d_stash_flags,
            &mut self.d_stash_values,
            &mut self.d_stash_count,
            d_in_keys,
            d_in_vals,
            &mut nmask,
            &mut ksize,
            &mut vsize,
            &mut nops,
            &mut d_count,
        ];

        unsafe {
            func.launch(cfg, &mut params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        let count_vec = self
            .device
            .dtoh_sync_copy(&d_count)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;
        let num_new = count_vec[0] as usize;

        let stash_vec = self
            .device
            .dtoh_sync_copy(&self.d_stash_count)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;
        if stash_vec[0] as usize > STASH_SIZE {
            return Err(FlashMapError::StashFull {
                stash_size: STASH_SIZE,
            });
        }

        self.len.fetch_add(num_new, Ordering::Relaxed);
        Ok(num_new)
    }

    /// Call `f` with references to all internal GPU table slices.
    ///
    /// This enables external CUDA kernels (such as `execute_transfers_gpu`) to
    /// operate directly on the cuckoo table's device memory without going through
    /// the FlashMap Rust API, eliminating any additional D→H/H→D transfers.
    ///
    /// The closure receives:
    /// - `d_keys` / `d_flags` / `d_values` — main table SoA buffers
    /// - `d_stash_keys` / `d_stash_flags` / `d_stash_values` / `d_stash_count` — stash
    /// - `num_buckets_mask` — for cuckoo bucket indexing (`num_buckets - 1`)
    pub fn with_gpu_table_raw<R, F>(&self, f: F) -> R
    where
        F: FnOnce(
            &CudaSlice<u8>,  // d_keys
            &CudaSlice<u32>, // d_flags
            &CudaSlice<u8>,  // d_values
            &CudaSlice<u8>,  // d_stash_keys
            &CudaSlice<u32>, // d_stash_flags
            &CudaSlice<u8>,  // d_stash_values
            &CudaSlice<u32>, // d_stash_count
            u64,             // num_buckets_mask
        ) -> R,
    {
        f(
            &self.d_keys,
            &self.d_flags,
            &self.d_values,
            &self.d_stash_keys,
            &self.d_stash_flags,
            &self.d_stash_values,
            &self.d_stash_count,
            self.num_buckets_mask,
        )
    }

    /// Device-to-device insert without count readback. Fully async.
    ///
    /// No D→H sync. No load factor check (caller's responsibility).
    /// Assumes all insertions are new — `len` is incremented by `count`.
    /// Call [`recount`] later if exact len is needed.
    pub fn bulk_insert_device_uncounted(
        &mut self,
        d_in_keys: &CudaSlice<u8>,
        d_in_vals: &CudaSlice<u8>,
        count: usize,
    ) -> Result<(), FlashMapError> {
        if count == 0 {
            return Ok(());
        }

        let key_size = std::mem::size_of::<K>();
        let value_size = std::mem::size_of::<V>();

        let mut d_count: CudaSlice<u32> = self
            .device
            .alloc_zeros(1)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let func = self
            .device
            .get_func(MODULE_INSERT, "flashmap_bulk_insert")
            .ok_or_else(|| FlashMapError::KernelLaunch("flashmap_bulk_insert not found".into()))?;

        let grid = (
            (count as u32 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
            1,
            1,
        );
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut ksize = key_size as u32;
        let mut vsize = value_size as u32;
        let mut nops = count as u32;
        let mut nmask = self.num_buckets_mask;
        let mut params = kernel_params![
            &mut self.d_keys,
            &mut self.d_flags,
            &mut self.d_values,
            &mut self.d_stash_keys,
            &mut self.d_stash_flags,
            &mut self.d_stash_values,
            &mut self.d_stash_count,
            d_in_keys,
            d_in_vals,
            &mut nmask,
            &mut ksize,
            &mut vsize,
            &mut nops,
            &mut d_count,
        ];

        unsafe {
            func.launch(cfg, &mut params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        self.len.fetch_add(count, Ordering::Relaxed);
        Ok(())
    }

    /// Recount occupied entries by scanning flags on GPU.
    ///
    /// Corrects internal `len` after `bulk_insert_device_uncounted`.
    pub fn recount(&self) -> Result<usize, FlashMapError> {
        let mut d_count: CudaSlice<u32> = self
            .device
            .alloc_zeros(1)
            .map_err(|e| FlashMapError::GpuAlloc(e.to_string()))?;

        let func = self
            .device
            .get_func(MODULE_INSERT, "flashmap_count")
            .ok_or_else(|| FlashMapError::KernelLaunch("flashmap_count not found".into()))?;

        let grid = (
            (self.capacity as u32 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
            1,
            1,
        );
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut cap = self.capacity as u64;
        let mut params = kernel_params![&self.d_flags, &mut cap, &mut d_count];
        unsafe {
            func.launch(cfg, &mut params)
                .map_err(|e| FlashMapError::KernelLaunch(e.to_string()))?;
        }

        let count_vec = self
            .device
            .dtoh_sync_copy(&d_count)
            .map_err(|e| FlashMapError::Transfer(e.to_string()))?;
        let actual = count_vec[0] as usize;

        self.len.store(actual, Ordering::Relaxed);
        Ok(actual)
    }
}
