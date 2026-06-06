//! # ternary-grid-launch
//!
//! Grid/block launch configuration for ternary GPU kernels.
//!
//! This crate computes optimal grid and block dimensions for launching ternary
//! (trit-based) GPU kernels. It accounts for 16-trit packing (where 16 trits
//! fit in a single 32-bit word using 2 bits per trit) and provides occupancy
//! estimation and shared memory sizing utilities.

/// Number of trits packed into a single 32-bit word (2 bits per trit).
pub const TRITS_PER_WORD: usize = 16;

/// Default maximum threads per block for GPU launch.
pub const DEFAULT_MAX_THREADS_PER_BLOCK: usize = 1024;

/// Default warp size.
pub const DEFAULT_WARP_SIZE: usize = 32;

/// A grid/block launch configuration for a ternary kernel.
#[derive(Debug, Clone)]
pub struct TernaryGridConfig {
    /// Grid dimensions (x, y, z).
    pub grid: (u32, u32, u32),
    /// Block dimensions (x, y, z).
    pub block: (u32, u32, u32),
    /// Number of elements covered.
    pub total_elements: usize,
    /// Number of packed words the grid processes.
    pub packed_words: usize,
    /// Threads per block.
    pub threads_per_block: usize,
    /// Total threads launched.
    pub total_threads: usize,
}

impl TernaryGridConfig {
    /// Total blocks in the grid.
    pub fn total_blocks(&self) -> u64 {
        self.grid.0 as u64 * self.grid.1 as u64 * self.grid.2 as u64
    }

    /// Effective occupancy ratio (total threads / total elements).
    pub fn occupancy_ratio(&self) -> f64 {
        if self.total_elements == 0 {
            return 1.0;
        }
        self.total_threads as f64 / self.total_elements as f64
    }
}

/// Compute 1D grid and block dimensions for processing `n` ternary elements.
///
/// With 16-trit packing, each thread processes one packed word (16 trits).
/// The actual number of threads needed is ceil(n / 16).
pub fn compute_grid_1d(n: usize) -> TernaryGridConfig {
    compute_grid_1d_with_params(n, DEFAULT_MAX_THREADS_PER_BLOCK)
}

/// Compute 1D grid with custom max threads per block.
pub fn compute_grid_1d_with_params(n: usize, max_threads_per_block: usize) -> TernaryGridConfig {
    let packed = (n + TRITS_PER_WORD - 1) / TRITS_PER_WORD;
    let threads_per_block = max_threads_per_block.min(packed.max(1));
    let num_blocks = (packed + threads_per_block - 1) / threads_per_block;

    TernaryGridConfig {
        grid: (num_blocks as u32, 1, 1),
        block: (threads_per_block as u32, 1, 1),
        total_elements: n,
        packed_words: packed,
        threads_per_block,
        total_threads: num_blocks * threads_per_block,
    }
}

/// Compute 2D grid and block dimensions for processing an image of `width x height` trits.
///
/// Each thread processes a 16-trit tile from the image.
pub fn compute_grid_2d(width: usize, height: usize) -> TernaryGridConfig {
    compute_grid_2d_with_params(width, height, DEFAULT_MAX_THREADS_PER_BLOCK)
}

/// Compute 2D grid with custom max threads per block.
pub fn compute_grid_2d_with_params(
    width: usize,
    height: usize,
    max_threads_per_block: usize,
) -> TernaryGridConfig {
    let total = width * height;
    let packed = (total + TRITS_PER_WORD - 1) / TRITS_PER_WORD;

    // Use 2D block layout: prefer block_x >= block_y
    let mut block_x = (max_threads_per_block as f64).sqrt().ceil() as u32;
    let mut block_y = (max_threads_per_block / block_x as usize) as u32;
    if block_x as usize * block_y as usize > max_threads_per_block {
        block_y = (max_threads_per_block / block_x as usize) as u32;
    }
    // Ensure block dims are nonzero
    block_x = block_x.max(1);
    block_y = block_y.max(1);

    let packed_w = (width + TRITS_PER_WORD - 1) / TRITS_PER_WORD;
    let packed_h = height;

    let grid_x = ((packed_w as u64 + block_x as u64 - 1) / block_x as u64) as u32;
    let grid_y = ((packed_h as u64 + block_y as u64 - 1) / block_y as u64) as u32;

    let threads_per_block = block_x as usize * block_y as usize;
    let total_threads = grid_x as usize * grid_y as usize * threads_per_block;

    TernaryGridConfig {
        grid: (grid_x, grid_y, 1),
        block: (block_x, block_y, 1),
        total_elements: total,
        packed_words: packed,
        threads_per_block,
        total_threads,
    }
}

/// Compute 3D grid and block dimensions for processing a volume of `x x y x z` trits.
///
/// Each thread processes a 16-trit tile from the volume.
pub fn compute_grid_3d(x: usize, y: usize, z: usize) -> TernaryGridConfig {
    compute_grid_3d_with_params(x, y, z, DEFAULT_MAX_THREADS_PER_BLOCK)
}

/// Compute 3D grid with custom max threads per block.
pub fn compute_grid_3d_with_params(
    x: usize,
    y: usize,
    z: usize,
    max_threads_per_block: usize,
) -> TernaryGridConfig {
    let total = x * y * z;
    let packed = (total + TRITS_PER_WORD - 1) / TRITS_PER_WORD;

    // Cube-root for balanced 3D block
    let side = ((max_threads_per_block as f64).powf(1.0 / 3.0).ceil()) as u32;
    let block_x = side.max(1);
    let block_y = side.max(1);
    let block_z = (max_threads_per_block / (block_x as usize * block_y as usize))
        .max(1) as u32;

    let packed_x = (x + TRITS_PER_WORD - 1) / TRITS_PER_WORD;

    let grid_x = ((packed_x as u64 + block_x as u64 - 1) / block_x as u64) as u32;
    let grid_y = ((y as u64 + block_y as u64 - 1) / block_y as u64) as u32;
    let grid_z = ((z as u64 + block_z as u64 - 1) / block_z as u64) as u32;

    let threads_per_block = block_x as usize * block_y as usize * block_z as usize;
    let total_threads = grid_x as usize * grid_y as usize * grid_z as usize * threads_per_block;

    TernaryGridConfig {
        grid: (grid_x, grid_y, grid_z),
        block: (block_x, block_y, block_z),
        total_elements: total,
        packed_words: packed,
        threads_per_block,
        total_threads,
    }
}

// ---------------------------------------------------------------------------
// Occupancy estimation
// ---------------------------------------------------------------------------

/// GPU occupancy estimation parameters.
#[derive(Debug, Clone)]
pub struct OccupancyParams {
    /// Max threads per SM.
    pub max_threads_per_sm: usize,
    /// Max blocks per SM.
    pub max_blocks_per_sm: usize,
    /// Shared memory per SM in bytes.
    pub shared_mem_per_sm: usize,
    /// Registers per SM.
    pub registers_per_sm: usize,
    /// Number of SMs.
    pub num_sms: usize,
}

impl Default for OccupancyParams {
    fn default() -> Self {
        // Typical values for a modern GPU (e.g., RTX 3080 class)
        Self {
            max_threads_per_sm: 1536,
            max_blocks_per_sm: 16,
            shared_mem_per_sm: 100 * 1024, // 100 KB
            registers_per_sm: 65536,
            num_sms: 68,
        }
    }
}

/// Estimated occupancy for a kernel launch.
#[derive(Debug, Clone)]
pub struct OccupancyEstimate {
    /// Threads per block used.
    pub threads_per_block: usize,
    /// Blocks that can fit per SM.
    pub blocks_per_sm: usize,
    /// Active warps per SM.
    pub active_warps_per_sm: usize,
    /// Occupancy ratio (0.0–1.0).
    pub occupancy: f64,
    /// Total SMs.
    pub num_sms: usize,
}

/// Estimate occupancy given block configuration and GPU parameters.
pub fn estimate_occupancy(
    threads_per_block: usize,
    shared_mem_per_block: usize,
    registers_per_thread: usize,
    params: &OccupancyParams,
) -> OccupancyEstimate {
    let warp_size = DEFAULT_WARP_SIZE;
    let warps_per_block = (threads_per_block + warp_size - 1) / warp_size;

    // Limits from each resource
    let thread_limit = params.max_threads_per_sm / threads_per_block.max(1);
    let block_limit = params.max_blocks_per_sm;
    let shared_limit = if shared_mem_per_block > 0 {
        params.shared_mem_per_sm / shared_mem_per_block
    } else {
        block_limit
    };
    let reg_limit = if registers_per_thread > 0 {
        params.registers_per_sm / (registers_per_thread * threads_per_block)
    } else {
        block_limit
    };

    let blocks_per_sm = thread_limit
        .min(block_limit)
        .min(shared_limit)
        .min(reg_limit);

    let active_warps_per_sm = blocks_per_sm * warps_per_block;
    let max_warps = params.max_threads_per_sm / warp_size;
    let occupancy = if max_warps > 0 {
        active_warps_per_sm as f64 / max_warps as f64
    } else {
        0.0
    };

    OccupancyEstimate {
        threads_per_block,
        blocks_per_sm,
        active_warps_per_sm,
        occupancy: occupancy.min(1.0),
        num_sms: params.num_sms,
    }
}

// ---------------------------------------------------------------------------
// Shared memory sizing
// ---------------------------------------------------------------------------

/// Calculate shared memory required per block for ternary data.
///
/// `num_trits`: number of trits to store in shared memory.
/// `use_padding`: whether to add bank-conflict-free padding.
///
/// Returns size in bytes.
pub fn shared_memory_size(num_trits: usize, use_padding: bool) -> usize {
    let packed_words = (num_trits + TRITS_PER_WORD - 1) / TRITS_PER_WORD;
    let base_bytes = packed_words * 4; // 4 bytes per packed word

    if use_padding {
        // Pad each 32-word bank row by 1 word to avoid conflicts
        let banks = 32;
        let rows = (packed_words + banks - 1) / banks;
        let padded_words = rows * (banks + 1);
        padded_words * 4
    } else {
        base_bytes
    }
}

/// Calculate shared memory for a 2D tile of ternary data.
pub fn shared_memory_tile_2d(
    tile_width: usize,
    tile_height: usize,
    use_padding: bool,
) -> usize {
    let total_trits = tile_width * tile_height;
    shared_memory_size(total_trits, use_padding)
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- 1D grid tests ---

    #[test]
    fn test_grid_1d_covers_all_elements() {
        let cfg = compute_grid_1d(1024);
        assert!(cfg.total_threads >= cfg.packed_words);
        assert_eq!(cfg.total_elements, 1024);
        assert_eq!(cfg.packed_words, 64); // 1024 / 16
    }

    #[test]
    fn test_grid_1d_small() {
        let cfg = compute_grid_1d(15);
        assert_eq!(cfg.packed_words, 1); // ceil(15/16) = 1
        assert_eq!(cfg.total_elements, 15);
    }

    #[test]
    fn test_grid_1d_exact() {
        let cfg = compute_grid_1d(16);
        assert_eq!(cfg.packed_words, 1);
        assert_eq!(cfg.total_elements, 16);
    }

    #[test]
    fn test_grid_1d_large() {
        let cfg = compute_grid_1d(1_000_000);
        assert!(cfg.total_threads >= cfg.packed_words);
        assert_eq!(cfg.grid.1, 1);
        assert_eq!(cfg.grid.2, 1);
    }

    #[test]
    fn test_grid_1d_zero() {
        let cfg = compute_grid_1d(0);
        assert_eq!(cfg.packed_words, 0);
    }

    #[test]
    fn test_ternary_packing_reduces_grid() {
        let cfg = compute_grid_1d(1024);
        // Without packing: 1024 threads needed
        // With 16-trit packing: only 64 packed words → fewer threads
        assert!(cfg.packed_words <= 1024 / TRITS_PER_WORD + 1);
        assert!(cfg.packed_words < cfg.total_elements);
    }

    // --- 2D grid tests ---

    #[test]
    fn test_grid_2d_image() {
        let cfg = compute_grid_2d(256, 256);
        assert_eq!(cfg.total_elements, 65536);
        assert!(cfg.grid.0 >= 1);
        assert!(cfg.grid.1 >= 1);
    }

    #[test]
    fn test_grid_2d_small() {
        let cfg = compute_grid_2d(16, 1);
        assert_eq!(cfg.packed_words, 1);
    }

    #[test]
    fn test_grid_2d_covers_all() {
        let cfg = compute_grid_2d(320, 240);
        let total_threads = cfg.total_threads;
        assert!(total_threads >= cfg.packed_words);
    }

    // --- 3D grid tests ---

    #[test]
    fn test_grid_3d_volume() {
        let cfg = compute_grid_3d(64, 64, 64);
        assert_eq!(cfg.total_elements, 262144);
        assert!(cfg.grid.0 >= 1);
        assert!(cfg.grid.1 >= 1);
        assert!(cfg.grid.2 >= 1);
    }

    #[test]
    fn test_grid_3d_small() {
        let cfg = compute_grid_3d(4, 4, 4);
        assert_eq!(cfg.total_elements, 64);
        assert_eq!(cfg.packed_words, 4); // 64/16
    }

    #[test]
    fn test_grid_3d_covers_all() {
        let cfg = compute_grid_3d(32, 32, 32);
        assert!(cfg.total_threads >= cfg.packed_words);
    }

    // --- Occupancy tests ---

    #[test]
    fn test_occupancy_reasonable() {
        let params = OccupancyParams::default();
        let est = estimate_occupancy(256, 0, 32, &params);
        assert!(est.occupancy > 0.0);
        assert!(est.occupancy <= 1.0);
        assert!(est.blocks_per_sm > 0);
    }

    #[test]
    fn test_occupancy_full() {
        let params = OccupancyParams::default();
        let est = estimate_occupancy(256, 0, 0, &params);
        // With no shared mem/register pressure, should achieve high occupancy
        assert!(est.occupancy >= 0.5);
    }

    #[test]
    fn test_occupancy_limited_by_shared_mem() {
        let params = OccupancyParams::default();
        let est = estimate_occupancy(256, 48 * 1024, 32, &params);
        // 48KB shared mem per block should limit blocks per SM
        assert!(est.blocks_per_sm <= 2);
    }

    #[test]
    fn test_occupancy_limited_by_threads() {
        let params = OccupancyParams {
            max_threads_per_sm: 128,
            max_blocks_per_sm: 8,
            shared_mem_per_sm: 65536,
            registers_per_sm: 32768,
            num_sms: 10,
        };
        let est = estimate_occupancy(256, 0, 0, &params);
        // 256 threads > 128 max → 0 blocks
        assert_eq!(est.blocks_per_sm, 0);
    }

    // --- Shared memory tests ---

    #[test]
    fn test_shared_memory_no_padding() {
        let size = shared_memory_size(16, false);
        assert_eq!(size, 4); // 1 word * 4 bytes
    }

    #[test]
    fn test_shared_memory_with_padding() {
        let size_no_pad = shared_memory_size(32 * 16, false);
        let size_pad = shared_memory_size(32 * 16, true);
        assert!(size_pad > size_no_pad);
    }

    #[test]
    fn test_shared_memory_tile_2d() {
        let size = shared_memory_tile_2d(32, 32, false);
        let expected_trits = 32 * 32;
        let expected_words = (expected_trits + TRITS_PER_WORD - 1) / TRITS_PER_WORD;
        assert_eq!(size, expected_words * 4);
    }

    // --- TernaryGridConfig tests ---

    #[test]
    fn test_total_blocks() {
        let cfg = compute_grid_1d(65536);
        let total = cfg.total_blocks();
        assert_eq!(total, cfg.grid.0 as u64);
    }

    #[test]
    fn test_custom_max_threads() {
        let cfg = compute_grid_1d_with_params(10000, 256);
        assert!(cfg.threads_per_block <= 256);
    }

    #[test]
    fn test_packing_advantage() {
        // 1M elements: without packing = 1M threads, with packing = 62500 words
        let cfg = compute_grid_1d(1_000_000);
        assert_eq!(cfg.packed_words, 62500);
        assert!(cfg.packed_words < cfg.total_elements);
    }
}
