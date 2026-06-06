# ternary-grid-launch

Grid/block launch configuration for ternary GPU kernels.

Every GPU kernel launch needs two numbers: how many blocks (the grid) and how many threads per block. Standard kernels use one thread per element. Ternary kernels change the math: with 16-trit packing, each thread processes 16 elements. This crate computes the optimal grid/block dimensions for 1D, 2D, and 3D ternary data, estimates occupancy, and sizes shared memory — all before you write a single line of GPU code.

The key insight: packing 16 ternary values (2 bits each) into a single `u32` means your kernel needs 16× fewer threads than a naive implementation. A million ternary elements? Only 62,500 threads. This changes block sizing, shared memory planning, and occupancy calculations entirely.

## Why This Exists

GPU launch configuration is tedious but critical. Too many threads per block and you exceed register limits. Too few and you waste SM capacity. With ternary packing, the thread count is no longer `N` — it's `⌈N/16⌉`. Every formula changes:

- Threads needed = `⌈N / 16⌉` (not `N`)
- Blocks needed = `⌈threads / block_size⌉`
- Shared memory per block = `⌈trits / 16⌉ × 4` bytes (packed words)
- Occupancy = min(limits by threads, blocks, shared mem, registers)

This crate handles all of it. You give it the problem dimensions, it gives you the launch configuration.

## Quick Start

```rust
use ternary_grid_launch::*;

// 1 million ternary elements
let cfg = compute_grid_1d(1_000_000);

println!("Grid:  {:?}", cfg.grid);       // (61, 1, 1)
println!("Block: {:?}", cfg.block);      // (1024, 1, 1)
println!("Packed words: {}", cfg.packed_words);  // 62,500
println!("Total threads: {}", cfg.total_threads); // 62,464

// The math: 1M elements → 62,500 packed words → 61 blocks of 1024
```

### 2D Image

```rust
let img = compute_grid_2d(1920, 1080);
println!("{} elements, {} packed words", img.total_elements, img.packed_words);
```

### 3D Volume

```rust
let vol = compute_grid_3d(64, 64, 64);
println!("{} blocks, {} threads", vol.total_blocks(), vol.total_threads);
```

## 16-Trit Packing

The encoding that makes everything work:

```
Trit value    2-bit encoding
──────────    ──────────────
   -1            10
    0            00
   +1            01
```

16 trits × 2 bits = 32 bits = one `u32` word. Benefits:
- **16× fewer threads** than one-element-per-thread
- **4 bytes per 16 trits** in shared memory (vs. 16 bytes for byte storage)
- **Cache-friendly**: one cache line (32 bytes) holds 128 trits

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                 TernaryGridConfig                    │
│  grid: (x, y, z)     block: (x, y, z)              │
│  total_elements       packed_words                  │
│  threads_per_block    total_threads                 │
│                                                     │
│  total_blocks()      occupancy_ratio()              │
├─────────────────────────────────────────────────────┤
│  compute_grid_1d(n)                                 │
│  compute_grid_2d(width, height)                     │
│  compute_grid_3d(x, y, z)                           │
│  (each with _with_params variant for custom block)  │
├─────────────────────────────────────────────────────┤
│  estimate_occupancy(threads, shared, regs, params)  │
│  shared_memory_size(trits, padding)                 │
│  shared_memory_tile_2d(w, h, padding)               │
└─────────────────────────────────────────────────────┘
```

### 1D Grid

```rust
let cfg = compute_grid_1d(n);
// packed_words = ⌈n / 16⌉
// threads_per_block = min(max_threads, packed_words)
// blocks = ⌈packed_words / threads_per_block⌉
```

### 2D Grid

```rust
let cfg = compute_grid_2d(width, height);
// Block dimensions: square-ish (√max_threads × √max_threads)
// Grid covers packed width × full height
```

### 3D Grid

```rust
let cfg = compute_grid_3d(x, y, z);
// Block dimensions: cube-root for balanced coverage
```

## Occupancy Estimation

GPU occupancy measures how well you're utilizing each streaming multiprocessor (SM):

```rust
use ternary_grid_launch::*;

let params = OccupancyParams::default(); // RTX 3080-class
let est = estimate_occupancy(
    256,    // threads per block
    4096,   // shared memory per block (bytes)
    32,     // registers per thread
    &params,
);

println!("Blocks/SM: {}", est.blocks_per_sm);
println!("Active warps/SM: {}", est.active_warps_per_sm);
println!("Occupancy: {:.1}%", est.occupancy * 100.0);
```

The estimator computes blocks per SM as the minimum of four limits:
1. **Thread limit**: `max_threads_per_sm / threads_per_block`
2. **Block limit**: `max_blocks_per_sm` (hardware constant)
3. **Shared memory limit**: `shared_mem_per_sm / shared_per_block`
4. **Register limit**: `registers_per_sm / (regs_per_thread × threads_per_block)`

The lowest limit wins. `OccupancyParams` defaults to RTX 3080-class values but is fully configurable.

### `OccupancyParams` defaults

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_threads_per_sm` | 1536 | Hardware limit |
| `max_blocks_per_sm` | 16 | Hardware limit |
| `shared_mem_per_sm` | 100 KB | Available shared memory |
| `registers_per_sm` | 65536 | Available registers |
| `num_sms` | 68 | Streaming multiprocessors |

## Shared Memory Sizing

```rust
use ternary_grid_launch::*;

// Basic: how much shared memory for N trits?
let size = shared_memory_size(4096, false);  // 1024 bytes (256 words × 4 bytes)

// With padding: +1 word per 32-word row to prevent bank conflicts
let padded = shared_memory_size(4096, true);  // larger, but conflict-free

// 2D tile
let tile = shared_memory_tile_2d(32, 32, true);
```

Padded mode adds one extra `u32` per 32-word row. Since `gcd(33, 32) = 1`, each row starts on a different bank — guaranteeing conflict-free column access. The overhead is ~3% (1 extra word per 32).

## API Reference

### Grid Configuration Functions

| Function | Description |
|----------|-------------|
| `compute_grid_1d(n)` | 1D: process n ternary elements |
| `compute_grid_2d(w, h)` | 2D: process w×h trit image |
| `compute_grid_3d(x, y, z)` | 3D: process x×y×z trit volume |
| `*_with_params(..., max_threads)` | Custom max threads per block |

### `TernaryGridConfig`

| Field | Description |
|-------|-------------|
| `grid` | Grid dimensions (x, y, z) |
| `block` | Block dimensions (x, y, z) |
| `total_elements` | Number of trits in the problem |
| `packed_words` | ⌈total_elements / 16⌉ |
| `threads_per_block` | Threads per block |
| `total_threads` | Total threads launched |

| Method | Description |
|--------|-------------|
| `total_blocks()` | Grid × × Grid y × Grid z |
| `occupancy_ratio()` | threads / elements |

### Memory Functions

| Function | Description |
|----------|-------------|
| `shared_memory_size(trits, padded)` | Bytes for N trits in shared memory |
| `shared_memory_tile_2d(w, h, padded)` | Bytes for a 2D tile |

## Real-World Example: Ternary Convolution Kernel

```rust
use ternary_grid_launch::*;

// Convolution: 256×256 input, 3×3 kernel, stride 1, padding 1
let input_w = 256;
let input_h = 256;
let output_w = input_w;
let output_h = input_h;

// Grid for the output feature map
let output_cfg = compute_grid_2d(output_w, output_h);
println!("Output grid: {:?}", output_cfg.grid);
println!("Output threads: {}", output_cfg.total_threads);

// Shared memory for the input tile (output tile + kernel extent)
let tile_w = 16; // block tile width
let tile_h = 16; // block tile height
let pad = 1;     // kernel radius
let shared_input = shared_memory_tile_2d(
    tile_w + 2 * pad,
    tile_h + 2 * pad,
    true, // padded for conflict-free access
);
let shared_kernel = shared_memory_size(3 * 3, false); // 9 trits for kernel
let total_shared = shared_input + shared_kernel;

println!("Shared memory per block: {} bytes", total_shared);

// Check occupancy
let params = OccupancyParams::default();
let est = estimate_occupancy(output_cfg.threads_per_block, total_shared, 32, &params);
println!("Occupancy: {:.1}% ({} blocks/SM)", est.occupancy * 100.0, est.blocks_per_sm);
```

## Ecosystem Connections

- **`ternary-warp-block`** — The warp primitives that run inside each block
- **`ternary-shared-memory`** — Detailed shared memory layout planning and bank conflict analysis
- **`ternary-register-file`** — Register allocation for kernel variables
- **`ternary-constant-cache`** — Cache simulation for read-only ternary constants

## Performance Notes

- **Packing advantage**: 1M elements → 62,500 threads instead of 1M. This is a 16× reduction in thread management overhead.
- **Block sizing**: Default 1024 threads/block is near-optimal for most GPUs. Smaller blocks (256, 512) help when shared memory or register pressure is high.
- **Shared memory padding**: Costs ~3% overhead but eliminates bank conflicts. Always use it for production kernels.

## Open Questions

- **Dynamic parallelism**: No support for device-side kernel launches. Would require modeling launch queues.
- **Multi-GPU**: No support for splitting grids across GPUs. Would need communication-aware partitioning.
- **Tensor core mapping**: Modern GPUs have tensor cores that could accelerate packed ternary operations. No mapping exists yet.

## License

MIT OR Apache-2.0
