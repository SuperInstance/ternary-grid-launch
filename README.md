# ternary-grid-launch

[![Tests](https://img.shields.io/badge/tests-22%20passing-brightgreen)]()
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue)]()

**Grid/block launch configuration for ternary GPU kernels.**

This crate computes optimal grid and block dimensions for launching GPU kernels that process ternary (trit-based) data. It accounts for **16-trit packing** — where 16 trits are packed into a single 32-bit word using 2 bits per trit — and provides occupancy estimation and shared memory sizing utilities.

## Why Ternary Grid Launch?

Standard GPU launch configurations assume one element per thread. Ternary kernels change the math: each thread processes a packed word of 16 trits, dramatically reducing the number of threads needed. This crate handles the dimensioning automatically for 1D, 2D, and 3D data.

## Quick Start

```rust
use ternary_grid_launch::*;

// Launch a kernel over 1 million ternary elements
let cfg = compute_grid_1d(1_000_000);
println!("Grid: {:?}", cfg.grid);       // e.g., (61, 1, 1)
println!("Block: {:?}", cfg.block);     // e.g., (1024, 1, 1)
println!("Packed words: {}", cfg.packed_words); // 62,500

// 2D image of ternary data
let img = compute_grid_2d(1920, 1080);
println!("Covering {} elements", img.total_elements);

// 3D volume
let vol = compute_grid_3d(64, 64, 64);
println!("{} total threads", vol.total_threads);
```

## Core API

### `compute_grid_1d(n)`

Compute grid/block for `n` ternary elements. With 16-trit packing, threads needed = ⌈n/16⌉.

### `compute_grid_2d(width, height)`

2D grid for images. Uses square-ish block dimensions, packed along x.

### `compute_grid_3d(x, y, z)`

3D grid for volumetric data. Uses cube-root block sizing for balanced coverage.

### Custom Parameters

Each function has a `_with_params` variant accepting a custom `max_threads_per_block`:

```rust
let cfg = compute_grid_1d_with_params(100_000, 256);
assert!(cfg.threads_per_block <= 256);
```

## `TernaryGridConfig`

The returned configuration struct:

| Field | Description |
|-------|-------------|
| `grid` | Grid dimensions (x, y, z) |
| `block` | Block dimensions (x, y, z) |
| `total_elements` | Number of ternary elements |
| `packed_words` | Number of packed 32-bit words |
| `threads_per_block` | Threads in each block |
| `total_threads` | Total threads across all blocks |

Methods:
- `total_blocks()` — Total blocks in the grid
- `occupancy_ratio()` — Threads-to-elements ratio

## Occupancy Estimation

```rust
use ternary_grid_launch::*;

let params = OccupancyParams::default(); // RTX 3080-class defaults
let est = estimate_occupancy(
    256,    // threads per block
    4096,   // shared memory per block (bytes)
    32,     // registers per thread
    &params,
);

println!("Blocks/SM: {}", est.blocks_per_sm);
println!("Occupancy: {:.1}%", est.occupancy * 100.0);
```

`OccupancyParams` models GPU hardware limits (threads/SM, blocks/SM, shared memory, registers). The estimator computes how many blocks fit per SM based on all resource constraints.

## Shared Memory Sizing

```rust
// 4096 trits, no padding
let size = shared_memory_size(4096, false);  // 1024 bytes

// With bank-conflict-free padding
let padded = shared_memory_size(4096, true);  // larger, conflict-free

// 2D tile
let tile = shared_memory_tile_2d(32, 32, true);
```

## 16-Trit Packing

Each ternary value uses 2 bits:
- `10` = −1 (Negative)
- `00` = 0 (Zero)  
- `01` = +1 (Positive)

16 trits × 2 bits = 32 bits = one `u32` word. This means a kernel processing N ternary elements only needs ⌈N/16⌉ threads — a 16× reduction compared to naive one-element-per-thread approaches.

## Testing

```bash
cargo test
```

22 tests covering: 1D/2D/3D grid coverage, packing efficiency, occupancy limits, and shared memory sizing.

## License

MIT OR Apache-2.0
