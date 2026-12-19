# Windows acceptance run

Measured December 11, 2026 in an optimized Windows build with Rust 1.100.1. Host: Ryzen 9 3900X (12 cores), 127.9 GiB RAM, RTX 3090 Ti (NVIDIA 610.88 / Windows driver 32.0.16.1088), Samsung 980 PRO NVMe SSD. The selected wgpu backend was Vulkan. Each dataset had one active **river=255** layer. Tile budgets were 512 MiB CPU and 256 MiB GPU, with reusable GPU grids reported separately.

| Metric | Editor pair, 8,193 × 8,193 | Generated, 20,001 × 20,003 |
|---|---:|---:|
| PNG input size | 62.43 MiB | 27.25 MiB |
| Prepare into a new cache | 4.84 s | 24.48 s |
| Peak prepare process working set | 18.24 MiB | 21.31 MiB |
| Cache on disk, without optional presence summaries | 261.87 MiB | 1,562.57 MiB |
| Warm open to first terrain frame | 0.90 s | 0.84 s |
| Distant jump to settled source detail | 33.04 ms | 5.19 ms |
| 1080p flight frame time, median / p95 | 1.50 / 12.79 ms | 1.77 / 12.82 ms |
| Settled flight frame time, median / p95 | 2.53 / 12.79 ms | 2.12 / 12.82 ms |
| Peak viewer process working set | 190.71 MiB | 156.55 MiB |
| Peak CPU tile cache payload | 15.06 MiB | 15.74 MiB |
| Peak estimated GPU tile residency | 21.23 MiB | 22.38 MiB |
| Peak reusable GPU index grids | 1.52 MiB | 4.48 MiB |
| Settled 1280 × 720 offscreen close-up | 0.65 s | 0.57 s |

Both runs met the initial targets of 2 seconds to a warm overview and 33 ms steady p95 at 1080p. The window reopened the scene saved by the offscreen renderer. Each flight ran the same four-second camera path twice. Frame times are app frame intervals, not a display scan-out measurement; settled samples exclude streaming frames. Peak process working set was sampled while each child process ran; GPU tile residency is an aligned payload estimate, not total driver allocation. “Prepare into a new cache” means no preexisting terrain packs; the operating system file cache was not flushed.

- **Editor pair:** the region scan found 1,272,540 exact water samples. The steepest matching pixel was **(5461, 7849)**: raw height **6284**, elevation **3068.41 m**, physical slope **72.65°**, river byte **255**. The requested close-up settled with eight level-zero patches and one coarser peripheral patch.
- **Generated:** probed **(16001, 10001)**: raw height **31579**, elevation **15419.67 m**, physical slope **79.80°**, river byte **255**. The close-up consisted of two level-zero patches and visibly retained the one-source-pixel river.

Reproduce with [scripts/benchmark.ps1](scripts/benchmark.ps1). The script writes the JSON results, captures and scenes under the ignored **local/benchmarks/** directory. The private editor inputs and generated data are not part of the repository.
