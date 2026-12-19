# Full-Volume Scaling Estimate (Candidate Native Tiling, z32 Slabs)

**These are estimates from the V100 synthetic benchmark, not full 13-volume runs.**

- Measured (candidate_infer_v2, V100, FP32 cuDNN off batch1, synthetic 160x1024x1024 input,
  ROI 80x1024x1024): 675 tile forwards, 3072 sparse blocks/chunks (98 MB), 176.45 s ≈ 3.82 tiles/s,
  peak GPU 9777 MiB, RSS 3.87 GB.
- Candidate crop: 80x128x128 native voxels, stride 40/64/64. For native XY shape Y×X, tile origins
  per axis: `ceil((Y-128)/64)+1` (with last edge origin) for Y>=128; times 2–3 z-origin rows for a
  32-native-z ROI slab (depends on full-volume z alignment and ROI origin).
- Using `release_limits.json` `z32_xy` native shapes for the 13 GP13/2027 volumes:

| Volume | native (32,Y,X) | pitch um | y origins | x origins | tiles (2 z rows) | tiles (3 z rows) |
|---|---|---:|---:|---:|---:|---:|
| PHerc0125 | 32, 8387, 8387 | 9.362 | 131 | 131 | 34,322 | 51,483 |
| PHerc0191 | 32, 8387, 8387 | 9.362 | 131 | 131 | 34,322 | 51,483 |
| PHerc0211 | 32, 7948, 7948 | 9.362 | 124 | 124 | 30,752 | 46,128 |
| PHerc0257 | 32, 8388, 8388 | 9.362 | 131 | 131 | 34,322 | 51,483 |
| PHerc0268 | 32, 12145, 12145 | 8.64 | 189 | 189 | 71,442 | 107,163 |
| PHerc0358 | 32, 7783, 7783 | 9.362 | 121 | 121 | 29,282 | 43,923 |
| PHerc0800 | 32, 9867, 9867 | 8.64 | 154 | 154 | 47,432 | 71,148 |
| PHerc0813 | 32, 7947, 7947 | 9.362 | 124 | 124 | 30,752 | 46,128 |
| PHerc0826 | 32, 8169, 8169 | 9.362 | 127 | 127 | 32,258 | 48,387 |
| PHerc1203 | 32, 6844, 6844 | 9.362 | 106 | 106 | 22,472 | 33,708 |
| PHerc1218 | 32, 7593, 7593 | 8.64 | 118 | 118 | 27,848 | 41,772 |
| PHerc1447 | 32, 8343, 8343 | 8.64 | 130 | 130 | 33,800 | 50,700 |
| PHerc1545 | 32, 7506, 7506 | 9.362 | 117 | 117 | 27,378 | 41,067 |
| **Total** | | | | | **456,382** | **684,573** |

- At 3.82 tiles/s: **~33.1 h (~1.4 GPU-days)** for 456k tiles (2 z-origin rows) to **~49.7 h
  (~2.1 GPU-days)** for 685k tiles (3 z-origin rows), excluding model load/setup and with 256
  missing synthetic input chunks (slightly optimistic I/O). Full z (not just a 32-layer slab) is
  far larger and still requires z-ROI/parallel workers.
- Dense native-grid chunk storage for z32 full XY across the 13 volumes ≈ 922,248 chunks × 32 KiB
  ≈ **28.1 GiB**; sparse z-ROI should be used to write only requested regions.
