# Candidate Inference Performance Benchmark (V100, 2026-12-19)

## `candidate_infer_v2.py` optimizations vs v1
- **O(1) journal metadata**: per-block records appended to `stream-journal.jsonl`; `.stream-meta` is a small header saved on init/finalize (v1 rewrote a growing full metadata JSON on every block -> O(N^2)).
- **Optional fsync**: `--fsync-chunks` / `--fsync-meta` default off (atomic temp+rename per chunk; journal append); enable for power-loss durability.
- **z-innermost output block order** (`y_x_z`) and `--lru-tiles 512` (default in public `candidate_infer_v2.py` after the full-shape ROI test; old default 32 caused 148 vs 80 forwards at ROI boundaries with byte-identical output) improve tile reuse. Use `--lru-tiles 32` to reproduce the earlier memory-light setting.
- Same single-crop inference contract, same window/blending/code encoding; `candidate_infer_v2.py` was verified **code-identical** to v1 on real fixture PHerc0800 (48 sparse chunks, changed=0).

## Large-ROI synthetic stress (V100)
- Input: synthetic uint8 Zarr v2 shape 160x1024x1024 (chunks 64^3), ROI origin(0,0,0) shape(80,1024,1024), 9.6 µm.
- Output: global shape (160,1024,1024), sparse 3072 blocks/chunks, 98 MB; verify complete (missing=0, bad=0).
- Runtime (model load excluded in manifest): **176.45 s** for 675 tile forwards + 3072 blocks written;
  `tiles_forwarded=675`, throughput **3.82 tiles/s**, peak GPU **9777.17 MiB**, max RSS ~3.87 GB,
  CPU 101% (single-thread Python/reader).
- Tile-local time ≈0.26 s/tile (FP32, cuDNN off, batch1, 80x128x128 native crop).
- Synthetic fixture had 256 missing input chunks (z boundary not written by generator) filled by reader;
  this slightly understates I/O; real scroll chunks are fully available. Not a full 13-volume run.

## Scaling note (extrapolation only)
13 volumes z32 XY from release_limits (~3.28M gambiarra 4.8 µm tiles) is a different tiling; the
candidate's native 80x128x128 crop (stride 40/64/64) covers a larger physical FOV per crop. For a
32-native-z full-XY slab, candidate tile count ≈ 3 z-origins × ceil(Y/64)×ceil(X/64) per scroll
(e.g. ~108k tiles for 12145×12145 native XY) → roughly 8 h at 3.82 tiles/s for that scroll
(excluding setup/writes), still requiring z-ROI or parallel workers for full volumes. Full 13-volume
and full-z runtime remains unmeasured.


## Optional FP16 autocast (`--amp`, default off)

`candidate_infer_v2.py --amp` enables `torch.autocast('cuda', dtype=torch.float16)` for CUDA forward; default remains FP32 and all parity results above used FP32. Engineering probe on V100 (public reconstructed weights, same config):

| Setting | Time | Peak GPU |
|---|---:|---:|
| FP32 single (warm) | ~0.219 s | 9,777 MiB |
| FP16 single | 0.169 s | 5,099 MiB |
| FP16 batch 2 | 0.326 s (6.13 tiles/s) | 5,505 MiB |
| FP16 batch 4 | 0.644 s (6.21 tiles/s) | 6,258 MiB |

Dev comparison on all 114 w00 dev patches (same-scroll dev only): AUROC `0.9573216 -> 0.9573228`, AUPRC `0.9335110 -> 0.9334947`, BA `0.8843748 -> 0.8843758`, macro AUROC `0.941631 -> 0.941636` (deltas ~1e-6 to 1.6e-5); logits mean abs diff 0.00094, max abs 0.012; 0.98% of code values differ (mostly 1 LSB). On the real PHerc0125 reserved crop, `--amp` completed 48/48 chunks with peak 5,090.98 MiB and 0.78% code differences vs FP32. Cross-scroll dev comparison under FP16 (same 30 crops and fixed `__getitem__` surfaces, cuDNN disabled in the eval script for comparability; dev diagnostics only): R67 PHerc0500P2 AUROC `0.5464285 -> 0.5464496` (+2.1e-5), AUPRC `0.5141182 -> 0.5141277` (+9.5e-6), BA `0.5191936 -> 0.5192288`; R68 PHerc0841 AUROC `0.8182178 -> 0.8182507` (+3.3e-5), AUPRC `0.4301466 -> 0.4301424` (-4.2e-6), BA `0.7035167 -> 0.7035632`; FP16 peak 5289.35 MiB and 7.75/7.86 s per 30 crops in the eval script. These remain dev diagnostics (R67 non-blind mixed; R68 provenance-gate failed), not official/gold. If using `--amp`, apply the same precision to every evaluation scroll. Raw evidence: `evidence/amp_probe.json`.
