# Official Evaluation Runbook — GP13 Volumes (Metadata & Cost Estimates)

**Status: engineering/runbook only; no official attainment/read-text claim; no full-volume inference has been run.** This file records live public-S3 metadata (read 2026-12-19) for the 13 GP13 8–9 µm masked volumes, the reserved highest-z-third boundary derived from the official rule, and tile/cost estimates for the current candidate inference script (`candidate_infer_v2.py`). Volume enumeration is public metadata only; no data from these volumes was used to train, fine-tune, distill, or initialise the candidate. Development-time inference on reserved regions is allowed by the rules; the smoke runs in `RESERVED_REGION_SMOKE.md` are engineering-only.

## Live metadata and reserved third

Reserved zone = highest 1/3 of each listed volume's z-voxel range. We use `reserved_z_start = ceil(2*Z/3) = (2*Z+2)//3` as the conservative first z index; the official rule says the highest 1/3 of the z range, so evaluator implementations should be treated as authoritative. All volumes are Zarr v2, uint8 (`|u1`), chunks `128^3`, compressor `null`, public S3 bucket `vesuvius-challenge-open-data`.

| Volume | S3 path under `volumes/` | Native shape (Z,Y,X) | Pitch (µm) | Reserved z start | Reserved z slices |
|---|---|---|---:|---:|---:|
| PHerc0125 | `20250821151825-9.362um-1.2m-113keV-masked.zarr/` | 20840×8387×8387 | 9.362 | 13894 | 6946 |
| PHerc0191 | `20250821151635-9.362um-1.2m-113keV-masked.zarr/` | 18977×8387×8387 | 9.362 | 12652 | 6325 |
| PHerc0211 | `20250821151803-9.362um-1.2m-113keV-masked.zarr/` | 19416×7948×7948 | 9.362 | 12944 | 6472 |
| PHerc0257 | `20250821151750-9.362um-1.2m-113keV-masked.zarr/` | 18872×8388×8388 | 9.362 | 12582 | 6290 |
| PHerc0268 | `20251110183117-8.640um-1.2m-116keV-masked.zarr/` | 14833×12145×12145 | 8.64 | 9889 | 4944 |
| PHerc0358 | `20250821151737-9.362um-1.2m-113keV-masked.zarr/` | 14744×7783×7783 | 9.362 | 9830 | 4914 |
| PHerc0800 | `20250521135224-8.640um-1.2m-116keV-masked.zarr/` | 24298×9867×9867 | 8.64 | 16199 | 8099 |
| PHerc0813 | `20250821151723-9.362um-1.2m-113keV-masked.zarr/` | 16993×7947×7947 | 9.362 | 11329 | 5664 |
| PHerc0826 | `20250821151701-9.362um-1.2m-113keV-masked.zarr/` | 16920×8169×8169 | 9.362 | 11280 | 5640 |
| PHerc1203 | `20250820131727-9.362um-1.2m-113keV-masked.zarr/` | 18977×6844×6844 | 9.362 | 12652 | 6325 |
| PHerc1218 | `20250521120456-8.640um-1.2m-116keV-masked.zarr/` | 23247×7593×7593 | 8.64 | 15498 | 7749 |
| PHerc1447 | `20250521151220-8.640um-1.2m-116keV-masked.zarr/` | 24297×8343×8343 | 8.64 | 16198 | 8099 |
| PHerc1545 | `20250821151648-9.362um-1.2m-113keV-masked.zarr/` | 20961×7506×7506 | 9.362 | 13974 | 6987 |

## Tile and cost estimates (fixed current settings)

Candidate settings: single crop `80×128×128` native voxels, stride `40×64×64`, FP32 deterministic, batch 1, V100 32GB. Physical crop extent at 9.362 µm = `0.749×1.198×1.198 mm`; at 8.640 µm = `0.691×1.106×1.106 mm` — both below the 2.5 mm/edge inference limit. Tile counts are exact for the script's global origin lattice (`axis_origins`) on the live shapes; reserved count = tiles intersecting `z >= reserved_z_start`. GPU-hour estimates use the measured v2 synthetic-ROI rate **3.82 tiles/s** (176.45 s for 675 tiles, `PERFORMANCE_BENCHMARK.md`) and are extrapolations, not measured full-volume runs.

| Volume | Full-z tiles | Full-z est GPUh @3.82 t/s | Reserved-zone tiles | Reserved est GPUh | Dense 32³ output chunks GiB (full vol) |
|---|---:|---:|---:|---:|---:|
| PHerc0125 | 8,923,720 | 648.9 | 2,986,014 | 217.1 | 1376.3 |
| PHerc0191 | 8,134,314 | 591.5 | 2,728,599 | 198.4 | 1253.9 |
| PHerc0211 | 7,457,360 | 542.3 | 2,506,288 | 182.2 | 1148.5 |
| PHerc0257 | 8,082,831 | 587.8 | 2,711,438 | 197.2 | 1245.4 |
| PHerc0268 | 13,216,770 | 961.1 | 4,429,404 | 322.1 | 2044.7 |
| PHerc0358 | 5,387,888 | 391.8 | 1,815,484 | 132.0 | 837.6 |
| PHerc0800 | 14,395,612 | 1046.8 | 4,838,064 | 351.8 | 2214.5 |
| PHerc0813 | 6,519,424 | 474.1 | 2,183,392 | 158.8 | 1006.6 |
| PHerc0826 | 6,806,438 | 494.9 | 2,274,189 | 165.4 | 1058.0 |
| PHerc1203 | 5,325,864 | 387.3 | 1,786,524 | 129.9 | 830.2 |
| PHerc1218 | 8,089,844 | 588.3 | 2,715,180 | 197.4 | 1256.7 |
| PHerc1447 | 10,258,300 | 746.0 | 3,447,600 | 250.7 | 1580.0 |
| PHerc1545 | 7,173,036 | 521.6 | 2,409,264 | 175.2 | 1105.6 |

**Totals (13 volumes):** full-z 109,771,401 tiles ≈ **7982 GPUh** single V100; reserved third 36,831,440 tiles ≈ **2678 GPUh**; dense output footprint if all 32³ chunks were materialised ≈ **16.6 TiB**. Sparse native-grid output writes only ROI blocks, so disk is proportional to selected z-range; compute remains proportional to intersecting tiles.

**Implication:** the current fixed crop/stride is suitable for correctness tests and z-ROI runs, but single-V100 whole-volume or whole-reserved-zone evaluation is not practical (thousands of GPU-hours). The official 2.5 mm limit allows larger crops (e.g. 256³ at 9 µm); a larger-crop/larger-stride inference variant and multi-GPU sharding would be needed for full-reserved-zone runs. This is an engineering limitation, disclosed honestly; no 13-volume run was performed here.

## Command templates

Use the same weights and settings for every volume (no per-scroll tuning). The current public weight is the v3 multi-segment model-only extract (`weights/reconstruct_weights.py` → `weights/candidate_model_model_only.pt`, SHA256 `acbf3b435d5676c07a89d02fd482a3f5fbd014c07c630deefa70c825dbd5f67f`); the full checkpoint SHA256 is `b9892477a4dbd791280139a84dafbd7c49f4085d0ac5adf74fbf1f998ddeac10` (historical D1 full SHA `154ee733…` is retained in evidence).

```bash
# Whole volume (sparse global native-grid code.zarr/0; block-aligned ROI blocks only)
python candidate_infer_v2.py \
  --zarr <mounted_or_local>/<volume>.zarr/0 --out <out_dir> \
  --native-spacing-um <pitch> --config deploy_model_config.json \
  --weights weights/candidate_model_model_only.pt --device cuda \
  --villa-root vendor/villa --output-manifest <out_dir>/manifest.json

# Reserved highest-z third (z-ROI; --origin/--shape are z,y,x)
# <reserved_z_start> and <shape> from the table above; output block_box aligns outward to 32-voxel blocks.
python candidate_infer_v2.py \
  --zarr <mounted_or_local>/<volume>.zarr/0 --out <out_dir> \
  --origin 0 0 <reserved_z_start> --shape <Z-reserved_z_start> <Y> <X> \
  --native-spacing-um <pitch> --config deploy_model_config.json \
  --weights weights/candidate_model_model_only.pt --device cuda \
  --villa-root vendor/villa --output-manifest <out_dir>/manifest.json
```

- Each forward receives only one `80×128×128` crop read from the input Zarr; no segmentation, mesh, second channel, or outside-crop information is passed.
- Post-processing is limited to per-crop robust-MAD normalization and separable-Hann blending of overlapping adjacent crop predictions (allowed simple blending).
- `--resume` / `--repair` resume or repair incomplete outputs using `.stream-meta` / journal state; chunks are 32³ uint8 codes `clip(floor(10*logit)+128,1,255)`, `0` = no prediction.
- Output Zarr shape is the full native input shape; only ROI blocks are written (sparse).

## Compliance notes

- Training data for this candidate is limited to PHercParis4 w00 level2 patches listed in `TRAINING_DATA_MANIFEST.md` (no GP13 reserved regions, no PHerc0172, no PHerc1447/PHerc0306B).
- The 13 GP13 paths above are listed for evaluation-run planning only; none was used for training. `PHerc1447` is a GP13 member and remains excluded from all training/derivative use.
- No inference run modifies model weights or creates training data.


## Inference crop-size probe (V100 32GB, FP32 batch 1, deterministic)

A quick forward-only probe (random input, candidate weights, cuDNN disabled, same architecture) tested whether larger contract-allowed crops could reduce tile count. Model load 4.84 s; peak memory includes loaded weights.

| Crop (z,y,x) | Forward s | Peak GPU MiB | Result |
|---|---:|---:|---|
| 80×128×128 (current) | 0.272 | 9,777 | fits; baseline |
| 80×160×160 | 0.566 | 15,052 | fits; slower per effective stride volume |
| 80×192×192 | 1.450 | 21,501 | fits; slower per effective stride volume |
| 80×256×256 | — | — | OOM at FP32 batch 1 on 32 GB |
| 128×192×192 | — | — | OOM |
| 128×256×256 | — | — | OOM |

Takeaway: simply increasing crop size on this architecture/V100 is not a free speedup (per-tile cost grows superlinearly; 256³ FP32 OOMs). The current `80×128×128`/`40×64×64` crop is efficient per output voxel for this model. Full-reserved-zone feasibility would require batching/sharding across GPUs and/or a re-trained architecture with larger receptive/crop settings validated under the contract, not an unvalidated runtime crop change. Raw probe: `evidence/crop_size_probe.json`. No quality claim; candidate settings unchanged.


## Full-shape global-origin ROI smoke and LRU setting (PHerc0125)

We ran the real candidate on a local input Zarr carrying the **full global shape `[20840, 8387, 8387]`** (chunks `128^3`) but with only 12 real chunks around the reserved ROI (other chunks filled 0 by the reader), using `--origin 15000 4000 4000 --shape 80 128 128`. Output metadata was full native shape `[20840, 8387, 8387]` with only 64 sparse `32^3` chunks written in the block-aligned box `[14976,15104] x [4000,4128] x [4000,4128]`; both runs `complete=true`, missing 0, bad 0, peak GPU 9777.17 MiB, `reader_missing_chunks=15` (expected only because the local test Zarr omitted context chunks; a full mounted volume has them present).

| Setting | Tiles forwarded | Elapsed s | Output |
|---|---:|---:|---|
| default `--lru-tiles 32` | 148 | 38.461 | 64 chunks byte-identical |
| `--lru-tiles 512` | 80 | 20.989 | 64 chunks byte-identical (tree SHA256 `9a40f07193609be248be77356ede58912242e9dce510f003064b140be2bafd69` — see evidence JSON) |

**Recommendation / public script default:** use `--lru-tiles 512` (CPU cache only; ~2.5 GB worst case) for whole-volume/ROI runs. The pre-change default 32 was memory-light but caused tile eviction/recomputation at ROI boundaries in this test (148 vs 80 forwards, ~1.83x slower; both outputs byte-identical). The public `candidate_infer_v2.py` default is therefore changed to 512; pass `--lru-tiles 32` to reproduce the old memory-light setting. This was a real full-shape metadata/global-origin-grid IO test, not a full-volume run. Evidence: `evidence/reserved_region_smoke/fullshape/{source.json,metrics.json,manifest_lru32.json,manifest_lru512.json}`.
