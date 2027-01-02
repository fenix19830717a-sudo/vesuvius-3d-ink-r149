# Run Instructions — Stage Candidate `candidate_infer.py`

> Freeze 2027-01-02 (rev T13, 2027-01-02): measured V100 cuda throughput on one real volume (PHerc0139 9.362 µm, non-reserved; OUT-OF-RANGE of the 8–9 µm evaluation band and of the 9.6 µm training nominal — a single reference point, not an 8–9 µm benchmark) is in `outputs/jan2027/r3_throughput/`. Whole-volume runtime remains an extrapolation from that single measured spacing (WRITEUP §9.2/§9.7).

## Requirements

- Python 3.12/3.14 with `torch` (verified 2.10.0+cu129), `numpy`; optional `numcodecs` if input
  zarr chunks use blosc. The script itself imports only stdlib/numpy/torch; `vendor/villa` supplies
  the Vesuvius model code.
- Vendor path: either pass `--villa-root "$PWD/vendor/villa"` or set
  `VESUVIUS_VILLA_SRC="$PWD/vendor/villa"` (must contain `vesuvius/src`).
- GPU recommended; CPU works but slower (clean-venv CPU fixture test 9.6 s; V100 2.19 s after load).
- Deterministic settings are enforced on import: `cudnn.enabled=False`, `cudnn.deterministic=True`,
  `cudnn.benchmark=False`, TF32 off, batch 1.

## Input

`--zarr` points to a local Zarr v2 array directory (contains `.zarray`) with native axis order ZYX,
uint8/int16/float32 data; chunks arbitrary; missing chunks are filled with `fill_value` (counted in
manifest; use `--missing-chunk-policy error` to fail closed). Geometry is native voxel grid.

## Commands

Full XY of a z-range (recommended for evaluation runs; sparse output keeps disk bounded):

```bash
cd submission_stage_20261219
export VESUVIUS_VILLA_SRC="$PWD/vendor/villa"
CUDA_VISIBLE_DEVICES=0 python -B candidate_infer.py \
  --zarr /path/to/volume_level.zarr \
  --out /path/to/out_zrange \
  --z-range 10000 10080 \
  --native-spacing-um 9.362 \
  --config deploy_model_config.json \
  --weights weights/candidate_model.pth \
  --device cuda \
  --output-manifest /path/to/out_zrange/manifest.json
```

Arbitrary native ROI:

```bash
python -B candidate_infer.py --zarr /path/to/volume_level.zarr --out out_roi \
  --origin 80 32 32 --shape 80 128 128 --native-spacing-um 9.6 \
  --config deploy_model_config.json --weights weights/candidate_model.pth --device cuda
```

Defaults: crop native shape 80x128x128; stride 40/64/64; Hann blend floor 1e-3; lru tiles 16;
lru chunks 256; `--resume` / `--repair` validate `.stream-meta`; `--output-manifest` writes runtime
and verification JSON. `--forward mock` is for CPU tests only.

## Output layout

`<out>/code.zarr/0`: Zarr v2 uint8, chunks 32^3, compressor null, shape = full native input volume
shape; only 32-aligned blocks intersecting the requested ROI are written; missing chunks read as 0
(no prediction). Encoding: `code = clip(floor(10*logit)+128, 1, 255)`, 0 = no prediction.
`<out>/.stream-meta`: params hash, output shape, block_box, per-block chunk SHA256/codes SHA256,
`complete`. `<out>/code.zarr/0/.zattrs`: voxel_size_um, native index mapping, ROI, block_box,
checkpoint SHA, encoding. The manifest records tiles forwarded, blocks written, elapsed, missing
chunks, verify stats.

Note: output is on the native input voxel grid. The model's own input/training spacing is
**9.6 um** (PHercParis4 level 2, nominal; `--native-spacing-um` default 9.6), not the 4.8 um
gambiarra baseline grid, and no resampling to 4.8 um happens or is targeted. The script reports
voxel_size_um in `.zattrs`; downstream rendering should use that spacing.

## Tests

```bash
# CPU mock; self-contained synthetic fixture (no GPU)
PYTHONPATH="$PWD/vendor/villa/vesuvius/src" python -B tests/test_candidate_infer.py
# real weights CPU on a small synthetic fixture (clean venv compatible; ~10 s)
python -B candidate_infer.py --zarr /tmp/pkg_synth_192x128x128 --out /tmp/pkg_real_test \
  --origin 0 0 0 --shape 80 128 128 --native-spacing-um 9.6 \
  --config deploy_model_config.json --weights weights/candidate_model.pth \
  --device cpu --villa-root "$PWD/vendor/villa"
```

## Known limitations

- Native 8-9 um volumes applied directly without resampling to training nominal 9.6 um; scale differs
  ~0-10% across scrolls. Same weights/settings are still applied to every scroll.
- Sparse native-grid output; dense full-volume output is intentionally not written. Whole-volume runtime on a full 8–9 µm scroll is an extrapolation from per-patch V100 throughput measured at one spacing (9.362 µm, non-reserved; OUT-OF-RANGE of the 9.6 µm training nominal); use z-ROI; 50% overlap means ~2x tile work.
- `--block-size` fixed 32 (chunk aligned); ROI is rounded outward to 32-aligned blocks.
- No D2 geometry auxiliary head; no read-text/gold/official attainment claim.
