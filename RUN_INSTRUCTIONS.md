# Run Instructions — Stage Candidate `candidate_infer.py`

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

## Performance-optimized v2 and official wrapper (recommended for evaluation)

The frozen stage script `candidate_infer.py` (v1) remains unchanged. For evaluation runs use the
output-equivalent `candidate_infer_v2.py` (O(1) journal metadata, optional fsync, z-innermost block
order, default `--lru-tiles 512`) via the wrapper, which reconstructs the model-only weights if
needed and applies fixed candidate settings:

```bash
# Choose one ROI form:
DEVICE=cuda bash run_official_inference.sh \
  --zarr /path/to/volume.zarr/0 --out /path/to/out_reserved \
  --native-spacing-um 9.362 \
  --origin 0 0 <reserved_z_start> --shape <Z-zstart> <Y> <X> \
  --output-manifest /path/to/out_reserved/manifest.json
DEVICE=cuda bash run_official_inference.sh \
  --zarr /path/to/volume.zarr/0 --out /path/to/out_zrange \
  --native-spacing-um 9.362 --z-range 10000 10080 \
  --output-manifest /path/to/out_zrange/manifest.json
```

`--origin/--shape` and `--z-range` are in native ZYX coordinates/order. Output layout and code
encoding are identical to v1 (`code.zarr/0` full native shape, sparse 32^3 chunks, uint8 codes);
v2 was verified byte-identical to v1 on the real fixture and to the stage full checkpoint output on
a real PHerc0125 reserved crop using the public reconstructed model-only weights (see
`RESERVED_REGION_SMOKE.md`). See `OFFICIAL_EVALUATION_RUNBOOK.md` for 13-volume metadata, reserved-z
boundaries, cost estimates, and `--lru-tiles 512` rationale. `python3 -B tests/test_candidate_infer_v2.py`
runs the self-contained v2 CPU mock suite (default lru512, z-range, resume/repair, >2.5mm rejection). Optional `--amp` enables CUDA FP16 autocast (default FP32; peak ~5.1 GB vs 9.8 GB on V100; w00 dev and R67/R68 cross-scroll dev metrics within ~3e-5 AUROC; use the same precision on every evaluation scroll; see `PERFORMANCE_BENCHMARK.md`).

## Output layout

`<out>/code.zarr/0`: Zarr v2 uint8, chunks 32^3, compressor null, shape = full native input volume
shape; only 32-aligned blocks intersecting the requested ROI are written; missing chunks read as 0
(no prediction). Encoding: `code = clip(floor(10*logit)+128, 1, 255)`, 0 = no prediction.
`<out>/.stream-meta`: params hash, output shape, block_box, per-block chunk SHA256/codes SHA256,
`complete`. `<out>/code.zarr/0/.zattrs`: voxel_size_um, native index mapping, ROI, block_box,
checkpoint SHA, encoding. The manifest records tiles forwarded, blocks written, elapsed, missing
chunks, verify stats.

Note: output is on the native input voxel grid (not resampled to 4.8 um). The script reports
voxel_size_um in `.zattrs`; downstream rendering should use that spacing. This matches the
candidate model's training grid (level2 ~9.6 um).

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
- Sparse native-grid output; dense full-volume output is intentionally not written. Whole-volume
  runtime on a full 8-9 um scroll is not benchmarked; use z-ROI; 50% overlap means ~2x tile work.
- `--block-size` fixed 32 (chunk aligned); ROI is rounded outward to 32-aligned blocks.
- No D2 geometry auxiliary head; no read-text/gold/official attainment claim.
