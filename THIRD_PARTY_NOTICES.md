# Third-Party Notices — Stage Candidate Package

Scope: this repository and the frozen stage package `submission_stage_20261219`. This file lists every third-party component
that the package builds on, redistributes, or links against, with the license
that governs it. Nothing here is relicensed by this package's `LICENSE`.

## 1. Model architecture / code

| Component | Location | License |
|---|---|---|
| ScrollPrize Villa snapshot (commit `f182f60bde294c50583515b7a1e97e44386af848`) | `vendor/villa` | MIT (`vendor/villa/LICENSE`) |
| DINOVOL code (DINOv3 evaluation/model code vendored by Villa) | `vendor/villa/dinovol` | MIT (`vendor/villa/dinovol/LICENSE`); Meta DINOv3 model-license note and Apache-2.0 material in `vendor/villa/dinovol/LICENSES/` (`DINOv3-LICENSE.md`, `Apache-2.0.txt`) |

Used only to construct and run the `vesuvius_unet` architecture. Candidate
inference does **not** use DINOVOL weights, DINOv3 checkpoints, or any external
geometry; no upstream model weight file is bundled with the exception of the
candidate weights described in §2.

## 2. Weights in this package

- `weights/candidate_model.pth` is the **v4** candidate (`extra867_ft_s42_500`), derived from
  project-local `runs/ink_full3d/ckpt_012000.pth` (trained from random
  initialization on PHercParis4 w00 only, per checkpoint config), fine-tuned
  on the 791-patch PHercParis4 w00 split, then fine-tuned on the v3 line (500 steps on 867 extra
  public PHercParis4 patches) and a further 1000 steps on all 14,298 extra public PHercParis4
  patches (7 segments) + 300 cached w00 train patches (50/50 balanced)
  (`evidence/extra_public_segments_manifest.json`, `evidence/v4_fullms_report.json`).
  **Shipped weight = model-only extract** (`{'model': state_dict}`): same model state dict,
  SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`, 407,914,179 bytes —
  shipped as `weights/candidate_model.pth` in the frozen package and as the GitHub Release
  `jan2027-candidate-v1` asset. `candidate_infer.py` loads the model-only form directly.
  Full training-checkpoint form SHA256 `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56`
  (778 MiB) is a training artifact only — not shipped and not a release asset.
  License: CC BY-NC 4.0 (`LICENSE`, `LICENSE-WEIGHTS.md`).
- It is **not** the official `gambiarra` baseline weights (`weights/model.safetensors`,
  sha `a3986efb...`), is not derived from PHerc0172, and is not derived from any
  GP13 reserved region.
- No upstream gambiarra weight file is bundled in this package.

## 3. Data

- PHercParis4 level-0/level-2 CT scan: Vesuvius Challenge open data
  (`s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/`).
  Not redistributed in this package; only patch coordinates/hashes are listed.
  Nominal training grid is level 2 = **9.6 um** (2.4 um scan / downsample 4).
- PHercParis4 w00 ink labels and supervision mask: public Vesuvius Challenge open
  data `s3://vesuvius-challenge-open-data/PHercParis4/segments/20231016151002/ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr/`
  (26 objects, 718,700 bytes; hashes in `evidence/public_training_data_hashes.json`;
  fetch script `training/fetch_public_training_data.py`; see `TRAINING_DATA_RELEASE.md`).
  Local backups matched all 26 public files byte-for-byte (0 mismatches).
  Labels are **not** redistributed in this package; only coordinates and hashes appear
  in `TRAINING_DATA_MANIFEST.md` / `evidence/training_data_manifest.json`.

### Public dataset license

`vesuvius-challenge-open-data` bucket root `LICENSE.txt` (19,346 bytes, SHA256
`3711f963c05d0be80d53e5923308a6dee31b203da23435c9cfb7c7b6e4dd5e19`) is CC BY-NC 4.0;
the open-data README states CC BY-NC 4.0. `PHercParis4/LICENSE.txt` returns 404, so
the bucket license is treated as the public notice for PHercParis4 CT, labels,
supervision and mesh. No raw data is redistributed in this package.

## 4. Python dependencies (not bundled)

| Package | License | Note |
|---|---|---|
| PyTorch >= 2.10 (verified 2.10.0+cu129) | BSD-style | runtime for `candidate_infer.py` |
| NumPy | BSD-3-Clause | array IO / normalization |
| numcodecs (optional) | MIT | only needed if input zarr chunks use blosc |

The inference script itself imports only stdlib + numpy + torch; zarr reading is
implemented in-file (`ZarrV2Reader`), so the `zarr` package is not required.
Users install compatible dependencies themselves; see `RUN_INSTRUCTIONS.md`.

## 5. Attribution required when reusing this package

Code: keep the MIT notice. Weights/docs: credit
"YG — Vesuvius 3D Ink R149 candidate" and link CC BY-NC 4.0.
