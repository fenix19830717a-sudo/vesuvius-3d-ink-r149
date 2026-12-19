# Third-Party Notices — Stage Candidate Package

## Model architecture / code
- ScrollPrize Villa: https://github.com/ScrollPrize/villa
- Source snapshot in `vendor/villa`: f182f60bde294c50583515b7a1e97e44386af848 (MIT; see
  `vendor/villa/LICENSE` and `vendor/villa/dinovol/LICENSE`, `LICENSES/`).
- Used only to construct and run the `vesuvius_unet` architecture; candidate inference does not use
  DINOVOL weights or any external geometry.

## Weights in this package
- `weights/candidate_model.pth` is a project-trained candidate derived from project-local
  `runs/ink_full3d/ckpt_012000.pth` (trained from random initialization on PHercParis4 w00 only,
  per checkpoint config) and fine-tuned on the 791-patch PHercParis4 w00 split. It is **not** the
  official `gambiarra` baseline weights (`weights/model.safetensors`, sha `a3986efb...`) and is not
  derived from PHerc0172 or any GP13 reserved region.
- No upstream gambiarra weight file is bundled in this package.

## Data
- PHercParis4 level-0/level-2 CT scan: Vesuvius Challenge open data
  (`s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/`).
  Not redistributed in this package; only patch coordinates/hashes are listed.
- PHercParis4 w00 labels & supervision mask: public Vesuvius Challenge open data
  `s3://vesuvius-challenge-open-data/PHercParis4/segments/20231016151002/ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr/`
  (26 objects, 718,700 bytes; hashes in `evidence/public_training_data_hashes.json`; script
  `training/fetch_public_training_data.py`; see `TRAINING_DATA_RELEASE.md`). Local backups matched
  all 26 public files byte-for-byte (0 mismatches).

## Python dependencies (not bundled)
- PyTorch (BSD-style), NumPy (BSD-3-Clause); optional numcodecs for blosc input chunks.
- Users must install compatible dependencies; see `RUN_INSTRUCTIONS.md`.


## Public dataset license (added 2026-12-19)

`vesuvius-challenge-open-data` bucket root `LICENSE.txt` (19,346 bytes, SHA256 `3711f963c05d0be80d53e5923308a6dee31b203da23435c9cfb7c7b6e4dd5e19`) is CC BY-NC 4.0; the open-data README states CC-BY-NC 4.0. `PHercParis4/LICENSE.txt` returns 404, so this bucket license is treated as the public notice for PHercParis4 CT, labels, supervision and mesh. No raw data is redistributed in this repository.
