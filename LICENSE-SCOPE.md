# License scope

| Path / artefact | License |
|---|---|
| `candidate_infer.py`, `candidate_infer_v2.py`, `run_official_inference.sh`, `tests/`, `scripts/` | **MIT** (`LICENSE`) |
| `weights/candidate_model.pth`, `weights/candidate_model_model_only.pt` (rebuilt from `weights/parts/`), GitHub Release assets under tag `jan2027-candidate-v1` | **CC BY-NC 4.0** (`LICENSE-WEIGHTS.md`) |
| Documentation: `README.md`, `WRITEUP.md`, `RUN_INSTRUCTIONS.md`, `TRAINING_DATA_MANIFEST.md`, `TRAINING_DATA_RELEASE.md`, `evidence/`, `training/` | **CC BY-NC 4.0** |
| `vendor/` — ScrollPrize Villa snapshot (`f182f60`) and DINOVOL code | MIT upstream; see `THIRD_PARTY_NOTICES.md` and `vendor/villa/LICENSE`, `vendor/villa/dinovol/LICENSE`, `vendor/villa/dinovol/LICENSES/` |
| PHercParis4 CT scan, labels, supervision masks, mesh | Vesuvius Challenge open data, CC BY-NC 4.0 — **not redistributed**; only coordinates and hashes are listed |

## Notes

- GitHub's license badge is derived from `LICENSE`, which is the MIT grant for code.
  The **weights are CC BY-NC 4.0, not MIT**; the full grant text and scope are in
  `LICENSE-WEIGHTS.md`.
- The frozen stage package `submission_stage_20261219` carries the same split in its
  single-file `LICENSE` + `LICENSE-SCOPE.md`.
- The 3D Ink Detection Prize terms permit open licenses such as MIT and CC BY-NC 4.0
  for code, weights and training-data descriptions.
- Nothing here is an official attainment claim for the Vesuvius Challenge 3D Ink
  Detection Prize; see `SUBMISSION_STAGE_STATUS.md`.
