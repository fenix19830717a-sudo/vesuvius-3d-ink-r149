# License scope

The repository is released under the MIT license (see `LICENSE`). This file
records what that covers and what it does not.

## Covered by MIT

- Inference code: `candidate_infer.py`, `candidate_infer_v2.py`,
  `run_official_inference.sh`, `tests/`.
- Candidate model weights distributed as base64 parts under `weights/`
  (rebuilt with `weights/reconstruct_weights.py`).
- Documentation in this package and the machine-readable evidence under
  `evidence/` and `training/`.

## Third-party code

`vendor/` holds the ScrollPrize Villa snapshot and DINOVOL code. Both remain
MIT as published upstream; see `THIRD_PARTY_NOTICES.md` and the license files
under `vendor/`. No upstream model weights are redistributed here.

## Training data

The candidate was trained on Vesuvius Challenge open data (PHerc. Paris 4 /
PHercParis4 CT series plus public label files). Those volumes and labels
are not redistributed in this repository. Only coordinates, hashes and download
scripts appear in `TRAINING_DATA_MANIFEST.md`, `TRAINING_DATA_RELEASE.md` and
`training/`; the data themselves stay under the terms the Vesuvius Challenge
publishes them with.

## Claims

Nothing here is an official attainment claim for the Vesuvius Challenge 3D Ink
Detection Prize or any Progress Prize. `SUBMISSION_STAGE_STATUS.md` lists the
evidence that is and is not claimed.
