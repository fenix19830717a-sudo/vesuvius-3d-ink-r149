# Model Weights — License (CC BY-NC 4.0)

SPDX-License-Identifier: CC-BY-NC-4.0

The model weights published with this repository —

- the frozen stage candidate `weights/candidate_model.pth`
  (SHA256 `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`),
- the model-only mirror `weights/candidate_model_model_only.pt` reconstructed from
  `weights/parts/` (SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`),
- and any checkpoint published as a GitHub Release asset under tag `jan2027-candidate-v1` —

are licensed under the **Creative Commons Attribution-NonCommercial 4.0
International License (CC BY-NC 4.0)**:
https://creativecommons.org/licenses/by-nc/4.0/

## What you may do

- Share: copy and redistribute the weights in any medium or format.
- Adapt: remix, transform, and build upon the weights (including fine-tuning
  and distillation for non-commercial research).

## Conditions

- **Attribution** — credit "YG — Vesuvius 3D Ink R149 candidate", link to the
  license, and indicate if changes were made.
- **NonCommercial** — you may not use the material for commercial purposes.
- No additional restrictions — you may not apply legal terms or technological
  measures that legally restrict others from doing anything the license permits.

## What this does not cover

- **Code** (`candidate_infer.py`, `candidate_infer_v2.py`,
  `run_official_inference.sh`, `tests/`, `scripts/`): MIT — see `LICENSE`.
- **Third-party code** (`vendor/`): MIT upstream (ScrollPrize Villa, DINOVOL) with
  bundled Apache-2.0 / DINOv3 notices — see `THIRD_PARTY_NOTICES.md` and the
  license files under `vendor/`.
- **Training data**: PHercParis4 CT, ink labels and supervision masks are Vesuvius
  Challenge open data (bucket `LICENSE.txt`, CC BY-NC 4.0), not redistributed here;
  only coordinates and hashes are listed (`TRAINING_DATA_MANIFEST.md`).
- **Documentation and data descriptions** in this repository: CC BY-NC 4.0,
  same terms as the weights.

The 3D Ink Detection Prize terms permit open licenses such as MIT and
CC BY-NC 4.0 for code, weights and training-data descriptions.

## Verify before use

```bash
sha256sum weights/candidate_model.pth
# 154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5
bash scripts/verify_release_asset.sh   # if present: downloads the release asset and compares
```

No official attainment or read-text claim is made for these weights; see
`SUBMISSION_STAGE_STATUS.md`.
