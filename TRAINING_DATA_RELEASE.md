# Training Data Release — R149 Stage Candidate

This document closes the open item in earlier stage notes that label files were only local. All data used to train the candidate is available from the **Vesuvius Challenge open-data S3 bucket**; no CT volume or label files need to be redistributed by this repository. We verified the public label objects byte-for-byte against the training workspace backup (all 26 files matched, 0 mismatches).

## 1. Public sources

| Resource | Public location | Details |
|---|---|---|
| CT scan (level 2, nominal 9.6 µm) | `s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2/` | Zarr v2, shape `[18946, 8174, 8174]`, chunks `128^3`, dtype `|u1`, compressor `null` |
| Ink labels (`w00_20231016151002`) | `s3://vesuvius-challenge-open-data/PHercParis4/segments/20231016151002/ink-labels/2.4um-volume-20260411134726/20260918/inklabels.zarr/` | Zarr v3 sharded, 13 objects (levels 0..5 + root metadata), uint8; public chunk metadata hash `20ff63ce86196f83...` (full hashes below) |
| Supervision mask (`w00_20231016151002`) | `s3://vesuvius-challenge-open-data/PHercParis4/segments/20231016151002/ink-labels/2.4um-volume-20260411134726/20260918/supervision.zarr/` | Zarr v3 sharded, 13 objects, uint8; public metadata hash `47394875d9c85689...` |
| Surface mesh (used only for the source initial-weight chain; not used in candidate inference) | `s3://vesuvius-challenge-open-data/PHercParis4/segments/20231016151002/mesh/20231016151002-on-20260411134726-2.4um.tifxyz/` | tifxyz mesh (4 objects) |

The 26 label/supervision objects total **718,700 bytes (~702 KiB)**. Full per-file SHA256 hashes are in `evidence/public_training_data_hashes.json`; the download script embeds the same hash table.

## 2. Fetch and verify

```bash
# standard Python 3, no third-party packages required (proxy optional)
python3 training/fetch_public_training_data.py --out /path/to/paris4_labels --proxy http://127.0.0.1:7890
# outputs:
#   /path/to/paris4_labels/inklabels.zarr/...
#   /path/to/paris4_labels/supervision.zarr/...
# script verifies SHA256 of all 26 files and prints CT/mesh metadata URLs
```

The CT level-2 volume is large and is not included in this repository or downloaded by the small label script; fetch it separately from the public bucket (e.g., `aws s3 sync --no-sign-request s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/ ./PHercParis4_2.4um.zarr/` or the challenge open-data tooling).

## 3. Reproduction mapping

- Patch coordinates (791 train + 114 dev; spatial split x-center, buffer 75 excluded): `training/patches_spatial_split.sanitized.json` (local path prefixes replaced with `<VESUVIUS_ROOT>`/`<R149_ROOT>`; coordinates/split membership unchanged; original local split SHA256 `9d482a1042ce89c9ba0bf92af4f672cca5c09edff4aa4571f66725e6e65e8d10`, sanitized SHA256 appears in `training/patches_spatial_split.meta.json`).
- Full per-patch bboxes and source-patch metadata: `evidence/training_data_manifest.json` and `TRAINING_DATA_MANIFEST.md`.
- Fine-tune config: `training/pure_ct_finetune.json`; seed-42 replication config `training/pure_ct_finetune_s43.json`; pilot config `training/pure_ct_pilot.json`; V100 runner `training/run_train.py` / `training/run_phase3_v100.py`.
- Candidate selected checkpoint: `weights/candidate_model.pth` = step 250 (SHA256 `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`), model-only shards under `weights/parts/` reconstruct to SHA256 `e3e053c84b9778520d57dc7167b687bee840615db2d1e1deefd7a7e31f2c4929`.
- Initial-weight chain: project-local `runs/ink_full3d/ckpt_012000.pth` trained from random init on the same PHercParis4 w00 980-patch index (see `TRAINING_DATA_MANIFEST.md`); no pretrained backbone; pure-CT adaptation slices the first conv channel.

## 4. Exclusions and license

- No GP13 reserved region data was used for training, fine-tuning, distillation, pseudo-labeling, initialization, or as a teacher; PHercParis4 is not a GP13 list volume. PHerc0172, PHerc1447/PHerc0306B, PHerc0800 fixture, and R67/R68 dev diagnostics were not training data.
- Code is MIT; candidate weights and documentation/data descriptions are CC BY-NC 4.0 (allowed by the 3D Ink Prize rule). The CT scan, labels, supervision mask, and mesh are distributed by the Vesuvius Challenge open-data bucket; this repository provides fetch/verification scripts and exact hashes rather than redistributing them.
- No personal information or credentials are included in the public repository.


## 5. Dataset license (public bucket)

The `vesuvius-challenge-open-data` S3 bucket root contains `LICENSE.txt` (19,346 bytes, SHA256 `3711f963c05d0be80d53e5923308a6dee31b203da23435c9cfb7c7b6e4dd5e19`), the Creative Commons **Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license; the open-data README also states `CC-BY-NC 4.0`. `PHercParis4/LICENSE.txt` itself is 404, so the bucket-root license is treated as the controlling public notice for the PHercParis4 CT volume, labels, supervision masks and mesh. This repository does not redistribute the raw CT/labels/mesh; it provides public S3 URLs, SHA256 hashes, and fetch/verification scripts. Our code is MIT; our weights/documentation are CC BY-NC 4.0, compatible with both the bucket license and the 3D Ink rule allowing non-commercial licenses. Final form T&C wording clarification remains with the user.
