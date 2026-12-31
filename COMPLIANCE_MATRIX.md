# Official 3D Ink Detection Prize — Compliance Matrix (Stage)

References: local official snapshot `villa/scrollprize.org/docs/34_prizes.md` §3D Ink Detection Prize
(2026-12-19). This is an engineering self-check for the stage package; final eligibility is the
organizers' decision. DEV diagnostics only; no official attainment/read-text claim.

| Requirement | Implementation / evidence | Status |
|---|---|---|
| Inference takes one 3D crop, ≤2.5 mm per side | `candidate_infer.py` `CROP_SHAPE=(80,128,128)`; runtime `max(patch*pitch)/1000 > 2.5` raises; at 8.64 µm = 0.691×1.106×1.106 mm, 9.6 µm = 0.768×1.229×1.229 mm. Test `>2.5mm crop rejection` PASS. | PASS |
| Only voxels inside the crop | `ZarrV2Reader.read_bbox` reads exactly the crop; `robust_mad_normalize` statistics computed from the crop only; forward receives only that crop. | PASS |
| No segmentation, mesh, or outside-crop information | `candidate_infer.py` has no tifxyz/mesh/segmentation/external channel path; `deploy_model_config.json` `mode=full_3d`, `in_channels=1`; tests scan for absence. | PASS |
| Intermediate quantities allowed (same crop) | None required at inference; optional training-only geometry-aux head (D2) was stripped for inference (`export_ink_only.py`), leaving pure-CT ink model. | PASS / disclosed |
| Post-processing only current crop | Only fixed separable Hann weighted blending of overlapping adjacent crop logits (official Exception 2 simple blending); output code quantization per voxel. | PASS |
| Same weights/settings for every scroll; no per-scroll tuning | Fixed v4 `weights/candidate_model_model_only.pt` (SHA `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`) / full checkpoint `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56` and fixed config; CLI has no per-scroll tuning; `--native-spacing-um` only records voxel size / checks crop limit. | PASS |
| No training on reserved regions (GP13 highest-z + same physical region any scan) | Training manifest: PHercParis4 `w00_20231016151002` level2 only (791 fine-tune + 980 source patches); no GP13 volumes; cross-scan physical mapping caveat documented in provenance. | PASS as far as recorded; cross-scan mapping open item |
| No PHerc0172 (internal G1 DENY), PHerc1447/0306B mixed, PHerc0800, R67/R68 in training | `training_data_manifest.json` exclusions_confirmed; manifest coordinate lists only w00; R67/R68 dev diagnostics only. | PASS |
| Code, weights, training data publicly released under open license by deadline | Public repo `vesuvius-3d-ink-r149` main + GitHub Release `jan2027-candidate-v1`: **code MIT** (`LICENSE`, `LICENSE-SCOPE.md`), **weights and docs CC BY-NC 4.0** (`LICENSE-WEIGHTS.md`); release asset `candidate_model_model_only.pt` (389 MiB, SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`) is the inference-identical model-only extract of v4 full checkpoint `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56`; the same model-only file is reconstructable from 130 base64 parts in `weights/parts/`; training-data coordinates in `TRAINING_DATA_MANIFEST.md`, public-data hashes in `evidence/public_training_data_hashes.json`; third-party components in `THIRD_PARTY_NOTICES.md`. Eligibility remains the organizers' decision. | DECLARED (organizer decision) |
| Submit code, weights, inference script for whole volume or z-range, instructions, write-up, training volume/region list | Public repo + `candidate_infer.py` (`--z-range`/ROI, resume/repair), `RUN_INSTRUCTIONS.md`, `WRITEUP.md`, `TRAINING_DATA_MANIFEST.md`/JSON. | READY |
| Mention preferred recto slab thickness | Not yet chosen (evaluation informs slab); can be added without weights/settings change. | OPEN |
| Readable text / papyrology evidence | NOT DONE; R67/R68 surface-point dev diagnostics only; no claim of official attainment/read-text. | NOT CLAIMED |
| Full-volume/full-z performance | Not benchmarked on real 8–9 µm full scroll; small ROI/V100 fixture + CPU mock only. | OPEN |

## Form / user actions
- Google Form submission and Terms checkbox: user action; local draft
  `docs/vesuvius-dsh-20261218/submission/official_form_draft.md` (0600, not in public repo).
- Official clarification email: draft only, not sent.
- No personal info/credentials in public repository.

