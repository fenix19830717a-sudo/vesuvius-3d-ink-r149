> **2026-12-20 update**: public `weights/parts/` now serve the v4 full-data candidate (full SHA `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56`, model-only `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`); historical v2 dice1 full `af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812`; frozen local stage package remains D1 historical evidence (`154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`). See `training/GPU_RUN3_DICE_REPORT.md`.

# Submission Stage Status (2026-12-19)

## Ready in this package
- [x] Candidate weights `weights/candidate_model.pth` (ckpt250, SHA256 `154ee733...`).
- [x] Inference script `candidate_infer.py` (single crop 80x128x128 <=1.23 mm/side; robust_mad per crop;
      overlap blend only; sparse native-grid `code.zarr/0`; `--z-range`/ROI; resume/repair; tests pass).
- [x] Exact training-data region list (791 train patches + 980 source patches; JSON bboxes; split hash).
- [x] Method write-up (`WRITEUP.md`), run instructions (`RUN_INSTRUCTIONS.md`), licenses/notices.
- [x] Dev evidence: w00 spatial dev 114 patches, cross-scroll R67/R68 diagnostics, V100 real fixture
      inference, GPU before/after and logs; CPU mock self-contained tests.
- [x] Other checkpoints/trajectory (250/500/750/1000) in `../train_ext/run_1k/`.

## Not ready / must do before official submission
- [ ] Public GitHub/LFS/hosting for 778 MiB weight (current GitHub private snapshot has only <=100 MB
      files; needs Git LFS or external release link; Form asks for repo link).
- [x] Final submitted checkpoint fixed 2026-12-31: **v4** (seed-42 full-multisegment fine-tune, model-only
      `4c3b3074…eda833` / full `6d81b5c2…60ee56`; 14,298 extra public patches + 300 w00; see
      `evidence/v4_fullms_report.json`); earlier seed42 ckpt250 (D1) and v3 are history only.
- [ ] Read-text/papyrology evaluation on independent/reserved regions (not done; rules require >=5
      regions with >=10 consecutive readable letters for top prize; we make no such claim).
- [ ] Depth-shift negative-control rise (0.661->0.713 vs real AUROC 0.909->0.957; gap narrows
      0.248->0.244) and same-scroll dev pretraining exposure need attention; label/random controls
      stay ~0.5. AUROC/AUPRC/BA/macro improve, strict control-clean Gate 2 is not complete; D2
      geometry-auxiliary training is in progress outside this package and not yet evaluated.
- [ ] Provenance/licensing: confirm redistribution terms for source `ckpt_012000`/labels and public
      data; current package states CC BY-NC 4.0 for weights/docs and MIT for code as stage
      declarations, subject to user/legal confirmation.
- [ ] Full-volume performance not proven (native-grid streaming mock/real small tests only); need
      full z-range runtime estimate on one real 9.362 um volume (a single 8-9 um-band point, not a full
      8-9 um benchmark; whole-volume runtime remains an extrapolation) and multi-GPU/optimization if required.
- [ ] Actual Google Form submission and official email/contact are user actions; not performed here.
      Form draft remains local 0600 under `docs/vesuvius-dsh-20261218/submission/`.
- [ ] Public repo update: current repo `fenix19830717a-sudo/vesuvius-3d-ink` remains private Round13
      snapshot; no R149 weights/docs pushed/publicized yet.

## Seed-43 replication (completed 2026-12-19)

Same split/config/1000 steps, seed 43 (`../train_ext/run_1k_s43/`, 1169.3 s V100, peak 12297.98 MiB,
gradient health 1000/1000 no non-finite). Results replicate the improvement direction:

| ckpt | w00 dev AUROC | w00 dev AUPRC | BA | macro AUROC | depth-shift ctrl |
|---|---:|---:|---:|---:|---:|
| baseline (shared) | 0.908982 | 0.851736 | 0.834164 | 0.905050 | 0.6609 |
| s43 ckpt250 | 0.960670 | 0.937801 | 0.892200 | 0.948508 | 0.7156 |
| s43 ckpt500 | 0.963136 | 0.942725 | 0.896419 | 0.951668 | 0.7196 |
| s43 ckpt750 | 0.964753 | 0.945261 | 0.898267 | 0.954233 | 0.7226 |
| s43 ckpt1000 | 0.964573 | 0.945034 | 0.897912 | 0.954009 | 0.7223 |

Cross-scroll dev (s43 ckpt250): R67 AUROC 0.5222 / AUPRC 0.5014 / macro 0.5462 vs baseline
0.5150/0.4829/0.5220; R68 AUROC 0.8245 / AUPRC 0.4595 / macro 0.6611 vs baseline 0.7256/0.2913/0.5564.
Both seeds improve all metrics on w00 dev; cross-scroll R68 replicates strongly, R67 improves
modestly (pooled +0.007 AUROC/+0.019 AUPRC) vs seed42 (+0.031/+0.031). Negative depth-shift control
still rises with checkpoints; not claimed as clean control-pass. Evidence JSONs/logs in `evidence/*s43*`.
