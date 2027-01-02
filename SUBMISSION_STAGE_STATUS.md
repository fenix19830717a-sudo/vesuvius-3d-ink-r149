# Submission Stage Status (2026-12-31, v4 candidate)

History: the 2026-12-19 stage draft selected D1 (seed-42 pure-CT run, ckpt250, SHA256 `154ee733…`).
On 2026-12-31 the submission candidate was fixed to **v4** and the package was unified to it. v4 = v3 line
(v2 `weight_dice=1.0` ckpt250 + 500 steps on 867 extra public patches) further fine-tuned 1000 steps (seed 42,
SGD lr 5e-5, momentum 0.9, wd 1e-4, batch 1, custom BCE+Dice, random y/x flips) on all 14,298 extra public
PHercParis4 patches (7 segments) + 300 cached w00 train patches (50/50 balanced); file name
`extra867_ft_s42_500` kept for provenance.

## Candidate weights (shipped)
- `weights/candidate_model.pth` = **v4 model-only** (`{'model': state_dict}`, inference-identical to the v4 full
  training checkpoint), 407,914,179 bytes, SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`;
  full checkpoint SHA256 `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56` (778 MiB, training provenance
  only — not shipped, not a release asset). Public mirror: 130 base64 parts `weights/parts/` + reconstruct script;
  GitHub Release `jan2027-candidate-v1` (prerelease; asset upload in progress 2026-12-31).
- Earlier candidates, history only: D1 = seed-42 pure-CT run step 250 (`154ee733…`, `../train_ext/run_1k/`);
  v2/v3 line (`af3a1ef2…` / `b9892477…`, `acbf3b43…`).
- Selection (same candidate eval protocol, pooled, dev diagnostics only): v4 dev AUROC/AUPRC 0.95698/0.93280
  (D1 0.957322/0.933511 — flat, −0.0003/−0.0007); R67 0.55470/0.52975, R68 0.83048/0.49332 (D1 0.546428/0.514118,
  0.818218/0.430147) — no worse on any set, R68 AUPRC +0.0632 / AUROC +0.0123 (R67 +0.0083/+0.0156). Seed-43
  replication: dev 0.95657/0.93185; R67 0.55357/0.53036; R68 0.83508/0.49630. Reports (public repo):
  `evidence/v3_multisegment_report.json`, `evidence/v4_fullms_report.json`.

## Ready in this package
- [x] Candidate weights `weights/candidate_model.pth` (v4 model-only, SHA256 `4c3b3074…`).
- [x] Inference script `candidate_infer.py` (single crop 80x128x128 <=1.23 mm/side; robust_mad per crop;
      overlap blend only; sparse native-grid `code.zarr/0`; `--z-range`/ROI; resume/repair; tests pass); it loads the
      model-only file directly (`{'model': sd}` accepted).
- [x] Exact training-data region list: 980 source + 791 train + 114 dev w00 patches (JSON bboxes, split hash)`;
      v4 extra fine-tune used all 14,298 extra public PHercParis4 patches (7 segments; per-segment counts in
      `evidence/extra_public_segments_manifest.json`, sum 14,298) + 300 cached w00 train patches; per-patch bbox
      JSON shipped for the v3 867-patch subset only (`evidence/extra867_train_patches.json`).
- [x] Method write-up (`WRITEUP.md`), run instructions (`RUN_INSTRUCTIONS.md`), licenses (`LICENSE` MIT code /
      CC BY-NC 4.0 weights+docs, `LICENSE-SCOPE.md`) and `THIRD_PARTY_NOTICES.md` — all v4-consistent.
- [x] Dev evidence: w00 spatial dev 114 patches, cross-scroll R67/R68 diagnostics, V100 real fixture inference,
      GPU before/after and logs, CPU mock self-contained tests.
- [x] Public repo `fenix19830717a-sudo/vesuvius-3d-ink-r149` (public, MIT code + CC BY-NC 4.0 weights) with the
      same docs, 130-part model-only weight mirror and `SHA256SUMS`; GitHub Release `jan2027-candidate-v1` created.

## Not ready / must do before official submission
- [ ] Release asset upload `candidate_model_model_only.pt` (389 MiB) + independent curl download sha256 check
      (mechanical; in progress 2026-12-31).
- [ ] Read-text/papyrology evaluation on independent/reserved regions (not done; rules require >=5 regions with
      >=10 consecutive readable letters for top prize; no such claim).
- [ ] Depth-shift negative-control rise (0.661->0.713; gap 0.248->0.244) and same-scroll dev pretraining exposure
      remain open caveats; label/random controls stay ~0.5; strict control-clean Gate 2 is not complete; D2
      geometry-auxiliary training is outside this package and not evaluated here.
- [ ] Provenance/licensing: code MIT, weights/docs CC BY-NC 4.0 as stage declarations subject to user/legal
      confirmation; source `ckpt_012000`/labels/public-data redistribution terms recorded in `THIRD_PARTY_NOTICES.md`.
- [ ] Full-volume performance not proven (streaming mock/real small tests only); need full z-range runtime estimate
  on one real 9.362 µm volume (single OUT-OF-RANGE reference point, not an 8–9 µm evaluation-band measurement) and multi-GPU/optimization if required.
- [ ] Actual Google Form submission and official email/contact are user actions; not performed here. Form draft
      remains local 0600 under `docs/vesuvius-dsh-20261218/submission/`.
- [ ] Cross-scan physical overlap general verification for GP13 reserved regions remains documented as an open item
      in the provenance clarification draft; training used PHercParis4 w00 + 7 public PHercParis4 segments only.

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

## Freeze 2027-01-02 (this copy = submission_freeze_20270102)

Status updates relative to the "Not ready" list above (nothing above is retroactively changed):

- **Full-volume performance (was "not proven"):** a real V100 cuda run on PHerc0139 9.362 µm
  (non-reserved scroll), three identical runs for consistency, was completed 2027-01-02 —
  see `outputs/jan2027/r3_throughput/` and WRITEUP §9.2/§9.7. This closes the "need full z-range
  runtime estimate on one real 9.362 µm volume (single OUT-OF-RANGE reference point)" gap with a measured per-patch throughput (the earlier
  §9.2 whole-volume numbers remain extrapolations).
- **Reserved-region audit:** v3 scroll-identity audit PASS_by_scroll_identity (j3_overlap_timing/RESERVED_OVERLAP_AUDIT_V3.json); caveat: no cross-scan registration; supersedes v1 UNKNOWN_cross_scan.
- **Release asset upload + independent sha256 check:** still a mechanical user action (was in progress
  2026-12-31); not re-done here. No public writes were performed during this freeze.
- **GAP9 bbox gap:** disclosed — see `evidence/gap9/GAP9_REPORT.md` and TRAINING_DATA_MANIFEST §1b.
- **J4 adapter:** diagnostic-only, no transfer (R67 0.5547→0.5191, R68 0.8305→0.7805); shipped v4
  unchanged (WRITEUP §9.5, `outputs/jan2027/adapter/RESULTS.md`).
- **Remaining user decisions (not performed here):** Google Form submission + official email;
  publishing the Release asset; legal confirmation of MIT/CC-BY-NC-4.0 split.
