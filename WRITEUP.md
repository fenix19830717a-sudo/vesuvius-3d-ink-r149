# 3D Ink Detection — Stage Candidate Method Write-up (R149)

## Method

Pure-CT single-channel 3D U-Net (`vesuvius_unet`, autoconfigured 6-stage encoder/decoder,
202.47M parameters, 80x128x128x1 input) adapted from a project-local dual-channel
`full_3d_single_wrap` checkpoint (`ckpt_012000.pth`, trained from random initialization on
PHercParis4 w00 only). The first convolution was sliced from 2 input channels to the CT channel
(`weight[:, 0:1]`, both `shared_encoder.stem.convs.0.conv.weight` and `.all_modules.0.weight`),
then fine-tuned in pure-CT `full_3d` mode for 1000 optimization steps:

- Data: PHercParis4 `w00_20231016151002`, level 2 nominal 9.6 um (2.4 um scan / downsample 4).
  Original 980-patch index split spatially along X-center (level2 voxels): train 791 patches
  (center < 6244 or >= 7256), dev holdout 114 patches (center in [6500,7000)), buffer 75 patches
  excluded; zero x-interval intersections between train/dev (see `TRAINING_DATA_MANIFEST.md`).
- Hyperparameters: seed 42, batch 1, FP32 (accelerate `mixed_precision=no`), SGD momentum 0.9,
  weight decay 1e-4, lr 1e-3 cosine warmup 50, loss `LabelSmoothedDCAndBCELoss` (BCE 1.0 + Dice 0.25),
  `label_projection_half_thickness=8`, `background_projection_half_thickness=8`, deterministic
  cuDNN off/TF32 off. 1000 iterations finished in 1017 s on one V100-32GB; peak allocated
  12297.98 MiB; gradient health 1000/1000 steps with no non-finite events.
- Selected / shipped checkpoint: **v4** (seed-42 full-multisegment fine-tune; internal name `extra867_ft_s42_500`
  kept for file-provenance only) — the v3 line (v2 `weight_dice=1.0` pure-CT ckpt250 + 500 steps on 867 extra
  public patches, seed 42, lr 5e-5, momentum 0.9, wd 1e-4, batch 1, custom BCE+Dice, random y/x flips;
  `training/finetune_extra867.py`, `evidence/v3_multisegment_report.json`) further fine-tuned **1000 steps**
  (seed 42, SGD lr 5e-5, momentum 0.9, wd 1e-4, batch 1, custom BCE+Dice, random y/x flips) on **all 14,298
  extra public PHercParis4 patches** discovered across 7 public PHercParis4 segments (20230702185753 1504,
  20230929220926 944, 20231007101619 3313, 20231012184424 4263, 20231031143852 748, 20231106155351 1307,
  20231210121321 2219) + 300 cached w00 train patches (50/50 balanced) (see `TRAINING_DATA_MANIFEST.md` §1 and §1b,
  `evidence/extra_public_segments_manifest.json`, `evidence/extra867_train_patches.json`). Shipped file `weights/candidate_model.pth` is the **model-only**
  extract (`{'model': state_dict}`), 407,914,179 bytes, SHA256
  `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`; full training checkpoint SHA256
  `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56` (778 MiB, training provenance only, not
  shipped). The earlier step-250 candidate D1 (`154ee733...`) and steps 500/750/1000 of the seed-42 pure-CT
  run are history (`../train_ext/run_1k/`); the tables below record that run, kept for audit.

## Inference contract compliance

- Each forward takes one native 3D CT crop of shape 80x128x128 voxels: at 9.6 um this is
  0.768 x 1.229 x 1.229 mm, at 8.64 um 0.691 x 1.106 x 1.106 mm, at 9.362 um 0.749 x 1.198 x 1.198 mm;
  all sides <= 2.5 mm. No crop is larger than 2.5 mm in any dimension.
- Only voxels inside the current crop are used. `robust_mad` normalization (p1/p99 clip, median/MAD,
  scale 1.4826*MAD, training fallbacks) is computed from the crop itself; no mesh, segmentation,
  surface channel, or external geometry is read. No external second channel.
- Overlapping adjacent crops (stride 40/64/64 native voxels, 50% overlap in y/x, 50% in z) are
  combined only by a fixed separable Hann window weighted average (simple blending allowed by
  official rule Exception 2). Same weights and settings apply to every volume; no per-scroll tuning.
- Output `code.zarr/0`: Zarr v2 uint8, chunks 32^3, compressor null, global shape = full native
  input volume shape; only 32-aligned blocks intersecting the requested `--z-range` or
  `--origin/--shape` ROI are written (sparse native-grid z-ROI); missing/outside chunks = 0
  (no prediction). Encoding: `clip(floor(10*logit)+128, 1, 255)`; 0 reserved for no prediction.
  `.zattrs` records voxel_size_um, ROI, block_box, checkpoint SHA, encoding and native index mapping.
- `--resume/--repair` verify per-block chunk SHA256 and parameter hash; mismatches/corruption fail closed.

## Evidence — DEV DIAGNOSTICS ONLY (not official/gold/read-text)

### 1) PHercParis4 w00 spatial dev holdout (114 patches, 6,821,934 supervision voxels; 2,500,537 pos / 4,321,397 neg)

Deterministic FP32, cuDNN disabled, TF32 off, batch 1; data cache SHA `25d803ab...`.
Metrics are pooled voxel AUROC/AUPRC, balanced accuracy at logit>=0, and per-patch macro AUROC.
Paired per-patch bootstrap (2000 resamples, seed 42) vs adapted baseline:

| Checkpoint | Pooled AUROC | Pooled AUPRC | Balanced Acc | Macro AUROC | Per-patch AUROC diff vs base [95% CI] | Pos patches |
|---|---:|---:|---:|---:|---|---:|
| baseline `ckpt_012000_adapted` (f281da47) | 0.908982 | 0.851736 | 0.834164 | 0.905050 | — | — |
| `ckpt_000250` (D1, history; 154ee733) | **0.957322** | **0.933511** | 0.884375 | 0.941631 | **AUROC +0.0366 [+0.0176,+0.0572]; AUPRC +0.0490 [+0.0217,+0.0757]** | 73/110 |
| `ckpt_000500` (64c32af0) | 0.961869 | 0.941393 | 0.892548 | 0.950389 | AUROC +0.0453 [+0.0266,+0.0652]; AUPRC +0.0594 [+0.0319,+0.0862] | 83/110 |
| `ckpt_000750` (e54b8ca5) | 0.962617 | 0.942784 | 0.892776 | 0.951909 | AUROC +0.0469 [+0.0287,+0.0668]; AUPRC +0.0612 [+0.0342,+0.0879] | 81/110 |
| `ckpt_001000` (f64aaa2e) | 0.962944 | 0.943194 | 0.893277 | 0.952203 | AUROC +0.0472 [+0.0290,+0.0672]; AUPRC +0.0612 [+0.0343,+0.0876] | 82/110 |

Negative controls (pooled; baseline -> ckpt250):
- depth-shift z37: 0.6609 -> **0.7130** (rose; gap real-minus-control 0.2481 -> 0.2443, slightly narrower);
- label permutation: 0.5004 -> 0.5003; random logit permutation: 0.5002 -> 0.5000.
AUPRC also improves strongly (pooled 0.8517->0.9335; per-patch +0.0490 CI[+0.0217,+0.0757]).
Interpretation: AUROC/BA/AUPRC/macro all improve in paired analysis, but the depth-shift negative
control rises alongside (0.661->0.713; gap real-minus-control narrows 0.248->0.244), and the
spatial dev is same-scroll with pretraining exposure; promising but not a fully clean
held-out-sealed Gate-2 pass. No D2 geometry arm was run.

**Final v4 selection** (same candidate eval protocol, pooled, dev diagnostics only): dev AUROC / AUPRC 0.95698 /
0.93280 (D1 0.957322 / 0.933511 — flat, −0.0003 / −0.0007); cross-scroll R67 0.55470 / 0.52975 and R68 0.83048 /
0.49332 (D1 0.546428 / 0.514118 and 0.818218 / 0.430147): no worse on any set, R68 AUPRC +0.0632 / AUROC +0.0123
(R67 +0.0083 / +0.0156). Seed-43 replication of v4: dev 0.95657 / 0.93185; R67 0.55357 / 0.53036; R68 0.83508 /
0.49630. Reports in the public repo: `evidence/v3_multisegment_report.json`, `evidence/v4_fullms_report.json`.
Selection used dev diagnostics only; no official/gold claim.

### 2) Cross-scroll DEV diagnostics (candidate 80x128x128 native crop, robust_mad; surface point labels)

(Checkpoint rows below are the seed-42 pure-CT run, D1 lineage, kept as history; final v4 pooled numbers are
in the selection paragraph in §1.)

| Dataset (role) | Checkpoint | Pooled AUROC | Pooled AUPRC | Balanced Acc | Macro AUROC | 2-class crops / >0.5 |
|---|---|---:|---:|---:|---:|---:|
| R67 PHerc0500P2 (official open labels mapped to 3D points; non-blind mixed dev) | baseline | 0.5150 | 0.4829 | 0.4991 | 0.5220 | 30 / 18 |
| | ckpt250 | **0.5464** | **0.5141** | **0.5192** | **0.5747** | 30 / 18 |
| | ckpt500 | 0.5305 | 0.5094 | 0.5114 | 0.5647 | 30 / 20 |
| | ckpt1000 | 0.5310 | 0.5094 | 0.5021 | 0.5596 | 30 / 20 |
| R68 PHerc0841 w00 (label-blind geometry selected; provenance gate FAILED; exploratory dev only) | baseline | 0.7256 | 0.2913 | 0.6422 | 0.5564 | 7 / 5 |
| | ckpt250 | **0.8182** | **0.4301** | **0.7035** | 0.6451 | 7 / 6 |
| | ckpt500 | 0.8126 | 0.4121 | 0.6989 | **0.6535** | 7 / 5 |
| | ckpt1000 | 0.8142 | 0.4126 | 0.6974 | 0.6181 | 7 / 5 |

R67 paired per-crop AUROC diff ckpt250-baseline +0.0527, 95% CI [-0.0014,+0.1100], 17/30 positive;
AUPRC diff +0.0506, 95% CI [-0.0050,+0.1095], 18/30 positive. R68 paired two-class crops (7):
AUROC diff +0.0887, 95% CI [-0.0300,+0.2128], 5/7 positive; AUPRC diff +0.0841,
95% CI [-0.0077,+0.2090] (per-metric bootstrap seed 42, 2000 resamples). Pooled/macro metrics improve for every candidate checkpoint on both
diagnostics, but per-crop CIs cross zero given the small dev crop counts. These are dev-only tests,
not independent reserved-region or papyrology results. R67/R68 were never used for training.

Seed-43 replication (same data/split/config; 1169.3 s, 1000/1000 health): dev AUROC/AUPRC
0.9607/0.9378 at ckpt250, 0.9631/0.9427 at ckpt500, peak 0.9648/0.9453 at ckpt750, 0.9646/0.9450
at ckpt1000; cross-scroll ckpt250 R67 0.5222/0.5014 (macro 0.5462), R68 0.8245/0.4595 (macro
0.6611). Direction replicates; depth-shift control still rises (0.716->0.722).

### 3) Inference script V100 test (real development fixture PHerc0800, engineering only, not training)

`round9/fixture_zarr0800x23` native 128^3, ROI origin(0,0,0) shape(80,128,128), native spacing 8.64 um:
3 native tiles forwarded, 48 sparse blocks written, `complete=true`, output global shape 128^3,
`.stream-meta` chunk/codes hashes verified, elapsed 2.19 s after startup, codes range 34..214
(mean 112.18 nonzero, 1,572,864 covered voxels). PHerc0800 is a GP13 scroll and is used only as an
engineering fixture, never for training/evaluation claims. CPU mock tests cover resume/corrupt/repair/
param mismatch/z-range/>2.5mm rejection.

## Reproducibility and files

- Configs/split/logs/evals in `evidence/`; `pure_ct_finetune.json`, `patches_spatial_split.json`
  (SHA `9d482a10...`), `training_data_manifest.json`.
- v4 provenance: `evidence/extra_public_segments_manifest.json` (7 public PHercParis4 segments, per-segment
  discovered patch counts summing to 14,298, label/mesh URLs; its `status` strings describe the earlier
  discovery stage and are superseded by the v4 training use); `evidence/extra867_train_patches.json` (867
  extra public patch bboxes of the v3 subset, 7 segments, SHA256 `23d9e0fb...`); repo
  `training/finetune_extra867.py`, `evidence/v3_multisegment_report.json`, `evidence/v4_fullms_report.json`.
- Source checkpoint `ckpt_012000.pth` SHA `02325769...`; adapted pure-CT ckpt `f281da47...`.
- Seed-43 replication run and additional checkpoints are kept in `../train_ext/run_1k_s43/` (completed; see
  `SUBMISSION_STAGE_STATUS.md` and `evidence/*s43*`).
- D2 geometry-auxiliary arm was not part of this stage package selection; a separate training run is in progress outside this package and will be reported separately. No claim of readable letters, official attainment, or gold.

---

# WRITEUP addendum — January 2027 (v4 candidate, pre-submission)

Status: evidence addendum prepared 2027-01-01. This section is appended to WRITEUP.md.
No official attainment claim is made. All numbers are reproductions on public data with the
shipped v4 model-only weights (SHA256 4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833,
407,914,179 bytes).

## 9.1 Cross-scroll transfer at measured 9.362 µm (outside the 8–9 µm evaluation band) — negative

The candidate v4 was fine-tuned on PHerc. Paris 4 at level 2 of the 2.400 µm scan (downsample factor 4, nominal 9.6 µm). The single evaluation-side spacing we measured is 9.362 µm on PHerc. 0139 w016 — a single measured point outside the 8–9 µm evaluation band (OUT-OF-RANGE of YG's strict 8.000–9.000 µm compliance window), not a resampling-calibrated grid and not 8.64 µm. The earlier internal note that called this a "4.8 µm -> 9 µm resolution shift" was a mis-remembering of the pyramid level and is withdrawn: the transfer test below varies scroll, not nominal resolution, and measures a ~2.5 % scale difference from the 9.6 µm training nominal.

The open question was instead whether v4 transfers to a labelled window of a scroll it never
saw. We measured it on PHerc. 0139 window w016 (9.362 µm, single measured spacing; official ink labels +
supervision mask, correct r2 alignment), v4 model-only weights, no tuning:

| quantity | value |
|---|---|
| volume / window | PHerc. 0139, 9.362 µm, w016 (window C) |
| eval voxels | 1,537,784 (supervision-mask coverage 0.1426) |
| metrics (v4 model-only, no tuning) | AUROC 0.4337 / AUPRC 0.3146 / BA 0.4936 / macro-F1 0.4413 |
| dev reference (same scroll w00, unseen-x dev split) | AUROC 0.957 |
| already-known cross-scroll R67 (PHerc.0500P2) | AUROC 0.5547 |
| already-known cross-scroll R68 (PHerc.0841B) | AUROC 0.8305 |
| delta vs dev | −0.5233 |

9.362 µm is one measured volume spacing outside the 9.6 µm nominal training grid (SPACING_COMPLIANCE.json, OUT-OF-RANGE) and outside the 8–9 µm evaluation band (YG strict compliance: BLOCKED); it is not presented as the 8–9 µm evaluation resolution as a whole. 8.64 µm is not a spacing measured in this package.

Interpretation: v4 transfers poorly and **unevenly** across scrolls (0.43 on PHerc.0139
w016, 0.55 on R67, 0.83 on R68, 0.96 on its own dev). Resolution is not the variable;
the variance is scroll-level (contrast / ink visibility / scan character). The candidate
is not usable as-is on unseen evaluation scrolls; this is a disclosed limitation, not a fix.
No per-scroll tuning was applied.

Reproduce: `outputs/jan2027/j1_res_transfer/EVAL_README.md` (3 steps), evidence
`eval_v4c_raw.json` + `res_transfer_0139w016.json`.

## 9.2 Whole-volume runtime (R3) — measured

Measured on V100 32 GB, FP32, batch 1: **0.3789 s/patch** (dev 114 patches, 43.2 s).
Extrapolated (single-patch throughput × tile count):

| volume | tiles (level 2) | estimated wall time |
|---|---|---|
| PHerc. 0139 full | 5,559,116 | ≈ 585 h (24.4 d) |
| PHerc. 0139 z-ROI 256 layers | — | ≈ 6.70 h |
| PHerc. Paris 4 level 2 full | 7,629,017 | ≈ 803 h (33.5 d) |

These are extrapolations from measured per-patch throughput, not full-scroll runs.
Evidence: `outputs/jan2027/j3_overlap_timing/RUNTIME_ESTIMATE.md`.

## 9.3 Training-data vs reserved regions (R4) — audited PASS_by_scroll_identity (v3, 2027-01-02)

We audited all 980 source / 791 train patches against the 2027 Grand Prize reserved set
(highest-z third of each listed 8–9 µm scroll volume, plus any other scan covering the same
physical region). Findings:

- Training used exactly one scroll, PHerc. Paris 4 (w00_20231016151002); no GP13-listed scroll
  appears in the manifest.
- PHerc. Paris 4 is **not** in the 13-scroll GP13 list, so the volume-scoped reserved set
  contains no Paris 4 region; the volume-level intersection is empty by definition.
- The remaining clause — "same physical region at any resolution" — was audited by scroll identity (v3, 2027-01-02): the 2027 eligibility files name 13 Grand Prize scrolls and 17 First Letters scrolls; PHerc. Paris 4 appears in neither list (prizeEligibility.json contains zero "paris"/"paris4" occurrences), atlasOverlay.json lists it as an independent identifier with no alias and 0 other identifier references. Verdict: **PASS_by_scroll_identity**. No cross-scan registration was performed (registration_files_used = 0), so the residual clause caveat stays disclosed. The v1 verdict UNKNOWN_cross_scan is superseded by v3.
- Disclosures carried into v3: U4 — all 980 source patches lie in the highest third of Paris 4's own level-2 z range (z index ≥ 12630 of 18946); U2 — the two z-offset readings differ by 3.6672 mm; caveat — no cross-scan registration was performed.

Evidence: outputs/jan2027/j3_overlap_timing/RESERVED_OVERLAP_AUDIT_V3.json (verdict PASS_by_scroll_identity; schema j3_reserved_overlap_audit_v3/1) supersedes RESERVED_OVERLAP_AUDIT.json (v1 UNKNOWN_cross_scan) and RESERVED_OVERLAP_AUDIT_V2.json; coordinate mapping in map_native_bbox.py.

## 9.4 Surface height-field arm — development evidence

See SURFACE_HEIGHTFIELD_DEV.md for the full surface-prediction line (a separate experiment,
not part of the shipped ink weights). Latest state is recorded in `evidence/surface_hreg_dev.json`.
Gate for that arm: both held-out scrolls r67 and r68 must simultaneously reach within-3 ≥0.65
and height MAE ≤3.0. Current status is reported honestly in that file; it is not an ink claim.

2027-01-01 update (protocol v2, post-hoc): under the frozen-rule v1 gate the arm was knife-edge (best ensemble E3: R67 0.9289 / 1.2064, R68 0.6502 / 2.8661; 12 gate evaluations, 4 pass, margins 0.002-0.022). Diagnosis: the eval GT target is a low-order fit over the crop's GT surface footprint, a small centred window (R68 34x34, valid_frac 0.05-0.11; R67 52x52, 0.12-0.26), while pool crops are full-support (0.94-1.00); the v1 pool selector picked a decoder whose prediction-side fit is over the whole 80x128 plane, which is biased on the sparse windows. A post-hoc protocol v2 (selection on pool crops with the target restricted to centred support windows {24, 34, 52, 64}; criterion max-min S) selects local4+gauss6 and gives R67 0.8916 / 1.3984, R68 0.7522 / 2.1243 (PASS with margin). The same decoder passes 17/17 trained specs (8 single checkpoints + 9 ensembles) vs 7/17 for the v1 decoder. v2 was defined after seeing the v1 and per-candidate R67/R68 numbers, so it is reported as a post-hoc revision, not a held-out claim. Tail crops: r68_02 0.000 -> 0.652; 7/30 R68 crops remain w3 < 0.5. Evidence: docs/E1_SHEET_SEG_20261231.md, evidence/e1_gate_v2_jan01.json, evidence/e1_gate_v2_matrix_jan01.json.

2027-01-02 update: independent-init members seed2301 (R68 0.6183 / 3.035 FAIL) and seed2303 (R68 0.5604 / 3.0619 FAIL) still miss single-member; ensembles that include a tilt3 member pass at R67 w3_nw ≥ 0.9155 / mae_nw ≤ 1.2633 and R68 w3_nw 0.6664–0.6825 / mae_nw 2.4810–2.6999 (PROGRESS_EVIDENCE_V2_20270102.md; e1_tilt3/results.json, e1_tilt3_ext/results.json). R68 keeps 7–9 of 30 crops with w3_nw < 0.5. Historical note: drafting text once called baseline R68 FAIL; the measured baseline v2_run14 is PASS (0.7522 / 2.1243).

## 9.5 Adaptation diagnostic on PHerc0139 (J4) — measured, negative cross-scroll

After the J1 transfer failure, a light fine-tune of the v4 weights was run on PHerc0139 columns
outside the held-out window C (51,851 columns; z 6561..6960, y 2969..3697, x 2601..4235;
PHerc0139 is not a listed 2027 Grand-Prize or First-Letters scroll; window C labels were never
used for training or selection). Frozen evaluation on window C (n=1,537,784; k=1):
v4 0.4337 -> runA 400 steps 0.6240 -> runB 800 steps 0.6381-0.6387 (AUPRC 0.4674, BA 0.6067,
macro-F1 0.6069 at step 800). Adaptation is real and saturates at ~0.639 (+0.205, ~39% of the
0.5233 gap); the cause of the ceiling is untested (iteration budget, window-C label geometry,
or context dependence of the 80x128x128 window). Cross-scroll check with the same evaluation
script: R67 0.5547->0.5191, R68 0.8305->0.7805 -> the adapted weights do NOT transfer; they are
a scroll-specific diagnostic only. The shipped v4 weights are unchanged.

Evidence: docs/J4_ADAPTER_20270101.md, evidence/j4_adapter_metrics.json in the public repo;
local outputs/jan2027/adapter/RESULTS.md, eval_B*.json, cross_scroll/*.json.
## 9.6 Boundaries

No reading / letter attainment is claimed. No reserved-region reading is reported.
Every number above is reproducible from the public repo and the cited files.

## 9.7 Freeze 2027-01-02 — submission_freeze_20270102 (this copy)

This copy is the frozen pre-submission package. Verification performed 2027-01-02 on this machine:

- `SHA256SUMS` verified **1209/1209 OK**; shipped weight `weights/candidate_model.pth` SHA256
  `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833` (407,914,179 bytes) re-confirmed.
- Copied from `outputs/round149-20261219/submission_stage_20261219/` via
  `rsync -a --no-hard-links` (excluding `__pycache__`, `*.pyc`, `*.bak*`, cache dirs). Copy is
  byte-identical to source on all 1185 kept files (0 differing SHA), 5 excluded files (.bak ×4, .pyc ×1),
  no hard links (every file `nlink=1`, inodes differ from source).
- **GAP9 — bbox evidence (CLOSED 2027-01-02):** v4 was fine-tuned on all 14,298 extra-public
  PHercParis4 patches (7 segments). The full per-patch bbox list is now shipped at
  `evidence/gap9/extra_public_patches_full_14298.{json,csv}` (+`.sha256`), built deterministically
  from the seven Dec-19 discovery outputs (input SHA256 verified, per-segment counts
  1504/944/3313/4263/748/1307/2219; the 867-patch v3 subset is an exact subset). Cross-scan physical
  regions: scroll-identity audit PASS (v3, §9.3); residual cross-scan registration caveat disclosed. No numbers were invented.
- **R3 measured throughput (real V100 cuda run, this copy's `candidate_infer.py` + v4; OUT-OF-RANGE
  reference — PHerc0139 9.362 µm exceeds YG's strict 8.000–9.000 µm):** three identical runs on
  PHerc0139 9.362 µm (non-reserved scroll), ROI origin (6592, 2880, 3136) shape (384, 448, 512) =
  0.0723 cm³ (formula 384·448·512·(9.362e-4 cm)³), crop 80×128×128 / stride 40/64/64, 864 tiles,
  2688 blocks, torch peak GPU 9777.17 MiB (framework value) and nvidia-smi peak 18618 MiB (captured
  on run3 via timestamped 0.5 s poller, 1445 samples). run1: inference 676.6 s / wall 684.5 s →
  **0.783 s/patch**, 2.60 h/cm³ (infer) / 2.63 h/cm³ (wall); run2: inference 736.4 s / wall
  744.5 s → 0.852 s/patch, 2.83 h/cm³ (infer) / 2.86 h/cm³ (wall); run3: inference 781.1 s / wall
  788.9 s → 0.904 s/patch, 3.00 h/cm³ (infer) / 3.03 h/cm³ (wall); output SHA256 byte-identical
  across all three runs (`f4f5431d…`). End-to-end (read+forward+blend+write incl fsync) is ≈2× the
  forward-only 0.3789 s/patch in §9.2, so the §9.2 whole-volume numbers (~585 h) underestimate a
  real full-volume run (~1209 h ≈ 50 d at the measured end-to-end rate — a theoretical
  extrapolation, not a whole-volume run). No complete non-reserved 8.000–9.000 µm local input
  exists, so no strict in-range measurement was possible (BLOCKED; see
  `outputs/jan2027/r3_throughput/SPACING_COMPLIANCE.json`). Evidence:
  `outputs/jan2027/r3_throughput/RESULTS.json` + `run_throughput.sh` + `run_r3_nvidia_smi.sh` +
  per-run manifests. The 474 `reader_missing_chunks` are boundary-tile halo (global tile grid
  overlaps the ROI by one crop), zero-filled by fill policy, not sparse holes inside the ROI
  (in_zarr_c is a complete 336/336-chunk block). Local ROI speed is not a whole-volume performance
  claim. Cumulative GPU occupancy (wall, 3 runs) = 684.5 + 744.5 + 788.9 = 2217.9 s =
  **0.616 GPUh** (≤ 2 GPUh cap; inference-only sum = 0.609 GPUh; original two runs = 0.397 GPUh).
- **J4 (PHerc0139 adapter) is diagnostic-only:** runA 400 steps window-C AUROC 0.6240, runB 800
  steps 0.6381–0.6387; cross-scroll of the adapted weights R67 0.5547→0.5191, R68 0.8305→0.7805 —
  no transfer, shipped v4 unchanged. Evidence: `outputs/jan2027/adapter/RESULTS.md`,
  `cross_scroll/*.json`, `eval_*.json`; init `outputs/jan2027/j4_v4_weights/`.
