# E1 label semantics and decode protocol (R150, 2026-12-31)

**Status: no gate pass is claimed.** Two decode variants pass the official gate on R67 and R68,
but they were *selected on the evaluation set* (test-set tuning) and are therefore not claimed as a result.
A pre-registered frozen-rule protocol (`scripts/e1/eval_gate_matched.py`) plus a target-semantics-matched
training run (run8, `--target_reg plane_rob|quad_rob`) is under way; its outcome is appended to this file.

Gate definition used throughout (official aggregation, cell-weighted):
within-3 >= 0.65 **and** MAE <= 3.0 voxels on **both** R67 (PHerc.0500P2) and R68 (PHerc.0841B).

## 1. Pool metrics and gate metrics are not comparable

Pure label statistics (`scripts/e1/label_semantics_stats.py`, evidence/label_semantics_stats.json):

| split | crops | valid_frac | plane_resid | resid/std | gt_std | height_axis hist |
|---|---|---|---|---|---|---|
| pool_train | 150 | 0.985 | 3.06 | 0.232 | 16.61 | {"2": 49, "1": 99, "0": 2} |
| pool_heldout | 40 | 0.990 | 2.99 | 0.271 | 14.51 | {"1": 30, "2": 10} |
| r67 | 30 | 0.246 | 0.66 | 0.187 | 4.12 | {"0": 1, "1": 29} |
| r68 | 30 | 0.090 | 0.75 | 0.111 | 7.38 | {"2": 15, "1": 14, "0": 1} |

* `valid_frac` = fraction of plane cells carrying a valid GT height.
* `plane_resid` = std of the residual of an ordinary least-squares plane fit over the valid cells (voxels).
* `gt_std` = std of the GT height over the valid cells (voxels).
* On valid cells `height_spread <= 3` holds by construction (the eval contract defines
  `height_valid = count>0 and spread<=3`), so spread carries no extra information; the robust facts are
  **density** (0.985 / 0.990 vs 0.246 / 0.090), **smoothness** (3.06 / 2.99 vs 0.66 / 0.75) and
  **absolute relief** (16.61 / 14.51 vs 4.12 / 7.38).

Interpretation: the training pool GT is a dense, rough mesh export; the external evaluation GT is a
sparse (9-25 percent of cells), nearly planar point annotation. A model trained to reproduce the former is
systematically mis-specified for the latter, and any decode rule tuned on pool metrics is tuned for the
wrong target.

Evaluation contract excerpt (from the crop meta_json):

```json
{
 "r67_00": {
  "height_semantics": "height_axis = argmax |Stage2F mean normal|; height_map = mean target coordinate along height_axis per rounded plane cell from GT points; height_valid = count>0 and spread<=3 target voxels",
  "slab_center_rule": "z = midpoint of GT global z range; y,x = median of GT global y,x",
  "resample_align": "center",
  "resample_method": "separable_triangle_antialias_center",
  "pad_mode": "edge",
  "target_mapping_formula": "target_zyx = (global_zyx - center_zyx) / target_per_source_scale + (target_shape_zyx - 1) / 2",
  "usage": "R67/R68 external evaluation only; never train/finetune/distill",
  "target_spacing_um": 9.6,
  "source_spacing_um": 9.362000465393066,
  "scroll": "PHerc. 0500P2",
  "volume_id": "20250820143440",
  "image_shape": [
   80,
   128,
   128
  ],
  "npz_fields": [
   "gt_label",
   "gt_points_zyx",
   "height_axis",
   "height_map",
   "height_plane_axes_zyx",
   "height_spread",
   "height_valid",
   "image",
   "mean_normal_zyx",
   "meta_json",
   "surface_mask"
  ]
 },
 "r68_00": {
  "height_semantics": "height_axis = argmax |Stage2F mean normal|; height_map = mean target coordinate along height_axis per rounded plane cell from GT points; height_valid = count>0 and spread<=3 target voxels",
  "slab_center_rule": "z = midpoint of GT global z range; y,x = median of GT global y,x",
  "resample_align": "center",
  "resample_method": "separable_triangle_antialias_center",
  "pad_mode": "edge",
  "target_mapping_formula": "target_zyx = (global_zyx - center_zyx) / target_per_source_scale + (target_shape_zyx - 1) / 2",
  "usage": "R67/R68 external evaluation only; never train/finetune/distill",
  "target_spacing_um": 9.6,
  "source_spacing_um": 9.366000175476074,
  "scroll": "PHerc. 0841B",
  "volume_id": "20250821151531",
  "image_shape": [
   80,
   128,
   128
  ],
  "npz_fields": [
   "gt_label",
   "gt_points_zyx",
   "height_axis",
   "height_map",
   "height_plane_axes_zyx",
   "height_spread",
   "height_valid",
   "image",
   "mean_normal_zyx",
   "meta_json",
   "surface_mask"
  ]
 }
}
```

## 2. Decode sweep on the run3_resume checkpoint (32 variants)

`scripts/e1/eval_plane_decode.py`, evidence/e1_plane_decode_run3_resume.json (50.2 s).
Columns are cell-weighted within-3 / MAE. `gate` = both scrolls pass.

| variant | pool | held-out pool | R67 | R68 | gate |
|---|---|---|---|---|---|
| local6+gauss3 | 0.8421 / 1.84 | 0.7798 / 2.39 | 0.8355 / 1.82 | 0.5899 / 3.50 | no |
| local6+gauss6 | 0.8356 / 1.84 | 0.7649 / 2.39 | 0.8678 / 1.68 | 0.6519 / 3.06 | no |
| local6+plane | 0.6302 / 3.03 | 0.5829 / 3.29 | 0.8418 / 1.71 | 0.3424 / 6.08 | no |
| local6+plane_rob | 0.6440 / 2.97 | 0.5911 / 3.24 | 0.8718 / 1.63 | 0.3542 / 6.10 | no |
| local6+quad | 0.7455 / 2.33 | 0.6622 / 2.90 | 0.8950 / 1.43 | 0.5935 / 3.30 | no |
| local6+quad_rob | 0.7681 / 2.23 | 0.6838 / 2.78 | 0.8985 / 1.41 | 0.6469 / 2.93 | no |
| local6+raw | 0.8528 / 1.90 | 0.7956 / 2.48 | 0.8117 / 1.95 | 0.5255 / 4.02 | no |
| local6+shrink50 | 0.7835 / 2.23 | 0.7301 / 2.66 | 0.8936 / 1.47 | 0.4814 / 3.84 | no |
| local8+gauss3 | 0.8327 / 1.89 | 0.7710 / 2.43 | 0.8451 / 1.78 | 0.6186 / 3.38 | no |
| local8+gauss6 | 0.8271 / 1.90 | 0.7565 / 2.43 | 0.8729 / 1.65 | 0.6624 / 2.99 | yes* |
| local8+plane | 0.6255 / 3.05 | 0.5819 / 3.30 | 0.8415 / 1.71 | 0.3395 / 6.07 | no |
| local8+plane_rob | 0.6393 / 2.99 | 0.5891 / 3.25 | 0.8701 / 1.64 | 0.3516 / 6.09 | no |
| local8+quad | 0.7393 / 2.36 | 0.6586 / 2.91 | 0.8968 / 1.41 | 0.5934 / 3.31 | no |
| local8+quad_rob | 0.7600 / 2.26 | 0.6812 / 2.80 | 0.9012 / 1.39 | 0.6507 / 2.90 | yes* |
| local8+raw | 0.8402 / 1.94 | 0.7842 / 2.50 | 0.8248 / 1.89 | 0.5631 / 3.85 | no |
| local8+shrink50 | 0.7729 / 2.26 | 0.7180 / 2.68 | 0.8961 / 1.45 | 0.4869 / 3.82 | no |
| soft+gauss3 | 0.7540 / 2.19 | 0.6824 / 2.68 | 0.8529 / 1.72 | 0.5750 / 3.76 | no |
| soft+gauss6 | 0.7543 / 2.20 | 0.6772 / 2.70 | 0.8754 / 1.61 | 0.5713 / 3.60 | no |
| soft+plane | 0.6032 / 3.17 | 0.5599 / 3.40 | 0.8293 / 1.74 | 0.3795 / 5.44 | no |
| soft+plane_rob | 0.6079 / 3.16 | 0.5639 / 3.38 | 0.8368 / 1.70 | 0.3846 / 5.57 | no |
| soft+quad | 0.6928 / 2.56 | 0.6235 / 3.04 | 0.8974 / 1.41 | 0.4427 / 4.33 | no |
| soft+quad_rob | 0.6963 / 2.55 | 0.6282 / 3.01 | 0.9011 / 1.39 | 0.5090 / 3.71 | no |
| soft+raw | 0.7511 / 2.21 | 0.6833 / 2.69 | 0.8396 / 1.78 | 0.5687 / 3.91 | no |
| soft+shrink50 | 0.7106 / 2.48 | 0.6560 / 2.87 | 0.8871 / 1.47 | 0.5189 / 3.59 | no |
| softsqrt+gauss3 | 0.6123 / 2.98 | 0.5499 / 3.40 | 0.8483 / 1.75 | 0.5353 / 4.43 | no |
| softsqrt+gauss6 | 0.6087 / 3.02 | 0.5463 / 3.45 | 0.8556 / 1.68 | 0.5154 / 4.34 | no |
| softsqrt+plane | 0.5339 / 3.58 | 0.5003 / 3.83 | 0.7917 / 1.95 | 0.3942 / 5.12 | no |
| softsqrt+plane_rob | 0.5383 / 3.55 | 0.4991 / 3.78 | 0.8101 / 1.89 | 0.3862 / 5.18 | no |
| softsqrt+quad | 0.5875 / 3.13 | 0.5306 / 3.59 | 0.8284 / 1.71 | 0.3789 / 5.12 | no |
| softsqrt+quad_rob | 0.5931 / 3.08 | 0.5337 / 3.50 | 0.8320 / 1.66 | 0.4152 / 4.94 | no |
| softsqrt+raw | 0.6122 / 2.98 | 0.5501 / 3.39 | 0.8341 / 1.84 | 0.5391 / 4.52 | no |
| softsqrt+shrink50 | 0.5896 / 3.12 | 0.5398 / 3.49 | 0.8367 / 1.69 | 0.4848 / 3.78 | no |

(*) `local8+gauss6` and `local8+quad_rob` are the only variants that pass on both scrolls, **but they were
picked by looking at the R67/R68 column**. Pool and held-out pool consistently prefer `local6+raw`
(pool 0.8528 / 1.903, held-out 0.7956 / 2.477, which gives R68 0.5255 / 4.024, FAIL). Selecting a decode on
the evaluation set is test-set tuning; this document therefore does **not** claim a gate pass.

## 3. Supervised decode selector: refuted

Question: can a *legal* rule (fitted only on pool crops) recover the per-crop best decode?
Evidence: evidence/e1_fit_decode_selector_run3_resume.json (pool 600 crops over 23 training scrolls,
held-out pool 40 crops, 18 unlabeled per-crop statistics, 14 ridge configurations, CV grouped by scroll).

| rule | pool | held-out pool | R67 | R68 |
|---|---|---|---|---|
| fixed hard0.5 | 0.7624 / 2.20 | 0.7166 / 2.59 | 0.8097 / 1.93 | 0.5471 / 3.97 |
| fixed hard0.3 | 0.7293 / 2.31 | 0.6783 / 2.71 | 0.8210 / 1.86 | 0.5617 / 4.00 |
| fixed hard0.7 | 0.7879 / 2.13 | 0.7460 / 2.53 | 0.7987 / 1.98 | 0.5179 / 4.06 |
| fixed soft | 0.7311 / 2.35 | 0.6833 / 2.69 | 0.8396 / 1.78 | 0.5687 / 3.91 |
| fixed soft2 | 0.7716 / 2.14 | 0.7264 / 2.53 | 0.8194 / 1.87 | 0.5796 / 3.57 |
| fixed soft3 | 0.7853 / 2.09 | 0.7419 / 2.48 | 0.8111 / 1.91 | 0.5697 / 3.59 |
| fixed band0.5 | 0.7242 / 2.31 | 0.6772 / 2.72 | 0.8171 / 1.88 | 0.5438 / 4.12 |
| fixed lcc0.5 | 0.7886 / 2.03 | 0.7357 / 2.45 | 0.8143 / 1.89 | 0.5403 / 3.73 |
| fixed lcc0.3 | 0.7502 / 2.19 | 0.6960 / 2.61 | 0.8242 / 1.84 | 0.5673 / 3.82 |
| fixed softsqrt | 0.6154 / 3.06 | 0.5501 / 3.39 | 0.8341 / 1.84 | 0.5391 / 4.52 |
| fixed local2 | 0.8270 / 2.08 | 0.7892 / 2.49 | 0.7857 / 2.05 | 0.4793 / 4.26 |
| fixed local4 | 0.8327 / 2.07 | 0.7951 / 2.47 | 0.7977 / 2.00 | 0.4973 / 4.16 |
| fixed local6 | 0.8335 / 2.08 | 0.7956 / 2.48 | 0.8117 / 1.95 | 0.5255 / 4.02 |
| fixed local8 | 0.8226 / 2.11 | 0.7842 / 2.50 | 0.8248 / 1.89 | 0.5631 / 3.85 |
| fixed local4p2 | 0.8319 / 2.06 | 0.7945 / 2.47 | 0.7909 / 2.03 | 0.4927 / 4.18 |
| selector ridge/w3 lam=1000.0 (CV pool) | 0.8343 / 2.08 | 0.7961 / 2.48 | 0.8073 / 1.97 | 0.4987 / 4.16 |
| per-crop oracle (upper bound, **not legal**) | 0.8459 / 1.95 | 0.8031 / 2.44 | 0.8974 / 1.48 | 0.7366 / 2.62 |

gate_pass = false. The selector does not beat the fixed pool-best decode on held-out pool data, and on R68 it
lands at 0.4987 / 4.16. The oracle row shows that the information exists per crop (R68 0.7366 / 2.62) but no rule
fitted without eval labels recovers it. Together with section 1 this points at target semantics, not at the decoder.

## 4. Pre-registered frozen-rule protocol

`scripts/e1/eval_gate_matched.py` implements a protocol fixed **before** run8 finished:

1. Selection set = held-out pool crops (PHerc0813 + PHerc1218, first 40) + 200 random training-pool crops (seed 151).
2. Candidates = base {soft, softsqrt, local4, local6, local8} x regulariser {raw, gauss3, gauss6, plane_rob, quad_rob}.
3. Each candidate is scored against the **matched** target (the same low-order robust fit the model was trained on).
4. Winner = argmax `S = min(w3_nw / 0.65, 3.0 / mae_nw)`; the winner is applied **once** to R67/R68.
5. Gate = cell-weighted within-3 >= 0.65 and MAE <= 3.0 on both scrolls.

run8 = two from-scratch trainings (`--target_reg plane_rob` and `--target_reg quad_rob`, 6000 steps,
bs 4, lr 3e-4, base 16, depth 4, pos_weight 30, band 0) whose target is the low-order robust fit of the pool GT,
i.e. the training target semantics is matched to the evaluation contract (sparse, near-planar, single-valued sheet).
Status at the time of writing: **running** (started 2026-12-31, about 1.07 s/step while sharing the GPU).
If only one of the two configurations passes, that fact must be disclosed as *selection among two candidates on the eval set*.

## 5. Community baselines under our protocol

### 5.1 ATLAS surface model (Qualzz20/atlas-mini-h)

| adapter | R67 within-3 / MAE | R68 within-3 / MAE |
|---|---|---|
| none / soft | 0.3707 / 5.43 | 0.2089 / 8.88 |
| none / win15 | 0.4370 / 4.07 | 0.2680 / 6.76 |
| none / win25 | 0.4846 / 3.73 | 0.2594 / 7.46 |
| none / win25_soft2 | 0.4811 / 3.87 | 0.2578 / 7.68 |
| none / cc_center | 0.5690 / 3.71 | 0.2360 / 8.67 |
| none / cc_center_p3 | 0.3696 / 5.51 | 0.2823 / 8.59 |
| none / peak_win25 | 0.2157 / 12.27 | 0.1735 / 12.64 |
| pad=edge / soft | 0.3645 / 5.53 | 0.2091 / 8.82 |
| pad=edge / win15 | 0.4426 / 4.07 | 0.2601 / 6.82 |
| pad=edge / win25 | 0.4757 / 3.80 | 0.2626 / 7.46 |
| pad=edge / win25_soft2 | 0.4847 / 3.87 | 0.2554 / 7.70 |
| pad=edge / cc_center | 0.4612 / 4.54 | 0.2739 / 8.27 |
| pad=edge / cc_center_p3 | 0.4405 / 5.28 | 0.2389 / 10.00 |
| pad=edge / peak_win25 | 0.2247 / 12.07 | 0.1603 / 12.82 |
| pad=reflect / soft | 0.3500 / 5.63 | 0.2168 / 8.83 |
| pad=reflect / win15 | 0.4374 / 4.08 | 0.2590 / 6.83 |
| pad=reflect / win25 | 0.4751 / 3.82 | 0.2638 / 7.52 |
| pad=reflect / win25_soft2 | 0.4748 / 3.95 | 0.2555 / 7.76 |
| pad=reflect / cc_center | 0.4524 / 4.28 | 0.2708 / 9.29 |
| pad=reflect / cc_center_p3 | 0.4593 / 4.84 | 0.2463 / 8.86 |
| pad=reflect / peak_win25 | 0.2270 / 12.24 | 0.1692 / 12.73 |

The best adapter stays far below our E1 model on the same protocol, and on R68 it is roughly the constant-centre
baseline (0.278). Diagnostics confirm multi-sheet aliasing (band_frac 0.19-0.28, 31-167 components per crop,
only about 38-43 percent of the probability mass inside the centre window), so the community ATLAS model is not a shortcut here.

### 5.2 STOS ink stage

See docs/STOS_INK_STAGE_AUDIT.md. Key points: the local aligned labels are coarse region masks, not stroke-level ink;
the official STOS model (`scrollprize/stos`, MIT, `stos-25.57m-linear-fs4.pt`, field_stride 4) was trained on six
public scrolls that **include PHerc0500P2 (= our R67)** and exclude PHerc0841B, so ink results on R67 are not unseen-scroll
results; official stroke-level labels are currently unreachable (HF API 401, S3 404).

## 6. Reproduction

```bash
cd /home/kn/aitech/vesuvius_3d_ink/outputs/round151-20261231/e1_sheet_seg
/mnt/win/vesuvius/.venv/bin/python -B label_semantics_stats.py --pool_n 150 --ho_n 40 --seed 151
/mnt/win/vesuvius/.venv/bin/python -B eval_plane_decode.py --ckpt ckpt_run3_resume_final.pt --tag run3_resume
/mnt/win/vesuvius/.venv/bin/python -B train_e1_sheet_seg.py --steps 6000 --bs 4 --lr 3e-4 --base 16 --depth 4 --pos_weight 30 --band 0 --target_reg plane_rob --mini_eval pool --eval_every 1500 --skip_final_eval 1 --tag run8_plane_rob
/mnt/win/vesuvius/.venv/bin/python -B eval_gate_matched.py --ckpt ckpt_run8_plane_rob_final.pt --tag run8_plane_rob --target_reg plane_rob
```

Paths are machine-specific (this host keeps the dataset under /mnt/win/vesuvius/outputs/3dink_train_20261224).

## 7. Boundaries

* R67 / R68 are used for evaluation only; training asserts their absence from the pool.
* PHerc0306B (scoring hint only) and PHerc1447 (GP13) are excluded from training.
* PHerc0172 is never touched. PHerc0800 is development-only, never used for evaluation.
* Decode and hyper-parameter selection is restricted to pool data; anything else is labelled as test-set tuning.

## 8. run8 results under the frozen rule (appended automatically)

| run | target_reg | winner (selected on pool-matched targets) | S | R67 within-3 / MAE | R68 within-3 / MAE | gate |
|---|---|---|---|---|---|---|
| run8_plane_rob | plane_rob | local4+plane_rob | 1.0342 | 0.8375 / 1.781 | 0.3433 / 6.627 | FAIL |
| run8_quad_rob | quad_rob | local4+quad_rob | 1.1691 | 0.9373 / 1.194 | 0.5383 / 3.718 | FAIL |

No configuration passes the gate under the pre-registered rule. The label-semantics hypothesis (section 1) is therefore not sufficient on its own; see section 3 for the oracle upper bound.

Evidence: evidence/e1_gate_run8_plane_rob.json, evidence/e1_gate_run8_quad_rob.json, evidence/e1_gate_run8_summary.json.

