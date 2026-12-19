> **v3 training contamination warning (2026-12-20)**: the current v3 candidate was fine-tuned on 867 cached patches drawn from all 7 extra segments described below. The extra-segment diagnostics in this file were measured with v2/D1 and are **training-contaminated and invalid for v3**; do not use them as v3 model metrics. w00 dev and R67/R68 remain dev diagnostics (v3 results in `evidence/v3_multisegment_report.json`).

# Extra Public Segment Diagnostic — PHercParis4 `20231031143852` (Exploratory Only)

**Scope: EXPLORATORY / DEV DIAGNOSTIC ONLY. Not Gold, not official, not a held-out scroll, no read-text or papyrology claim. This segment was NOT used to train the candidate.** It is a different labeled segment of the same PHercParis4 scroll, added to probe generalization beyond the w00 dev split.

## Provenance

- Segment `20231031143852` of PHercParis4 (public S3 open data; PHercParis4 is not a GP13 volume).
- Public 2D ink labels and supervision mask at `PHercParis4/segments/20231031143852/ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr/` (2D Zarr v3 sharded, levels 0..5); mesh `.../mesh/20231031143852-on-20260411134726-2.4um.tifxyz/`.
- Converted locally to the 65-plane training label pyramid with `vesuvius.tifxyz_label_transfer.make_label_zarrs.write_label_zarr` from public level0 (`34180×44020`); not redistributed, not used in training.
- `InkDataset` patch discovery found 748 patches for this segment. A fixed exploratory subset of 12 patch indices `[0,50,100,150,200,250,300,350,400,450,500,600]` was read using the stock `full_3d` pipeline (crop `80×128×128` at level2, label/background projection half-thickness 8).

## Results (12 patches, pooled on supervision>0 voxels)

| Model | AUROC | AUPRC | Balanced Acc | Macro AUROC | Macro AUPRC |
|---|---:|---:|---:|---:|---:|
| Candidate (D1 ckpt250 model-only, `e3e053c8…`) | **0.8140** | **0.7460** | **0.7583** | **0.7316** | **0.5887** |
| Baseline (`ckpt_012000_adapted` `f281da47…`) | 0.7744 | 0.6516 | 0.7003 | 0.7164 | 0.5313 |

- Pooled differences candidate-baseline: AUROC +0.0396, AUPRC +0.0944, BA +0.0580. Paired per-patch (12 patches): candidate wins 8/12 AUROC and 10/12 AUPRC; mean paired per-patch diff AUROC +0.0152 (per-patch bootstrap 95% CI [-0.0758, +0.0900]), AUPRC +0.0574 (CI [+0.0010, +0.1450]), BA +0.0649 (CI [+0.0094, +0.1307]) — wide CIs with n=12, exploratory only.
- Negative controls: depth-shift (z+37) AUROC `0.6022 -> 0.6410`, label permutation ~0.50, random logits ~0.50 — same caveat as w00: the depth-shift control also rises, so the real-minus-depth gap is essentially unchanged (~0.172 -> ~0.173); not a clean control pass.
- This is a same-scroll, single-extra-segment, 12-patch exploratory diagnostic with converted public labels; it is supporting evidence only, not the ≥5 reserved scrolls readable-text bar.

## Evidence

`evidence/extra_segment_eval_results.json` (per-patch metrics, paired bootstrap, negative controls, provenance). Candidate weights and settings are unchanged.


## Second extra segment: PHercParis4 `20231106155351` (8 patches, exploratory only)

- Provenance: public S3 `PHercParis4/segments/20231106155351/ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr/` (2D Zarr v3 level0 `34300×51240`) and 2.4 µm mesh; converted locally to 65-plane pyramid via `write_label_zarr`; not redistributed and not used in training. `InkDataset` discovered 1307 patches; fixed exploratory subset indices `[0,150,300,450,600,750,900,1050]` (8 patches) read through the stock `full_3d` pipeline.
- Results (pooled on supervision>0 voxels):

| Model | AUROC | AUPRC | Balanced Acc | Macro AUROC | Macro AUPRC | Depth-shift control AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Candidate D1 ckpt250 | **0.7391** | **0.7706** | **0.6654** | **0.6897** | **0.7512** | 0.6246 |
| Baseline ckpt_012000_adapted | 0.5696 | 0.5879 | 0.5402 | 0.4788 | 0.5862 | 0.6244 |

- Paired per-patch (8 patches): candidate wins 8/8 on AUROC, AUPRC, and balanced accuracy; mean paired diffs AUROC +0.2109 (95% CI [+0.1584,+0.2716]), AUPRC +0.1650 ([+0.1144,+0.2237]), BA +0.1530 ([+0.0935,+0.2101]). Depth-shift control is ~equal for both (~0.624), so the candidate's real-minus-depth gap is positive (~0.115) while baseline's is negative (~-0.055), but the control remains high; exploratory only.
- Evidence: `evidence/extra_segment_20231106155351_results.json`. Same caveats: same scroll, single segment, 8 patches, locally converted public 2D labels; not official/Gold/read-text.


## Third extra segment: PHercParis4 `20230702185753` (6 patches, exploratory only)

- Provenance: public S3 `PHercParis4/segments/20230702185753/ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr/` (2D Zarr v3 level0 `50600×36400`) and 2.4 µm mesh; converted locally to 65-plane pyramid via `write_label_zarr`; not redistributed and not used in training. `InkDataset` discovered 1504 patches; fixed exploratory subset indices `[0,250,500,750,1000,1250]` (6 patches) read through the stock `full_3d` pipeline.
- Results (pooled on supervision>0 voxels):

| Model | AUROC | AUPRC | Balanced Acc | Macro AUROC | Macro AUPRC | Depth-shift control AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Candidate D1 ckpt250 | **0.7071** | **0.6461** | **0.6551** | **0.6835** | **0.6373** | 0.5745 |
| Baseline ckpt_012000_adapted | 0.6083 | 0.4727 | 0.5812 | 0.5950 | 0.5086 | 0.5909 |

- Paired per-patch (6 patches): candidate wins 5/6 AUROC and 6/6 AUPRC and balanced accuracy; mean paired diffs AUROC +0.0886 (95% CI [+0.0180,+0.1695]), AUPRC +0.1288 ([+0.0557,+0.2005]), BA +0.0773 ([+0.0526,+0.1082]). Depth-shift control is lower for candidate (0.5745 vs 0.5909), real-minus-depth gap +0.1326 vs +0.0174; still exploratory same-scroll, 6 patches, locally converted public 2D labels; not official/Gold/read-text.
- Evidence: `evidence/extra_segment_20230702185753_results.json`.


## Fourth extra segment: PHercParis4 `20231210121321` (6 patches, exploratory only)

- Provenance: public S3 `PHercParis4/segments/20231210121321/ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr/` (2D Zarr v3 level0 `51000×39980`) and 2.4 µm mesh; converted locally to 65-plane pyramid via `write_label_zarr`; not redistributed and not used in training. `InkDataset` discovered 2219 patches; fixed exploratory subset indices `[0,300,600,900,1200,1500]` (6 patches) read through the stock `full_3d` pipeline. Evaluated on CPU (16 threads; deterministic model forward; no GPU contention during training run).
- Results (pooled on supervision>0 voxels):

| Model | AUROC | AUPRC | Balanced Acc | Macro AUROC | Depth-shift control AUROC |
|---|---:|---:|---:|---:|---:|
| Candidate D1 ckpt250 | **0.8322** | **0.8480** | **0.7565** | **0.8676** | 0.5125 |
| Baseline ckpt_012000_adapted | 0.7746 | 0.7147 | 0.7219 | 0.8154 | 0.5229 |

- Paired per-patch (valid paired patches; JSON has exact n/wins/CI): candidate wins 4/6 AUROC, 5/6 AUPRC, 4/6 BA; see `evidence/extra_segment_20231210121321_results.json`. Depth-shift control near 0.5 for both; candidate real-minus-depth gap +0.3197 vs baseline +0.2517. Same exploratory caveats: same scroll, 6 patches, locally converted public 2D labels; not official/Gold/read-text.


## Fifth extra segment: PHercParis4 `20230929220926` (6 patches, exploratory only)

- Provenance: public S3 `PHercParis4/segments/20230929220926/ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr/` (2D Zarr v3 level0 `32080×75800`) and 2.4 µm mesh; converted locally to 65-plane pyramid via `write_label_zarr`; not redistributed and not used in training. `InkDataset` discovered 944 patches; fixed exploratory subset indices `[0,150,300,450,600,750]` (6 patches) read through the stock `full_3d` pipeline. Evaluated on CPU (16 threads; no GPU contention during training run).
- Results (pooled on supervision>0 voxels):

| Model | AUROC | AUPRC | Balanced Acc | Macro AUROC | Depth-shift control AUROC |
|---|---:|---:|---:|---:|---:|
| Candidate D1 ckpt250 | **0.7722** | **0.8422** | **0.7080** | **0.6219** | 0.6487 |
| Baseline ckpt_012000_adapted | 0.6903 | 0.7618 | 0.6547 | 0.5640 | 0.6024 |

- Paired per-patch: candidate wins 5/6 AUROC (diff +0.0578, 95% CI [+0.0149,+0.1139]), 5/6 AUPRC (+0.0206, CI [-0.0027,+0.0465]), 5/6 BA (+0.0704, CI [+0.0218,+0.1291]). Depth-shift control rises for both; real-minus-depth gap +0.1235 (candidate) vs +0.0879 (baseline). Exploratory same-scroll, 6 patches, locally converted public 2D labels; not official/Gold/read-text.
- Evidence: `evidence/extra_segment_20230929220926_results.json`.


## Sixth extra segment: PHercParis4 `20231012184424` (6 patches, exploratory only)

- Provenance: public S3 `PHercParis4/segments/20231012184424/ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr/` (2D Zarr v3 level0 `50800×75720`) and 2.4 µm mesh; converted locally to 65-plane pyramid via `write_label_zarr` (supervision conversion rerun with longer timeout after initial partial write); not redistributed and not used in training. `InkDataset` discovered 4263 patches; fixed exploratory subset indices `[0,700,1400,2100,2800,3500]` (6 patches) read through the stock `full_3d` pipeline. Evaluated on CPU (16 threads).
- Results (pooled on supervision>0 voxels):

| Model | AUROC | AUPRC | Balanced Acc | Macro AUROC | Depth-shift control AUROC |
|---|---:|---:|---:|---:|---:|
| Candidate D1 ckpt250 | **0.7594** | **0.8098** | **0.6885** | **0.7682** | 0.7088 |
| Baseline ckpt_012000_adapted | 0.6865 | 0.7315 | 0.6305 | 0.6869 | 0.6525 |

- Paired per-patch: candidate wins 5/6 AUROC (+0.0813, 95% CI [+0.0347,+0.1113]), 5/6 AUPRC (+0.0384, CI [-0.0039,+0.0736]), 5/6 BA (+0.0599, CI [+0.0195,+0.1040]). Depth-shift control rises for both; real-minus-depth gap +0.0506 (candidate) vs +0.0340 (baseline). Exploratory same-scroll, 6 patches, locally converted public 2D labels; not official/Gold/read-text.
- Evidence: `evidence/extra_segment_20231012184424_results.json`.


## Seventh (last) extra segment: PHercParis4 `20231007101619` (6 patches, exploratory only)

- Provenance: public S3 `PHercParis4/segments/20231007101619/ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr/` (2D Zarr v3 level0 `52040×108140`, 5.6B pixels) and 2.4 µm mesh; converted locally to 65-plane pyramid via `write_label_zarr` (ink labels 189.4s; supervision 230.8s); not redistributed and not used in training. `InkDataset` discovered 3313 patches; fixed exploratory subset indices `[0,550,1100,1650,2200,2750]` (6 patches; patch 0 has zero positive labels and is excluded from per-patch AUROC) read through the stock `full_3d` pipeline. Evaluated on CPU (16 threads).
- Results (pooled on supervision>0 voxels):

| Model | AUROC | AUPRC | Balanced Acc | Macro AUROC | Depth-shift control AUROC |
|---|---:|---:|---:|---:|---:|
| Candidate D1 ckpt250 | **0.8037** | **0.6224** | **0.7053** | **0.8825** | 0.5445 |
| Baseline ckpt_012000_adapted | 0.7064 | 0.4097 | 0.6120 | 0.7806 | 0.5371 |

- Paired per-patch (valid paired n=5): candidate wins 4/5 AUROC (+0.1019, 95% CI [+0.0131,+0.2335]), 5/5 AUPRC (+0.1970, CI [+0.0582,+0.4163]), 4/5 BA (+0.1078, CI [+0.0124,+0.2219]). Depth-shift control ~0.54 for both; real-minus-depth gap +0.2592 (candidate) vs +0.1693 (baseline). Same exploratory caveats: same scroll, 6 patches, locally converted public 2D labels, public data license CC BY-NC 4.0; not official/Gold/read-text.
- Evidence: `evidence/extra_segment_20231007101619_results.json`.

## All 7 extra public segments summary (exploratory, same scroll)

Candidate D1 ckpt250 vs baseline `ckpt_012000_adapted` pooled AUROC/AUPRC:

| Segment | Patches | Candidate AUROC/AUPRC | Baseline AUROC/AUPRC |
|---|---:|---|---|
| 20231031143852 | 12 | .8140/.7460 | .7744/.6516 |
| 20231106155351 | 8 | .7391/.7706 | .5696/.5879 |
| 20230702185753 | 6 | .7071/.6461 | .6083/.4727 |
| 20231210121321 | 6 | .8322/.8480 | .7746/.7147 |
| 20230929220926 | 6 | .7722/.8422 | .6903/.7618 |
| 20231012184424 | 6 | .7594/.8098 | .6865/.7315 |
| 20231007101619 | 6 | .8037/.6224 | .7064/.4097 |

All seven are same-scroll PHercParis4 exploratory diagnostics (not training data; depth-shift controls often elevated; not official/Gold/read-text). They support that D1 generalizes better than the baseline across different Paris4 segments, but do not satisfy the official cross-scroll readable-text bar.
