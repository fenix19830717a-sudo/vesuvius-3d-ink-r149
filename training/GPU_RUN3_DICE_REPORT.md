# GPU Run 3 — Dice-term weight ablation (weight_dice=1.0) and v2 candidate

**Status: v2 candidate selected 2026-12-19; dev/cross diagnostics only, not official/Gold/read-text.**

## Change
Single-variable change vs D1: `LabelSmoothedDCAndBCELoss` `weight_dice` 0.25 -> 1.0 (`weight_ce`=1.0), same PHercParis4 w00 train791/dev114/buffer75 split, deterministic FP32, 80x128x128, batch1, 1000 steps, SGD lr1e-3, warmup50, seed42, default augmentation, start `ckpt_012000_adapted`.

## Selected v2 checkpoint
- Full checkpoint: `ckpt_000250.pth` SHA256 `af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812`
- Model-only: SHA256 `a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753` (reconstructed from `weights/parts/`)
- Config: `training/pure_ct_finetune_dice1.json`

## Diagnostics (seed42, v2 vs previous D1)
| Metric | D1 ckpt250 | v2 dice1 ckpt250 |
|---|---:|---:|
| w00 dev pooled AUROC / AUPRC / BA | .95732 / .93351 / .88437 | .9570 / .9330 / .8819 |
| R67 PHerc0500P2 AUROC / AUPRC / BA | .54643 / .51412 / .51919 | **.5468 / .5222 / .5265** |
| R68 PHerc0841 AUROC / AUPRC / BA | .81822 / .43015 / .70352 | **.8225 / .4500 / .7071** |

- Paired per-crop v2-D1: R67 AUROC +.0060 CI[-.0048,+.0171], AUPRC +.0102 CI[-.0012,+.0229], BA +.0109 CI[+.0022,+.0209]; R68 AUROC +.0177 CI[+.0049,+.0286], AUPRC +.0151 CI[+.0044,+.0263], BA +.0071 CI[+.0009,+.0139].
- Extra 7 public Paris4 segments (same-scroll exploratory): 5/7 AUROC/AUPRC higher than D1; seg values in evidence JSON.
- Seed43 replication (dice1 vs seed43 baseline): dev .9608/.9379/.8916 vs .9607/.9378/.8922; R67 .5273/.5105/.4976 vs .5222/.5014/.4944; R68 .8281/.4826/.7179 vs .8245/.4595/.7178 — consistent cross-scroll direction, dev unchanged.
- Real PHerc0125 reserved single-crop smoke with new model-only weights: 48/48 chunks complete, 0.402s, peak 9777.17MiB (engineering only; no labels/training/read-text claim).
- Caveats: dev pooled differences tiny and non-significant; R67/R68 dev diagnostics; depth-shift control caveat remains; no readable-text claim.


## Follow-up sweep: weight_dice=2.0 (not promoted)

After v2 promotion, weight_dice=2.0 was tested with both seeds:
- seed42 ckpt250: dev .9564/.9320/.8796; R67 .5477/.5307/.5313; R68 .8238/.4593/.7093.
- seed43 ckpt250: dev .9606/.9372/.8913; R67 .5327/.5211/.5023; R68 .8270/.4950/.7145; ckpt750 dev .9640/.9434/.8953, R67 .5538/.5283/.5092, R68 .8215/.4955/.6993.
- Dice2 is roughly comparable to dice1 (tiny cross-scroll changes within seed noise; dev slightly lower at ckpt250; R68/BA variance across seeds/checkpoints). **Not promoted**; v2 dice1 ckpt250 remains selected to avoid chasing noise. Full metrics in local `train_ext/eval_run2/dice2*`.


## Cross-seed dice1 weight soups (not promoted)

- v2(seed42 ckpt250)+seed43 dice1 ckpt250: dev .9598/.9368/.8882; R67 .5357/.5167; R68 .8274/.4717 (R67 lower than v2).
- v2+seed43 dice1 ckpt750: dev .9621/.9408/.8915; R67 .5433/.5223; R68 .8272/.4761 (R67 lower than v2).
Neither improves both cross-scroll diagnostics vs v2; not promoted. v2 dice1 seed42 ckpt250 remains selected.


## Follow-up augmentation sweep: dice1 + `spatial_intensity_no_clip` (rejected)

- Config `run_1k_dice1_spint`, seed42, 1000 steps, otherwise dice1 settings; ckpt250 dev .9580/.9360/.8876, R67 .5449/.5191/.5189, R68 .7995/.4246/.6854 (R68 notably lower than v2 .8225/.4500); ckpt500–1000 R67 .5335–.5358, R68 .8051–.8062. Rejected; v2 dice1 ckpt250 retained. Local evidence `train_ext/eval_run2/dice1_spint`.


## Follow-up label-thickness sweep: dice1 + projection half-thickness 4/4 (rejected)

- Config `run_1k_dice1_th4`, seed42, 1000 steps, `full_3d.label_projection_half_thickness=4`, `background_projection_half_thickness=4`; ckpt250 dev .9576/.9339/.8831; R67 .5458/.5203/.5251; R68 .8203/.4430/.7051; ckpt500–1000 R68 .8070–.8112. Slightly lower cross-scroll than v2 (.5468/.5222 R67, .8225/.4500 R68); rejected, v2 retained. Local evidence `train_ext/eval_run2/dice1_th4`.


## Multi-segment cached pilot: extra_ft_200 (positive signal, not promoted)

Fine-tuned v2 dice1 ckpt250 for 200 steps (SGD lr1e-4, custom BCE+Dice, random y/x flips) on 48 cached extra public PHercParis4 patches from the 7 converted extra segments (public CC BY-NC 4.0; extra-segment diagnostics become training-contaminated and are not used).
- seed42 ft200: dev .9558/.9310/.8781; R67 .5489/.5275/.5328; R68 .8343/.4833/.7188 (vs v2 .9570/.9330/.8819; .5468/.5222/.5265; .8225/.4500/.7071). R68 paired per-crop AUROC +.0131 CI[+.0045,+.0215], AUPRC +.0225 CI[+.0016,+.0569]; R67 tiny positive CI crosses 0.
- seed43 ft200 (different random order/flips, same 48 patches): dev .9554/.9303/.8769; R67 .5486/.5297/.5300; R68 .8315/.4792/.7190 — direction replicated.
- Dev paired differences: AUROC -.0012 CI[-.0025,+.0001], AUPRC -.0040 CI[-.0064,-.0019], BA -.0032 CI[-.0060,-.0001] (tiny but slight regression).
- Decision: **not promoted** to official candidate (only 48 patches, custom script, small dev regression, extra diagnostics contaminated); recorded as positive pilot motivating cloud multi-segment training with all 14,298 patches. Evidence: `evidence/multisegment_cached_pilot_extra_ft.json`.


## Multi-segment cached pilot lower-LR sweep (lr=5e-5, not promoted)

Same 48 cached extra public PHercParis4 patches, lr=5e-5 (vs 1e-4), seed42:
- ft100: dev .9567/.9327/.8809; R67 .5473/.5233; R68 .8262/.4606.
- ft200: dev .9564/.9321/.8800; R67 .5481/.5249; R68 .8290/.4683.
Finite steps/LR smoothly trade small dev change for cross-scroll gains; still 48 patches/custom script/extra diagnostics contaminated, so **not promoted**; v2 dice1 retained. Evidence `evidence/multisegment_cached_pilot_lr5e5.json`.


## Mixed cached pilot: 50/50 w00 + extra (preserves dev, smaller cross gain)

From v2 dice1 ckpt250, 200 steps lr1e-4 custom BCE+Dice, sampling 50% from 100 cached w00 train patches and 50% from 48 cached extra public segment patches:
- ft100: dev .9569/.9328/.8815; R67 .5455/.5220; R68 .8266/.4570.
- ft200: dev .9565/.9325/.8804; R67 .5467/.5241; R68 .8263/.4599.
Balancing w00 keeps dev nearly unchanged while still giving R68 gains; extra-only gave larger R68 gain with slightly larger dev drop. Neither promoted (pilot, 48 extra patches, custom script). Evidence `evidence/mixed_cached_pilot.json`.


## Larger cached multi-segment pilot: 528 extra patches (positive, not promoted)

Fine-tuned v2 dice1 ckpt250 for 500 steps (SGD lr5e-5, custom BCE+Dice, random y/x flips) on **528 fully-cached extra public PHercParis4 patches** (all 7 segments, segment-balanced sampling; local cache already held their CT chunks; public CC BY-NC 4.0). Extra-segment diagnostics are training-contaminated and not used.
- seed42 ft500: dev .9567/.9321/.8805; R67 .5461/.5269/.5256; R68 .8346/.4867/.7163 (vs v2 .9570/.9330/.8819; .5468/.5222/.5265; .8225/.4500/.7071). R68 paired per-crop AUROC +.0257 CI[+.0051,+.0473], AUPRC +.0321 CI[-.0021,+.0893]; dev AUROC/BA CIs cross 0, AUPRC -.0028 CI[-.0051,-.0009].
- seed43 ft500: dev .9560/.9314/.8787; R67 .5474/.5254; R68 .8327/.4891 — direction replicated.
- Decision: **not promoted** (custom pilot script, 528/14,298 patches, slight dev AUPRC/BA drop); v2 dice1 retained. Strong evidence that multi-segment data improves cross-scroll, supporting cloud training on all 14,298 patches. Evidence: `evidence/multisegment_cached528_pilot.json`.


## Balanced cached pilot: 50/50 w00(300) + extra(528)

From v2 dice1 ckpt250, 500 steps lr5e-5 custom BCE+Dice, 50% from 300 cached w00 train patches + 50% from 528 fully-cached extra public PHercParis4 patches (segment-balanced; extra diagnostics contaminated):
- ft250: dev .95703/.93309/.88125; R67 .5458/.5227; R68 .8271/.4649.
- ft500: dev .95692/.93295/.88082; R67 .5460/.5243; R68 .8265/.4650.
Dev matches v2 (.9570/.9330/.8819) closely while R68 gains +.0046 AUROC/+ .015 AP; weaker cross gain than extra-only ft500 but better dev preservation. Not promoted (pilot/custom script); supports cloud balanced multi-segment training. Evidence `evidence/mixed300_528_pilot.json`.


## Soup v2 + 528-patch multi-segment fine-tune (not promoted)

Weight soups between v2 dice1 ckpt250 and the 528-patch extra public segment ft500 checkpoint:
- seed42 α=0.25: dev .95698/.93291/.88161; R67 .5467/.5232; R68 .8256/.4597.
- seed42 α=0.50: dev .95693/.93271/.88126; R67 .5465/.5243; R68 .8287/.4690.
- seed43 ft500 α=0.50: dev .9566/.9324/.8804; R67 .5472/.5236; R68 .8278/.4698.
Consistent R68 gains (+.005–.006 AUROC/+ .020 AUPRC) with tiny dev drop (-.0001–.0004); R67 flat/slightly improved. Not promoted (tiny gain, custom pilot weights, extra diagnostics contaminated); evidence `evidence/soup_v2_extra528_evidence.json`; candidate for cloud-scale retrain.


## Export-free expanded multi-segment pilot: 867 cached extra patches (positive, not promoted)

Expanded local extra training cache from 528 to 867 patches (segment-balanced, all 7 segments) by downloading 200 missing CT chunks (~400 MiB) into a local sparse level-2 zarr (re-downloaded one NTFS-cached chunk with I/O error; all local chunks materialized). Fine-tuned v2 dice1 ckpt250 500 steps lr5e-5 seed42 custom BCE+Dice:
- ft250: dev .95677/.93241/.88113; R67 .5497/.5255; R68 .8248/.4633.
- ft500: dev .95654/.93202/.88001; R67 .5514/.5275; R68 .8284/.4798 (vs v2 .9570/.9330/.8819; .5468/.5222/.5265; .8225/.4500/.7071).
Cross-scroll R67/R68 both improve; dev AUPRC/BA slight drop (-.001/-.002). Extra diagnostics contaminated; not promoted (custom pilot, 867/14,298 patches); evidence `evidence/multisegment_cached867_pilot.json`.


## Further cache expansion: 1058 extra patches (no further gain, v3 retained)

Downloaded another 100 missing CT chunks (~200 MiB; total ~400 MiB over two expansions) to expand local extra patch coverage 867 -> 1058 (+191). Fine-tuned v2 500 steps lr5e-5 seed42:
- ft250: dev .95681/.93256/.88080; R67 .5467/.5236; R68 .8270/.4672.
- ft500: dev .95650/.93200/.87982; R67 .5481/.5248; R68 .8301/.4801.
No improvement over v3 (867 ft500: dev .9565/.9320/.8800; R67 .5514/.5275; R68 .8284/.4798); **v3 retained**, extra expansion recorded as negative/neutral. Evidence `evidence/multisegment_cached1058_pilot.json`.

## Clean segment-level hold-out (2026-12-20, positive small, uncontaminated)

First uncontaminated cross-segment generalization control: fine-tune v2 dice1 ckpt250 on 6 extra public segments (656 cached patches), evaluate on held-out segment 20230702185753 (402 patches, excluded from training). SGD lr5e-5, batch1, BCE+Dice, y/x flips, seed42, 500 steps. Voxel-level AUROC/AP/BA within supervision mask.

| pooled AUROC/AP/BA | v2 baseline | ft250 | ft500 |
|---|---|---|---|
| AUROC | .8705 | .8725 | .8736 |
| AP | .8395 | .8418 | .8432 |
| BA | .7954 | .7971 | .7978 |

- v2 generalizes well to unseen segments (AUROC .87 — not memorized to w00).
- Multi-segment fine-tune gives a small consistent positive gain, monotonic baseline→ft250→ft500 (+.003 AUROC / +.004 AP pooled).
- Supports full 14,298-patch cloud training; incremental, not transformative.
- Evidence `evidence/segfold_holdout_evidence.json`; doc `SEGFOLD_HOLDOUT.md`.

## Clean segment-level hold-out — second fold (cross-check, replicates)

Held-out segment `20231012184424` (287 patches / 282 eval), train on the other 6 segments (771 patches), same protocol (v2 dice1 ckpt250, lr5e-5, 500 steps, seed42). Pooled AUROC/AP/BA: baseline .7590/.7130/.6924 → ft250 .7614/.7161/.6955 → ft500 .7641/.7193/.6984 (Δ +.0051/+.0063/+.0060). Replicates fold1's positive, monotonic cross-segment gain on a second independent held-out segment.

## v4 candidate (full 14,298-patch + w00-balanced fine-tune, PROMOTED, 2026-12-21)

T3 full-data training: v3 fine-tuned 1000 steps (SGD lr5e-5, batch1, BCE+Dice, y/x flips) on all 14,298 extra public PHercParis4 patches (7 segments) + 300 cached w00 train patches (50/50 balanced sampling), seed42 and seed43.
- seed42 ft1000: dev .95698/.93280/.88028; R67 .55470/.52975/.53078; R68 .83048/.49332/.71304.
- seed43 ft1000: dev .95657/.93185; R67 .55357/.53036; R68 .83508/.49630.
- Paired vs v3 (seed42/seed43): R68 AUROC +.0112/+.0192 (both CI exclude 0, significant); dev ~equal; R67 ~flat (ns). w00-balancing recovered dev; full data did NOT break the R67 ceiling (~.551).
- **Promoted v4 = fullms_v4_s42_1000** (full SHA `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56`, model-only `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`). Reserved-region smoke PHerc0125 48/48 blocks complete. R67 remains an unresolved bottleneck (data/step invariant).
