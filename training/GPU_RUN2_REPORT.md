# GPU Experiment Run 2 — Report (2026-12-19)

**Status: dev/cross diagnostics only; candidate weights unchanged (D1 ckpt250 retained). Not official/Gold/read-text.** Three V100 FP32 fine-tune ablations were run from PHercParis4 w00 train791 split under the same deterministic setup; all use only PHercParis4 w00 training data (no GP13 reserved/0172/1447/0306B/0800/R67/R68).

## Experiments

- **A `ckpt020000`**: start from later source `ckpt_020000_adapted.pth`, 1000 steps lr1e-3 seed42 default augmentation. Train OK 999.8s, peak 12298MiB.
- **B `lr3e4`**: start `ckpt_012000_adapted`, 1500 steps lr3e-4 warmup100 seed42 default aug. Train OK 1475.2s, peak 12298MiB.
- **C `noaug`**: start `ckpt_012000_adapted`, 1000 steps lr1e-3 seed42 `augmentation_preset=none`. Train OK 934.1s, peak 12298MiB.

## Results (selected checkpoints; full per-checkpoint table in `evidence/gpu_run2_summary.json`)

| Run / checkpoint | w00 dev AUROC/AUPRC/BA | R67 AUROC/AUPRC | R68 AUROC/AUPRC | Extra segments (5) trend |
|---|---|---|---|---|
| **D1 ckpt250 (retained)** | **0.9573/0.9335/0.8844** | **0.5464/0.5141** | **0.8182/0.4301** | reference |
| A_ckpt020000 ckpt_000250.pth | 0.9707/0.9557/0.9048 | 0.4750/0.4802 | 0.7799/0.3565 | AUROC 0.815/0.744/0.679/0.806/0.780 |
| A_ckpt020000 ckpt_001000.pth | 0.9778/0.9660/0.9159 | 0.5039/0.5067 | 0.7321/0.3107 | AUROC 0.798/0.724/0.686/0.801/0.804 |
| B_lr3e4 ckpt_000250.pth | 0.9560/0.9291/0.8833 | 0.5342/0.4943 | 0.8099/0.3973 | AUROC 0.806/0.680/0.667/0.821/0.754 |
| B_lr3e4 ckpt_001000.pth | 0.9640/0.9435/0.8957 | 0.5271/0.4933 | 0.8218/0.4095 | AUROC 0.816/0.732/0.679/0.841/0.774 |
| B_lr3e4 ckpt_001500.pth | 0.9642/0.9440/0.8961 | 0.5279/0.4942 | 0.8195/0.4048 | AUROC 0.815/0.733/0.679/0.842/0.774 |
| C_noaug ckpt_000250.pth | 0.9624/0.9410/0.8954 | 0.5369/0.5118 | 0.8108/0.4116 | AUROC 0.807/0.668/0.655/0.822/0.765 |
| C_noaug ckpt_001000.pth | 0.9684/0.9506/0.9045 | 0.5310/0.5149 | 0.8106/0.3862 | AUROC 0.809/0.699/0.676/0.834/0.778 |

Soups (zero-training weight average): D1+C250 dev .9606 / R67 .5412 / R68 .8155; D1+B1000 dev .9613 / R67 .5350 / R68 .8212; D1+early200 dev .9568 / R67 .5427 / R68 .8216 — none improves both cross-scroll diagnostics over D1 ckpt250.

## Conclusion / decision

- A (later source) improves w00 dev strongly (.9778/.9660) but **degrades cross-scroll diagnostics** (R67 .475–.507, R68 .722–.780 vs D1 .546/.818); rejected as overfit/same-scroll-specific under the pre-set gate.
- B (lower LR longer) gives dev .9642 and R68 .8218 at step1000/1500 but R67 .527–.534 < D1 .546; not a consistent cross-scroll improvement.
- C (no augmentation) gives dev .9684/.9506 and R67 .5369/.5118, R68 .8108/.4116 at step250; both cross-scroll metrics remain below D1 ckpt250.
- **Decision: retain D1 ckpt250 as stage candidate**; no public weights/repo candidate change. All runs remain dev diagnostics (R67 non-blind mixed; R68 provenance-gate failed; extra segments same-scroll exploratory). Negative results recorded for transparency.

## Artifacts

- Local full eval outputs: `train_ext/eval_run2/{ckpt020000,lr3e4,noaug,summary.json}`.
- Configs: `train_ext/pure_ct_finetune_{ckpt020000,lr3e4,noaug}.json`; start adapted `train_ext/source_020000_adapted.pth`.
- GPU ledger entries for A/B/C training and evals added to local `GPU_HOURS.jsonl`.

## Early checkpoint probe (save_every=50)

A same-config D1 run with `save_every=50` was stopped at ~250 steps; ckpt250 model-state hash `397fc2e8...` equals D1. Results: ckpt200 R68 AUROC/AUPRC .8243/.4419 (slightly above D1 .8182/.4301) but R67 .5394/.5101 (below D1 .5464/.5141); ckpt50/100/150 dev .946/.946/.953, R67 .522–.534, R68 .789–.811. No dual cross-scroll improvement; D1 retained. (Local evidence `train_ext/eval_run2/early_s50`.)

## Freeze-encoder configuration note (no-op run)

An attempted `freeze_encoder=true` run completed (1000 steps) but stock `InkConfig` only enables the flag when `pretrained_backbone` is non-empty; parsing showed `freeze_encoder=False`, so it duplicated D1 (model-state hash identical; all metrics identical to D1). A separate runner (`train_ext/train_true_freeze.py`) was verified for 10 steps (encoder diff 0/448 keys, decoder diff 52/52). Its full 1000-step run (`run_1k_truefreeze`) was stopped at ~step905 by a read-only coordination request; the saved checkpoints 250/500/750 were evaluated and are much worse than D1: dev AUROC/AUPRC .9308/.8909 (250), .9378/.9051 (500), .9389/.9078 (750); R67 .5193–.5200 / AUPRC .4835–.4841; R68 .7387–.7441 / AUPRC .3066–.3205. True freeze-encoder is rejected; D1 retained.
