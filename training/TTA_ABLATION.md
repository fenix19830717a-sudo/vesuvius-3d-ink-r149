# Test-Time Augmentation (TTA) Ablation — Negative Result (2026-12-19)

Candidate D1 ckpt250 and spatialaug ckpt1000 were evaluated on the first 24 w00 spatial-dev patches
with fixed TTA variants (same weights, no tuning per scroll):
- identity: AUROC 0.946532 / AUPRC 0.926239 / BA 0.8632
- y/x flip4 (id + fx + fy + fxy): 0.897562 / 0.867744 / 0.8028
- y/x dihedral8 (flips + rot90): 0.898600 / 0.866902 / 0.8023
- spatialaug ckpt1000 identity 0.945749 / 0.925010; flip4 0.909744 / 0.880937; dihedral8 0.911689 / 0.880719

TTA hurts both models (default training used photometric augmentation only; spatial-only run did not
make the model flip/rotation-equivariant enough). TTA was **not adopted**; candidate stays single-pass
ckpt250. Script/evidence in local `train_ext`; no official claim.
