#!/usr/bin/env python3
"""Spatially held-out train/dev split of approved PHercParis4 w00 patch index.

Split along X (patch center): dev centers in [6500,7000), train centers outside
[6244,7256) (256-voxel buffer > patch x width 128 to prevent overlap leakage).
Only approved segment w00_20231016151002 is used; all source patches are the
existing 980-patch cache; buffer patches are dropped from both sets.
"""
import json, hashlib, sys
from pathlib import Path
import numpy as np
BASE=Path('<VESUVIUS_ROOT>/runs/ink_full3d/flat_ink_patches_dm-labeled_pf-labeled-default-v7-po-0.5-mlc-0.05-pfs-_ps-80x128x128_labels-auto.json')
OUT=Path(__file__).resolve().parent/'patches_spatial_split.json'
META=Path(__file__).resolve().parent/'patches_spatial_split.meta.json'
DEV_LO, DEV_HI = 6500.0, 7000.0
BUF = 256.0
recs=json.loads(BASE.read_text())
assert len(recs)==980
train=[]; dev=[]; excluded=[]
for r in recs:
    assert r['segment_relpath']=='w00_20231016151002'
    b=r['bbox']; cx=(b[2]+b[5])/2.0
    rr=dict(r)
    if DEV_LO <= cx < DEV_HI:
        rr['is_validation']=True; dev.append((cx,rr))
    elif cx < DEV_LO-BUF or cx >= DEV_HI+BUF:
        rr['is_validation']=False; train.append((cx,rr))
    else:
        excluded.append((cx,r))
# verify zero x-interval overlap between train and dev patches
tv=np.array([r['bbox'][2:6:3] for _,r in train]); dv=np.array([r['bbox'][2:6:3] for _,r in dev])
# x interval [x0, x1]
min_gap=min(abs(a-c) for a,b in tv for c,d in dv)
# check no interval intersection
intersect=sum(1 for a,b in tv for c,d in dv if max(a,c)<min(b,d))
patches=[r for _,r in train]+[r for _,r in dev]
OUT.write_text(json.dumps(patches,indent=1)+'\n')
meta={'schema':'r149_train_ext_spatial_split_v1','source':str(BASE),
      'source_sha256':hashlib.sha256(BASE.read_bytes()).hexdigest(),
      'patch_cache_file':str(OUT),
      'patch_cache_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),
      'segment':'w00_20231016151002','axis':'x_center','dev_center_range':[DEV_LO,DEV_HI],'buffer':BUF,
      'train_patches':len(train),'dev_patches':len(dev),'excluded_buffer_patches':len(excluded),
      'x_interval_intersections':int(intersect)}
META.write_text(json.dumps(meta,indent=2)+'\n')
print('wrote',OUT,'train',len(train),'dev',len(dev),'excl',len(excluded),'x_intersections',intersect,
      'sha',hashlib.sha256(OUT.read_bytes()).hexdigest())
