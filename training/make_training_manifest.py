#!/usr/bin/env python3
"""Build machine-readable training-data manifest for the R149 extended candidate."""
import hashlib, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
SRC=Path('<VESUVIUS_ROOT>/runs/ink_full3d/flat_ink_patches_dm-labeled_pf-labeled-default-v7-po-0.5-mlc-0.05-pfs-_ps-80x128x128_labels-auto.json')
SPLIT=HERE/'patches_spatial_split.json'
META=HERE/'patches_spatial_split.meta.json'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
recs=json.loads(SPLIT.read_text()); meta=json.loads(META.read_text())
orig=json.loads(SRC.read_text())
train=[r for r in recs if not r['is_validation']]; dev=[r for r in recs if r['is_validation']]
out={
 'schema':'r149_candidate_training_data_manifest_v1',
 'status':'STAGE DELIVERABLE; dev-only diagnostics; not official attainment/read-text',
 'fine_tune':{
   'config':str(HERE/'pure_ct_finetune.json'),'config_sha256':sha(HERE/'pure_ct_finetune.json'),
   'seed':42,'num_iterations':1000,'batch_size':1,'mixed_precision':'fp32_no_autocast',
   'optimizer':'sgd','learning_rate':0.001,'warmup_steps':50,'weight_decay':0.0001,
   'patch_size_zyx':[80,128,128],'mode':'full_3d','in_channels':1,
   'epochs_budget':'1000 iterations on 791 train patches (sampled with replacement)',
   'train_patches_count':len(train),'dev_holdout_patches_count':len(dev),
   'buffer_excluded_patches_count':len(orig)-len(recs),
   'split_file':str(SPLIT),'split_sha256':sha(SPLIT),'split_meta':str(META),'split_meta_sha256':sha(META),
   'dev_holdout_axis':'patch x center in [6500,7000) level2 voxels; train excludes [6244,7256) buffer (256 vox > patch x width 128)',
   'train_patch_bboxes_zyx':[r['bbox'] for r in train],
   'dev_patch_bboxes_zyx':[r['bbox'] for r in dev],
   'volume':{
     'scroll':'PHercParis4','segment':'w00_20231016151002','volume':'s1_090_surf',
     'meta_json':'<VESUVIUS_ROOT>/ink-dataset/phercparis4/w00_20231016151002/meta.json',
     'meta_sha256':sha('<VESUVIUS_ROOT>/ink-dataset/phercparis4/w00_20231016151002/meta.json'),
     'ct_source_s3':'s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/',
     'pyramid_level':2,'native_scan_spacing_um':2.4,'level2_nominal_spacing_um':9.6,
     'downsample_factor':4,'coordinate_space':'PHercParis4 level2 ZYX voxel indices',
     'labels_dir':'<VESUVIUS_ROOT>/ink-dataset/phercparis4/w00_20231016151002/',
     'label_fingerprint_sample':recs[0].get('label_fingerprint'),
     'training_region_note':'all 791 train patches lie inside the w00 label support; coords above are the exact list'
   },
   'initial_weights':{
     'path':'<VESUVIUS_ROOT>/runs/ink_full3d/ckpt_012000.pth',
     'sha256':sha('<VESUVIUS_ROOT>/runs/ink_full3d/ckpt_012000.pth'),
     'adapted_pure_ct_ckpt':'../train2/pilot/ckpt_012000_adapted.pth',
     'adapted_sha256':sha('../train2/pilot/ckpt_012000_adapted.pth'),
     'adaptation':'first conv input channels sliced [:,0:1] (CT channel) from dual-channel full_3d_single_wrap model; strict load missing=0 unexpected=0',
     'source_run_config':{'mode':'full_3d_single_wrap','in_channels':2,'batch_size':8,'mixed_precision':'fp16','num_iterations':20000,'completed_step':11999,'learning_rate':0.01,'warmup_steps':1000,'seed':42,
       'datasets':[{'scroll':'PHercParis4','segment':'w00_20231016151002','volume_scale':2,'volume_path':'s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/'}]},
     'source_patch_index_path':str(SRC),'source_patch_index_sha256':sha(SRC),
     'source_patch_count':len(orig),
     'source_patch_bboxes_zyx':[r['bbox'] for r in orig]
   }
 },
 'dev_diagnostics_only':{
   'r67':'PHerc0500P2 round67 official open 2D surface labels mapped to 3D points; non-blind mixed dev; not training/gold',
   'r68':'PHerc0841 w00 round68 label-blind geometry-selected; provenance gate FAILED; exploratory dev only; not training/gold',
   'no_training_on_dev_scrolls':True
 },
 'exclusions_confirmed':['GP13 reserved highest-z third and same-physical-region scans','PHerc0172 (G1 DENY)','PHerc1447 / PHerc0306B mixed case','PHerc0800 (engineering fixture only)','R67 PHerc0500P2 and R68 PHerc0841 not used in training'],
 'license_notes':{
   'code':'project candidate code to be released under MIT',
   'weights':'project-trained candidate weights (derived only from PHercParis4 w00) offered under CC BY-NC 4.0 for 3D Ink Prize (non-commercial permitted by 34_prizes.md L433 footnote); verify before public push',
   'data':'PHercParis4 CT is Vesuvius Challenge open data; not redistributed in package; coordinates manifest only'
 }
}
outp=HERE/'training_data_manifest.json'
outp.write_text(json.dumps(out,indent=2)+'\n')
print('wrote',outp,'bytes',outp.stat().st_size,'sha',sha(outp))
