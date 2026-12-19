#!/usr/bin/env python3
"""Cross-scroll DEV diagnostic for the candidate pure-CT 3D U-Net.

Reuses R67 (PHerc0500P2, official open labels, non-blind mixed dev) and R68
(PHerc0841 w00, exploratory provenance-failed dev) surface point labels, but
replaces the fixed gambiarra wrapper with the candidate 80x128x128 native-crop
model.  Each cached 128^3 chunk provides a single 80x128x128 native crop
(z 80*spacing ~749um; y/x 128*spacing ~1199um, all <=2.5mm) covering the
original 70^3 patch; robust_mad normalization matches training.  DEV DIAGNOSTIC
ONLY; no training on R67/R68, no per-scroll tuning, no official/gold claim.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import tifffile, zarr
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
CROP = 70
PATCH = (80, 128, 128)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _order_stats(y, s):
    y = np.asarray(y, dtype=np.int8); s = np.asarray(s, dtype=np.float64)
    npos = int((y == 1).sum()); nneg = int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return None, None
    order = np.argsort(s, kind='mergesort')
    ss = s[order]; ys = y[order]
    change = np.r_[True, ss[1:] != ss[:-1]]
    starts = np.flatnonzero(change); ends = np.r_[starts[1:], len(ss)]
    pos_g = np.add.reduceat(ys.astype(np.int64), starts)
    avg_rank = (starts + 1 + ends) / 2.0
    au = (float(np.dot(pos_g, avg_rank)) - npos * (npos + 1) / 2.0) / (npos * nneg)
    pos_desc = pos_g[::-1]
    starts_desc = starts[::-1]
    cum_pos = np.cumsum(pos_desc)
    cum_n = len(ss) - starts_desc
    ap = float(np.sum((pos_desc / npos) * (cum_pos / cum_n)))
    return float(au), ap


def metrics(y, logits):
    y = np.asarray(y, dtype=np.int8); logits = np.asarray(logits, dtype=np.float32)
    npos = int((y == 1).sum()); nneg = int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return {'n': int(len(y)), 'n_pos': npos, 'n_neg': nneg, 'auroc': None, 'auprc': None,
                'balanced_acc': None}
    pred = logits >= 0.0
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    tn = int(((~pred) & (y == 0)).sum()); fn = int(((~pred) & (y == 1)).sum())
    tpr = tp / (tp + fn) if tp + fn else None; tnr = tn / (tn + fp) if tn + fp else None
    ba = None if tpr is None or tnr is None else 0.5 * (tpr + tnr)
    au, ap = _order_stats(y, logits)
    return {'n': int(len(y)), 'n_pos': npos, 'n_neg': nneg, 'prevalence': npos / max(1, npos + nneg),
            'auroc': au, 'auprc': ap, 'balanced_acc': ba, 'tpr': tpr, 'tnr': tnr,
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'logits_mean': float(logits.mean()),
            'logits_std': float(logits.std())}


def bilin(arr, rr, cc):
    rr = np.asarray(rr, dtype=np.float32); cc = np.asarray(cc, dtype=np.float32)
    r0 = np.floor(rr).astype(np.int32); c0 = np.floor(cc).astype(np.int32)
    r1 = np.minimum(r0 + 1, arr.shape[0] - 1); c1 = np.minimum(c0 + 1, arr.shape[1] - 1)
    fr = rr - r0; fc = cc - c0
    return (arr[r0, c0] * (1 - fr) * (1 - fc) + arr[r0, c1] * (1 - fr) * fc
            + arr[r1, c0] * fr * (1 - fc) + arr[r1, c1] * fr * fc)


def dataset_spec(which):
    if which == 'r67':
        R = Path('<VESUVIUS_ROOT>/sprint_20261215/round67'); D = R / 'data'
        spec = json.loads((R / 'patch_specs.json').read_text())
        mesh = D / 'PHerc0500P2_mesh_9.362um_t2'
        labels = D / 'PHerc0500P2_labels_zarr'
        spacing = float(spec['scale9']); s2 = float(spec['scale2'])
        return {'id': 'R67_PHerc0500P2', 'root': R, 'D': D, 'spec': spec,
                'patches': spec['patches'], 'mesh': mesh, 'labels': labels,
                'spacing': spacing, 's2': s2, 's9': spacing,
                'mesh_scale': spacing, 'r68': False}
    R = Path('<VESUVIUS_ROOT>/sprint_20261215/round68'); D = R / 'data'
    spec = json.loads((R / 'geometry_patch_specs.json').read_text())
    mesh = D / 'PHerc0841_mesh_9.366um_t2'; mesh2 = D / 'PHerc0841_mesh_2.403um_t2'
    meta9 = json.loads((mesh / 'meta.json').read_text()); meta2 = json.loads((mesh2 / 'meta.json').read_text())
    s9 = float(meta9['scale'][0]); s2 = float(meta2['scale'][0])
    return {'id': 'R68_PHerc0841_w00', 'root': R, 'D': D, 'spec': spec,
            'patches': spec['patches'], 'mesh': mesh, 'labels': D / 'PHerc0841_labels_zarr',
            'spacing': 9.366, 's2': s2, 's9': s9, 'mesh_scale': s9, 'r68': True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['r67', 'r68'], required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', default=str(HERE / 'pure_ct_finetune.json'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-crops', type=int, default=None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    import torch
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, '<VESUVIUS_ROOT>/release/vesuvius_3d_ink/vendor/villa/vesuvius/src')
    from vesuvius.ink_detection.training.train import stage_training_request
    from vesuvius.ink_detection.models.model import make_model
    from vesuvius.ink_detection.models.checkpoint import load_model_state
    from vesuvius.ink_detection.data.normalization import normalize_image
    req = stage_training_request(args.config)
    cfg = req.config
    norm_cfg = cfg.ink.data.normalization
    model = make_model(cfg.ink)
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state = payload.get('model') if isinstance(payload, dict) and 'model' in payload else payload
    load_model_state(model, state)
    model.to(args.device).eval()
    del payload, state
    if str(args.device).startswith('cuda'):
        import torch as _torch
        _torch.cuda.empty_cache()
    ds = dataset_spec(args.dataset)
    R, D = ds['root'], ds['D']
    mesh = ds['mesh']
    x = tifffile.imread(str(mesh / 'x.tif')).astype(np.float32)
    y = tifffile.imread(str(mesh / 'y.tif')).astype(np.float32)
    z = tifffile.imread(str(mesh / 'z.tif')).astype(np.float32)
    s_mesh = float(ds['mesh_scale']); s2 = float(ds['s2']); ratio = ds['s9'] / s2
    ink = zarr.open_array(str(ds['labels'] / 'inklabels.zarr' / '0'), mode='r')[:]
    sup = zarr.open_array(str(ds['labels'] / 'supervision.zarr' / '0'), mode='r')[:]
    val = zarr.open_array(str(ds['labels'] / 'validation.zarr' / '0'), mode='r')[:]
    H = int(round(x.shape[0] / s_mesh)); W = int(round(x.shape[1] / s_mesh))
    patches = list(ds['patches'])
    if args.max_crops:
        patches = patches[:args.max_crops]
    recs = []; all_y = []; all_s = []; t_eval = time.time(); peak = 0.0
    for k, p in enumerate(patches):
        cz, cy, cx = p['chunk']; start_z, start_y, start_x = p['crop_start']
        chunk_path = R / 'chunks' / f'{cz}_{cy}_{cx}.bin'
        if not chunk_path.is_file():
            recs.append({'index': k, 'chunk': p['chunk'], 'error': 'missing_chunk'}); continue
        arr = np.fromfile(str(chunk_path), dtype=np.uint8).reshape(128, 128, 128)
        oz = start_z - cz * 128; oy = start_y - cy * 128; ox = start_x - cx * 128
        if not (0 <= oz and oz + CROP <= 128 and 0 <= oy and oy + CROP <= 128 and 0 <= ox and ox + CROP <= 128):
            recs.append({'index': k, 'chunk': p['chunk'], 'error': 'crop_outside_chunk'}); continue
        # 80x128x128 native window inside this chunk covering the 70^3 patch
        zoff = int(np.clip(oz - (PATCH[0] - CROP) // 2, 0, 128 - PATCH[0]))
        win = arr[zoff:zoff + PATCH[0], :, :].astype(np.float32)
        win = normalize_image(win, norm_cfg)
        t1 = time.time()
        with torch.no_grad():
            xt = torch.from_numpy(np.ascontiguousarray(win))[None, None].to(args.device)
            out = model(xt)
            out = out['ink'] if isinstance(out, dict) else out
            logits = out[0, 0].detach().float().cpu().numpy()
        if str(args.device).startswith('cuda'):
            peak = max(peak, torch.cuda.max_memory_allocated(0) / 2**20)
        Rs, Cs = p['surface_rc']; span = 26
        rr = np.arange(max(0, Rs - span), min(H, Rs + span + 1))
        cc = np.arange(max(0, Cs - span), min(W, Cs + span + 1))
        rr2, cc2 = np.meshgrid(rr, cc, indexing='ij')
        gz = bilin(z, rr2 * s_mesh, cc2 * s_mesh)
        gy = bilin(y, rr2 * s_mesh, cc2 * s_mesh)
        gx = bilin(x, rr2 * s_mesh, cc2 * s_mesh)
        LR = np.rint(rr2 * ratio).astype(np.int32); LC = np.rint(cc2 * ratio).astype(np.int32)
        inb = ((LR >= 0) & (LR < ink.shape[0]) & (LC >= 0) & (LC < ink.shape[1])
               & np.isfinite(gz) & np.isfinite(gy) & np.isfinite(gx))
        rz = gz - start_z; ry = gy - start_y; rx = gx - start_x
        ins = inb & (rz >= 0) & (rz <= CROP - 1) & (ry >= 0) & (ry <= CROP - 1) & (rx >= 0) & (rx <= CROP - 1)
        if ds['r68'] and 'center_zyx' in p:
            Z0, Y0, X0 = p['center_zyx']
            ins &= (np.abs(gz - Z0) <= 17) & (np.abs(gy - Y0) <= 17) & (np.abs(gx - X0) <= 17)
        idx = np.where(ins)
        rzv = rz[idx]; ryv = ry[idx]; rxv = rx[idx]; LRv = LR[idx]; LCv = LC[idx]
        iv = ink[LRv, LCv]
        vm = (sup[LRv, LCv] > 0) & (val[LRv, LCv] > 0) & np.isin(iv, [0, 255])
        rzv, ryv, rxv, LRv, LCv, iv = rzv[vm], ryv[vm], rxv[vm], LRv[vm], LCv[vm], iv[vm]
        # map crop coords to window coords
        wz = rzv + oz - zoff; wy = ryv + oy; wx = rxv + ox
        inw = ((wz >= 0) & (wz <= PATCH[0] - 1) & (wy >= 0) & (wy <= PATCH[1] - 1)
               & (wx >= 0) & (wx <= PATCH[2] - 1))
        rzv, ryv, rxv, LRv, LCv, iv, wz, wy, wx = (a[inw] for a in (rzv, ryv, rxv, LRv, LCv, iv, wz, wy, wx))
        sv = map_coordinates(logits.astype(np.float64), [wz, wy, wx], order=1, mode='constant', cval=np.nan)
        fin = np.isfinite(sv); sv = sv[fin]; iv = iv[fin]; LRv = LRv[fin]
        yv = (iv == 255).astype(np.int8); Rv = LRv.astype(np.int64)
        m = metrics(yv, sv)
        m.update({'index': k, 'chunk': p['chunk'], 'crop_start': p['crop_start'],
                  'z_window_offset': zoff, 'n_surface_in_crop': int(ins.sum()),
                  'n_valid_mask': int(vm.sum()), 'n_used': int(len(yv)),
                  'elapsed_sec': round(time.time() - t1, 2)})
        recs.append(m)
        all_y.append(yv); all_s.append(sv.astype(np.float32))
        print(f"{ds['id']} crop {k:02d} chunk {p['chunk']} n={len(yv)} pos={int(yv.sum())} "
              f"auroc={m['auroc']} t={m['elapsed_sec']}s", flush=True)
    if all_y:
        yy = np.concatenate(all_y); ss = np.concatenate(all_s)
        pooled = metrics(yy, ss)
        aucs = [r['auroc'] for r in recs if r.get('auroc') is not None]
        out = {
            'schema': f'r149_train_ext_{args.dataset}_cross_scroll_dev_v1',
            'scope': 'DEV DIAGNOSTIC ONLY; candidate pure-CT 80x128x128 native crop model on R67/R68 surface point labels; no training on these scrolls; paired baseline/candidate comparison only; not gold/G3/official/read-text',
            'dataset': ds['id'], 'checkpoint': str(args.checkpoint),
            'checkpoint_sha256': sha_file(args.checkpoint),
            'config': str(Path(args.config).resolve()), 'config_sha256': sha_file(args.config),
            'normalization': norm_cfg.mode, 'crop_native_shape': list(PATCH), 'native_spacing_um': ds['spacing'],
            'n_crops_completed': len([r for r in recs if 'auroc' in r]),
            'pooled': pooled,
            'macro_auroc_mean': float(np.mean(aucs)) if aucs else None,
            'macro_auroc_median': float(np.median(aucs)) if aucs else None,
            'n_two_class_crops': len(aucs), 'n_auroc_gt_0_5': int(sum(a > 0.5 for a in aucs)),
            'crops': recs, 'elapsed_sec': round(time.time() - t_eval, 2),
            'peak_gpu_mib': round(peak, 2),
        }
        Path(args.out).write_text(json.dumps(out, indent=2) + '\n')
        print(f"WROTE {args.out} pooled_auroc={pooled['auroc']} auprc={pooled['auprc']} "
              f"macro={out['macro_auroc_mean']} n_crops={out['n_crops_completed']} peak={peak:.1f}MiB", flush=True)


if __name__ == '__main__':
    main()
