#!/usr/bin/env python3
"""Spatially held-out PHercParis4 w00 dev evaluator for D1/train_ext checkpoints.

Builds/loads a fixed dev cache from the validation split (114 patches), then
evaluates one or more checkpoints under deterministic FP32 (cuDNN off, TF32 off,
batch 1) using the training-equivalent forward (single model call, dict['ink']).
Reports pooled/per-patch AUROC/AUPRC on supervision>0 voxels, balanced accuracy
at logit>=0, and depth-shift / label-shuffle negative controls.
DEV ONLY (same PHercParis4 w00 scroll as training, spatial holdout); not held-out
scroll/gold/official evidence.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / 'pure_ct_finetune.json'
DEFAULT_CACHE = HERE / 'dev_cache.npz'


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _order_stats(y, s):
    """Vectorized tie-aware AUROC and AP for binary labels y in {0,1} and scores s."""
    y = np.asarray(y, dtype=np.int8); s = np.asarray(s, dtype=np.float64)
    npos = int((y == 1).sum()); nneg = int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return None, None
    order = np.argsort(s, kind='mergesort')
    ss = s[order]; ys = y[order]
    # group boundaries for ties
    change = np.r_[True, ss[1:] != ss[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(ss)]
    pos_per_group = np.add.reduceat(ys.astype(np.int64), starts)
    # AUROC via average ranks: group [i, j) has 1-based ranks i+1..j, avg (i+1+j)/2
    avg_rank = (starts + 1 + ends) / 2.0
    rank_sum_pos = float(np.dot(pos_per_group, avg_rank))
    auroc_v = (rank_sum_pos - npos * (npos + 1) / 2.0) / (npos * nneg)
    # AP: accumulate from highest scores downward (descending score groups)
    pos_desc = pos_per_group[::-1]
    starts_desc = starts[::-1]
    cum_pos = np.cumsum(pos_desc)
    # highest-score group first: cumulative count = total - its ascending start index
    cum_n = len(ss) - starts_desc
    precision = cum_pos / cum_n
    ap_v = float(np.sum((pos_desc / npos) * precision))
    return float(auroc_v), ap_v


def auroc(y, s):
    return _order_stats(y, s)[0]


def auprc(y, s):
    return _order_stats(y, s)[1]


def metrics(y, logits):
    y = np.asarray(y, dtype=np.int8); logits = np.asarray(logits, dtype=np.float32)
    npos = int((y == 1).sum()); nneg = int((y == 0).sum())
    pred = logits >= 0.0
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    tn = int(((~pred) & (y == 0)).sum()); fn = int(((~pred) & (y == 1)).sum())
    tpr = tp / (tp + fn) if tp + fn else None
    tnr = tn / (tn + fp) if tn + fp else None
    ba = None if tpr is None or tnr is None else 0.5 * (tpr + tnr)
    auc_v, ap_v = _order_stats(y, logits)
    return {'n': int(len(y)), 'n_pos': npos, 'n_neg': nneg, 'prevalence': npos / max(1, npos + nneg),
            'auroc': auc_v, 'auprc': ap_v, 'balanced_acc': ba, 'tpr': tpr, 'tnr': tnr,
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'logits_mean': float(logits.mean()), 'logits_std': float(logits.std())}

def build_cache(config_path, cache_path):
    sys.path.insert(0, '<VESUVIUS_ROOT>/release/vesuvius_3d_ink/vendor/villa/vesuvius/src')
    from vesuvius.ink_detection.training.train import stage_training_request, training_dataset_config
    from vesuvius.ink_detection.data.dataset import InkDataset
    req = stage_training_request(config_path)
    dc = training_dataset_config(req.config)
    shared = InkDataset(dc, do_augmentations=False)
    vp = shared.validation_patches
    vd = InkDataset(dc, do_augmentations=False, patches=vp, segments=shared.segments)
    n = len(vd)
    images = np.empty((n, 80, 128, 128), dtype=np.float32)
    labels = np.empty((n, 80, 128, 128), dtype=np.uint8)
    sup = np.empty((n, 80, 128, 128), dtype=np.uint8)
    bboxes = []
    t0 = time.time()
    for i in range(n):
        s = vd[i]
        images[i] = s['image'][0].numpy()
        lab = s['inklabels'][0].numpy(); ms = s['supervision_mask'][0].numpy()
        assert set(np.unique(lab)).issubset({0.0, 1.0}), np.unique(lab)
        labels[i] = (lab > 0.5).astype(np.uint8)
        sup[i] = (ms > 0.5).astype(np.uint8)
        bboxes.append(list(vp[i].bbox))
        if i % 20 == 0:
            print(f'cache {i}/{n} sec={time.time()-t0:.1f}', flush=True)
    np.savez(cache_path, images=images, labels=labels, sup=sup, bboxes=np.asarray(bboxes),
             config=str(config_path))
    print(f'wrote {cache_path} n={n} bytes={Path(cache_path).stat().st_size} sec={time.time()-t0:.1f}', flush=True)


def evaluate(config_path, cache_path, checkpoints, out_path, device='cuda', max_patches=None):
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
    req = stage_training_request(config_path)
    cfg = req.config
    z = np.load(cache_path)
    images, labels, sup = z['images'], z['labels'], z['sup']
    n = images.shape[0]
    if max_patches is not None:
        n = min(n, int(max_patches)); images = images[:n]; labels = labels[:n]; sup = sup[:n]
    results = {}
    for ckpt in checkpoints:
        ckpt = Path(ckpt)
        model = make_model(cfg.ink)
        payload = torch.load(ckpt, map_location='cpu', weights_only=False)
        state = payload.get('model') if isinstance(payload, dict) and 'model' in payload else payload
        load_model_state(model, state)
        model.to(device).eval()
        del payload, state
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()
        all_logits = np.empty((n, 80, 128, 128), dtype=np.float32)
        with torch.no_grad():
            for i in range(n):
                x = torch.from_numpy(images[i]).unsqueeze(0).unsqueeze(0).to(device)
                out = model(x)
                out = out['ink'] if isinstance(out, dict) else out
                all_logits[i] = out[0, 0].detach().float().cpu().numpy()
        elapsed = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated(0) / 2**20 if str(device).startswith('cuda') else 0.0
        del model
        torch.cuda.empty_cache()
        # valid voxels: supervision>0 and label in {0,1}; supervision defines projection support
        valid = sup.astype(bool)
        y_pool = labels[valid]
        l_pool = all_logits[valid]
        pooled = metrics(y_pool, l_pool)
        per = []
        for i in range(n):
            m = valid[i]
            if not m.any():
                continue
            yy = labels[i][m]; ll = all_logits[i][m]
            mm = metrics(yy, ll)
            mm['index'] = i; per.append(mm)
        aucs = [m['auroc'] for m in per if m['auroc'] is not None]
        # negative controls: depth shift by 37 (cyclic along z) and label permutation (seed42)
        shifted = np.roll(all_logits, 37, axis=1)
        depth_shift = metrics(y_pool, shifted[valid])
        rng = np.random.default_rng(42)
        y_perm = rng.permutation(y_pool)
        label_perm = metrics(y_perm, l_pool)
        # random logit control (same distribution)
        rng2 = np.random.default_rng(43)
        rand_logits = rng2.permutation(l_pool)
        rand_ctrl = metrics(y_pool, rand_logits)
        results[ckpt.name + '|' + sha_file(ckpt)] = {
            'checkpoint': str(ckpt),
            'checkpoint_sha256': sha_file(ckpt),
            'pooled': pooled,
            'per_patch': per,
            'macro_auroc_mean': float(np.mean(aucs)) if aucs else None,
            'macro_auroc_median': float(np.median(aucs)) if aucs else None,
            'n_two_class_patches': len(aucs),
            'n_auroc_gt_0_5': int(sum(a > 0.5 for a in aucs)),
            'negative_controls': {'depth_shift_z37': depth_shift, 'label_permutation': label_perm,
                                  'random_logits_permutation': rand_ctrl},
            'eval_elapsed_s': round(elapsed, 3), 'peak_gpu_mib': round(peak, 2),
        }
        print(f'EVAL {ckpt.name} sha={sha_file(ckpt)[:12]} pooled_auroc={pooled["auroc"]:.6f} '
              f'pooled_auprc={pooled["auprc"]:.6f} macro={results[ckpt.name + "|" + sha_file(ckpt)]["macro_auroc_mean"]} '
              f'ba={pooled["balanced_acc"]} depth_shift={depth_shift["auroc"]:.6f} elapsed={elapsed:.1f}s peak={peak:.1f}MiB', flush=True)
    out = {'schema': 'r149_train_ext_dev_eval_v1',
           'scope': 'DEV ONLY: spatially held-out PHercParis4 w00 patches (x center 6500..7000); same scroll as training; not independent scroll/gold/official; deterministic FP32 cuDNN off batch1; no threshold tuning',
           'cache': str(cache_path), 'cache_sha256': sha_file(cache_path), 'n_patches': int(n),
           'valid_voxels_total': int(sup.astype(bool).sum()),
           'results': results}
    Path(out_path).write_text(json.dumps(out, indent=2) + '\n')
    print(f'wrote {out_path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--cache', default=str(DEFAULT_CACHE))
    ap.add_argument('--build-cache', action='store_true')
    ap.add_argument('--checkpoint', action='append', default=[])
    ap.add_argument('--out', default=str(HERE / 'dev_eval_results.json'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max-patches', type=int, default=None)
    args = ap.parse_args()
    if args.build_cache:
        build_cache(args.config, args.cache)
    if args.checkpoint:
        evaluate(args.config, args.cache, args.checkpoint, args.out, args.device, args.max_patches)


if __name__ == '__main__':
    main()
