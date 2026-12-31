#!/usr/bin/env python3
# ADEPT-4: geometry-regularised decodes (plane / quadratic / smoothed height maps).
# Rationale: the eval contract defines height_map as the mean of tightly clustered GT points
# (height_valid = count>0 and spread<=3 target voxels), i.e. a locally smooth single-valued sheet;
# a papyrus sheet inside a 128x128 crop at 9.6um is locally near-planar. Our predictions are 2.4-3.7x
# rougher than the eval GT, so low-order regularisation of the predicted height map is tested here.
import argparse, glob, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_e1_sheet_seg import UNet3D, predict_volume, score, EVAL_DIR, HELDOUT_SCROLLS, EXCLUDE_SCROLLS, build_manifest  # noqa: E402
from eval_decode_sweep import decode, height_from_weights  # noqa: E402

BASES = ['soft', 'softsqrt', 'local6', 'local8']


def fit_poly(h, order=1, w=None):
    n0, n1 = h.shape
    ii, jj = np.meshgrid(np.arange(n0), np.arange(n1), indexing='ij')
    cols = [np.ones(h.size), ii.ravel().astype('float64'), jj.ravel().astype('float64')]
    if order >= 2:
        cols += [(ii * ii).ravel().astype('float64'), (ii * jj).ravel().astype('float64'), (jj * jj).ravel().astype('float64')]
    A = np.stack(cols, 1)
    y = h.ravel().astype('float64')
    if w is None:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    else:
        sw = np.sqrt(np.maximum(w.ravel().astype('float64'), 1e-8))
        coef, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
    return (A @ coef).reshape(h.shape).astype('float32')


def fit_robust(h, order=1, iters=2, k=3.0):
    w = np.ones_like(h, dtype='float64')
    out = fit_poly(h, order, w)
    for _ in range(iters):
        r = np.abs(h - out)
        mad = np.median(r) + 1e-6
        w = (r <= k * 1.4826 * mad).astype('float64')
        if w.sum() < 50:
            break
        out = fit_poly(h, order, w)
    return out


def gauss(h, sigma):
    r = int(max(1, round(3 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-(x ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    a = np.pad(h.astype('float64'), ((r, r), (0, 0)), mode='edge')
    a = np.apply_along_axis(lambda m: np.convolve(m, k, mode='valid'), 0, a)
    a = np.pad(a, ((0, 0), (r, r)), mode='edge')
    a = np.apply_along_axis(lambda m: np.convolve(m, k, mode='valid'), 1, a)
    return a.astype('float32')


def regularise(h):
    p1 = fit_poly(h, 1)
    return {
        'raw': h,
        'plane': p1,
        'plane_rob': fit_robust(h, 1),
        'quad': fit_poly(h, 2),
        'quad_rob': fit_robust(h, 2),
        'shrink50': (0.5 * h + 0.5 * p1).astype('float32'),
        'gauss3': gauss(h, 3.0),
        'gauss6': gauss(h, 6.0),
    }


def run_split(model, device, files, split, limit=None):
    out = {}
    for f in (files[:limit] if limit else files):
        z = np.load(f, allow_pickle=False)
        ax = int(z['height_axis'])
        plane = [int(x) for x in z['height_plane_axes_zyx']]
        hm = z['height_map'].astype('float32')
        hv = z['height_valid'].astype(bool)
        prob = predict_volume(model, z['image'], device)
        for b in BASES:
            w = decode(prob, b, ax, plane)
            h, _ = height_from_weights(w, ax, plane)
            for name, hh in regularise(h).items():
                key = b + '+' + name
                out.setdefault(key, []).append(score(hh, hm, hv))
    return out


def agg(list_of_scores):
    w3 = np.array([s['w3'] for s in list_of_scores])
    mae = np.array([s['mae'] for s in list_of_scores])
    n = np.array([s['n'] for s in list_of_scores], float)
    w = n / max(n.sum(), 1.0)
    return {'n_crops': len(list_of_scores), 'w3': round(float(w3.mean()), 4), 'mae': round(float(mae.mean()), 4),
            'w3_nw': round(float((w3 * w).sum()), 4), 'mae_nw': round(float((mae * w).sum()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--pool_n', type=int, default=200)
    ap.add_argument('--pool_seed', type=int, default=151)
    ap.add_argument('--out', default=HERE)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    a = ck.get('args', {})
    model = UNet3D(a.get('base', 16), a.get('depth', 4))
    model.load_state_dict(ck['model'])
    device = 'cuda'
    model = model.to(device).eval()
    t0 = time.time()
    res = {}
    res['r67'] = run_split(model, device, sorted(glob.glob(os.path.join(EVAL_DIR, 'r67_*.npz'))), 'r67')
    res['r68'] = run_split(model, device, sorted(glob.glob(os.path.join(EVAL_DIR, 'r68_*.npz'))), 'r68')
    man = build_manifest()
    ho_files = []
    for s in sorted(HELDOUT_SCROLLS):
        ho_files += [r['path'] for r in man if r['scroll'] == s][:20]
    res['ho'] = run_split(model, device, ho_files, 'ho')
    train_files = [r['path'] for r in man if r['scroll'] not in HELDOUT_SCROLLS and r['scroll'] not in EXCLUDE_SCROLLS]
    rng = np.random.default_rng(args.pool_seed)
    sel = rng.choice(len(train_files), size=min(args.pool_n, len(train_files)), replace=False)
    res['pool'] = run_split(model, device, [train_files[i] for i in sorted(sel)], 'pool')
    table = {k: {kk: agg(v) for kk, v in d.items()} for k, d in res.items()}
    keys = sorted(table['r68'].keys())
    print('variant              pool            ho              r67             r68')
    for k in keys:
        row = [table[s][k] for s in ('pool', 'ho', 'r67', 'r68')]
        print('%-20s %s' % (k, '  '.join('%.4f/%.3f' % (r['w3'], r['mae']) for r in row)))
    gate = {k: bool(table['r67'][k]['w3'] >= 0.65 and table['r67'][k]['mae'] <= 3.0 and table['r68'][k]['w3'] >= 0.65 and table['r68'][k]['mae'] <= 3.0) for k in keys}
    print('gate passing variants:', [k for k in keys if gate[k]])
    p = os.path.join(args.out, 'plane_decode_' + args.tag + '.json')
    json.dump({'ckpt': args.ckpt, 'tag': args.tag, 'seconds': round(time.time() - t0, 1), 'table': table, 'gate': gate}, open(p, 'w'), indent=1)
    print('wrote', p, 'in', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()