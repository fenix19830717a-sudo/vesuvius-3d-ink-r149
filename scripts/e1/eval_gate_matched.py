#!/usr/bin/env python3
"""Frozen-rule gate evaluation for the E1 sheet-segmentation model.

Pre-registered protocol (fixed BEFORE any R67/R68 number of the checkpoint is seen):
  1. selection data  = pool crops (held-out scrolls + a train-pool sample), scored against the
     MATCHED target = low-order fit of the pool GT height map (same order / robustness as the
     --target_reg the model was trained with);
  2. candidate space = base decode {soft, softsqrt, local4, local6, local8}
                       x regulariser {raw, gauss3, gauss6, plane_rob, quad_rob};
  3. criterion       = argmax over candidates of S = min(w3_nw / 0.65, 3.0 / mae_nw) on the
     cell-weighted pool-matched scores (tie -> lower mae_nw);
  4. the winner is applied unchanged to R67 / R68 (raw eval GT) and reported once.

R67/R68 are never used for selection; only the frozen winner is evaluated on them.
Gate definition (unchanged): cell-weighted within-3 >= 0.65 AND MAE <= 3.0 on BOTH scrolls.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_e1_sheet_seg import (UNet3D, predict_volume, score, EVAL_DIR, HELDOUT_SCROLLS,
                                EXCLUDE_SCROLLS, build_manifest, fit_low_order)  # noqa: E402
from eval_decode_sweep import decode, height_from_weights  # noqa: E402
from eval_plane_decode import regularise  # noqa: E402

BASES = ['soft', 'softsqrt', 'local4', 'local6', 'local8']
REGS = ['raw', 'gauss3', 'gauss6', 'plane_rob', 'quad_rob']


def load_model(ckpt, device):
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    a = ck.get('args', {})
    m = UNet3D(a.get('base', 16), a.get('depth', 4))
    m.load_state_dict(ck['model'])
    return m.to(device).eval(), a


def matched_target(hm, hv, target_reg):
    if target_reg == 'none':
        return hm
    order = 'plane' if target_reg.startswith('plane') else 'quad'
    rob = target_reg.endswith('_rob')
    fr = fit_low_order(hm, hv, order, rob)
    return fr[0].astype(np.float32) if fr is not None else hm


def sweep(model, device, files, target_reg):
    out_m, out_r = {}, {}
    for f in files:
        z = np.load(f, allow_pickle=False)
        ax = int(z['height_axis']); plane = [int(x) for x in z['height_plane_axes_zyx']]
        hm = z['height_map'].astype(np.float32); hv = z['height_valid'].astype(bool)
        tgt = matched_target(hm, hv, target_reg)
        prob = predict_volume(model, z['image'], device)
        for b in BASES:
            w = decode(prob, b, ax, plane)
            h, _ = height_from_weights(w, ax, plane)
            regs = regularise(h)
            for r in REGS:
                key = b + '+' + r
                out_m.setdefault(key, []).append(score(regs[r], tgt, hv))
                out_r.setdefault(key, []).append(score(regs[r], hm, hv))
    return out_m, out_r


def agg(rows):
    good = [s for s in rows if s.get('n')]
    if not good:
        return {'n_crops': 0, 'w3': 0.0, 'mae': 99.0, 'w3_nw': 0.0, 'mae_nw': 99.0}
    w3 = np.array([s['w3'] for s in good]); mae = np.array([s['mae'] for s in good])
    n = np.array([s['n'] for s in good], float); w = n / n.sum()
    return {'n_crops': len(good),
            'w3': round(float(w3.mean()), 4), 'mae': round(float(mae.mean()), 4),
            'w3_nw': round(float((w3 * w).sum()), 4), 'mae_nw': round(float((mae * w).sum()), 4)}


def crit(a):
    return min(a['w3_nw'] / 0.65, 3.0 / max(a['mae_nw'], 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--target_reg', default='plane_rob')
    ap.add_argument('--pool_n', type=int, default=200)
    ap.add_argument('--pool_seed', type=int, default=151)
    ap.add_argument('--ho_limit', type=int, default=40)
    ap.add_argument('--out', default=HERE)
    args = ap.parse_args()
    device = 'cuda'
    model, targs = load_model(args.ckpt, device)
    print('loaded %s train_args.target_reg=%s' % (args.ckpt, targs.get('target_reg')), flush=True)

    man = build_manifest()
    ho = [r['path'] for r in man if r['scroll'] in HELDOUT_SCROLLS]
    tr = [r['path'] for r in man if r['scroll'] not in EXCLUDE_SCROLLS and r['scroll'] not in HELDOUT_SCROLLS]
    rng = np.random.default_rng(args.pool_seed)
    sel = sorted(rng.choice(len(tr), size=min(args.pool_n, len(tr)), replace=False).tolist())
    pool_files = ho[:args.ho_limit] + [tr[i] for i in sel]
    print('selection crops: ho=%d pool_train=%d' % (len(ho[:args.ho_limit]), len(sel)), flush=True)

    t0 = time.time()
    m_rows, r_rows = sweep(model, device, pool_files, args.target_reg)
    table_m = {k: agg(v) for k, v in m_rows.items()}
    table_r = {k: agg(v) for k, v in r_rows.items()}
    scored = sorted(((crit(a), a['mae_nw'], k) for k, a in table_m.items()), key=lambda t: (-t[0], t[1]))
    winner = scored[0][2]
    print('selection done in %.1fs; winner=%s S=%.4f' % (time.time() - t0, winner, scored[0][0]), flush=True)
    for k, a in sorted(table_m.items(), key=lambda kv: -crit(kv[1]))[:8]:
        print('  cand %-18s matched w3=%.4f mae=%.3f S=%.3f | raw w3=%.4f mae=%.3f' % (
            k, a['w3_nw'], a['mae_nw'], crit(a), table_r[k]['w3_nw'], table_r[k]['mae_nw']), flush=True)

    base, reg = winner.split('+')
    gate = {}
    for name in ('r67', 'r68'):
        files = sorted(glob.glob(os.path.join(EVAL_DIR, name + '_*.npz')))
        rows = []
        for f in files:
            z = np.load(f, allow_pickle=False)
            ax = int(z['height_axis']); plane = [int(x) for x in z['height_plane_axes_zyx']]
            hm = z['height_map'].astype(np.float32); hv = z['height_valid'].astype(bool)
            prob = predict_volume(model, z['image'], device)
            w = decode(prob, base, ax, plane)
            h, _ = height_from_weights(w, ax, plane)
            hh = regularise(h)[reg]
            rows.append(score(hh, hm, hv))
        a = agg(rows)
        a['per_crop'] = [{'crop': os.path.basename(f), 'w3': s.get('w3'), 'mae': s.get('mae'), 'n': s.get('n')}
                         for f, s in zip(files, rows)]
        gate[name] = a
    ok = (gate['r67']['w3_nw'] >= 0.65 and gate['r67']['mae_nw'] <= 3.0 and
          gate['r68']['w3_nw'] >= 0.65 and gate['r68']['mae_nw'] <= 3.0)
    res = {'tag': args.tag, 'ckpt': args.ckpt, 'target_reg': args.target_reg,
           'protocol': 'pool-matched selection; single-shot R67/R68 application',
           'criterion': 'S = min(w3_nw/0.65, 3.0/mae_nw) on pool-matched targets',
           'winner': winner, 'winner_S': round(scored[0][0], 4),
           'selection_matched': table_m, 'selection_raw': table_r,
           'gate': {'r67': {k: gate['r67'][k] for k in ('n_crops', 'w3', 'mae', 'w3_nw', 'mae_nw')},
                    'r68': {k: gate['r68'][k] for k in ('n_crops', 'w3', 'mae', 'w3_nw', 'mae_nw')},
                    'pass': bool(ok)},
           'per_crop_r67': gate['r67']['per_crop'], 'per_crop_r68': gate['r68']['per_crop']}
    with open(os.path.join(args.out, 'gate_%s.json' % args.tag), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({'winner': winner, 'gate': res['gate']}, indent=1), flush=True)
    print('GATE_PASS %s' % bool(ok), flush=True)


if __name__ == '__main__':
    main()
