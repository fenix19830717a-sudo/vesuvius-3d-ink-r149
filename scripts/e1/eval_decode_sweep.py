#!/usr/bin/env python3
"""Decode-variant sweep for E1 sheet-segmentation checkpoints.

Same eval protocol as train_e1_sheet_seg.py (height field along height_axis,
w1/w3/mae on height_valid), but sweeps how the predicted probability volume is
turned into a height map: hard thresholds, soft-argmax weightings, band dilation,
largest-connected-component filtering.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_e1_sheet_seg import UNet3D, predict_volume, score, EVAL_DIR, ROOT, HELDOUT_SCROLLS, EXCLUDE_SCROLLS, build_manifest


def height_from_weights(w, ax, plane):
    """w: float volume (z,y,x) of non-negative weights -> per-plane-cell weighted mean coordinate."""
    order = [ax, plane[0], plane[1]]
    m = np.transpose(w, order).astype(np.float32)
    S = m.shape[0]
    zz = np.arange(S, dtype=np.float32)[:, None, None]
    tot = m.sum(0)
    h = (m * zz).sum(0) / np.maximum(tot, 1e-6)
    hole = tot <= 1e-6
    if hole.any() and (~hole).any():
        idx = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
        h = h[tuple(idx)]
    return h, ~hole


def _local_window(prob, ax, plane, k, power=1.0):
    """Keep weights within +-k voxels of the per-column argmax along the height axis."""
    order = [ax, plane[0], plane[1]]
    m = np.transpose(prob, order).astype(np.float32)
    S = m.shape[0]
    am = m.argmax(0)
    zz = np.arange(S, dtype=np.float32)[:, None, None]
    keep = np.abs(zz - am[None]) <= k
    w = (m ** power) * keep
    return np.transpose(w, np.argsort(order)).astype(np.float32)


def decode(prob, variant, ax=None, plane=None):
    if variant == "hard0.5":
        return (prob > 0.5).astype(np.float32)
    if variant == "hard0.3":
        return (prob > 0.3).astype(np.float32)
    if variant == "hard0.7":
        return (prob > 0.7).astype(np.float32)
    if variant == "soft":
        return prob.astype(np.float32)
    if variant == "soft2":
        return (prob.astype(np.float32)) ** 2
    if variant == "soft3":
        return (prob.astype(np.float32)) ** 3
    if variant == "softsqrt":
        return np.sqrt(prob.astype(np.float32))
    if variant.startswith("local"):
        k = int(variant[5:].split("p")[0])
        power = float(variant.split("p")[1]) if "p" in variant else 1.0
        return _local_window(prob, ax, plane, k, power)
    if variant == "band0.5":
        m = prob > 0.5
        return ndimage.binary_dilation(m, structure=np.ones((3, 3, 3), bool)).astype(np.float32)
    if variant == "lcc0.5":
        m = prob > 0.5
        lab, n = ndimage.label(m)
        if n == 0:
            return m.astype(np.float32)
        sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
        keep = lab == (1 + int(np.argmax(sizes)))
        return keep.astype(np.float32)
    if variant == "lcc0.3":
        m = prob > 0.3
        lab, n = ndimage.label(m)
        if n == 0:
            return m.astype(np.float32)
        sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
        keep = lab == (1 + int(np.argmax(sizes)))
        return keep.astype(np.float32)
    raise ValueError(variant)


VARIANTS = ["hard0.5", "hard0.3", "hard0.7", "soft", "soft2", "soft3", "band0.5", "lcc0.5", "lcc0.3",
            "softsqrt", "local2", "local4", "local6", "local8", "local4p2"]


def eval_files(model, device, files, variants, limit=None):
    acc = {v: {"n": 0, "w1": 0.0, "w3": 0.0, "mae": 0.0} for v in variants}
    per_crop = []
    for f in (files[:limit] if limit else files):
        z = np.load(f, allow_pickle=False)
        ax = int(z["height_axis"]); plane = [int(x) for x in z["height_plane_axes_zyx"]]
        hm = z["height_map"].astype(np.float32); hv = z["height_valid"].astype(bool)
        prob = predict_volume(model, z["image"], device)
        row = {"crop": os.path.basename(f)}
        for v in variants:
            w = decode(prob, v, ax, plane)
            h, _ = height_from_weights(w, ax, plane)
            s = score(h, hm, hv)
            row[v] = s
            if s.get("n"):
                acc[v]["n"] += s["n"]
                acc[v]["w1"] += s["w1"] * s["n"]
                acc[v]["w3"] += s["w3"] * s["n"]
                acc[v]["mae"] += s["mae"] * s["n"]
        per_crop.append(row)
    agg = {}
    for v in variants:
        n = acc[v]["n"]
        agg[v] = {"cells": n, "w1": acc[v]["w1"] / n, "w3": acc[v]["w3"] / n, "mae": acc[v]["mae"] / n} if n else {"cells": 0}
    return agg, per_crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="sweep")
    ap.add_argument("--eval_limit", type=int, default=0)
    ap.add_argument("--heldout_limit", type=int, default=40,
                    help="per held-out scroll (0 = off); pool scrolls never seen in training")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    variants = [v for v in args.variants.split(",") if v]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    model = UNet3D(a.get("base", 16), a.get("depth", 4))
    model.load_state_dict(ck["model"])
    device = "cuda"
    model = model.to(device).eval()
    lim = args.eval_limit if args.eval_limit > 0 else None
    r67 = sorted(glob.glob(os.path.join(EVAL_DIR, "r67_*.npz")))
    r68 = sorted(glob.glob(os.path.join(EVAL_DIR, "r68_*.npz")))
    t0 = time.time()
    res = {"ckpt": args.ckpt, "step": ck.get("step"), "variants": variants, "eval_limit": lim}
    res["r67"], res["per_crop_r67"] = eval_files(model, device, r67, variants, lim)
    res["r68"], res["per_crop_r68"] = eval_files(model, device, r68, variants, lim)
    if args.heldout_limit > 0:
        man = build_manifest()
        res["heldout"] = {}
        for s in sorted(HELDOUT_SCROLLS):
            files = [r["path"] for r in man if r["scroll"] == s][:args.heldout_limit]
            agg_s, _ = eval_files(model, device, files, variants, None)
            res["heldout"][s] = {"n_files": len(files), "variants": agg_s}
    res["seconds"] = time.time() - t0
    best = None
    for v in variants:
        g = (res["r67"][v].get("w3", 0) >= 0.65 and res["r67"][v].get("mae", 99) <= 3.0 and
             res["r68"][v].get("w3", 0) >= 0.65 and res["r68"][v].get("mae", 99) <= 3.0)
        res["r67"][v]["gate_pass"] = bool(g)
        if best is None or (res["r67"][v].get("w3", 0) + res["r68"][v].get("w3", 0)) > best[1]:
            best = (v, res["r67"][v].get("w3", 0) + res["r68"][v].get("w3", 0))
    res["best_variant_by_w3_sum"] = best[0] if best else None
    p = os.path.join(args.out, f"decode_sweep_{args.tag}.json")
    with open(p, "w") as fh:
        json.dump(res, fh, indent=1)
    for split in ("r67", "r68"):
        print(f"== {split} ==")
        for v in variants:
            d = res[split][v]
            print(f"  {v:9s} w1={d.get('w1',0):.4f} w3={d.get('w3',0):.4f} mae={d.get('mae',0):.3f} gate={d.get('gate_pass')}")
    for s, blk in (res.get("heldout") or {}).items():
        print(f"== heldout {s} (n={blk['n_files']}) ==")
        for v in variants:
            d = blk["variants"][v]
            print(f"  {v:9s} w1={d.get('w1',0):.4f} w3={d.get('w3',0):.4f} mae={d.get('mae',0):.3f}")
    print("best:", res["best_variant_by_w3_sum"], "->", p, f"({res['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
