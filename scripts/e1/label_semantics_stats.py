#!/usr/bin/env python3
"""Label-semantics statistics for E1: pool (mesh-exported GT) vs held-out pool scrolls vs
external eval crops (R67 PHerc.0500P2 / R68 PHerc.0841B).

Pure label statistics: no model, no predictions. Used to document the train/eval target
semantics mismatch (density + smoothness) that motivates run8 (--target_reg).
"""
import argparse, glob, json, os, random
import numpy as np

ROOT = "/mnt/win/vesuvius/outputs/3dink_train_20261224"
EVAL_DIR = os.path.join(ROOT, "stage8_surface_external_eval/external_npz")
EXCLUDE_SCROLLS = {"PHerc0306B", "PHerc1447"}
HELDOUT_SCROLLS = {"PHerc0813", "PHerc1218"}


def build_manifest():
    fs = sorted(glob.glob(os.path.join(ROOT, "stage8_atlas_data/surface_patches/*.npz"))) + \
         sorted(glob.glob(os.path.join(ROOT, "stage8_atlas_expanded/surface_patches/*.npz")))
    return [{"path": f, "scroll": os.path.basename(f).split("__")[0]} for f in fs]


def plane_stats(hm, hv):
    idx = np.argwhere(hv)
    if len(idx) < 10:
        return None
    i = idx[:, 0].astype(np.float64); j = idx[:, 1].astype(np.float64)
    h = hm[hv].astype(np.float64)
    A = np.stack([i, j, np.ones_like(i)], 1)
    coef, *_ = np.linalg.lstsq(A, h, rcond=None)
    resid = h - A @ coef
    gt_std = float(h.std())
    return {"n_valid": int(len(idx)), "gt_std": gt_std,
            "plane_resid": float(resid.std()),
            "resid_over_std": float(resid.std() / (gt_std + 1e-9)),
            "tilt": float(np.hypot(coef[0], coef[1])),
            "h_mean": float(h.mean()), "h_min": float(h.min()), "h_max": float(h.max())}


def crop_stats(path):
    z = np.load(path, allow_pickle=False)
    hm = z["height_map"].astype(np.float32)
    hv = z["height_valid"].astype(bool)
    sp = z["height_spread"].astype(np.float32) if "height_spread" in z.files else None
    out = {"crop": os.path.basename(path), "height_axis": int(z["height_axis"]),
           "grid": [int(x) for x in hm.shape], "cells": int(hv.size),
           "valid_frac": float(hv.mean())}
    if sp is not None and hv.any():
        out["spread_median"] = float(np.median(sp[hv]))
        out["frac_spread_le3"] = float((sp[hv] <= 3).mean())
    ps = plane_stats(hm, hv)
    if ps:
        out.update(ps)
    return out


def agg(rows):
    keys = ["valid_frac", "spread_median", "frac_spread_le3", "gt_std", "plane_resid",
            "resid_over_std", "tilt", "n_valid"]
    out = {"n_crops": len(rows)}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k + "_mean"] = float(np.mean(v)); out[k + "_median"] = float(np.median(v))
    ax = {}
    for r in rows:
        ax[str(r["height_axis"])] = ax.get(str(r["height_axis"]), 0) + 1
    out["height_axis_hist"] = ax
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool_n", type=int, default=150)
    ap.add_argument("--ho_n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=151)
    ap.add_argument("--out", default="label_semantics_stats.json")
    a = ap.parse_args()
    rows = build_manifest()
    train = [r for r in rows if r["scroll"] not in EXCLUDE_SCROLLS and r["scroll"] not in HELDOUT_SCROLLS]
    ho = [r for r in rows if r["scroll"] in HELDOUT_SCROLLS]
    rng = random.Random(a.seed)
    pool = rng.sample(train, min(a.pool_n, len(train)))
    ho_s = rng.sample(ho, min(a.ho_n, len(ho)))
    r67 = sorted(glob.glob(os.path.join(EVAL_DIR, "r67_*.npz")))
    r68 = sorted(glob.glob(os.path.join(EVAL_DIR, "r68_*.npz")))
    splits = {"pool_train": [r["path"] for r in pool],
              "pool_heldout": [r["path"] for r in ho_s],
              "r67": r67, "r68": r68}
    res = {"seed": a.seed, "splits": {}}
    for name, files in splits.items():
        rs = [crop_stats(f) for f in files]
        res["splits"][name] = {"summary": agg(rs), "per_crop": rs}
    # eval contract excerpt
    contract = {}
    for tag, f in (("r67_00", r67[0] if r67 else None), ("r68_00", r68[0] if r68 else None)):
        if not f:
            continue
        z = np.load(f, allow_pickle=False)
        m = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
        keep = ["height_semantics", "slab_center_rule", "resample_align", "resample_method",
                "pad_mode", "target_mapping_formula", "usage", "target_spacing_um",
                "source_spacing_um", "scroll", "volume_id"]
        contract[tag] = {k: m[k] for k in keep if k in m}
        contract[tag]["image_shape"] = [int(x) for x in z["image"].shape]
        contract[tag]["npz_fields"] = sorted(z.files)
    res["eval_contract"] = contract
    res["note"] = ("valid_frac = fraction of plane cells with height_valid; spread_median over valid cells; "
                    "gt_std = std of GT height over valid cells; plane_resid = std of residual of an "
                    "ordinary least-squares plane fit over valid cells; tilt = |grad| of that plane "
                    "(voxels per cell). Pure label statistics, no model involved.")
    json.dump(res, open(a.out, "w"), indent=1)
    for name, d in res["splits"].items():
        s = d["summary"]
        print(name, "n=%d" % s["n_crops"], "valid_frac=%.3f" % s["valid_frac_mean"],
              "spread_med=%.2f" % s["spread_median_median"], "le3=%.3f" % s["frac_spread_le3_mean"],
              "gt_std=%.2f" % s["gt_std_mean"], "plane_resid=%.2f" % s["plane_resid_mean"],
              "resid/std=%.3f" % s["resid_over_std_mean"], "axes=%s" % s["height_axis_hist"])


if __name__ == "__main__":
    main()