#!/usr/bin/env python3
"""E1: 3D sheet (surface) segmentation on atlas surface_patches, evaluated with the
exact eval protocol (surface_mask -> height_map along height_axis, within-3 / MAE on
height_valid cells).

Boundary compliance:
  * PHerc0306B excluded (scoring hint only)
  * PHerc1447 excluded (GP13)
  * PHerc0172 never touched (not present in pool)
  * PHerc0800 kept for development training only, never used for eval
  * R67 (PHerc.0500P2) / R68 (PHerc.0841B) eval only, asserted absent from training pool
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage

ROOT = "/mnt/win/vesuvius/outputs/3dink_train_20261224"
EVAL_DIR = os.path.join(ROOT, "stage8_surface_external_eval/external_npz")
EXCLUDE_SCROLLS = {"PHerc0306B", "PHerc1447"}
HELDOUT_SCROLLS = {"PHerc0813", "PHerc1218"}
FORBIDDEN_IN_TRAIN = {"PHerc0500P2", "PHerc0841B", "PHerc.0500P2", "PHerc.0841B", "PHerc0172", "PHerc.0172"}


def build_manifest():
    fs = sorted(glob.glob(os.path.join(ROOT, "stage8_atlas_data/surface_patches/*.npz"))) + \
         sorted(glob.glob(os.path.join(ROOT, "stage8_atlas_expanded/surface_patches/*.npz")))
    rows = []
    for f in fs:
        sid = os.path.basename(f).split("__")[0]
        rows.append({"path": f, "scroll": sid})
    return rows


def load_stack(paths, verbose=True):
    n = len(paths)
    imgs = np.zeros((n, 80, 128, 128), dtype=np.uint8)
    masks = np.zeros((n, 80, 128, 128), dtype=np.uint8)
    meta = []
    t0 = time.time()
    for i, p in enumerate(paths):
        z = np.load(p, allow_pickle=False)
        imgs[i] = z["image"]
        masks[i] = (z["surface_mask"] > 0).astype(np.uint8)
        meta.append({"ax": int(z["height_axis"]),
                     "plane": [int(x) for x in z["height_plane_axes_zyx"]],
                     "hm": z["height_map"].astype(np.float32),
                     "hv": z["height_valid"].astype(bool)})
        if verbose and (i + 1) % 500 == 0:
            print(f"  loaded {i+1}/{n} in {time.time()-t0:.0f}s", flush=True)
    return imgs, masks, meta


def _basis(i, j, order):
    i = np.asarray(i, dtype=np.float64); j = np.asarray(j, dtype=np.float64)
    if order == "plane":
        return np.stack([i, j, np.ones_like(i)], 1)
    return np.stack([i * i, i * j, j * j, i, j, np.ones_like(i)], 1)


def fit_low_order(hm, hv, order="plane", robust=True, k=3.0, rounds=2):
    """Low-order (plane / quad) fit of a height map over its valid cells.

    Matches the documented external-eval target semantics (a smooth, single-valued sheet:
    height_valid = count>0 and spread<=3). Robust = MAD trimming at k sigma, `rounds`
    refits. Returns (fit[P0,P1], kept_fraction) or None when too few valid cells.
    """
    ok = hv & np.isfinite(hm)
    ii, jj = np.nonzero(ok)
    if len(ii) < 20:
        return None
    A = _basis(ii, jj, order); y = hm[ok].astype(np.float64)
    keep = np.ones(len(y), bool)
    coef = None
    for _ in range(max(1, rounds if robust else 1)):
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        r = y - A @ coef
        med = np.median(r[keep]); mad = np.median(np.abs(r[keep] - med)) + 1e-6
        new = np.abs(r - med) <= k * 1.4826 * mad
        if new.sum() < 20:
            break
        keep = new
    coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
    P0, P1 = hm.shape
    gi, gj = np.meshgrid(np.arange(P0), np.arange(P1), indexing="ij")
    fit = (_basis(gi.ravel(), gj.ravel(), order) @ coef).reshape(P0, P1)
    return fit, float(keep.mean())


def regularize_mask(mask, hm, hv, ax, order="plane", robust=True):
    """Rebuild the 3D sheet target as one voxel per plane cell at the low-order fit.

    Footprint (any mask voxel along ax) is preserved; the sheet sits at rint(fit), clipped
    into the volume. Returns (new_mask, fit, stats).
    """
    res = fit_low_order(hm, hv, order, robust)
    if res is None:
        return mask, None, {}
    fit, keepfrac = res
    S = mask.shape[ax]
    m = np.moveaxis(mask, ax, 0)
    foot = (m > 0).any(0)
    idx = np.clip(np.rint(fit), 0, S - 1).astype(int)
    new = np.zeros_like(m, dtype=np.uint8)
    p0, p1 = np.nonzero(foot)
    new[idx[p0, p1], p0, p1] = 1
    ok = hv & np.isfinite(hm)
    resid = float(np.abs(hm[ok] - fit[ok]).mean()) if ok.any() else float("nan")
    oob = float(((fit < 0) | (fit > S - 1))[foot].mean()) if foot.any() else 0.0
    return np.moveaxis(new, 0, ax), fit.astype(np.float32), {"resid": resid, "keep": keepfrac, "oob": oob}


def far_weight_volume(mask, hm, hv, ax, far_w, far_cap):
    """Per-voxel BCE weight: negatives far from the GT sheet get up to 1+far_w.

    diag56 showed the predicted blob is 5-21 voxels thick (prob>0.5) while the GT sheet is
    ~1 voxel; pos_weight=30 buys recall by smearing probability. Weighting negatives by
    distance to the GT height directly penalises that smear.
    """
    S = mask.shape[ax]
    shape = [1, 1, 1]
    shape[ax] = S
    zz = np.arange(S, dtype=np.float32).reshape(shape)
    hvol = np.expand_dims(hm.astype(np.float32), ax)
    vvol = np.expand_dims(hv.astype(bool), ax)
    d = np.abs(zz - hvol)
    w = 1.0 + far_w * np.clip(d / max(far_cap, 1e-6), 0.0, 1.0)
    w = np.where(vvol, w, 1.0).astype(np.float32)
    return np.where(mask > 0.5, 1.0, w).astype(np.float32)


def tilt_augment(xt, yt, wt, axes, planes, rng, max_deg, p):
    """Random tilt about the two plane axes (in voxel space), applied to image/target/weights.

    diag53: R68 sheets have median normal off-axis 44.5 deg, beyond the training pool p90 (40.0).
    Rotation is composed in voxel space and converted to affine_grid's normalised frame:
    A = S R S^-1 with S = diag(2/size).
    """
    import torch.nn.functional as F
    B = xt.shape[0]
    dev = xt.device
    size = torch.tensor(xt.shape[2:], dtype=torch.float32, device=dev)
    S = torch.diag(2.0 / size)
    Sinv = torch.diag(size / 2.0)
    A = torch.eye(3, device=dev).unsqueeze(0).repeat(B, 1, 1)
    for b in range(B):
        if rng.random() >= p:
            continue
        R = torch.eye(3, device=dev)
        for pa in planes[b]:
            ang = float(np.radians(rng.uniform(-max_deg, max_deg)))
            c, s = float(np.cos(ang)), float(np.sin(ang))
            i, j = int(axes[b]), int(pa)
            R[i, i] = c; R[i, j] = -s; R[j, i] = s; R[j, j] = c
        A[b] = S @ R @ Sinv
    theta = torch.cat([A, torch.zeros(B, 3, 1, device=dev)], dim=2)
    grid = F.affine_grid(theta, list(xt.shape), align_corners=False)
    xo = F.grid_sample(xt, grid, mode="bilinear", padding_mode="border", align_corners=False)
    yo = F.grid_sample(yt, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    yo = (yo > 0.5).float()
    wo = None if wt is None else F.grid_sample(wt, grid, mode="bilinear", padding_mode="border",
                                                 align_corners=False)
    return xo, yo, wo


def derive_height(prob_or_mask, ax, plane, thresh=0.5):
    """mask/prob volume -> per-plane-cell mean coordinate along ax, holes filled."""
    order = [ax, plane[0], plane[1]]
    m = np.transpose(prob_or_mask, order).astype(np.float32)
    S = m.shape[0]
    zz = np.arange(S, dtype=np.float32)[:, None, None]
    w = m * (m > thresh)
    cnt = w.sum(0)
    h = (w * zz).sum(0) / np.maximum(cnt, 1e-6)
    hole = cnt <= 0
    if hole.any() and (~hole).any():
        idx = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
        h = h[tuple(idx)]
    return h, cnt > 0


def score(pred_h, gt_h, valid):
    sel = valid & np.isfinite(pred_h)
    if sel.sum() == 0:
        return {"n": 0}
    d = np.abs(pred_h[sel] - gt_h[sel])
    return {"n": int(sel.sum()), "w1": float((d <= 1).mean()), "w3": float((d <= 3).mean()),
            "mae": float(d.mean()), "p95": float(np.percentile(d, 95))}


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm3d(cout), nn.ReLU(inplace=True),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm3d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    def __init__(self, base=16, depth=4):
        super().__init__()
        chs = [base * (2 ** i) for i in range(depth)]
        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()
        prev = 1
        for c in chs:
            self.enc.append(ConvBlock(prev, c))
            prev = c
        self.pool = nn.MaxPool3d(2)
        self.bott = ConvBlock(chs[-1], chs[-1] * 2)
        prev = chs[-1] * 2
        for c in reversed(chs):
            self.dec.append(ConvBlock(prev + c, c))
            prev = c
        self.out = nn.Conv3d(prev, 1, 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bott(x)
        for i, d in enumerate(self.dec):
            x = nn.functional.interpolate(x, size=skips[-(i + 1)].shape[2:], mode="trilinear", align_corners=False)
            x = d(torch.cat([x, skips[-(i + 1)]], 1))
        return self.out(x)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum() + eps
    den = p.sum() + target.sum() + eps
    return 1 - num / den


@torch.no_grad()
def predict_volume(model, img_u8, device, amp=True):
    x = ((img_u8.astype(np.float32) - float(img_u8.mean())) / (float(img_u8.std()) + 1e-6)).astype(np.float32)
    t = torch.from_numpy(x)[None, None].to(device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        logit = model(t)
    return torch.sigmoid(logit.float())[0, 0].cpu().numpy()


def eval_set(model, device, files, tag, amp=True, gt_sanity=False, limit=None):
    rows = []
    for f in (files[:limit] if limit else files):
        z = np.load(f, allow_pickle=False)
        ax = int(z["height_axis"]); plane = [int(x) for x in z["height_plane_axes_zyx"]]
        hm = z["height_map"].astype(np.float32); hv = z["height_valid"].astype(bool)
        src = z["surface_mask"].astype(np.float32) if gt_sanity else predict_volume(model, z["image"], device, amp)
        ph, _ = derive_height(src, ax, plane)
        s = score(ph, hm, hv)
        s["crop"] = os.path.basename(f)
        rows.append(s)
    agg = {"tag": tag, "n_crops": len(rows)}
    good = [r for r in rows if r.get("n")]
    if good:
        tot = sum(r["n"] for r in good)
        agg.update({"cells": tot,
                    "w1": sum(r["w1"] * r["n"] for r in good) / tot,
                    "w3": sum(r["w3"] * r["n"] for r in good) / tot,
                    "mae": sum(r["mae"] * r["n"] for r in good) / tot})
    return agg, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--pos_weight", type=float, default=30.0)
    ap.add_argument("--band", type=int, default=0, help="dilate target mask N times (3x3x3) -> band target")
    ap.add_argument("--eval_every", type=int, default=0, help="mini-eval every N steps (0=off)")
    ap.add_argument("--resume", default="", help="checkpoint to resume from")
    ap.add_argument("--eval_limit", type=int, default=0)
    ap.add_argument("--far_w", type=float, default=0.0,
                    help="extra BCE weight for negatives far from the GT sheet (0=off)")
    ap.add_argument("--far_cap", type=float, default=8.0,
                    help="distance in voxels at which the far weight saturates")
    ap.add_argument("--tilt_deg", type=float, default=0.0,
                    help="max random tilt (deg) about the plane axes; 0=off")
    ap.add_argument("--tilt_p", type=float, default=0.5,
                    help="probability that a sample gets tilted")
    ap.add_argument("--out", default="/home/kn/aitech/vesuvius_3d_ink/outputs/round151-20261231/e1_sheet_seg")
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--target_reg", default="none", choices=["none", "plane", "plane_rob", "quad", "quad_rob"],
                    help="replace the GT sheet target by its low-order fit (eval-contract matching)")
    ap.add_argument("--mini_eval", default="eval", choices=["eval", "pool"],
                    help="mini-eval split: eval=R67/R68 monitoring (never used for selection), pool=ho/train only")
    ap.add_argument("--skip_final_eval", type=int, default=0,
                    help="1 = never touch R67/R68 at the end (frozen-rule eval runs separately)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"

    man = build_manifest()
    bad = [r for r in man if r["scroll"] in FORBIDDEN_IN_TRAIN]
    assert not bad, f"forbidden scrolls present in pool: {set(r["scroll"] for r in bad)}"
    train_rows = [r for r in man if r["scroll"] not in EXCLUDE_SCROLLS and r["scroll"] not in HELDOUT_SCROLLS]
    hold_rows = [r for r in man if r["scroll"] in HELDOUT_SCROLLS]
    print(f"pool={len(man)} train={len(train_rows)} heldout={len(hold_rows)} "
          f"excluded={sorted(EXCLUDE_SCROLLS)} heldout={sorted(HELDOUT_SCROLLS)}", flush=True)

    imgs, masks, meta = load_stack([r["path"] for r in train_rows])
    print(f"train stack {imgs.shape} mask_frac={masks.mean():.4f}", flush=True)
    if args.target_reg != "none":
        order = "plane" if args.target_reg.startswith("plane") else "quad"
        robust = args.target_reg.endswith("_rob")
        stats = []
        for i in range(len(masks)):
            nm, fit, st = regularize_mask(masks[i], meta[i]["hm"], meta[i]["hv"], meta[i]["ax"], order, robust)
            if fit is not None:
                masks[i] = nm
                meta[i]["hm_raw"] = meta[i]["hm"]
                meta[i]["hv_raw"] = meta[i]["hv"]
                meta[i]["hm"] = fit
                meta[i]["hv"] = np.ones_like(meta[i]["hv"], dtype=bool)
            stats.append(st)
        good = [s for s in stats if s]
        print("target_reg=%s crops=%d fitted=%d mean|hm-fit|=%.3f keep=%.3f oob=%.4f mask_frac=%.5f" % (
            args.target_reg, len(masks), len(good), np.mean([s["resid"] for s in good]),
            np.mean([s["keep"] for s in good]), np.mean([s["oob"] for s in good]), masks.mean()), flush=True)

    model = UNet3D(args.base, args.depth).to(device)
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"resumed from {args.resume} (step {ck.get('step')})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    scaler = torch.amp.GradScaler("cuda")
    pw = torch.tensor([args.pos_weight], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    bce_none = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")

    rng = np.random.default_rng(0)
    t0 = time.time()
    losses = []
    struct = np.ones((3, 3, 3), bool)
    r67_mini = sorted(glob.glob(os.path.join(EVAL_DIR, "r67_*.npz")))[:6]
    r68_mini = sorted(glob.glob(os.path.join(EVAL_DIR, "r68_*.npz")))[:6]
    ho_mini = [r["path"] for r in hold_rows][:8]
    tr_mini = [train_rows[i]["path"] for i in range(0, min(len(train_rows), 400), 50)][:8]
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, len(imgs), size=args.bs)
        xb = imgs[idx].astype(np.float32)
        yb = masks[idx].astype(np.float32)
        wb = None
        if args.far_w > 0:
            wb = np.stack([far_weight_volume(masks[int(i)], meta[int(i)]["hm"], meta[int(i)]["hv"],
                                             meta[int(i)]["ax"], args.far_w, args.far_cap)
                           for i in idx]).astype(np.float32)
        if args.band > 0:
            for b in range(yb.shape[0]):
                m = yb[b] > 0.5
                for _ in range(args.band):
                    m = ndimage.binary_dilation(m, structure=struct)
                yb[b] = m.astype(np.float32)
        for b in range(xb.shape[0]):
            for a in range(3):
                if rng.random() < 0.5:
                    xb[b] = np.flip(xb[b], axis=a)
                    yb[b] = np.flip(yb[b], axis=a)
                    if wb is not None:
                        wb[b] = np.flip(wb[b], axis=a)
        mu = xb.mean(axis=(1, 2, 3), keepdims=True); sd = xb.std(axis=(1, 2, 3), keepdims=True) + 1e-6
        xb = (xb - mu) / sd
        xt = torch.from_numpy(xb)[:, None].to(device, non_blocking=True)
        yt = torch.from_numpy(yb)[:, None].to(device, non_blocking=True)
        wt = None if wb is None else torch.from_numpy(wb)[:, None].to(device, non_blocking=True)
        if args.tilt_deg > 0:
            axes = [meta[int(i)]["ax"] for i in idx]
            planes = [meta[int(i)]["plane"] for i in idx]
            xt, yt, wt = tilt_augment(xt, yt, wt, axes, planes, rng, args.tilt_deg, args.tilt_p)
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(xt)
            if wt is None:
                lb = bce(logit, yt)
            else:
                lb = (bce_none(logit, yt) * wt).mean() / wt.mean()
            loss = lb + dice_loss(logit, yt)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step == 1:
            el = time.time() - t0
            print(f"step {step}/{args.steps} loss={np.mean(losses[-50:]):.4f} "
                  f"{el/step:.2f}s/step elapsed={el/60:.1f}min", flush=True)
        if step % 1000 == 0:
            torch.save({"model": model.state_dict(), "args": vars(args), "step": step},
                       os.path.join(args.out, f"ckpt_{args.tag}_{step}.pt"))
        if args.eval_every and step % args.eval_every == 0 and args.mini_eval == "eval":
            model.eval()
            for name, files in (("r67", r67_mini), ("r68", r68_mini)):
                agg_h, _ = eval_set(model, device, files, name + "_hard", limit=None)
                soft_rows = []
                for f in files:
                    z = np.load(f, allow_pickle=False)
                    ax = int(z["height_axis"]); plane = [int(x) for x in z["height_plane_axes_zyx"]]
                    prob = predict_volume(model, z["image"], device)
                    ph, _ = derive_height(prob, ax, plane, thresh=0.0)
                    soft_rows.append(score(ph, z["height_map"].astype(np.float32), z["height_valid"].astype(bool)))
                good = [r for r in soft_rows if r.get("n")]
                if good:
                    tot = sum(r["n"] for r in good)
                    sw3 = sum(r["w3"] * r["n"] for r in good) / tot
                    smae = sum(r["mae"] * r["n"] for r in good) / tot
                else:
                    sw3, smae = 0.0, 99.0
                print(f"  [mini {step}] {name} hard w3={agg_h.get('w3',0):.4f} mae={agg_h.get('mae',0):.3f} | "
                      f"soft w3={sw3:.4f} mae={smae:.3f}", flush=True)
            model.train()
        elif args.eval_every and step % args.eval_every == 0:
            model.eval()
            order = "plane" if (args.target_reg.startswith("plane") or args.target_reg == "none") else "quad"
            rob = True if args.target_reg == "none" else args.target_reg.endswith("_rob")
            for name, files in (("ho", ho_mini), ("tr", tr_mini)):
                rows = {"matched": [], "raw": []}
                for f in files:
                    z = np.load(f, allow_pickle=False)
                    ax = int(z["height_axis"]); plane = [int(x) for x in z["height_plane_axes_zyx"]]
                    prob = predict_volume(model, z["image"], device)
                    ph, _ = derive_height(prob, ax, plane, thresh=0.0)
                    hm_r = z["height_map"].astype(np.float32); hv_r = z["height_valid"].astype(bool)
                    rows["raw"].append(score(ph, hm_r, hv_r))
                    fr = fit_low_order(hm_r, hv_r, order, rob)
                    if fr is not None:
                        rows["matched"].append(score(ph, fr[0].astype(np.float32), hv_r))
                for lbl in ("matched", "raw"):
                    good = [r for r in rows[lbl] if r.get("n")]
                    if good:
                        tot = sum(r["n"] for r in good)
                        w3 = sum(r["w3"] * r["n"] for r in good) / tot
                        mae = sum(r["mae"] * r["n"] for r in good) / tot
                        print("  [mini %d] %s %s soft w3=%.4f mae=%.3f" % (step, name, lbl, w3, mae), flush=True)
            model.train()

    torch.save({"model": model.state_dict(), "args": vars(args), "step": args.steps},
               os.path.join(args.out, f"ckpt_{args.tag}_final.pt"))

    model.eval()
    lim = args.eval_limit if args.eval_limit > 0 else None
    res = {"tag": args.tag, "args": vars(args), "train_seconds": time.time() - t0,
           "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6}
    if args.skip_final_eval:
        res["note"] = "final external eval skipped (--skip_final_eval); frozen-rule eval via eval_gate_matched.py"
        with open(os.path.join(args.out, "eval_%s.json" % args.tag), "w") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps({k: res[k] for k in ("tag", "train_seconds", "peak_vram_mb", "note")}, indent=1), flush=True)
        return

    r67 = sorted(glob.glob(os.path.join(EVAL_DIR, "r67_*.npz")))
    r68 = sorted(glob.glob(os.path.join(EVAL_DIR, "r68_*.npz")))
    res["gt_sanity_r67"], _ = eval_set(model, device, r67, "gt_sanity_r67", gt_sanity=True, limit=5)
    res["r67"], rows67 = eval_set(model, device, r67, "r67", limit=lim)
    res["r68"], rows68 = eval_set(model, device, r68, "r68", limit=lim)
    hold_files = [r["path"] for r in hold_rows]
    res["heldout"], _ = eval_set(model, device, hold_files, "heldout", limit=lim or 40)
    res["per_crop_r67"] = rows67
    res["per_crop_r68"] = rows68
    res["baselines"] = {"const_centre": {"r67": {"w3": 0.532, "mae": 3.40}, "r68": {"w3": 0.278, "mae": 6.46}},
                        "hreg_run4": {"r67": {"w3": 0.8295}, "r68": {"w3": 0.4362}}}
    gate = (res["r67"].get("w3", 0) >= 0.65 and res["r67"].get("mae", 99) <= 3.0 and
            res["r68"].get("w3", 0) >= 0.65 and res["r68"].get("mae", 99) <= 3.0)
    res["gate_pass"] = bool(gate)
    with open(os.path.join(args.out, f"eval_{args.tag}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("tag", "train_seconds", "peak_vram_mb", "gt_sanity_r67", "r67", "r68", "heldout", "gate_pass")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
