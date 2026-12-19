#!/usr/bin/env python3
"""D2 two-arm geometry-auxiliary training (training-only surface head).

Same data/split/seed/budget as train_ext pure-CT run, but network has an extra
surface-distance head trained from the same CT crop (surface_mask target from
full_3d_single_wrap dataset). Input remains pure CT (in_channels=1); auxiliary
head is stripped for deployment/inference. Deterministic FP32, cuDNN off, TF32 off.
"""
from __future__ import annotations
import argparse, copy, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(HERE / 'pure_ct_geoaux.json'))
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--out-dir', default=None)
    args = ap.parse_args()
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    authored = json.loads(Path(args.config).read_text())
    cfg = dict(authored)
    steps = int(args.steps or cfg['num_iterations'])
    out_dir = Path(args.out_dir or cfg['out_dir']); out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg['seed']); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    sys.path.insert(0, '<VESUVIUS_ROOT>/release/vesuvius_3d_ink/vendor/villa/vesuvius/src')
    from vesuvius.ink_detection.config import InkConfig, InkDataConfig
    from vesuvius.ink_detection.models.model import _base_build_mapping, _build_network
    from vesuvius.ink_detection.models.checkpoint import load_model_state
    from vesuvius.ink_detection.training.losses import create_loss
    from vesuvius.ink_detection.data.dataset import InkDataset
    from vesuvius.models.training.lr_schedulers import get_scheduler

    # data config: single_wrap gives surface_mask target; model input is CT only
    data_cfg = InkDataConfig.from_mapping(cfg)
    shared = InkDataset(data_cfg, do_augmentations=False)
    train_ds = InkDataset(data_cfg, do_augmentations=True, patches=shared.training_patches,
                          segments=shared.segments)
    print(f'DATA train={len(train_ds)} val={len(shared.validation_patches)} steps={steps}', flush=True)
    # ink config for loss (single target)
    ink_auth = copy.deepcopy(cfg); ink_auth['mode'] = 'full_3d'; ink_auth['in_channels'] = 1
    ink_auth['targets'] = {'ink': {'out_channels': 1, 'activation': 'none', 'z_projection_mode': 'none'}}
    ink_cfg = InkConfig.from_mapping(ink_auth)
    loss = create_loss(ink_cfg)
    # multi-target network mapping (ink + surface aux), pure CT input
    mapping = _base_build_mapping(ink_cfg)
    mapping['in_channels'] = 1
    mapping['crop_size'] = list(cfg['patch_size'])
    mapping['targets'] = {
        'ink': {'out_channels': 1, 'activation': 'none', 'z_projection_mode': 'none'},
        'surface': {'out_channels': 1, 'activation': 'none', 'z_projection_mode': 'none'},
    }
    model = _build_network(mapping, op_dims=3)
    ckpt = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=False)
    state = ckpt.get('model') if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected_missing = {'task_heads.surface.weight', 'task_heads.surface.bias'}
    assert not unexpected and set(missing) <= expected_missing, (missing, unexpected)
    print(f'LOAD_INIT missing={sorted(missing)} unexpected={sorted(unexpected)} checkpoint={cfg["checkpoint"]}', flush=True)
    model.to('cuda').train()
    model.requires_grad_(True)
    opt = torch.optim.SGD(model.parameters(), lr=float(cfg['learning_rate']),
                          momentum=float(cfg['optimizer_momentum']),
                          weight_decay=float(cfg['weight_decay']), nesterov=bool(cfg.get('optimizer_nesterov', False)))
    sched = get_scheduler('diffusers_cosine_warmup', opt, initial_lr=float(cfg['learning_rate']),
                          max_steps=steps, warmup_steps=int(cfg['warmup_steps']))
    geo = cfg.get('geo_aux') or {}
    lam = float(geo.get('lambda', 0.1)); pos_weight = float(geo.get('pos_weight', 10.0))
    aux_loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device='cuda'))
    gen = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(train_ds, replacement=True, num_samples=steps, generator=gen)
    loader = DataLoader(train_ds, batch_size=1, sampler=sampler, num_workers=0)
    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter(); peaks = {}
    nonfinite = []; losses = []
    save_at = {250, 500, 750, 1000}
    for step, batch in enumerate(loader):
        x = batch['image'].float().to('cuda')
        out = model(x)
        ink = out['ink']; surf = out['surface']
        ignore = (batch['supervision_mask'] <= 0).to(dtype=torch.float32, device='cuda')
        target = torch.cat((batch['inklabels'].float().to('cuda'), ignore), dim=1)
        ink_loss = loss(ink.float(), target)
        surf_t = batch['surface_mask'].float().to('cuda')
        surf_loss = aux_loss(surf.float(), surf_t)
        total = ink_loss + lam * surf_loss
        if not torch.isfinite(total):
            nonfinite.append(int(step)); raise RuntimeError(f'nonfinite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        total.backward()
        bad = [n for n,p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item()]
        if bad:
            nonfinite.append(int(step)); raise RuntimeError(f'nonfinite grad at step {step}: {bad[:5]}')
        opt.step(); sched.step()
        losses.append((int(step), float(ink_loss.item()), float(surf_loss.item()), float(total.item()), float(opt.param_groups[0]['lr'])))
        if step % 10 == 0 or step == steps - 1:
            print(f'step {step:4d} ink={ink_loss.item():.4f} surf={surf_loss.item():.4f} total={total.item():.4f} lr={opt.param_groups[0]["lr"]:.2e}', flush=True)
        if (step + 1) in save_at or step == steps - 1:
            p = out_dir / f'ckpt_{step+1:06d}.pth'
            torch.save({'model': {k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'config': authored, 'step': int(step), 'geo_aux': geo,
                        'nonfinite_events': nonfinite}, p)
            print(f'SAVED {p}', flush=True)
    torch.cuda.synchronize(0)
    elapsed = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(0) / 2**20
    summary = {'schema':'r149_train_geoaux_v1','config':str(Path(args.config).resolve()),
               'initial_checkpoint':cfg['checkpoint'],'steps':steps,'seed':seed,'geo_aux':geo,
               'elapsed_s':round(elapsed,3),'peak_gpu_mib':round(peak,2),
               'nonfinite_events':nonfinite,'last_10_losses':losses[-10:]}
    (out_dir/'train_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out_dir/'losses.json').write_text(json.dumps(losses)+'\n')
    print('TRAIN_GEOAUX_OK', json.dumps({k:summary[k] for k in ['steps','elapsed_s','peak_gpu_mib','nonfinite_events']}), flush=True)


if __name__ == '__main__':
    main()
