#!/usr/bin/env python3
"""Strip training-only geometry auxiliary head from a geoaux checkpoint."""
import argparse, json
from pathlib import Path
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input'); ap.add_argument('output')
    args = ap.parse_args()
    ck = torch.load(args.input, map_location='cpu', weights_only=False)
    sd = ck.get('model') if isinstance(ck, dict) and 'model' in ck else ck
    keep = {k: v for k, v in sd.items() if not k.startswith('task_heads.surface.')}
    dropped = sorted(set(sd) - set(keep))
    out = {'model': keep, 'source_checkpoint': str(Path(args.input).resolve()),
           'source_step': ck.get('step') if isinstance(ck, dict) else None,
           'dropped_aux_keys': dropped,
           'note': 'ink-only state dict; geometry auxiliary head stripped for inference/deployment'}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    # verify strict load in single-head model
    import sys
    sys.path.insert(0, '<VESUVIUS_ROOT>/release/vesuvius_3d_ink/vendor/villa/vesuvius/src')
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    cfg = json.loads((Path(__file__).resolve().parent / 'pure_ct_finetune.json').read_text())
    m = make_model(InkConfig.from_mapping(cfg))
    missing, unexpected = m.load_state_dict(keep, strict=False)
    print(f'EXPORTED {args.output} kept={len(keep)} dropped={dropped} missing={len(missing)} unexpected={len(unexpected)}')
    assert not missing and not unexpected, (missing[:5], unexpected[:5])

if __name__ == '__main__':
    main()
