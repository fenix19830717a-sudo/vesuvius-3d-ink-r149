# Weight Hosting Note

The candidate full checkpoint (778 MiB, SHA256 `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`)
is not yet in this repository (GitHub single-file limit). Model-only extract (389 MB FP32; same model
state dict; SHA256 `e3e053c84b9778520d57dc7167b687bee840615db2d1e1deefd7a7e31f2c4929`) can be produced
with:

```python
import torch
ck = torch.load('candidate_model.pth', map_location='cpu', weights_only=False)
torch.save({'model': ck['model']}, 'candidate_model_model_only.pt')
```

Then run `candidate_infer.py --weights candidate_model_model_only.pt` (it extracts `payload['model']`).
Public hosting via Git LFS / release is an open item before the official deadline; local frozen package
holds the full checkpoint.
