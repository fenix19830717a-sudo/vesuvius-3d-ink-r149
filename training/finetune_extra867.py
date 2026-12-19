import sys,time,json,random
import numpy as np, torch, torch.nn.functional as F
torch.backends.cudnn.enabled=False; torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
sys.path.insert(0,'/home/kn/aitech/vesuvius_3d_ink/outputs/round149-20261219/submission_stage_20261219/vendor/villa/vesuvius/src')
from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.models.model import make_model
from vesuvius.ink_detection.models.checkpoint import load_model_state
import argparse
ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=42); args=ap.parse_args()
cfg=json.load(open('deploy_model_config.json')); model=make_model(InkConfig.from_mapping(cfg))
ck=torch.load('<R149_ROOT>/run_1k_dice1/ckpt_000250.pth',map_location='cpu',weights_only=False)
load_model_state(model,ck['model']); model.cuda().train(); model.requires_grad_(True)
tload=time.time()
z1=np.load('<CACHE>/extra_cached528.npz'); i1=z1['images']; l1=z1['labels']; s1=z1['sup']; m1=json.load(open('<CACHE>/extra_cached528_meta.json'))
z2=np.load('<CACHE>/extra_cached_new339.npz'); i2=z2['images']; l2=z2['labels']; s2=z2['sup']; m2=json.load(open('<CACHE>/extra_cached_new339_meta.json'))
print('loaded',i1.shape,i2.shape,round(time.time()-tload,1),flush=True)
sets=[(i1,l1,s1,m1),(i2,l2,s2,m2)]
byseg={}
for si,(_,_,_,meta) in enumerate(sets):
 for i,m in enumerate(meta): byseg.setdefault(m['segment'],[]).append((si,i))
segs=list(byseg)
print('total',sum(len(v) for v in byseg.values()),'segs',[(s,len(v)) for s,v in byseg.items()],flush=True)
opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=5e-5,momentum=0.9,weight_decay=1e-4)
rng=random.Random(args.seed); t0=time.time()
for step in range(1,501):
 seg=rng.choice(segs); si,i=rng.choice(byseg[seg]); im,la,su=sets[si][:3]
 x=torch.from_numpy(im[i])[None,None].cuda(); y=torch.from_numpy(la[i])[None,None].float().cuda(); m=torch.from_numpy(su[i])[None,None].float().cuda()
 if rng.random()<0.5: x=torch.flip(x,[3]); y=torch.flip(y,[3]); m=torch.flip(m,[3])
 if rng.random()<0.5: x=torch.flip(x,[4]); y=torch.flip(y,[4]); m=torch.flip(m,[4])
 opt.zero_grad(); out=model(x); out=out['ink'] if isinstance(out,dict) else out
 bce=F.binary_cross_entropy_with_logits(out,y,reduction='none'); ce=(bce*m).sum()/m.sum().clamp(min=1e-8)
 p=torch.sigmoid(out); inter=(p*y*m).sum(); denom=(p*m).sum()+(y*m).sum()+1e-6; dice=1-2*inter/denom; loss=ce+dice
 loss.backward(); opt.step()
 if step%50==0: print('step',step,'loss',round(float(loss.detach()),4),'sec',round(time.time()-t0,1),flush=True)
 if step in (250,500): torch.save({'model':model.state_dict()},f'<OUT>/extra867_ft_s{args.seed}_{step}.pth'); print('SAVED',step,flush=True)
print('DONE_EXTRA867',flush=True)
