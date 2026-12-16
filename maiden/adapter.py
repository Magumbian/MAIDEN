import os,json,math,sys
from pathlib import Path
from maiden import train_joint as t
import torch
from maiden.model import configure_film
from maiden.eval_sr2d_sinc_adapter import native_runner,preupsampling_runner

def restore(path,device):
    c=torch.load(path,map_location='cpu',weights_only=True)
    a=c['args']
    pix=a.get('subpixel',False)
    if pix:
        grids=t.ROBUST_AUDIO_GRIDS if a.get('rate_aug') else t.SUBPIXEL_AUDIO_SCALES
        model=t.SubpixelSR2D(a['width'],a['n_res'],grids)
    else:
        model=t.UnifiedSR2D(a['width'],a['n_res'])
    configure_film(model,a.get('film_conditioning','full'))
    model.load_state_dict(c['model'])
    print(path,c['prim'],c['g'],flush=True)
    return model.to(device).eval(),pix,c

def load(device):
    m,pix,_=restore(os.environ['SR_CHECKPOINT'],device)
    return (native_runner if pix else preupsampling_runner)(m,device)

if __name__=='__main__':
    dev='cuda'
    path=os.environ['SR_CHECKPOINT']
    model,pix,c=restore(path,dev)
    counts=dict(Set5=5,Set14=14,BSD100=100,Urban100=100,DIV2K_valid=100)
    r=t.T.evaluate(model,dev,list(counts),Path.home()/'datasets/SRbench',native=pix)
    assert {k:v['n'] for k,v in r.items()}=={f'{k}_x{s}':n for k,n in counts.items() for s in (2,3,4)}
    assert all(math.isfinite(v[k]) for v in r.values() for k in ('psnr','ssim'))
    with open(sys.argv[1],'x') as out:
        json.dump(dict(ckpt=path,prim=c['prim'],result=r),out,indent=1)
    print(t.T.fmt(r))
