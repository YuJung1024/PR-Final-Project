"""
Definition of the cubic B-spline layer and the 11-D feature representation
used in the early version.
"""
import argparse
import csv
import json
import math
import random
import tarfile
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from sice_paper_style_adapter import SICEPaperDataset, read_csv


class CubicSplineKANLayer(nn.Module):
    """Channel-wise sum of uniform cubic B-splines, no convolution or linear layer."""
    def __init__(self, in_dim, out_dim, grid=12, initial_std=.015, zero=False):
        super().__init__()
        self.in_dim=in_dim; self.out_dim=out_dim; self.grid=grid
        self.coeff=nn.Parameter(torch.randn(in_dim,grid+3,out_dim)*initial_std)
        self.bias=nn.Parameter(torch.zeros(out_dim))
        if zero: nn.init.zeros_(self.coeff)

    def forward(self,x):
        # x: [N, in_dim], features all in [0,1]
        n,d=x.shape
        z=x.clamp(0,1-1e-6)*self.grid
        cell=torch.floor(z).long()
        t=z-cell
        b=torch.stack(((1-t)**3/6,
                       (3*t**3-6*t**2+4)/6,
                       (-3*t**3+3*t**2+3*t+1)/6,
                       t**3/6),dim=-1)
        idx=cell.unsqueeze(-1)+torch.arange(4,device=x.device).view(1,1,4)
        dim=torch.arange(d,device=x.device).view(1,d,1)
        sampled=self.coeff[dim,idx]   # [N,D,4,O]
        return (sampled*b.unsqueeze(-1)).sum(dim=(1,2))+self.bias


class PureKAN(nn.Module):
    def __init__(self,hidden=24,grid=12,max_delta=.35):
        super().__init__()
        self.first=CubicSplineKANLayer(11,hidden,grid)
        self.second=CubicSplineKANLayer(hidden,3,grid,zero=True)
        self.max_delta=max_delta

    def forward_pixels(self,feat,pix):
        hidden=torch.sigmoid(self.first(feat)*4.)
        offset=self.max_delta*torch.tanh(self.second(hidden))
        return (pix+offset).clamp(0,1)


def features(x):
    """Fixed nonlearned 11-channel features."""
    b,c,h,w=x.shape
    y=(x[:,0:1]*.2126+x[:,1:2]*.7152+x[:,2:3]*.0722)
    a5=F.avg_pool2d(y,5,1,2)
    a21=F.avg_pool2d(y,21,1,10)
    # 8x8 spatial mean approximations, no learned weights.
    a8=F.interpolate(F.adaptive_avg_pool2d(y,(8,8)),size=(h,w),mode='bilinear',align_corners=False)
    contrast=((y-a21)*.5+.5).clamp(0,1)
    saturation=x.amax(dim=1,keepdim=True)-x.amin(dim=1,keepdim=True)
    coordx=torch.linspace(0,1,w,device=x.device,dtype=x.dtype).view(1,1,1,w).expand(b,1,h,w)
    coordy=torch.linspace(0,1,h,device=x.device,dtype=x.dtype).view(1,1,h,1).expand(b,1,h,w)
    return torch.cat((x,y,a5,a21,a8,contrast,saturation,coordx,coordy),dim=1)


def infer(model,x,chunk):
    feat=features(x)
    pixels=x.permute(0,2,3,1).reshape(-1,3)
    flat=feat.permute(0,2,3,1).reshape(-1,11)
    output=[]
    for st in range(0,len(pixels),chunk):
        output.append(model.forward_pixels(flat[st:st+chunk],pixels[st:st+chunk]))
    return torch.cat(output,dim=0).view(x.shape[0],x.shape[2],x.shape[3],3).permute(0,3,1,2)

# sample only use in training process
def sample_pixels(x,gt,n):
    feat=features(x)
    b,_,h,w=feat.shape
    # Independent random pixel indices per image. No image resizing for training.
    idx=torch.randint(0,h*w,(b,n),device=x.device)
    f=feat.flatten(2).transpose(1,2)
    xx=x.flatten(2).transpose(1,2)
    yy=gt.flatten(2).transpose(1,2)
    f=torch.gather(f,1,idx[...,None].expand(-1,-1,11)).reshape(-1,11)
    xx=torch.gather(xx,1,idx[...,None].expand(-1,-1,3)).reshape(-1,3)
    yy=torch.gather(yy,1,idx[...,None].expand(-1,-1,3)).reshape(-1,3)
    return f,xx,yy


def fixed_validation_indices(root,manifest,ds):
    triples=read_csv(Path(manifest)/'quality_val.csv')
    if len(triples)!=59: raise RuntimeError('Expected 59 validation scenes')
    lookup={r['input']:i for i,r in enumerate(ds.rows)}
    indices=[]
    for r in triples:
        medium=r['medium']
        if medium not in lookup: raise RuntimeError('Missing medium exposure: '+medium)
        indices.append(lookup[medium])
    return indices


def evaluate(model,ds,indices,device,chunk):
    model.eval();rs=[]
    with torch.inference_mode():
        for i in indices:
            x,gt,sid=ds[i]
            x=x[None].to(device);gt=gt[None].to(device)
            pred=infer(model,x,chunk)
            v=((pred-gt)*255).square().mean().item()
            rs.append({'scene_id':sid,'mse255':float(v),'psnr':10*math.log10(65025/max(v,1e-12))})
    return {'mse255_scene_macro':float(np.mean([r['mse255'] for r in rs])),
            'psnr_scene_macro':float(np.mean([r['psnr'] for r in rs])),
            'scenes':len(rs)}


def evaluate_identity(ds,indices):
    results=[]
    for i in indices:
        x,gt,_=ds[i]
        m=float(((x-gt)*255).square().mean())
        results.append((m,10*math.log10(65025/max(m,1e-12))))
    return {'mse255_scene_macro':float(np.mean([z[0] for z in results])),
            'psnr_scene_macro':float(np.mean([z[1] for z in results])),
            'scenes':len(results)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',default='origin_SICE_dataset')
    ap.add_argument('--manifest-dir',default='splits/sice_paper_style_seed42')
    ap.add_argument('--out',default='results/paper_style_pure_kan_seed42')
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--pixels-per-image',type=int,default=1024)
    ap.add_argument('--max-train-batches',type=int,default=60,help='0=all batches, 60=short exploration')
    ap.add_argument('--max-val-scenes',type=int,default=59,help='1..59, fixed medium exposure per scene')
    ap.add_argument('--hidden',type=int,default=24)
    ap.add_argument('--grid',type=int,default=12)
    ap.add_argument('--image-size',type=int,default=256)
    ap.add_argument('--chunk',type=int,default=8192)
    ap.add_argument('--max-delta',type=float,default=0.35,help='Maximum absolute RGB residual per channel; 0.35 is original baseline')
    ap.add_argument('--lr',type=float,default=0.001)
    ap.add_argument('--patience',type=int,default=2)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--eval-only',action='store_true',help='Evaluate stored best.pth on all 59 validation medium exposures')
    a=ap.parse_args()
    if not (1<=a.max_val_scenes<=59):ap.error('max-val-scenes must be 1..59')
    if not (0 < a.max_delta <= 1.0):ap.error('--max-delta must be in (0,1]')
    if a.image_size!=256:ap.error('Use 256 for comparable data preprocessing')
    if 'Manually verified input/GT orientation mismatches' not in Path('sice_paper_style_adapter.py').read_text():
        ap.error('Orientation correction not found in Dataset Adapter')
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
    device=torch.device(a.device)
    model=PureKAN(a.hidden,a.grid,max_delta=a.max_delta).to(device)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('KAN-only trainable parameters:',trainable, 'No Conv2d, Linear or pretrained backbone.',flush=True)
    output=Path(a.out)
    if output.exists() and not a.eval_only:ap.error('Refusing to overwrite: '+str(output))
    valds=SICEPaperDataset(a.root,a.manifest_dir,'val','single',a.image_size,True)
    if len(valds)!=453:raise RuntimeError('Unexpected validation count')
    idx=fixed_validation_indices(a.root,a.manifest_dir,valds)[:a.max_val_scenes]
    output.mkdir(parents=True,exist_ok=True)
    if a.eval_only:
        ck=output/'best.pth'
        if not ck.is_file():ap.error('Missing trained checkpoint: '+str(ck))
        model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict'])
        record=evaluate(model,valds,fixed_validation_indices(a.root,a.manifest_dir,valds),device,a.chunk)
        (output/'eval_all_59_medium.json').write_text(json.dumps(record,indent=2)+'\n')
        print('ALL 59 MEDIUM EVAL:',json.dumps(record),flush=True)
        return
    trainds=SICEPaperDataset(a.root,a.manifest_dir,'train','single',a.image_size,True)
    if len(trainds)!=3358:raise RuntimeError('Unexpected train count')
    dl=DataLoader(trainds,batch_size=a.batch_size,shuffle=True,num_workers=0,
                  generator=torch.Generator().manual_seed(a.seed))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5)
    baseline=evaluate_identity(valds,idx)
    print('IDENTITY (input as output) validation:',baseline,flush=True)
    history=[];best=float('inf');best_epoch=0;bad=0
    tic=time.monotonic()
    for epoch in range(1,a.epochs+1):
        model.train();total=0.;n=0
        for bi,(x,gt,_) in enumerate(dl):
            if a.max_train_batches and bi>=a.max_train_batches:break
            x=x.to(device);gt=gt.to(device)
            feat,pix,target=sample_pixels(x,gt,a.pixels_per_image)
            pred=model.forward_pixels(feat,pix)
            loss=F.smooth_l1_loss(pred,target,beta=.05)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step();total+=float(loss.detach());n+=1
        val=evaluate(model,valds,idx,device,a.chunk)
        record={'epoch':epoch,'train_loss':total/max(n,1),'train_batches':n,
                'val_mse255_medium':val['mse255_scene_macro'], 'val_psnr_medium':val['psnr_scene_macro'],
                'seconds_elapsed':round(time.monotonic()-tic,2)}
        history.append(record)
        with (output/'history.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(record));w.writeheader();w.writerows(history)
        print('EPOCH',epoch, json.dumps(record),flush=True)
        if val['mse255_scene_macro'] < best-1e-5:
            best=val['mse255_scene_macro'];best_epoch=epoch;bad=0
            torch.save({'state_dict':model.state_dict(),'epoch':epoch,'config':vars(a)},output/'best.pth')
        else:
            bad+=1
            if bad>=a.patience:
                print('EARLY STOP',flush=True);break
    report={'type':'KAN-only fixed feature RGB mapping','note':'No trainable CNN and no pretrained checkpoint. Not a parameter-matched whole-network comparison to Hybrid.',
            'train_samples_total':len(trainds),'val_total':len(valds),'val_exposure_selection':'fixed medium, 1 per scene',
            'val_scenes_evaluated':len(idx),'trainable_parameters':trainable,'identity_baseline':baseline,
            'best_epoch':best_epoch,'best_val_mse255_medium':best,'training_mode':'exploratory limited batches' if a.max_train_batches else 'all train batches',
            'elapsed_seconds':round(time.monotonic()-tic,2),'config':vars(a)}
    (output/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    archive=Path('exports')/(output.name+'_report.tar.gz')
    if archive.exists(): raise RuntimeError('Refusing to overwrite report: '+str(archive))
    archive.parent.mkdir(exist_ok=True)
    with tarfile.open(archive,'w:gz') as tar:
        for name in ('summary.json','history.csv'):
            tar.add(output/name,arcname=str(output/name))
    print('SUMMARY',json.dumps(report,indent=2),flush=True)
    print('CREATED',archive,flush=True)

if __name__=='__main__':main()
