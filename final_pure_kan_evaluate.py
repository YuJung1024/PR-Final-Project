"""For testing with 256×256 resized images, including image saving functionality."""
import argparse, csv, json, math, tarfile, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
from sice_paper_style_adapter import SICEPaperDataset
from train_paper_style_pure_kan_global_ab import GlobalExposureKAN, infer as kan_infer
from train_paper_style_pure_mlp_global_matched import FixedFeatureMLP, infer as mlp_infer

NAMES=('mlp','kan','ft')

def load_models(args, device):
    models={}; ckpts={}
    for name, path in [('mlp', args.mlp),('kan',args.kan),('ft',args.finetuned)]:
        p=Path(path)
        if not p.is_file(): raise FileNotFoundError(str(p))
        ck=torch.load(str(p),map_location='cpu')
        cfg=ck.get('config',{})
        if cfg.get('feature_variant','global') != 'global' or int(cfg.get('feature_count',15))!=15:
            raise ValueError('Wrong feature variant / feature count: '+str(p))
        if name=='mlp':
            m=FixedFeatureMLP(max_delta=float(cfg.get('max_delta',.8)))
            if int(cfg.get('hidden',271))!=271:raise ValueError('Unexpected MLP hidden')
        else:
            m=GlobalExposureKAN('global',grid=int(cfg.get('grid',12)),max_delta=float(cfg.get('max_delta',.8)))
            if int(cfg.get('hidden',19))!=19:raise ValueError('Unexpected KAN hidden')
        m.load_state_dict(ck['state_dict'],strict=True)
        models[name]=m.to(device).eval().requires_grad_(False)
        ckpts[name]={'path':str(p),'epoch':ck.get('epoch'),'parameters':sum(x.numel() for x in m.parameters()),'config':cfg}
    return models,ckpts

def pred_model(name,model,x,chunk):
    return (mlp_infer if name=='mlp' else kan_infer)(model,x,chunk)[0]

def scores(p,y):
    a=p.detach().float().clamp(0,1).cpu().numpy().transpose(1,2,0)
    b=y.detach().float().clamp(0,1).cpu().numpy().transpose(1,2,0)
    # mse255
    mse=float(np.mean(((a.astype(np.float64)-b.astype(np.float64))*255.)**2))

    # Compute the predicted image luminance (Y) using BT.709 coefficients
    lum_a=.2126*a[:,:,0]+.7152*a[:,:,1]+.0722*a[:,:,2]
    lum_b=.2126*b[:,:,0]+.7152*b[:,:,1]+.0722*b[:,:,2]
    return {'mse255':mse,'psnr':10*math.log10(65025/max(mse,1e-12)),
            'ssim':float(structural_similarity(a,b,data_range=1.,channel_axis=2)),
            'luma_mae255':float(np.abs(lum_a-lum_b).mean()*255)}

# Group the evaluation metrics by scene and then compute the scene-macro average
def macro(rows,name):
    byscene=defaultdict(list)
    for r in rows: byscene[r['scene_id']].append(r)
    d={'scenes':len(byscene),'exposures':len(rows)}
    for m in ('mse255','psnr','ssim','luma_mae255'):
        key=name+'_'+m
        d[m]=float(np.mean([np.mean([e[key] for e in rs]) for rs in byscene.values()]))
    return d

def manifest_info(root,split):
    with open(root/('m1_'+split+'.csv'),encoding='utf-8-sig',newline='') as f:
        manifest=list(csv.DictReader(f))
    gs=defaultdict(list)
    for i,r in enumerate(manifest):gs[r['scene_id']].append((i,float(r['median_luminance'])))
    groups={}
    for sid, items in gs.items():
        for rank,(i,_) in enumerate(sorted(items,key=lambda x:x[1])):
            groups[i]=('dark','medium','bright')[min(2,3*rank//len(items))]
    return manifest,groups,gs

def save_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def to_pil(t):
    a=(t.detach().float().clamp(0,1).cpu().numpy().transpose(1,2,0)*255).round().astype(np.uint8)
    return Image.fromarray(a,'RGB')

# Generate preview comparison images when save_previews=True
def do_evaluate(args,models,ckpts,device,split,save_previews=False):
    n=453 if split=='val' else 989
    sc=59 if split=='val' else 118
    # size = 256 x 256
    ds=SICEPaperDataset(args.root,args.manifest_dir,split,'single',256,True)
    manifest,groups,scene_list=manifest_info(Path(args.manifest_dir),split)
    if len(ds)!=n or len(manifest)!=n or len(scene_list)!=sc:
        raise ValueError('Unexpected split size for '+split)
    out=Path(args.out)
    if out.exists() or Path(args.archive).exists():raise FileExistsError('Refusing overwrite')
    out.mkdir(parents=True)
    # Preview selection fixed before examining model predictions; no cherry picking.
    chosen={}
    if save_previews:
        for sid in sorted(scene_list)[:args.preview_scenes]:
            picks=defaultdict(list)
            for i,_ in scene_list[sid]:picks[groups[i]].append(i)
            for group in ('dark','medium','bright'):
                if picks[group]:chosen[picks[group][len(picks[group])//2]]=(sid,group)
    rows=[]; files=[]
    with torch.inference_mode():
        for i in range(n):
            x,y,sid=ds[i]
            if str(sid)!=manifest[i]['scene_id']:
                raise RuntimeError('Manifest order differs at '+str(i))
            inputs=x.unsqueeze(0).to(device)
            r={'index':i,'scene_id':str(sid),'input_path':manifest[i]['input'],'exposure_group':groups[i]}
            preds={}
            for name,model in models.items():
                pred=pred_model(name,model,inputs,args.chunk)
                r.update({name+'_'+k:v for k,v in scores(pred,y).items()})
                if i in chosen:preds[name]=pred
            rows.append(r)
            if i in chosen:
                names=['Input','Ground Truth','Global MLP','Global KAN','Fine-tuned KAN']
                tensors=[x,y,preds['mlp'],preds['kan'],preds['ft']]
                tile=Image.new('RGB',(256*5,256+36),'white'); draw=ImageDraw.Draw(tile)
                for j,(nm,t) in enumerate(zip(names,tensors)):
                    tile.paste(to_pil(t),(j*256,36));draw.text((j*256+8,10),nm,fill='black')
                sid,group=chosen[i]
                fp=out/('preview_%02d_%s_%s.png'%(i,sid.replace('/','-'),group))
                tile.save(fp);files.append(fp)
            if (i+1)%100==0 or i+1==n:print(split.upper(),i+1,'/',n,flush=True)
    summary={'split':split,'protocol':'SICE scene-safe seed42, corrected orientation, 256x256; scene-macro',
             'warning':'Prior Test examples have been viewed. Do not use TEST for model selection.' if split=='test' else 'Validation previews predetermined by scene-ID ordering, not score.',
             'checkpoints':ckpts,'overall':{k:macro(rows,k) for k in NAMES},
             'groups':{g:{k:macro([r for r in rows if r['exposure_group']==g],k) for k in NAMES} for g in ('dark','medium','bright')},
             'preview_scenes':sorted(scene_list)[:args.preview_scenes] if save_previews else []}
    with (out/'summary.json').open('w',encoding='utf-8') as f:json.dump(summary,f,indent=2,ensure_ascii=False)
    save_csv(out/'per_exposure.csv',rows)
    scenes=[]
    for sid in sorted(scene_list):
        z=[r for r in rows if r['scene_id']==sid]
        r={'scene_id':sid,'exposures':len(z)}
        for name in NAMES:
            for met in ('mse255','psnr','ssim'):
                r[name+'_'+met]=float(np.mean([u[name+'_'+met] for u in z]))
        scenes.append(r)
    save_csv(out/'per_scene.csv',scenes)
    archive=Path(args.archive);archive.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(str(archive),'w:gz') as tf:
        for f in [out/'summary.json',out/'per_exposure.csv',out/'per_scene.csv']+files:tf.add(f,arcname=f.name)
    print('SUMMARY',json.dumps(summary['overall'],indent=2),flush=True)
    print('ARCHIVE',archive,flush=True)

def benchmark(args,models,ckpts,device):
    if device.type!='cuda':raise RuntimeError('Benchmark requires CUDA for comparable GPU measurements')
    torch.manual_seed(42); x=torch.rand(1,3,256,256,device=device)
    data={}; torch.cuda.synchronize()
    for name,model in models.items():
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for _ in range(args.warmup):pred_model(name,model,x,args.chunk)
            torch.cuda.synchronize(); vals=[]
            for _ in range(args.repeats):
                st=time.perf_counter();pred_model(name,model,x,args.chunk);torch.cuda.synchronize()
                vals.append((time.perf_counter()-st)*1000)
        data[name]={'params':ckpts[name]['parameters'],'mean_ms':float(np.mean(vals)),
                    'std_ms':float(np.std(vals)),'median_ms':float(np.median(vals)),
                    'peak_alloc_mib':float(torch.cuda.max_memory_allocated()/(1024**2))}
        print(name,data[name],flush=True)
    out=Path(args.out)
    if out.exists() or Path(args.archive).exists():raise FileExistsError('Refusing overwrite')
    out.mkdir(parents=True)
    payload={'protocol':'RTX GPU, batch=1, RGB256, FP32 forward including fixed feature extraction; excludes IO, no CUDA graph',
             'warmup':args.warmup,'repeats':args.repeats,'gpu':torch.cuda.get_device_name(device),'results':data}
    (out/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    archive=Path(args.archive);archive.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(str(archive),'w:gz') as tf:tf.add(out/'summary.json',arcname='summary.json')
    print('ARCHIVE',archive)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('preview','test','benchmark'),required=True)
    p.add_argument('--mlp',default='results/pure_mlp_global_matched_seed42/best.pth')
    p.add_argument('--kan',default='results/pure_kan_global_global_seed42/best.pth')
    p.add_argument('--finetuned',default='results/pure_kan_global_low_lr_seed42/best.pth')
    p.add_argument('--root',default='origin_SICE_dataset')
    p.add_argument('--manifest-dir',default='splits/sice_paper_style_seed42')
    p.add_argument('--out',default=None)
    p.add_argument('--archive',default=None)
    p.add_argument('--chunk',type=int,default=8192)
    p.add_argument('--preview-scenes',type=int,default=4)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--repeats',type=int,default=15)
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    if a.chunk<1 or a.preview_scenes<1 or a.repeats<1 or a.warmup<0:p.error('Invalid positive argument')
    if not Path('sice_paper_style_adapter.py').is_file() or 'Manually verified input/GT orientation mismatches' not in Path('sice_paper_style_adapter.py').read_text(encoding='utf-8'):
        p.error('Orientation-corrected adapter required')
    a.out=a.out or 'results/pure_final_'+a.mode+'_seed42'
    a.archive=a.archive or 'exports/pure_final_'+a.mode+'_seed42.tar.gz'
    device=torch.device(a.device)
    models,ckpts=load_models(a,device)
    if a.mode=='benchmark':benchmark(a,models,ckpts,device)
    else:do_evaluate(a,models,ckpts,device,'val' if a.mode=='preview' else 'test',a.mode=='preview')
if __name__=='__main__':main()
