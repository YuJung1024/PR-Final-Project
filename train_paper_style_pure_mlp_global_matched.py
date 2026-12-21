"""Two-layer MLP architecture with a parameter count matching the KAN model."""
import argparse
import csv
import json
import math
import random
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sice_paper_style_adapter import SICEPaperDataset
from train_paper_style_pure_kan_global_ab import make_features as global_kan_features

## feature extractor (get original 11 features)
def make_features(x, variant):
    return global_kan_features(x, "global")


class FixedFeatureMLP(nn.Module):
    def __init__(self, variant='global', grid=12, max_delta=.80):
        super().__init__()
        self.variant = 'global'
        self.first = nn.Linear(15, 271)
        self.second = nn.Linear(271, 3)
        # Match the Pure KAN initialization of a zero residual output
        nn.init.zeros_(self.second.weight)
        nn.init.zeros_(self.second.bias)
        self.max_delta = max_delta
        self.feature_count = 15
        self.hidden = 271

    def forward_pixels(self, feat, pixels):
        h = torch.sigmoid(self.first(feat) * 4.)
        residual = self.max_delta * torch.tanh(self.second(h))
        return (pixels + residual).clamp(0, 1)


def infer(model, x, chunk):
    feat = make_features(x, model.variant)
    pixels = x.permute(0, 2, 3, 1).reshape(-1, 3)
    ff = feat.permute(0, 2, 3, 1).reshape(-1, model.feature_count)
    outs = []
    for start in range(0, pixels.shape[0], chunk):
        outs.append(model.forward_pixels(ff[start:start + chunk], pixels[start:start + chunk]))
    b, _, h, w = x.shape
    return torch.cat(outs, dim=0).reshape(b, h, w, 3).permute(0, 3, 1, 2)


def sample_pixels(model, x, gt, count):
    feat = make_features(x, model.variant)
    b, _, h, w = feat.shape
    idx = torch.randint(h * w, (b, count), device=x.device)
    f = feat.flatten(2).transpose(1, 2)
    xx = x.flatten(2).transpose(1, 2)
    yy = gt.flatten(2).transpose(1, 2)
    ff = f.gather(1, idx[..., None].expand(-1, -1, model.feature_count)).reshape(-1, model.feature_count)
    px = xx.gather(1, idx[..., None].expand(-1, -1, 3)).reshape(-1, 3)
    target = yy.gather(1, idx[..., None].expand(-1, -1, 3)).reshape(-1, 3)
    return ff, px, target


def evaluate(model, ds, device, chunk):
    model.eval()
    scene = defaultdict(list)
    with torch.inference_mode():
        for i in range(len(ds)):
            x, gt, sid = ds[i]
            pred = infer(model, x.unsqueeze(0).to(device), chunk)[0]
            mse = float(((pred - gt.to(device)) * 255).square().mean())
            psnr = 10 * math.log10(65025 / max(mse, 1e-12))
            scene[str(sid)].append((mse, psnr))
    if len(scene) != 59 or sum(map(len, scene.values())) != 453:
        raise RuntimeError('Expected 453 val exposures over 59 scenes')
    return {'mse255_scene_macro': float(np.mean([np.mean([v[0] for v in rows]) for rows in scene.values()])),
            'psnr_scene_macro': float(np.mean([np.mean([v[1] for v in rows]) for rows in scene.values()])),
            'scenes': 59, 'exposures': 453}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant', default='global', choices=['global'])
    ap.add_argument('--root', default='origin_SICE_dataset')
    ap.add_argument('--manifest-dir', default='splits/sice_paper_style_seed42')
    ap.add_argument('--out', default=None)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--pixels-per-image', type=int, default=1024)
    ap.add_argument('--max-train-batches', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--max-delta', type=float, default=.80)
    ap.add_argument('--grid', type=int, default=12)
    ap.add_argument('--chunk', type=int, default=8192)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.pixels_per_image < 1 or a.patience < 1 or a.chunk < 1:
        ap.error('epochs, batch-size, pixels-per-image, patience, and chunk must be positive')
    if a.max_train_batches < 0 or not (0 < a.max_delta <= 1) or a.grid < 2:
        ap.error('Invalid max-train-batches, max-delta, or grid')
    adapter = Path('sice_paper_style_adapter.py')
    if not adapter.exists() or 'Manually verified input/GT orientation mismatches' not in adapter.read_text(encoding='utf8'):
        ap.error('Orientation-corrected adapter required')
    base_file = Path('train_paper_style_pure_kan_global_ab.py')
    if not base_file.exists():
        ap.error('Missing train_paper_style_pure_kan_range.py in working directory')
    out = Path(a.out or 'results/pure_mlp_global_matched_seed42')
    archive = Path('exports') / (out.name + '_report.tar.gz')
    if out.exists() or archive.exists():
        ap.error('Refusing overwrite: {} / {}'.format(out, archive))
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = torch.device(a.device)
    model = FixedFeatureMLP(max_delta=a.max_delta).to(device)
    params = sum(p.numel() for p in model.parameters())
    expected = 5152
    if params != expected:
        raise RuntimeError('Unexpected parameter count {} (expected {})'.format(params, expected))
    train_ds = SICEPaperDataset(a.root, a.manifest_dir, 'train', 'single', 256, True)
    val_ds = SICEPaperDataset(a.root, a.manifest_dir, 'val', 'single', 256, True)
    if len(train_ds) != 3358 or len(val_ds) != 453:
        raise RuntimeError('Unexpected train/val length: {} / {}'.format(len(train_ds), len(val_ds)))
    out.mkdir(parents=True)
    loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(a.seed))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    tic = time.monotonic()
    initial = evaluate(model, val_ds, device, a.chunk)
    print('BASELINE epoch0:', json.dumps(initial), 'params:', params, flush=True)
    history = [{'epoch': 0, 'train_loss': '', 'train_batches': 0,
                'val_scene_mse255': initial['mse255_scene_macro'],
                'val_scene_psnr': initial['psnr_scene_macro'], 'elapsed_seconds': 0}]
    best = initial['mse255_scene_macro']; best_epoch = 0; bad = 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.; count = 0
        for i, (x, gt, _) in enumerate(loader):
            if a.max_train_batches and i >= a.max_train_batches:
                break
            x = x.to(device); gt = gt.to(device)
            feat, px, target = sample_pixels(model, x, gt, a.pixels_per_image)
            pred = model.forward_pixels(feat, px)
            loss = F.smooth_l1_loss(pred, target, beta=.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.detach().item(); count += 1
        val = evaluate(model, val_ds, device, a.chunk)
        rec = {'epoch': epoch, 'train_loss': total / max(1, count), 'train_batches': count,
               'val_scene_mse255': val['mse255_scene_macro'],
               'val_scene_psnr': val['psnr_scene_macro'],
               'elapsed_seconds': round(time.monotonic() - tic, 1)}
        history.append(rec)
        with (out / 'history.csv').open('w', newline='', encoding='utf8') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rec))
            writer.writeheader(); writer.writerows(history)
        print('EPOCH', epoch, json.dumps(rec), flush=True)
        if val['mse255_scene_macro'] < best - 1e-4:
            best = val['mse255_scene_macro']; best_epoch = epoch; bad = 0
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch,
                        'config': {'hidden': model.hidden, 'grid': a.grid, 'max_delta': a.max_delta,
                                   'feature_variant': a.variant, 'feature_count': model.feature_count, 'architecture': 'linear_mlp'},
                        'optimizer_reset': False}, out / 'best.pth')
        else:
            bad += 1
            if bad >= a.patience:
                print('EARLY STOP', flush=True)
                break
    summary = {'variant': a.variant, 'feature_count': model.feature_count,
               'hidden': model.hidden, 'grid': a.grid, 'max_delta': a.max_delta,
               'parameters': params, 'train_total': len(train_ds), 'val_total': len(val_ds),
               'validation_selection': 'full 453, scene macro MSE255',
               'initial_full_val': initial, 'best_epoch': best_epoch,
               'best_val_scene_mse255': best,
               'best_val_scene_psnr': next(r['val_scene_psnr'] for r in history if r['epoch'] == best_epoch),
               'elapsed_seconds': round(time.monotonic() - tic, 1), 'config': vars(a),
               'note': 'MLP control, 5152 parameters, same 15 fixed GLOBAL exposure features as V5 KAN; from scratch, full validation, no Test used. Compare with V5 Global KAN.'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'w:gz') as tf:
        tf.add(out / 'summary.json', arcname='summary.json')
        tf.add(out / 'history.csv', arcname='history.csv')
    print('SUMMARY', json.dumps(summary, indent=2), flush=True)
    print('CREATED', archive, flush=True)

if __name__ == '__main__':
    main()
