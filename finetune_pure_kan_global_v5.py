"""finetune KAN model using smaller learning rate"""
import argparse
import csv
import json
import math
import random
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sice_paper_style_adapter import SICEPaperDataset
from train_paper_style_pure_kan_global_ab import GlobalExposureKAN, sample_pixels, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-checkpoint', default='results/pure_kan_global_global_seed42/best.pth')
    p.add_argument('--out', default='results/pure_kan_global_low_lr_seed42')
    p.add_argument('--archive', default='exports/pure_kan_global_low_lr_seed42_report.tar.gz')
    p.add_argument('--root', default='origin_SICE_dataset')
    p.add_argument('--manifest-dir', default='splits/sice_paper_style_seed42')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--max-train-batches', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--pixels-per-image', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--chunk', type=int, default=8192)
    p.add_argument('--baseline-tolerance', type=float, default=2.0,
                   help='Max permissible difference from V5 validation MSE255 at epoch 0')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()

    if min(a.epochs, a.batch_size, a.pixels_per_image, a.patience, a.chunk) < 1 or a.lr <= 0:
        p.error('Invalid non-positive training argument')
    if a.max_train_batches < 0:
        p.error('--max-train-batches must be >= 0')
    source = Path(a.init_checkpoint).resolve()
    out = Path(a.out)
    archive = Path(a.archive)
    if not source.is_file():
        p.error('Missing checkpoint: {}'.format(source))
    if out.exists() or archive.exists():
        p.error('Refusing overwrite; choose new --out and --archive')
    adapter = Path('sice_paper_style_adapter.py')
    if not adapter.is_file() or 'Manually verified input/GT orientation mismatches' not in adapter.read_text(encoding='utf8'):
        p.error('Orientation-corrected SICE adapter is required')

    ckpt = torch.load(str(source), map_location='cpu')
    cfg = ckpt.get('config', {})
    if not isinstance(cfg, dict) or cfg.get('feature_variant') != 'global':
        p.error('Expected Global V5 checkpoint (feature_variant=global), got {}'.format(cfg))
    if int(cfg.get('feature_count', -1)) != 15 or int(cfg.get('hidden', -1)) != 19:
        p.error('Expected 15 features / hidden 19: {}'.format(cfg))
    grid = int(cfg.get('grid', -1))
    max_delta = float(cfg.get('max_delta', -1.0))
    if grid != 12 or not math.isclose(max_delta, .8, abs_tol=1e-7):
        p.error('Expected grid 12 / max_delta 0.8: {}'.format(cfg))

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    device = torch.device(a.device)
    model = GlobalExposureKAN('global', grid=grid, max_delta=max_delta).to(device)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    params = sum(p_.numel() for p_ in model.parameters())
    if params != 5152:
        raise RuntimeError('Unexpected model size: {}'.format(params))

    val_ds = SICEPaperDataset(a.root, a.manifest_dir, 'val', 'single', 256, True)
    train_ds = SICEPaperDataset(a.root, a.manifest_dir, 'train', 'single', 256, True)
    if len(val_ds) != 453 or len(train_ds) != 3358:
        raise RuntimeError('Unexpected train/val sizes {} / {}'.format(len(train_ds), len(val_ds)))

    # Do not create output until the epoch-0 baseline is checked.
    start_val = evaluate(model, val_ds, device, a.chunk)
    print('EPOCH 0', json.dumps(start_val), flush=True)
    expected = 665.26
    if abs(start_val['mse255_scene_macro'] - expected) > a.baseline_tolerance:
        raise RuntimeError('Epoch 0 MSE255 {:.4f} differs from expected {:.2f}; check preprocessing/checkpoint'.format(
            start_val['mse255_scene_macro'], expected))

    out.mkdir(parents=True, exist_ok=False)
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Ensure a best checkpoint always exists, even if no later epoch improves.
    shutil.copy2(str(source), str(out / 'best.pth'))
    loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(a.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    fields = ['epoch', 'train_loss', 'train_batches', 'val_mse255_scene_macro',
              'val_psnr_scene_macro', 'elapsed_seconds']
    history = [dict(epoch=0, train_loss='', train_batches=0,
                    val_mse255_scene_macro=start_val['mse255_scene_macro'],
                    val_psnr_scene_macro=start_val['psnr_scene_macro'], elapsed_seconds=0)]
    best = start_val['mse255_scene_macro']
    best_psnr = start_val['psnr_scene_macro']
    best_epoch = 0
    bad = 0
    tic = time.monotonic()

    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        batches = 0
        for bi, (x, gt, _) in enumerate(loader):
            if a.max_train_batches and bi >= a.max_train_batches:
                break
            x = x.to(device)
            gt = gt.to(device)
            ff, px, target = sample_pixels(model, x, gt, a.pixels_per_image)
            pred = model.forward_pixels(ff, px)
            loss = F.smooth_l1_loss(pred, target, beta=.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item()
            batches += 1

        val = evaluate(model, val_ds, device, a.chunk)
        row = dict(epoch=epoch, train_loss=total / max(1, batches), train_batches=batches,
                   val_mse255_scene_macro=val['mse255_scene_macro'],
                   val_psnr_scene_macro=val['psnr_scene_macro'],
                   elapsed_seconds=round(time.monotonic() - tic, 2))
        history.append(row)
        with (out / 'history.csv').open('w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(history)
        print('EPOCH', epoch, json.dumps(row), flush=True)

        if val['mse255_scene_macro'] < best - 1e-4:
            best = val['mse255_scene_macro']
            best_psnr = val['psnr_scene_macro']
            best_epoch = epoch
            bad = 0
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch,
                        'config': {'hidden': 19, 'grid': grid, 'max_delta': max_delta,
                                   'feature_variant': 'global', 'feature_count': 15},
                        'source_checkpoint': str(source),
                        'optimizer_reset': True,
                        'fine_tune_epoch': epoch}, out / 'best.pth')
            print('NEW BEST', best, flush=True)
        else:
            bad += 1
            if bad >= a.patience:
                print('EARLY STOP', flush=True)
                break

    summary = {
        'model': 'V5 Global Pure KAN (15 features, hidden19, 5152 parameters)',
        'source_checkpoint': str(source), 'source_epoch': ckpt.get('epoch'),
        'optimization': 'weight initialization + fresh AdamW (not optimizer-state resume)',
        'validation_selection': '59 scenes / 453 exposures, scene macro MSE255',
        'baseline_epoch0': start_val, 'best_epoch': best_epoch,
        'best_val_scene_mse255': best, 'best_val_scene_psnr': best_psnr,
        'mse_reduction_percent': 100 * (start_val['mse255_scene_macro'] - best) / start_val['mse255_scene_macro'],
        'new_best_saved': best_epoch > 0,
        'parameters': params, 'history': history, 'arguments': vars(a),
        'original_checkpoint_untouched': True,
        'test_data_used': False,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    with tarfile.open(str(archive), 'w:gz') as t:
        t.add(str(out / 'summary.json'), arcname='summary.json')
        t.add(str(out / 'history.csv'), arcname='history.csv')
    print('SUMMARY', json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print('REPORT', archive, flush=True)
    print('BEST CHECKPOINT', out / 'best.pth', flush=True)

if __name__ == '__main__':
    main()
