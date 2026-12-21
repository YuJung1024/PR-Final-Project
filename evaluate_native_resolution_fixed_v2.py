"""
Testing at the original image resolution.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from final_pure_kan_evaluate import load_models, scores
from train_paper_style_pure_kan_range import features as base_features

CW_SCENES = {'127', '169', '193', '194', '195', '208'}
CCW_SCENES = {'212'}
METRICS = ('mse255', 'psnr', 'ssim', 'luma_mae255')
FIELDS = ['scene_id', 'input', 'gt', 'height', 'width'] + [
    '{}_{}'.format(n, m) for n in ('mlp', 'kan', 'ft') for m in METRICS
]


def load_rgb(root, rel, max_side):
    path = Path(root) / rel
    with Image.open(str(path)) as im:
        im = im.convert('RGB')
        # Same input-only orientation corrections as the training adapter.
        parts = Path(rel).parts
        if len(parts) >= 3 and parts[0] == 'Dataset_Part2' and parts[1] != 'Label':
            if parts[1] in CW_SCENES:
                im = im.transpose(Image.Transpose.ROTATE_270 if hasattr(Image, 'Transpose') else Image.ROTATE_270)
            elif parts[1] in CCW_SCENES:
                im = im.transpose(Image.Transpose.ROTATE_90 if hasattr(Image, 'Transpose') else Image.ROTATE_90)
        if max_side > 0 and max(im.size) > max_side:
            scale = max_side / float(max(im.size))
            size = tuple(max(1, int(round(s * scale))) for s in im.size)
            mode = Image.Resampling.BICUBIC if hasattr(Image, 'Resampling') else Image.BICUBIC
            im = im.resize(size, mode)
        array = np.asarray(im, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def make_features_safe(x_cpu):
    """x_cpu: [1,3,H,W] on CPU; output [1,15,H,W] on CPU.

    Matches global KAN feature definitions. NumPy uses all input pixels,
    with no extra resampling or approximation for quantile features.
    """
    base = base_features(x_cpu)
    y = (0.2126 * x_cpu[:, 0:1] +
         0.7152 * x_cpu[:, 1:2] +
         0.0722 * x_cpu[:, 2:3])
    flat = y.flatten(1)
    avg = flat.mean(dim=1)
    std = flat.std(dim=1, unbiased=False)
    percentiles = np.quantile(flat.numpy(), [0.10, 0.90], axis=1)
    q = torch.from_numpy(percentiles.copy()).to(dtype=x_cpu.dtype)
    b, _, h, w = y.shape
    globals_ = torch.stack((avg, std, q[0], q[1]), dim=1).clamp(0, 1)
    broadcast = globals_[:, :, None, None].expand(b, 4, h, w)
    return torch.cat((base, broadcast), dim=1)


def infer_from_features(model, x_cpu, feature_cpu, device, chunk):
    """Move only feature/pixel chunks to CUDA, return full prediction on CPU."""
    _, _, height, width = x_cpu.shape
    total = height * width
    output = torch.empty((total, 3), dtype=torch.float32, device='cpu')
    # Avoid materializing a second huge [H*W,15] tensor.
    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        idx = torch.arange(start, stop, dtype=torch.long)
        rows = torch.div(idx, width, rounding_mode='floor')
        cols = idx % width
        f = feature_cpu[0, :, rows, cols].transpose(0, 1).contiguous().to(device)
        p = x_cpu[0, :, rows, cols].transpose(0, 1).contiguous().to(device)
        assert f.shape == (stop - start, 15), f"Unexpected feature shape: {tuple(f.shape)}"
        assert p.shape == (stop - start, 3), f"Unexpected pixel shape: {tuple(p.shape)}"
        with torch.inference_mode():
            pred = model.forward_pixels(f, p)
        output[start:stop] = pred.float().cpu()
    return output.reshape(height, width, 3).permute(2, 0, 1).contiguous()


def aggregate(records):
    by_scene = defaultdict(list)
    for row in records:
        by_scene[row['scene_id']].append(row)
    result = {'scenes': len(by_scene), 'exposures': len(records), 'models': {}}
    for name in ('mlp', 'kan', 'ft'):
        result['models'][name] = {}
        for metric in METRICS:
            key = '{}_{}'.format(name, metric)
            result['models'][name][metric] = float(np.mean([
                np.mean([float(r[key]) for r in scene_rows])
                for scene_rows in by_scene.values()
            ])) if by_scene else None
    return result


def read_existing(path):
    if not path.exists():
        return []
    with path.open('r', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='origin_SICE_dataset')
    ap.add_argument('--manifest', default='splits/sice_paper_style_seed42/m1_test.csv')
    ap.add_argument('--mlp', default='results/pure_mlp_global_matched_seed42/best.pth')
    ap.add_argument('--kan', default='results/pure_kan_global_global_seed42/best.pth')
    ap.add_argument('--finetuned', default='results/pure_kan_global_low_lr_seed42/best.pth')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--chunk', type=int, default=1024)
    ap.add_argument('--max-side', type=int, default=0, help='0: native resolution; 1024: preserve aspect ratio and limit longest side')
    ap.add_argument('--max-images', type=int, default=6, help='0: entire test set')
    ap.add_argument('--out', default='results/native_resolution_fixed_smoke')
    ap.add_argument('--preview-images', type=int, default=0, help='Save first N successful images in comparison grids')
    args = ap.parse_args()
    if args.chunk < 1 or args.max_side < 0 or args.max_images < 0 or args.preview_images < 0:
        ap.error('Invalid argument values')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        ap.error('CUDA is not available; use --device cpu')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'per_exposure.csv'
    skipped_path = out / 'skipped.csv'

    device = torch.device(args.device)
    models, ckpts = load_models(args, device)
    with open(args.manifest, newline='', encoding='utf-8-sig') as f:
        manifest = list(csv.DictReader(f))
    if args.max_images:
        manifest = manifest[:args.max_images]

    completed = read_existing(csv_path)
    done_keys = {r['input'] for r in completed}
    skipped = read_existing(skipped_path)
    skipped_keys = {r['input'] for r in skipped}
    saved_previews = len(list(out.glob('comparison_*.png')))

    print('Device:', args.device, '| max-side:', args.max_side,
          '| requested:', len(manifest), '| already complete:', len(done_keys), flush=True)
    for i, row in enumerate(manifest, 1):
        rel = row['input']
        if rel in done_keys or rel in skipped_keys:
            continue
        x = load_rgb(args.root, rel, args.max_side)
        gt = load_rgb(args.root, row['gt'], args.max_side)
        if x.shape != gt.shape:
            reason = 'shape mismatch: input {} vs GT {}'.format(tuple(x.shape), tuple(gt.shape))
            print('SKIP', i, rel, reason, flush=True)
            with skipped_path.open('a', newline='', encoding='utf-8') as fh:
                writer = csv.DictWriter(fh, fieldnames=['input', 'gt', 'scene_id', 'reason'])
                if fh.tell() == 0: writer.writeheader()
                writer.writerow({'input': rel, 'gt': row['gt'], 'scene_id': row['scene_id'], 'reason': reason})
            skipped_keys.add(rel)
            continue
        with torch.inference_mode():
            features = make_features_safe(x.unsqueeze(0))
        rec = {'scene_id': row['scene_id'], 'input': rel, 'gt': row['gt'],
               'height': int(x.shape[-2]), 'width': int(x.shape[-1])}
        previews = [x, gt]
        for name, model in models.items():
            pred = infer_from_features(model, x.unsqueeze(0), features, device, args.chunk)
            for metric, value in scores(pred, gt).items():
                rec['{}_{}'.format(name, metric)] = value
            if saved_previews < args.preview_images:
                previews.append(pred)
            del pred
        # Commit each finished sample before processing the next one.
        with csv_path.open('a', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            if fh.tell() == 0: writer.writeheader()
            writer.writerow(rec)
            fh.flush()
        completed.append({k: str(v) for k, v in rec.items()})
        done_keys.add(rel)
        if saved_previews < args.preview_images:
            # Input | GT | MLP | KAN | FT, preserving native proportions.
            from PIL import ImageDraw
            pil_images = []
            for img in previews:
                a = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                pil_images.append(Image.fromarray(a, mode='RGB'))
            w, h = pil_images[0].size
            # Comparison previews are capped for practical file size only.
            scale = min(1.0, 512.0 / max(w, h))
            if scale < 1.0:
                pil_images = [im.resize((max(1,round(w*scale)), max(1,round(h*scale)))) for im in pil_images]
            w, h = pil_images[0].size
            grid = Image.new('RGB', (w*5, h+28), 'white')
            draw = ImageDraw.Draw(grid)
            for j, (im, label) in enumerate(zip(pil_images, ['Input','GT','MLP','KAN','FT'])):
                grid.paste(im, (j*w, 28))
                draw.text((j*w+5, 6), label, fill='black')
            grid.save(out / 'comparison_{:03d}.png'.format(i))
            saved_previews += 1
        print('[{}/{}] {} {}x{} MLP={:.2f} KAN={:.2f} FT={:.2f}'.format(
            i, len(manifest), rel, x.shape[-1], x.shape[-2],
            rec['mlp_mse255'], rec['kan_mse255'], rec['ft_mse255']), flush=True)
        del x, gt, features

    summary = aggregate(completed)
    summary['protocol'] = 'Original frozen checkpoints; full-pixel evaluation; CPU feature extraction; NumPy full-pixel P10/P90'
    summary['max_side'] = args.max_side
    summary['requested_exposures'] = len(manifest)
    summary['skipped_exposures'] = len(skipped_keys)
    summary['checkpoint_details'] = ckpts
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str)+'\n', encoding='utf-8')
    print('DONE', summary['scenes'], 'scenes,', summary['exposures'], 'exposures; skipped', len(skipped_keys))
    print('Files:', csv_path, out/'summary.json', flush=True)

if __name__ == '__main__':
    main()
