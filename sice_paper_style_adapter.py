"""
This code is designed for the original full dataset, 
not the initially tested Hugging Face preprocessed version.
"""
import argparse
import csv
import json
from pathlib import Path


def read_csv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def audit(root, manifest_dir, check_images=False):
    root, manifest_dir = Path(root), Path(manifest_dir)
    singles = {s: read_csv(manifest_dir / ('m1_' + s + '.csv')) for s in ('train', 'val', 'test')}
    triples = {s: read_csv(manifest_dir / ('m4_quality_' + s + '.csv')) for s in ('train', 'val', 'test')}
    expected_scenes = {'train': 412, 'val': 59, 'test': 118}
    expected_images = {'train': 3358, 'val': 453, 'test': 989}
    ids = {}
    for split in singles:
        a, b = singles[split], triples[split]
        sid = {r['scene_id'] for r in a}
        tid = {r['scene_id'] for r in b}
        assert len(a) == expected_images[split], (split, 'single_count', len(a))
        assert len(sid) == len(tid) == len(b) == expected_scenes[split], (split, 'scene_count')
        assert sid == tid, (split, 'single/triplet scene mismatch')
        assert all(r['split'] == split for r in a + b)
        gt_by_scene = {}
        exposure_by_scene = {}
        for r in a:
            scene = r['scene_id']
            assert r['input'].startswith(scene + '/')
            assert r['gt'].startswith(scene.split('/')[0] + '/Label/')
            assert not (Path(r['input']).is_absolute() or Path(r['gt']).is_absolute())
            gt_by_scene.setdefault(scene, set()).add(r['gt'])
            exposure_by_scene.setdefault(scene, set()).add(r['input'])
        assert all(len(v) == 1 for v in gt_by_scene.values())
        assert sum(len(v) for v in exposure_by_scene.values()) == len(a)
        for r in b:
            assert r['gt'] in gt_by_scene[r['scene_id']]
            assert len({r['dark'], r['medium'], r['bright']}) == 3
            assert {r['dark'], r['medium'], r['bright']}.issubset(exposure_by_scene[r['scene_id']])
        ids[split] = sid
    assert not (ids['train'] & ids['val'] or ids['train'] & ids['test'] or ids['val'] & ids['test'])
    assert len(set.union(*ids.values())) == 589
    if check_images:
        missing = []
        for split, rows in singles.items():
            for r in rows:
                for k in ('input', 'gt'):
                    if not (root / r[k]).is_file():
                        missing.append(str(root / r[k]))
                        if len(missing) >= 10:
                            raise FileNotFoundError('Missing examples: ' + str(missing))
        if missing:
            raise FileNotFoundError('Missing examples: ' + str(missing))
    return {'splits': {s: {'scenes': len(ids[s]), 'single_inputs': len(singles[s]), 'triplets': len(triples[s])} for s in ids}, 'cross_split_scene_overlap': 0, 'check_images': check_images}


class SICEPaperDataset:
    def __new__(cls, root, manifest_dir, split='train', mode='single', image_size=256, return_scene=False):
        import torch
        from PIL import Image
        import numpy as np
        from torch.utils.data import Dataset
        if split not in ('train', 'val', 'test') or mode not in ('single', 'triplet'):
            raise ValueError((split, mode))
        class _Dataset(Dataset):
            def __init__(self):
                self.root = Path(root)
                filename = ('m1_' if mode == 'single' else 'm4_quality_') + split + '.csv'
                self.rows = read_csv(Path(manifest_dir) / filename)
                self.return_scene = return_scene
            def __len__(self):
                return len(self.rows)
            def load_rgb(self, rel):
                with Image.open(self.root / rel) as im:
                    im = im.convert('RGB')
                    # Manually verified input/GT orientation mismatches in SICE Part2.
                    # Rotation is applied ONLY to exposure inputs, NEVER Label/GT.
                    parts = Path(rel).parts
                    if len(parts) >= 3 and parts[0] == 'Dataset_Part2' and parts[1] != 'Label':
                        if parts[1] in ('127', '169', '193', '194', '195', '208'):
                            im = im.transpose(Image.Transpose.ROTATE_270 if hasattr(Image, 'Transpose') else Image.ROTATE_270)  # CW 90
                        elif parts[1] == '212':
                            im = im.transpose(Image.Transpose.ROTATE_90 if hasattr(Image, 'Transpose') else Image.ROTATE_90)  # CCW 90
                    # resize to 256 × 256 using Bicubic Interpolation
                    im = im.resize((image_size, image_size), Image.Resampling.BICUBIC if hasattr(Image, 'Resampling') else Image.BICUBIC)
                    # normalize to [0, 1]
                    rgb = np.asarray(im, dtype=np.float32).copy()/255.
                return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
            def __getitem__(self, i):
                row = self.rows[i]
                if mode == 'single':
                    inp = self.load_rgb(row['input'])
                else:
                    inp = torch.stack([self.load_rgb(row[key]) for key in ('dark', 'medium', 'bright')], dim=0)
                gt = self.load_rgb(row['gt'])
                return (inp, gt, row['scene_id']) if self.return_scene else (inp, gt)
        return _Dataset()


def make_loaders(root='origin_SICE_dataset', manifest_dir='splits/sice_paper_style_seed42', mode='single', image_size=256, batch_size=8, seed=42, workers=0, include_test=False, return_scene=False):
    import torch
    from torch.utils.data import DataLoader
    names = ('train', 'val', 'test') if include_test else ('train', 'val')
    out = {}
    for name in names:
        data = SICEPaperDataset(root, manifest_dir, name, mode, image_size, return_scene)
        out[name] = DataLoader(data, batch_size=batch_size if name == 'train' else 1, shuffle=name == 'train', generator=torch.Generator().manual_seed(seed), num_workers=workers, pin_memory=torch.cuda.is_available())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='origin_SICE_dataset')
    p.add_argument('--manifest-dir', default='splits/sice_paper_style_seed42')
    p.add_argument('--check-images', action='store_true')
    p.add_argument('--smoke-batch', action='store_true')
    p.add_argument('--output', default='results/sice_paper_style/preflight.json')
    args = p.parse_args()
    report = audit(args.root, args.manifest_dir, args.check_images)
    if args.smoke_batch:
        for mode in ('single', 'triplet'):
            batch = next(iter(make_loaders(args.root, args.manifest_dir, mode=mode)['train']))
            inp, gt = batch[:2]
            assert inp.ndim == (4 if mode == 'single' else 5) and tuple(gt.shape[1:]) == (3,256,256)
            assert (inp >= 0).all() and (inp <= 1).all() and (gt >= 0).all() and (gt <= 1).all()
            report[mode + '_batch_shape'] = list(inp.shape)
            report[mode + '_gt_batch_shape'] = list(gt.shape)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
