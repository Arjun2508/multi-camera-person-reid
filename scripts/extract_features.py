"""
Phase 1 — Step 1: Extract OSNet embeddings for all query and gallery images.
Saves a .npz per split containing features + metadata (pid, cam, seg, frame).

Usage:
    python extract_features.py
    python extract_features.py --weights log/osnet_prw_finetune/model/model.pth.tar-40
    python extract_features.py --weights log/osnet_prw_finetune/model/model.pth.tar-40 \\
                               --data_root . --out_dir features
"""

import os
import re
import glob
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import torchreid

# ──────────────────────────────────────────────────────────────────────────────
# Filename parser  →  pid, cam, seg, frame
# Pattern matches both gallery  (0479_c1s1_000151.jpg)
#               and query       (479_c1s3_016471.jpg)
# ──────────────────────────────────────────────────────────────────────────────

PATTERN = re.compile(r'^(\d+)_c(\d+)s(\d+)_(\d+)\.jpg$')


def parse_filename(fname):
    """Return (pid, cam, seg, frame) or None if pattern does not match."""
    m = PATTERN.match(fname)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))


# ──────────────────────────────────────────────────────────────────────────────
# Dataset: loads images from a folder, keeps metadata
# ──────────────────────────────────────────────────────────────────────────────

class CropDataset(Dataset):
    def __init__(self, folder, transform):
        self.transform = transform
        # (path, pid, cam, seg, frame)
        self.records = []
        for path in sorted(glob.glob(os.path.join(folder, '*.jpg'))):
            parsed = parse_filename(os.path.basename(path))
            if parsed is None:
                continue
            pid, cam, seg, frame = parsed
            self.records.append((path, pid, cam, seg, frame))

        if len(self.records) == 0:
            raise RuntimeError(f"No valid images found in {folder}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path = self.records[idx][0]
        img = Image.open(path).convert('RGB')
        return self.transform(img), idx   # return idx so we can map back


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def count_train_pids(processed_root):
    """Count unique PIDs in bounding_box_train to determine num_classes."""
    pids = set()
    for p in glob.glob(os.path.join(processed_root, 'bounding_box_train', '*.jpg')):
        parsed = parse_filename(os.path.basename(p))
        if parsed:
            pids.add(parsed[0])
    return len(pids)


@torch.no_grad()
def extract_features(model, loader, device):
    """Run model in eval mode and collect all feature vectors."""
    model.eval()
    all_feats = []
    for imgs, _ in loader:
        imgs = imgs.to(device)
        feats = model(imgs)
        # In eval mode OSNet returns the feature tensor directly (not a tuple)
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        all_feats.append(feats.cpu().numpy())
    return np.vstack(all_feats).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(weights_path, data_root, out_dir, batch_size, num_workers):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    processed_root = os.path.join(data_root, 'PRW-processed')
    num_classes = count_train_pids(processed_root)
    print(f"Training PIDs detected: {num_classes}")

    # Build model — must match fine-tuning config exactly
    model = torchreid.models.build_model(
        name='osnet_x1_0',
        num_classes=num_classes,
        pretrained=False,
        loss='triplet',
    )
    print(f"Loading weights: {weights_path}")
    torchreid.utils.load_pretrained_weights(model, weights_path)
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    splits = {
        'query':   os.path.join(processed_root, 'query'),
        'gallery': os.path.join(processed_root, 'bounding_box_test'),
    }

    for split, folder in splits.items():
        print(f"\n── {split.upper()} ──────────────────────────────────────")
        ds = CropDataset(folder, transform)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

        feats = extract_features(model, loader, device)

        # Build metadata arrays in the same order as ds.records
        pids   = np.array([r[1] for r in ds.records], dtype=np.int32)
        cams   = np.array([r[2] for r in ds.records], dtype=np.int32)
        segs   = np.array([r[3] for r in ds.records], dtype=np.int32)
        frames = np.array([r[4] for r in ds.records], dtype=np.int32)
        paths  = np.array([r[0] for r in ds.records])

        out_path = os.path.join(out_dir, f'{split}.npz')
        np.savez(out_path,
                 feats=feats,
                 pids=pids,
                 cams=cams,
                 segs=segs,
                 frames=frames,
                 paths=paths)

        print(f"  Images    : {len(ds)}")
        print(f"  Feat shape: {feats.shape}")
        print(f"  Cameras   : {sorted(np.unique(cams).tolist())}")
        print(f"  Unique PIDs: {len(np.unique(pids))}")
        print(f"  Saved → {out_path}")

    print("\n✓ Feature extraction complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract OSNet features for PRW query/gallery')
    parser.add_argument('--weights',     default='log/osnet_prw_finetune_new/model/model.pth.tar-80')
    parser.add_argument('--data_root',   default='.')
    parser.add_argument('--out_dir',     default='features')
    parser.add_argument('--batch_size',  type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()
    main(args.weights, args.data_root, args.out_dir, args.batch_size, args.num_workers)
