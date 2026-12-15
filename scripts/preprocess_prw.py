import os
import scipy.io as sio
import numpy as np
from PIL import Image
import shutil
from pathlib import Path


def get_boxes(ann_path):
    """
    Load annotation .mat and return array of shape (N, 5): [x, y, w, h, id].
    Handles varying internal variable names across PRW releases.
    """
    ann = sio.loadmat(str(ann_path))
    # Filter out scipy metadata keys
    keys = [k for k in ann.keys() if not k.startswith('_')]
    if not keys:
        return np.empty((0, 5))
    for key in ["box_new", "anno_file", "anno_previous"]:
        if key in ann:
            data = ann[key]
            break
    else:
        return np.empty((0, 5))
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def parse_frame_name(frame_name):
    """
    'c1s1_000151' → cam_id=1, cam_seg='c1s1', frame_num='000151'
    """
    parts = frame_name.strip().split('_')
    cam_seg = parts[0]          # e.g. 'c1s1'
    frame_num = parts[1]        # e.g. '000151'
    cam_id = int(cam_seg[1])    # camera number
    return cam_id, cam_seg, frame_num


def extract_crops(frame_list, frames_dir, ann_dir, dest_dir, valid_ids=None):
    frames_dir = Path(frames_dir)
    ann_dir = Path(ann_dir)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    skipped = 0

    for i in range(frame_list.shape[0]):
        frame_name = frame_list[i][0][0].strip()
        img_path = frames_dir / (frame_name + '.jpg')
        ann_path = ann_dir / (frame_name + '.jpg.mat')

        if not img_path.exists() or not ann_path.exists():
            skipped += 1
            continue

        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"  [WARN] Could not open {img_path}: {e}")
            skipped += 1
            continue

        boxes = get_boxes(ann_path)
        cam_id, cam_seg, frame_num = parse_frame_name(frame_name)
        W, H = img.size

        for box in boxes:
            if box.shape[0] < 5:
                continue
            pid = int(box[0])
            if pid == -2:
                continue
            if valid_ids is not None and pid not in valid_ids:
                continue

            x, y, w, h = int(box[1]), int(box[2]), int(box[3]), int(box[4])
            # Clamp to image bounds
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = img.crop((x1, y1, x2, y2))
            out_name = f'{pid:04d}_{cam_seg}_{frame_num}.jpg'
            crop.save(dest_dir / out_name)
            saved += 1

    return saved, skipped


def preprocess_prw(prw_root, output_dir):
    prw_root = Path(prw_root)
    output_dir = Path(output_dir)

    frames_dir = prw_root / 'frames'
    ann_dir = prw_root / 'annotations'
    query_box_dir = prw_root / 'query_box'

    train_dir = output_dir / 'bounding_box_train'
    gallery_dir = output_dir / 'bounding_box_test'
    query_dir = output_dir / 'query'

    # Load split files
    print("Loading split .mat files...")
    frame_train = sio.loadmat(prw_root / 'frame_train.mat')['img_index_train']
    frame_test = sio.loadmat(prw_root / 'frame_test.mat')['img_index_test']
    id_train = sio.loadmat(prw_root / 'ID_train.mat')['ID_train'].flatten().tolist()
    # id_test not needed here — gallery includes all annotated persons in test frames

    print(f"  Train frames : {frame_train.shape[0]}")
    print(f"  Test  frames : {frame_test.shape[0]}")
    print(f"  Train IDs    : {len(id_train)}")

    # --- Train crops ---
    print("\nExtracting train crops...")
    saved, skipped = extract_crops(
        frame_train, frames_dir, ann_dir, train_dir,
        valid_ids=set(id_train)
    )
    print(f"  Saved: {saved}  |  Skipped frames: {skipped}")

    # --- Gallery crops (all valid IDs in test frames) ---
    print("\nExtracting gallery crops...")
    saved, skipped = extract_crops(
        frame_test, frames_dir, ann_dir, gallery_dir,
        valid_ids=None      # include all non -2 IDs
    )
    print(f"  Saved: {saved}  |  Skipped frames: {skipped}")

    # --- Query images (already cropped, just copy) ---
    print("\nCopying query images...")
    query_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for f in query_box_dir.iterdir():
        if f.suffix.lower() == '.jpg':
            shutil.copy(f, query_dir / f.name)
            count += 1
    print(f"  Copied: {count} query images")

    print("\nPreprocessing complete.")
    print(f"  Output directory: {output_dir.resolve()}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--prw_root', default='./PRW')
    parser.add_argument('--output_dir', default='./PRW-processed')
    args = parser.parse_args()
    preprocess_prw(args.prw_root, args.output_dir)
