import os
import re
import glob
import argparse
import random

import numpy as np
import torch
import torchreid
from torchreid.data import ImageDataset


class PRWReID(ImageDataset):
    """
    PRW person crops formatted for torchreid.

    Expected structure:
        PRW-processed/
            bounding_box_train/
            bounding_box_test/
            query/
    """

    dataset_dir = 'PRW-processed'

    def __init__(self, root='', **kwargs):
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.train_dir = os.path.join(self.dataset_dir, 'bounding_box_train')
        self.query_dir = os.path.join(self.dataset_dir, 'query')
        self.gallery_dir = os.path.join(self.dataset_dir, 'bounding_box_test')

        self._check_before_run()

        train = self._process_dir(self.train_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=False)
        gallery = self._process_dir(self.gallery_dir, relabel=False)

        super(PRWReID, self).__init__(train, query, gallery, **kwargs)

    def _check_before_run(self):
        for d in [self.dataset_dir, self.train_dir, self.query_dir, self.gallery_dir]:
            if not os.path.exists(d):
                raise RuntimeError(f'Missing directory: {d}')

    def _process_dir(self, dir_path, relabel=False):
        pattern = re.compile(r'^(\d+)_c(\d+)s(\d+)_(\d+)\.jpg$')
        img_paths = sorted(glob.glob(os.path.join(dir_path, '*.jpg')))

        pid_set = set()
        valid = []

        for path in img_paths:
            fname = os.path.basename(path)
            m = pattern.match(fname)
            if m is None:
                continue

            pid = int(m.group(1))
            camid = int(m.group(2)) - 1
            pid_set.add(pid)
            valid.append((path, pid, camid))

        if relabel:
            pid2label = {pid: lbl for lbl, pid in enumerate(sorted(pid_set))}
            valid = [(p, pid2label[pid], cam) for p, pid, cam in valid]

        return valid


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def build_datamanager(root, height, width, batch_train, batch_test, workers):
    try:
        torchreid.data.register_image_dataset('prw_reid_improved', PRWReID)
    except ValueError:
        # already registered in the current interpreter
        pass

    datamanager = torchreid.data.ImageDataManager(
        root=root,
        sources='prw_reid_improved',
        targets='prw_reid_improved',
        height=height,
        width=width,
        batch_size_train=batch_train,
        batch_size_test=batch_test,
        transforms=['random_flip', 'random_patch', 'color_jitter', 'random_erase'],
        train_sampler='RandomIdentitySampler',
        num_instances=4,
        workers=workers,
    )
    return datamanager


def main(args):
    set_seed(args.seed)

    datamanager = build_datamanager(
        root=args.root,
        height=args.height,
        width=args.width,
        batch_train=args.batch_size_train,
        batch_test=args.batch_size_test,
        workers=args.workers,
    )

    print(f"Train PIDs: {datamanager.num_train_pids}")
    print(f"Save dir  : {args.save_dir}")

    model = torchreid.models.build_model(
        name='osnet_x1_0',
        num_classes=datamanager.num_train_pids,
        pretrained=False,
        loss='triplet',
    )
    model = model.cuda()

    print(f"\nLoading MSMT weights: {args.weights}")
    torchreid.utils.load_pretrained_weights(model, args.weights)

    optimizer = torchreid.optim.build_optimizer(
        model,
        optim='amsgrad',
        lr=args.lr,
        weight_decay=args.weight_decay,
        staged_lr=True,
        new_layers=['classifier'],
        base_lr_mult=args.base_lr_mult,
    )

    scheduler = torchreid.optim.build_lr_scheduler(
        optimizer,
        lr_scheduler='cosine',
        max_epoch=args.max_epoch,
    )

    engine = torchreid.engine.ImageTripletEngine(
        datamanager,
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        margin=args.margin,
        weight_t=args.weight_t,
        weight_x=args.weight_x,
        label_smooth=True,
    )

    engine.run(
        save_dir=args.save_dir,
        max_epoch=args.max_epoch,
        fixbase_epoch=args.fixbase_epoch,
        open_layers=['classifier'],
        start_eval=args.start_eval,
        eval_freq=args.eval_freq,
        print_freq=args.print_freq,
        dist_metric='cosine',
        normalize_feature=True,
        test_only=False,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Improved OSNet MSMT->PRW finetuning')
    parser.add_argument('--root', type=str, default='.')
    parser.add_argument('--weights', type=str, default='weights/osnet_x1_0_msmt17.pth')
    parser.add_argument('--save-dir', type=str, default='log/osnet_prw_finetune_new')
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--batch-size-train', type=int, default=32)
    parser.add_argument('--batch-size-test', type=int, default=100)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-epoch', type=int, default=80)
    parser.add_argument('--fixbase-epoch', type=int, default=10)
    parser.add_argument('--start-eval', type=int, default=10)
    parser.add_argument('--eval-freq', type=int, default=5)
    parser.add_argument('--print-freq', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.0015)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--base-lr-mult', type=float, default=0.1)
    parser.add_argument('--margin', type=float, default=0.3)
    parser.add_argument('--weight-t', type=float, default=0.7)
    parser.add_argument('--weight-x', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    main(args)
