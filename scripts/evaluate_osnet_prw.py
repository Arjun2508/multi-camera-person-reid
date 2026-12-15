import os
import re
import glob
import argparse

import torch
import torchreid
from torchreid.data import ImageDataset


class PRWReID(ImageDataset):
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
            m = pattern.match(os.path.basename(path))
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


def build_datamanager(root, height, width, batch_test, workers):
    try:
        torchreid.data.register_image_dataset('prw_reid_improved_eval', PRWReID)
    except ValueError:
        pass

    return torchreid.data.ImageDataManager(
        root=root,
        sources='prw_reid_improved_eval',
        targets='prw_reid_improved_eval',
        height=height,
        width=width,
        batch_size_train=32,
        batch_size_test=batch_test,
        transforms=[],
        workers=workers,
    )


def main(args):
    datamanager = build_datamanager(
        root=args.root,
        height=args.height,
        width=args.width,
        batch_test=args.batch_size_test,
        workers=args.workers,
    )

    model = torchreid.models.build_model(
        name='osnet_x1_0',
        num_classes=datamanager.num_train_pids,
        pretrained=False,
        loss='triplet',
    )
    model = model.cuda()

    print(f"Loading weights: {args.weights}")
    torchreid.utils.load_pretrained_weights(model, args.weights)

    optimizer = torchreid.optim.build_optimizer(model, optim='adam', lr=0.0003)
    engine = torchreid.engine.ImageTripletEngine(
        datamanager,
        model,
        optimizer=optimizer,
        label_smooth=True,
    )

    eval_setups = [
        {
            'name': 'baseline_euclidean',
            'dist_metric': 'euclidean',
            'normalize_feature': False,
            'rerank': False,
        },
        {
            'name': 'cosine_normalized',
            'dist_metric': 'cosine',
            'normalize_feature': True,
            'rerank': False,
        },
        {
            'name': 'cosine_normalized_rerank',
            'dist_metric': 'cosine',
            'normalize_feature': True,
            'rerank': True,
        },
    ]

    for cfg in eval_setups:
        run_dir = os.path.join(args.save_dir, cfg['name'])
        print('\n' + '=' * 80)
        print(f"Evaluating: {cfg['name']}")
        print(f"save_dir={run_dir}")
        print(f"dist_metric={cfg['dist_metric']}, normalize_feature={cfg['normalize_feature']}, rerank={cfg['rerank']}")
        print('=' * 80 + '\n')

        engine.run(
            save_dir=run_dir,
            max_epoch=0,
            test_only=True,
            dist_metric=cfg['dist_metric'],
            normalize_feature=cfg['normalize_feature'],
            rerank=cfg['rerank'],
            visrank=args.visrank,
            visrank_topk=args.visrank_topk,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate improved OSNet MSMT->PRW finetuning')
    parser.add_argument('--root', type=str, default='.')
    parser.add_argument('--weights', type=str, default='log/osnet_prw_finetune_new/model/model.pth.tar-80')
    parser.add_argument('--save-dir', type=str, default='log/osnet_prw_finetune_new/eval')
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--batch-size-test', type=int, default=100)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--visrank', action='store_true')
    parser.add_argument('--visrank-topk', type=int, default=10)
    args = parser.parse_args()
    main(args)
