# ------------------------------------------------------------------------
# BEAUTY DETR
# Copyright (c) 2022 Ayush Jain & Nikolaos Gkanatsios
# Licensed under CC-BY-NC [see LICENSE for details]
# All Rights Reserved
# ------------------------------------------------------------------------
# Parts adapted from Group-Free
# Copyright (c) 2021 Ze Liu. All Rights Reserved.
# Licensed under the MIT License.
# ------------------------------------------------------------------------
"""Shared utilities for all main scripts."""

import argparse
import contextlib
import copy
import json
import os
import random
import time
import math

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from models import HungarianMatcher, SetCriterion, compute_hungarian_loss
from models.losses.dualview import (
    build_mask_lang_consensus,
    extract_mask_lang_view,
    mask_lang_consensus_loss,
)
from utils import get_scheduler, setup_logger

from utils import record_tensorboard

from tqdm import tqdm

def parse_option():
    """Parse cmd arguments."""
    parser = argparse.ArgumentParser()
    # Model
    parser.add_argument('--num_target', type=int, default=256,
                        help='Proposal number')
    parser.add_argument('--sampling', default='kps', type=str,
                        help='Query points sampling method (kps, fps)')

    # Transformer
    parser.add_argument('--num_encoder_layers', default=3, type=int)
    parser.add_argument('--num_decoder_layers', default=6, type=int)    # 6
    parser.add_argument('--self_position_embedding', default='loc_learned',
                        type=str, help='(none, xyz_learned, loc_learned)')
    parser.add_argument('--self_attend', action='store_true')
    parser.add_argument('--model', type=str, default='PVGround')

    # Loss
    parser.add_argument('--query_points_obj_topk', default=4, type=int)
    parser.add_argument('--use_contrastive_align', action='store_true')
    parser.add_argument('--use_soft_token_loss', action='store_true')
    parser.add_argument('--joint_det', action='store_true')

    # Data
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch Size during training')
    parser.add_argument('--dataset', type=str, default=['scanrefer'],
                        nargs='+', choices=['scanrefer', 'nr3d'],
                        help='datasets to train on')
    parser.add_argument('--test_dataset', default='scanrefer',
                        choices=['scanrefer', 'nr3d'])
    parser.add_argument('--data_root', default='./')
    parser.add_argument('--use_color', action='store_true',
                        help='Use RGB color in input.')
    parser.add_argument('--wo_obj_name', default='None')
    parser.add_argument('--mirror_chirality_prob', type=float, default=0.0)
    parser.add_argument('--view_synonym_prob', type=float, default=0.0)
    parser.add_argument('--rel_synonym_prob', type=float, default=0.0)
    parser.add_argument('--bucket_b_d4_reflect', action='store_true')
    parser.add_argument('--bucket_c_exact_d4', action='store_true')
    parser.add_argument('--scale_jitter', type=float, default=0.02)
    parser.add_argument('--color_aug_v2', action='store_true')

    # Dual-view mask_lang consensus
    parser.add_argument('--dual_view', action='store_true')
    parser.add_argument('--consistency_weight', type=float, default=0.5)
    parser.add_argument('--cons_type', default='mask_lang',
                        choices=['mask_lang'])
    parser.add_argument('--w_mask_cons', type=float, default=0.5,
                        help='weight for target superpoint mask consensus')
    parser.add_argument('--w_lang_cons', type=float, default=0.25,
                        help='weight for 7-slot language KL consensus')
    parser.add_argument('--cand_score_temp', type=float, default=0.1,
                        help='temperature on signed candidate scores for posterior alpha')
    parser.add_argument('--lang_target_only', action='store_true',
                        help='restrict L_lang 7-slot KL to target slot 0')
    parser.add_argument('--w_box_cons', type=float, default=0.0,
                        help='weight for Top-K 3D box equivariant consensus')
    parser.add_argument('--box_cons_topk', type=int, default=4,
                        help='number of target-cluster queries refined by L_box')
    parser.add_argument('--pos_thr', type=float, default=0.5, help='IoU threshold for target query match')
    parser.add_argument('--neg_thr', type=float, default=0.25, help='IoU threshold for distractor/cluster match')
    parser.add_argument('--cons_warmup_frac', type=float, default=0.2)
    parser.add_argument('--ema_decay', type=float, default=0.996,
                        help='EMA momentum for teacher model')
    parser.add_argument('--ema_gate_iou', type=float, default=0.5,
                        help='min teacher top-1 IoU with GT to distill a sample (<=0 disables)')
    parser.add_argument('--ema_min_cands', type=int, default=4,
                        help='minimum candidate objects per sample')
    parser.add_argument('--num_workers', type=int, default=8)

    # Training
    parser.add_argument('--start_epoch', type=int, default=1)
    parser.add_argument('--max_epoch', type=int, default=400)
    parser.add_argument('--optimizer', type=str, default='adamW')
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--lr_backbone", default=1e-4, type=float)
    parser.add_argument("--text_encoder_lr", default=1e-5, type=float)
    parser.add_argument('--lr-scheduler', type=str, default='step',
                        choices=["step", "cosine"])
    parser.add_argument('--lr_decay_epochs', type=int, default=[280, 340],
                        nargs='+', help='when to decay lr, can be a list')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1,
                        help='for step scheduler. decay rate for lr')
    parser.add_argument('--clip_norm', default=0.1, type=float,
                        help='gradient clipping max norm')
    parser.add_argument('--bn_momentum', type=float, default=0.1)
    parser.add_argument('--syncbn', action='store_true')
    parser.add_argument('--warmup-epoch', type=int, default=-1)
    parser.add_argument('--warmup-multiplier', type=int, default=100)
    parser.add_argument('--frozen', action='store_true')
    parser.add_argument('--small_lr',  default=False,action='store_true')

    # AMP / gradient accumulation / resume
    parser.add_argument('--amp', action='store_true', help='automatic mixed precision')
    parser.add_argument('--accum_steps', type=int, default=1,
                        help='gradient accumulation steps (effective batch x accum_steps)')
    parser.add_argument('--resume', action='store_true',
                        help='restore epoch / optimizer / scheduler from --checkpoint_path')

    # io
    parser.add_argument('--checkpoint_path', default=None,
                        help='Model checkpoint path')
    parser.add_argument('--log_dir', default='log',
                        help='Dump dir to save model checkpoint')
    parser.add_argument('--exp', default='exp',
                        help='exp name to save model checkpoint')
    parser.add_argument('--print_freq', type=int, default=10)  # batch-wise
    parser.add_argument('--save_freq', type=int, default=10)  # epoch-wise
    parser.add_argument('--val_freq', type=int, default=5)  # epoch-wise

    # others
    # torch.distributed.launch / torchrun pass --local-rank (hyphen);
    # keep --local_rank for backward compatibility.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=-1,
                        help='local rank for DistributedDataParallel')
    parser.add_argument("--rng_seed", type=int, default=111, help='manual seed')
    parser.add_argument("--debug", action='store_true',
                        help="try to overfit few samples")
    parser.add_argument('--eval', default=False, action='store_true')
    parser.add_argument('--eval_train', action='store_true')
    parser.add_argument('--pp_checkpoint', default=None)
    parser.add_argument('--reduce_lr', action='store_true')

    args, _ = parser.parse_known_args()

    args.eval = args.eval or args.eval_train

    return args

# BRIEF load checkpoint.
def _load_state_dict(args, model, state_dict, tag=''):
    """``load_state_dict`` that also reports how many keys actually matched."""
    model_keys = set(model.state_dict().keys())
    state_keys = set(state_dict.keys())
    matched = len(model_keys & state_keys)
    missing = sorted(model_keys - state_keys)
    unexpected = sorted(state_keys - model_keys)
    missing = [k for k in missing if 'position_ids' not in k]
    unexpected = [k for k in unexpected if 'position_ids' not in k]
    model.load_state_dict(state_dict, strict=False)
    print(f"=> loaded {tag}'{args.checkpoint_path}' "
          f"({matched} matched, {len(missing)} missing, {len(unexpected)} unexpected)")
    if missing and len(missing) <= 12:
        print(f'   missing keys: {missing}')
    if unexpected and len(unexpected) <= 12:
        print(f'   unexpected keys: {unexpected}')
    return matched


def load_checkpoint(args, model, optimizer, scheduler):
    """Load from checkpoint.

    ``--resume`` additionally restores ``epoch``/``optimizer``/``scheduler``.
    """
    print("=> loading checkpoint '{}'".format(args.checkpoint_path))
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu', weights_only=False)

    state = checkpoint['model']
    _load_state_dict(args, model, state, tag='')

    if getattr(args, 'resume', False) and not args.eval:
        args.start_epoch = int(checkpoint.get('epoch', 0)) + 1
        if checkpoint.get('optimizer') is not None:
            optimizer.load_state_dict(checkpoint['optimizer'])
        if checkpoint.get('scheduler') is not None and scheduler is not None:
            # keep the horizon of the *current* run (--max_epoch may have been
            # extended since the checkpoint was written)
            cur_tmax = getattr(scheduler, 'T_max', None)
            scheduler.load_state_dict(checkpoint['scheduler'])
            if cur_tmax is not None:
                scheduler.T_max = cur_tmax
            if getattr(scheduler, 'last_epoch', 0) >= getattr(scheduler, 'T_max', 1e18):
                print('   [WARN] the restored scheduler is already at the end of its '
                      'cosine horizon, the learning rate will stay at eta_min')
        print(f"=> resumed from epoch {args.start_epoch - 1} "
              f"(next epoch {args.start_epoch})")

    print("=> loaded successfully '{}' (epoch {})".format(
        args.checkpoint_path, checkpoint.get('epoch')
    ))
    del checkpoint
    torch.cuda.empty_cache()


# BRIEF save model.
def save_checkpoint(args, epoch, model, optimizer, scheduler, save_cur=False):
    """Save checkpoint if requested."""
    if save_cur or epoch % args.save_freq == 0:
        state = {
            'config': args,
            'save_path': '',
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler is not None else None,
            'epoch': epoch,
        }

        spath = os.path.join(args.log_dir, f'ckpt_epoch_{epoch}.pth')
        state['save_path'] = spath
        torch.save(state, spath)
        print("Saved in {}".format(spath))
    else:
        print("not saving checkpoint")


class DualViewBatchSampler:
    """Yield ``[(idx, 0, seed) ...] + [(idx, 1, seed) ...]`` for every step.

    Both views of the same samples travel in one batch, so the two forwards see
    exactly the same scenes in the same order and the object-level distributions
    can be compared element by element. ``Dataset.__getitem__`` understands the
    tuples, ``view=0`` being the untouched input.

    ``seed`` is drawn per (index, epoch) here and handed to both views: the
    synthetic scannet prompts draw their utterance and target with ``np.random``
    inside the item, so without a shared seed the clean and the augmented view
    would describe *different* objects and the consistency term would be
    meaningless.
    """

    def __init__(self, sampler, batch_size):
        self.sampler = sampler
        self.batch_size = batch_size
        self.epoch = 0

    def set_epoch(self, epoch):
        if hasattr(self.sampler, 'set_epoch'):
            self.sampler.set_epoch(epoch)
        self.epoch = epoch

    def __iter__(self):
        indices = list(self.sampler)
        n = self.batch_size
        rng = random.Random(0x5EED + self.epoch)
        for start in range(0, len(indices) - n + 1, n):
            chunk = indices[start:start + n]
            seeds = [rng.randrange(2 ** 31) for _ in chunk]
            yield ([(i, 0, s) for i, s in zip(chunk, seeds)]
                   + [(i, 1, s) for i, s in zip(chunk, seeds)])

    def __len__(self):
        return len(self.sampler) // self.batch_size


def split_view_batch(batch, half):
    """Split a collated ``2 * half`` batch into its two view halves.

    ``points`` / ``voxels`` / ``voxel_num_points`` / ``voxel_coords`` are
    concatenated along the points axis rather than stacked along a batch axis,
    so they are split with the sample index stored in their first column (for
    ``voxels`` / ``voxel_num_points`` the mask comes from ``voxel_coords``,
    whose rows are produced in the same order). Everything else has a real
    leading batch dimension.

    The second half is renumbered to ``[0, half)`` - otherwise the sparse
    convolution would see batch indices in ``[half, 2 * half)``.
    """
    n = 2 * half
    coords = batch.get('voxel_coords')
    pts = batch.get('points')

    def take(val, mask):
        if torch.is_tensor(val):
            return val[torch.as_tensor(mask, device=val.device)]
        return val[np.asarray(mask)]

    vox_mask = None
    if coords is not None:
        idx = coords[:, 0]
        idx = idx.cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx)
        vox_mask = idx < half
    pts_mask = None
    if pts is not None:
        idx = pts[:, 0]
        idx = idx.cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx)
        pts_mask = idx < half

    first, second = {}, {}
    voxel_keys = ('voxels', 'voxel_num_points', 'voxel_coords')
    for key, val in batch.items():
        if key in voxel_keys and vox_mask is not None:
            first[key] = take(val, vox_mask)
            second[key] = take(val, ~vox_mask)
            continue
        if key == 'points' and pts_mask is not None:
            first[key] = take(val, pts_mask)
            second[key] = take(val, ~pts_mask)
            continue

        lead = None
        if isinstance(val, (torch.Tensor, np.ndarray)) and getattr(val, 'ndim', 0) > 0:
            lead = val.shape[0]
        elif isinstance(val, (list, tuple)):
            lead = len(val)
        if lead == n:
            first[key] = val[:half]
            second[key] = val[half:]
        else:
            first[key] = val
            second[key] = val

    first['batch_size'] = half
    second['batch_size'] = half
    for key in ('voxel_coords', 'points'):
        val = second.get(key)
        if val is not None:
            val = val.copy() if isinstance(val, np.ndarray) else val.clone()
            val[:, 0] -= half
            second[key] = val
    return first, second


class BaseTrainTester:
    """Basic train/test class to be inherited."""

    # logger.
    def __init__(self, args):
        """Initialize."""
        name = args.log_dir.split('/')[-1]  # log_dir: './logs/eda', name: eda
        
        # Create log dir
        args.log_dir = os.path.join(
            args.log_dir,
            ','.join(args.dataset),
            args.exp,
            f'{int(time.time())}'
        )
        os.makedirs(args.log_dir, exist_ok=True)

        # Create logger
        self.logger = setup_logger(
            output=args.log_dir, distributed_rank=dist.get_rank(),
            name=name
        )

        # tensorboard
        self.tensorboard = record_tensorboard.TensorBoard(args.log_dir, distributed_rank=dist.get_rank())

        # Save config file and initialize tb writer
        if dist.get_rank() == 0:
            path = os.path.join(args.log_dir, "config.json")
            with open(path, 'w') as f:
                json.dump(vars(args), f, indent=2)
            self.logger.info("Full config saved to {}".format(path))
            self.logger.info(str(vars(args)))

    @staticmethod
    def get_datasets(args):
        """Initialize datasets."""
        train_dataset = None
        test_dataset = None
        return train_dataset, test_dataset


    def get_collate_fn(self):
        """Optional custom ``collate_fn`` (``None`` keeps the default one)."""
        return None

    # BRIEF dataloader.
    def get_loaders(self, args):
        """Initialize data loaders."""
        def seed_worker(worker_id):
            worker_seed = torch.initial_seed() % 2**32
            np.random.seed(worker_seed)
            random.seed(worker_seed)
            np.random.seed(np.random.get_state()[1][0] + worker_id)

        # Datasets
        train_dataset, test_dataset = self.get_datasets(args)
        
        # Samplers and loaders
        g = torch.Generator()
        g.manual_seed(0)

        # Prefetch deeper: the pipeline otherwise stalls the GPU at every step
        # boundary. Workers are kept alive across epochs for training only, so
        # the validation pass does not leave a second pool of idle processes
        # (each worker holds a copy-on-write view of the whole dataset).
        nw = int(getattr(args, 'num_workers', 0))
        loader_kwargs = dict(
            num_workers=nw,
            worker_init_fn=seed_worker,
            pin_memory=True,
            prefetch_factor=4 if nw > 0 else None,
            collate_fn=self.get_collate_fn(),
        )

        if args.eval:
            train_loader = None
        else:
            train_sampler = DistributedSampler(train_dataset)
            if getattr(args, 'dual_view', False):
                # One batch carries the clean and the augmented view of the same
                # samples; ``split_view_batch`` separates them in the loop.
                train_loader = DataLoader(
                    train_dataset,
                    batch_sampler=DualViewBatchSampler(train_sampler, args.batch_size),
                    generator=g,
                    persistent_workers=nw > 0,
                    **loader_kwargs
                )
            else:
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,      # TODO 
                    sampler=train_sampler,
                    drop_last=True,
                    generator=g,
                    persistent_workers=nw > 0,
                    **loader_kwargs
                )
        
        test_sampler = DistributedSampler(test_dataset, shuffle=False)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=test_sampler,
            drop_last=False,
            generator=g,
            **loader_kwargs
        )
        return train_loader, test_loader

    @staticmethod
    def get_model(args):
        """Initialize the model."""
        return None

    @staticmethod
    def get_criterion(args):
        """Get loss criterion for training."""
        losses = ['boxes', 'labels', 'masks']
        if args.use_contrastive_align:
            losses.append('contrastive_align')
        matcher = HungarianMatcher(1, 0, 2, args.use_soft_token_loss)
        set_criterion = SetCriterion(
            matcher=matcher,
            losses=losses, eos_coef=0.1, temperature=0.07
        )
        criterion = compute_hungarian_loss

        return criterion, set_criterion

    @staticmethod
    def get_optimizer(args, model):
        """Initialize optimizer."""
        if args.frozen:
            print("-------------------------------frozen backbone parameters------------------------------------")
            for n, p in model.named_parameters():
                if "backbone_net" in n or "text_encoder" in n:
                    p.requires_grad = False
                else:
                    p.requires_grad = True
            param_dicts = [
                {
                    "params": [
                        p for n, p in model.named_parameters()
                        if "backbone_net" not in n
                        and "text_encoder" not in n
                        and p.requires_grad
                    ]
                },
                {
                    "params": [],
                    "lr": args.lr_backbone
                },
                {
                    "params": [],
                    "lr": args.text_encoder_lr
                }
            ]
        elif args.small_lr:
            param_dicts = [
                {
                    "params": [
                        p for n, p in model.named_parameters()
                        if "x_mask" in n or "x_query" in n or "seed_decoder" in n
                    ],
                    "lr": args.lr
                },
                {
                    "params": [
                        p for n, p in model.named_parameters()
                        if "backbone_net" not in n and "text_encoder" not in n 
                        and "x_mask" not in n and "x_query" not in n and "seed_decoder" not in n
                        and p.requires_grad
                    ],
                    "lr": args.lr * 0.01
                },
                {
                    "params": [
                        p for n, p in model.named_parameters()
                        if "backbone_net" in n and p.requires_grad
                    ],
                    "lr": args.lr_backbone * 0.01
                },
                {
                    "params": [
                        p for n, p in model.named_parameters()
                        if "text_encoder" in n and p.requires_grad
                    ],
                    "lr": args.text_encoder_lr * 0.01
                }
            ]
        else:
            param_dicts = [
                {
                    "params": [
                        p for n, p in model.named_parameters()
                        if "backbone_net" not in n and "text_encoder" not in n
                        and p.requires_grad
                    ]
                },
                {
                    "params": [
                        p for n, p in model.named_parameters()
                        if "backbone_net" in n and p.requires_grad
                    ],
                    "lr": args.lr_backbone
                },
                {
                    "params": [
                        p for n, p in model.named_parameters()
                        if "text_encoder" in n and p.requires_grad
                    ],
                    "lr": args.text_encoder_lr
                }
            ]
        optimizer = optim.AdamW(param_dicts,
                                lr=args.lr,
                                weight_decay=args.weight_decay)
        return optimizer


    # BRIEF main training/testing
    def main(self, args):
        """Run main training/testing pipeline."""
        # Get loaders
        train_loader, test_loader = self.get_loaders(args)
        if not args.eval:
            n_data = len(train_loader.dataset)
            self.logger.info(f"length of training dataset: {n_data}")
        n_data = len(test_loader.dataset)
        self.logger.info(f"length of testing dataset: {n_data}")

        # Get model
        model = self.get_model(args)

        # Get criterion
        criterion, set_criterion = self.get_criterion(args)

        # Get optimizer
        optimizer = self.get_optimizer(args, model)

        # Get scheduler (one step per *optimizer* update, i.e. per accumulation window)
        accum_steps = max(int(getattr(args, 'accum_steps', 1)), 1)
        if not args.eval:
            scheduler = get_scheduler(
                optimizer, max(len(train_loader) // accum_steps, 1), args)
        else:
            scheduler = None
        
        # Move model to devices
        if torch.cuda.is_available():
            if args.syncbn and torch.cuda.device_count() > 1:
                model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model = model.cuda()

        # note Distributed Data-Parallel Training (DDP)
        # Every parameter takes part in the forward graph now that the unused
        # ``text_query_proj`` branch is gone, so DDP does not have to search for
        # unused parameters on every iteration.
        model = DistributedDataParallel(
            model, device_ids=[args.local_rank],
            output_device=args.local_rank,
            broadcast_buffers=False, find_unused_parameters=False
        )

        # Check for a checkpoint
        if args.checkpoint_path:
            assert os.path.isfile(args.checkpoint_path)
            load_checkpoint(args, model, optimizer, scheduler)
        
        # ##############################################
        # NOTE [eval-only] Just eval and end execution #
        # ##############################################
        if args.eval:
            print("Testing evaluation.....................")
            self.evaluate_one_epoch(
                args.start_epoch, test_loader,
                model, criterion, set_criterion, args
            )
            return

        # ##############################
        # NOTE Training and Validation #
        # ##############################
        # AMP scaler (no-op when --amp is not given)
        if hasattr(torch.amp, 'GradScaler'):
            scaler = torch.amp.GradScaler('cuda', enabled=bool(getattr(args, 'amp', False)))
        else:  # pragma: no cover - older torch
            scaler = torch.cuda.amp.GradScaler(enabled=bool(getattr(args, 'amp', False)))
        if getattr(args, 'amp', False):
            self.logger.info('AMP enabled (GradScaler, fp16 autocast)')

        ema_model = None
        if getattr(args, 'dual_view', False):
            src_model = model.module if hasattr(model, 'module') else model
            ema_model = copy.deepcopy(src_model)
            ema_model.eval()
            for p in ema_model.parameters():
                p.requires_grad_(False)
            self.logger.info(
                f'EMA teacher initialized (decay={getattr(args, "ema_decay", 0.996)}, '
                f'gate_iou={getattr(args, "ema_gate_iou", 0.5)}, '
                f'min_cands={getattr(args, "ema_min_cands", 4)})'
            )

        for epoch in range(args.start_epoch, args.max_epoch + 1):
            # A DataLoader built from ``batch_sampler`` still exposes a
            # SequentialSampler as ``.sampler``, which has no ``set_epoch``, so
            # the dual-view sampler has to be preferred when present.
            batch_sampler = getattr(train_loader, 'batch_sampler', None)
            if batch_sampler is not None and hasattr(batch_sampler, 'set_epoch'):
                batch_sampler.set_epoch(epoch)
            else:
                train_loader.sampler.set_epoch(epoch)
            tic = time.time()

            # train *
            self.train_one_epoch(
                epoch, train_loader, model,
                criterion, set_criterion,
                optimizer, scheduler, args, scaler=scaler,
                ema_model=ema_model
            )
            
            # log
            self.logger.info(
                'epoch {}, total time {:.2f}, '
                'lr_base {:.5f}, lr_pointnet {:.5f}'.format(
                    epoch, (time.time() - tic),
                    optimizer.param_groups[0]['lr'],
                    optimizer.param_groups[1]['lr']
                )
            )

            # save model every --save_freq epochs (independent of validation,
            # so a crash costs at most save_freq epochs of work)
            if epoch % args.save_freq == 0:
                if dist.get_rank() == 0:
                    save_checkpoint(args, epoch, model, optimizer, scheduler)

            # validate every --val_freq epochs
            if epoch % args.val_freq == 0:
                print("Test evaluation.......")
                self.evaluate_one_epoch(
                    epoch, test_loader,
                    model, criterion, set_criterion, args
                )

        # Training is over. Only rank 0 writes the shared last checkpoint;
        # concurrent DDP writers can otherwise corrupt the file.
        saved_path = os.path.join(args.log_dir, 'ckpt_epoch_last.pth')
        if dist.get_rank() == 0:
            save_checkpoint(args, 'last', model, optimizer, scheduler, True)
            self.logger.info("Saved in {}".format(saved_path))
        self.evaluate_one_epoch(
            args.max_epoch, test_loader,
            model, criterion, set_criterion, args
        )
        return saved_path

    @staticmethod
    def _to_gpu(data_dict):
        if torch.cuda.is_available():
            for key in data_dict:
                if isinstance(data_dict[key], torch.Tensor):
                    data_dict[key] = data_dict[key].cuda(non_blocking=True)
        return data_dict

    @staticmethod
    def _get_inputs(batch_data):
        return {
            'point_clouds': batch_data['point_clouds'].float(),
            'text': batch_data['utterances']
        }

    @staticmethod
    def _compute_loss(end_points, criterion, set_criterion, args):
        loss, end_points = criterion(
            end_points, args.num_decoder_layers,
            set_criterion,
            query_points_obj_topk=args.query_points_obj_topk
        )
        return loss, end_points

    @staticmethod
    def _accumulate_stats(stat_dict, end_points):
        """Accumulate scalars without syncing the GPU at every key.

        Scalars are summed as GPU tensors and only converted to ``float`` where
        they are logged (every ``print_freq`` steps), which removes dozens of
        device synchronisations per iteration.
        """
        for key in end_points:
            if 'loss' in key or 'acc' in key or 'ratio' in key:
                val = end_points[key]
                if torch.is_tensor(val):
                    # losses are 1-element tensors (num_boxes has shape [1]);
                    # anything bigger is a per-query vector and is not logged
                    if val.numel() != 1:
                        continue
                    val = val.reshape(()).detach()
                elif isinstance(val, (float, int)):
                    val = float(val)
                else:
                    continue
                stat_dict[key] = stat_dict.get(key, 0) + val
        return stat_dict


    # BRIEF Training
    def _forward_view(self, batch_data, model, criterion, set_criterion, args,
                      use_amp):
        """Forward one view and compute its grounding loss.

        Kept separate so the dual-view loop can run the same code twice (clean
        view and augmented view) without holding two graphs at once.
        """
        inputs = self._get_inputs(batch_data)
        with torch.amp.autocast('cuda', enabled=use_amp):
            end_points = model(inputs)

        for key in batch_data:
            assert (key not in end_points)
            end_points[key] = batch_data[key]
        with torch.amp.autocast('cuda', enabled=use_amp):
            loss, end_points = self._compute_loss(
                end_points, criterion, set_criterion, args
            )
        return loss, end_points

    def train_one_epoch(self, epoch, train_loader, model,
                        criterion, set_criterion,
                        optimizer, scheduler, args, scaler=None,
                        ema_model=None):
        """
        Run a single epoch.

        Supports automatic mixed precision (``--amp``, ``scaler``) and gradient
        accumulation (``--accum_steps``).

        Some of the args:
            model: a nn.Module that returns end_points (dict)
            criterion: a function that returns (loss, end_points)
        """
        stat_dict = {}  # collect statistics
        model.train()  # set model to training mode

        accum_steps = max(int(getattr(args, 'accum_steps', 1)), 1)
        use_amp = bool(getattr(args, 'amp', False)) and scaler is not None
        n_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)

        # Loop over batches
        train_loader = tqdm(train_loader, ascii=True)
        dual = bool(getattr(args, 'dual_view', False))
        consistency_weight = float(getattr(args, 'consistency_weight', 0.5))
        if dual:
            ema_d = float(getattr(args, 'ema_decay', 0.996))
            cand_t = float(getattr(args, 'cand_score_temp', 0.1))
            if not (0.0 <= ema_d < 1.0):
                raise ValueError('--ema_decay must be in [0, 1)')
            if not (math.isfinite(cand_t) and cand_t > 0):
                raise ValueError('--cand_score_temp must be finite and > 0')
            frac = float(getattr(args, 'cons_warmup_frac', 0.2))
            if not 0.0 <= frac <= 1.0:
                raise ValueError('--cons_warmup_frac must be in [0, 1]')
            if ema_model is None:
                raise ValueError('dual_view requires an initialized ema_model')
        iters_per_epoch = max(1, len(train_loader))
        total_iters = max(1, iters_per_epoch * max(1, args.max_epoch))
        cons_warm = max(1, int(getattr(args, 'cons_warmup_frac', 0.2) * total_iters))

        for batch_idx, batch_data in enumerate(train_loader):
            batch_data = self._to_gpu(batch_data)

            is_last = (batch_idx + 1) == n_batches
            sync_grads = ((batch_idx + 1) % accum_steps == 0) or is_last

            if dual:
                clean, augmented = split_view_batch(
                    batch_data, int(batch_data['batch_size']) // 2)
                halves = (clean, augmented)
                views = (0, 1)
                micro_batches = [halves[0], halves[1]]
            else:
                views = (1,)
                micro_batches = [batch_data]

            ema_ref = None
            if dual:
                tea_pos_thr = float(getattr(args, 'pos_thr', 0.5))
                tea_neg_thr = float(getattr(args, 'neg_thr', 0.25))
                tea_gate_iou = float(getattr(args, 'ema_gate_iou', 0.5))
                tea_min_cands = int(getattr(args, 'ema_min_cands', 4))
                tea_keys = (
                    'center_label', 'size_gts', 'box_label_mask',
                    'positive_map', 'modify_positive_map',
                    'pron_positive_map', 'rel_positive_map',
                    'other_entity_map', 'all_bboxes', 'all_bbox_label_mask',
                    'distractor_ids', 'target_id', 'dual_sym_op',
                )
                with torch.no_grad():
                    ema_in0 = self._get_inputs(halves[0])
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        tea_pts0 = ema_model(ema_in0)
                    for k in tea_keys:
                        if k in halves[0]:
                            tea_pts0[k] = halves[0][k]

                    def _attach_tea_matcher(tea_pts, batch_v):
                        tgt_v = [
                            {
                                "labels": batch_v['sem_cls_label'][b, batch_v['box_label_mask'][b].bool()],
                                "boxes": torch.cat([
                                    batch_v['center_label'][b, batch_v['box_label_mask'][b].bool()],
                                    batch_v['size_gts'][b, batch_v['box_label_mask'][b].bool()],
                                ], dim=-1),
                                "masks": batch_v['gt_masks'][b, batch_v['box_label_mask'][b].bool()],
                                "positive_map": batch_v['positive_map'][b, batch_v['box_label_mask'][b].bool()],
                            }
                            for b in range(batch_v['box_label_mask'].shape[0])
                        ]
                        out_v = {
                            "pred_logits": tea_pts['last_sem_cls_scores'],
                            "pred_boxes": torch.cat([
                                tea_pts['last_center'],
                                tea_pts['last_pred_size'].clamp(min=1e-6),
                            ], dim=-1),
                            "pred_masks": tea_pts['last_pred_masks'],
                            "superpoints": batch_v['superpoint'],
                        }
                        tea_pts['last_match_indices'] = set_criterion.matcher(out_v, tgt_v)

                    _attach_tea_matcher(tea_pts0, halves[0])
                    ml_v0 = extract_mask_lang_view(
                        tea_pts0,
                        min_candidates=tea_min_cands,
                        target_iou_thresh=tea_pos_thr,
                        iou_thresh=tea_neg_thr,
                        detach_visual=True,
                        box_cons_topk=int(getattr(args, 'box_cons_topk', 4)),
                    )
                    del tea_pts0

                    ema_in1 = self._get_inputs(halves[1])
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        tea_pts1 = ema_model(ema_in1)
                    for k in tea_keys:
                        if k in halves[1]:
                            tea_pts1[k] = halves[1][k]
                    _attach_tea_matcher(tea_pts1, halves[1])
                    ml_v1 = extract_mask_lang_view(
                        tea_pts1,
                        cand_obj_ids=ml_v0['cand_ids'],
                        target_iou_thresh=tea_pos_thr,
                        iou_thresh=tea_neg_thr,
                        detach_visual=True,
                        box_cons_topk=int(getattr(args, 'box_cons_topk', 4)),
                    )
                    del tea_pts1

                    usable_both = ml_v0['usable'] & ml_v1['usable']
                    dsets_t = halves[0].get('anno_dataset')
                    if isinstance(dsets_t, (list, tuple)):
                        keep_t = torch.tensor(
                            [d != 'scannet' for d in dsets_t],
                            device=ml_v0['cand_ids'].device, dtype=torch.bool)
                        usable_both = usable_both & keep_t
                    ema_ref = build_mask_lang_consensus(
                        ml_v0, ml_v1, usable_both,
                        cand_score_temp=float(getattr(args, 'cand_score_temp', 0.1)),
                        gate_iou=tea_gate_iou,
                    )
            end_points = None
            for step, micro_batch in enumerate(micro_batches):
                last_micro = (step == len(micro_batches) - 1) and sync_grads
                no_sync = hasattr(model, 'no_sync') and not last_micro
                ctx = model.no_sync() if no_sync else contextlib.nullcontext()

                with ctx:
                    loss, view_points = self._forward_view(
                        micro_batch, model, criterion, set_criterion, args, use_amp
                    )
                    cons = None
                    if dual:
                        dsets = micro_batch.get('anno_dataset')
                        dev = view_points['last_center'].device
                        keep_sample = None
                        if isinstance(dsets, (list, tuple)):
                            keep_sample = torch.tensor(
                                [d != 'scannet' for d in dsets],
                                device=dev, dtype=torch.bool)

                        stu_ml = extract_mask_lang_view(
                            view_points,
                            cand_obj_ids=ema_ref['cand_ids'],
                            target_iou_thresh=getattr(args, 'pos_thr', 0.5),
                            iou_thresh=getattr(args, 'neg_thr', 0.25),
                            detach_visual=False,
                            box_cons_topk=int(getattr(args, 'box_cons_topk', 4)),
                        )
                        stu_usable = stu_ml['usable']
                        if keep_sample is not None:
                            stu_usable = stu_usable & keep_sample
                        v_mask = stu_usable & ema_ref['hit_mask']
                        v_lang = stu_usable & ema_ref['hit_lang']
                        v_box = stu_usable & ema_ref['hit_box']
                        cons, l_mask, l_lang, l_box = mask_lang_consensus_loss(
                            stu_ml, ema_ref, v_mask, v_lang,
                            valid_box=v_box,
                            view_idx=views[step],
                            w_mask=float(getattr(args, 'w_mask_cons', 0.5)),
                            w_lang=float(getattr(args, 'w_lang_cons', 0.25)),
                            w_box=float(getattr(args, 'w_box_cons', 0.0)),
                            lang_target_only=bool(getattr(args, 'lang_target_only', False)),
                        )
                        n_views_f = float(len(micro_batches))
                        stat_dict['cons_loss_mask'] = stat_dict.get(
                            'cons_loss_mask', 0) + l_mask / n_views_f
                        stat_dict['cons_loss_lang'] = stat_dict.get(
                            'cons_loss_lang', 0) + l_lang / n_views_f
                        stat_dict['cons_loss_box'] = stat_dict.get(
                            'cons_loss_box', 0) + l_box / n_views_f
                        if step == 1:
                            v_any = v_mask | v_lang | v_box
                            w_any = v_any.to(stu_ml['slot_probs'].dtype)
                            denom = w_any.sum().clamp(min=1.0)
                            n_cands = ema_ref['cand_mask'].sum(dim=-1).to(
                                stu_ml['slot_probs'].dtype)
                            base_denom = ema_ref['usable_base'].float().sum().clamp(
                                min=1.0)
                            stat_dict['cons_valid'] = stat_dict.get(
                                'cons_valid', 0) + v_any.float().mean()
                            stat_dict['cons_valid_n_mean'] = stat_dict.get(
                                'cons_valid_n_mean', 0) + v_any.float().sum()
                            stat_dict['cons_hit_mask'] = stat_dict.get(
                                'cons_hit_mask', 0) + (
                                    (ema_ref['hit_mask'] & ema_ref['usable_base']).float().sum()
                                    / base_denom)
                            stat_dict['cons_hit_lang'] = stat_dict.get(
                                'cons_hit_lang', 0) + (
                                    (ema_ref['hit_lang'] & ema_ref['usable_base']).float().sum()
                                    / base_denom)
                            stat_dict['cons_hit_box'] = stat_dict.get(
                                'cons_hit_box', 0) + (
                                    (ema_ref['hit_box'] & ema_ref['usable_base']).float().sum()
                                    / base_denom)
                            stat_dict['cons_box_iou'] = stat_dict.get(
                                'cons_box_iou', 0) + (
                                    (ema_ref['cons_box_iou'] * ema_ref['usable_base'].float()).sum()
                                    / base_denom)
                            stat_dict['cons_rescue_pos'] = stat_dict.get(
                                'cons_rescue_pos', 0) + (
                                    ema_ref['rescued_pos'].float().sum()
                                    / base_denom)
                            stat_dict['cons_rescue_sem'] = stat_dict.get(
                                'cons_rescue_sem', 0) + (
                                    ema_ref['rescued_sem'].float().sum()
                                    / base_denom)
                            stat_dict['cons_alpha_pos'] = stat_dict.get(
                                'cons_alpha_pos', 0) + (
                                    (ema_ref['alpha_pos'] * ema_ref['usable_base'].float()).sum()
                                    / base_denom)
                            stat_dict['cons_alpha_sem'] = stat_dict.get(
                                'cons_alpha_sem', 0) + (
                                    (ema_ref['alpha_sem'] * ema_ref['usable_base'].float()).sum()
                                    / base_denom)
                            stat_dict['cons_cand_n'] = stat_dict.get(
                                'cons_cand_n', 0) + (n_cands * w_any).sum() / denom

                        stat_dict['loss_consistency'] = stat_dict.get(
                            'loss_consistency', 0) + cons.detach() / n_views_f
                        stat_dict[f'loss_view{views[step]}'] = stat_dict.get(
                            f'loss_view{views[step]}', 0) + loss.detach()

                    scaled_loss = loss / (accum_steps * len(micro_batches))
                    if cons is not None:
                        global_it = (epoch - 1) * iters_per_epoch + batch_idx + 1
                        lam = consistency_weight * min(1.0, global_it / cons_warm)
                        world_size = (dist.get_world_size()
                                      if dist.is_initialized() else 1)
                        n_views_f = float(len(micro_batches))
                        scaled_loss = scaled_loss + lam * cons / (
                            accum_steps * n_views_f * world_size)
                        stat_dict['cons_lambda'] = stat_dict.get(
                            'cons_lambda', 0) + lam / n_views_f
                    if use_amp:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                end_points = view_points

            if sync_grads:
                if use_amp:
                    scaler.unscale_(optimizer)
                if args.clip_norm > 0:
                    grad_total_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.clip_norm
                    )
                    stat_dict['grad_norm'] = grad_total_norm

                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema_model is not None:
                    ema_d = float(getattr(args, 'ema_decay', 0.996))
                    src_model = model.module if hasattr(model, 'module') else model
                    with torch.no_grad():
                        for p_ema, p_stu in zip(ema_model.parameters(), src_model.parameters()):
                            p_ema.mul_(ema_d).add_(p_stu, alpha=1.0 - ema_d)
                        for b_ema, b_stu in zip(ema_model.buffers(), src_model.buffers()):
                            b_ema.copy_(b_stu)

            # Accumulate statistics and print out
            stat_dict = self._accumulate_stats(stat_dict, end_points)

            # print loss
            if (batch_idx + 1) % args.print_freq == 0:
                # Terminal logs
                self.logger.info(
                    f'Train: [{epoch}][{batch_idx + 1}/{len(train_loader)}]  '  # Train: [30][2000/2432]
                )
                self.logger.info(''.join([
                    f'{key} {float(stat_dict[key]) / (batch_idx + 1):.4f} \t'
                    for key in sorted(stat_dict.keys())
                    if ('loss' in key or key.startswith('cons_'))
                    and 'proposal_' not in key
                    and 'last_' not in key and 'head_' not in key
                ])) # loss，loss_bbox，loss_ce，loss_sem_align，loss_giou，query_points_generation_loss

                # # reset stat_dict
                # for key in sorted(stat_dict.keys()):
                #     stat_dict[key] = 0
                
                if dist.get_rank() == 0:
                    for key in self.tensorboard.item["train_loss"]:
                        self.tensorboard.item["train_loss"][key] = (
                            float(stat_dict[key]) / (batch_idx + 1)
                            if key in stat_dict else 0.0
                        )
                    self.tensorboard.dump_tensorboard("train_loss", (epoch-1)*len(train_loader)+batch_idx+1)

        # tensorboard
        if dist.get_rank() == 0:
            # loss
            for key in self.tensorboard.item["train_loss"]:
                self.tensorboard.item["train_loss"][key] = (
                    float(stat_dict[key]) / len(train_loader)
                    if key in stat_dict else 0.0
                )
            self.tensorboard.dump_tensorboard("train_loss", (epoch-1)*len(train_loader)+batch_idx+1)
            # lr
            self.tensorboard.item["train_lr"]["lr_base"] = optimizer.param_groups[0]['lr']
            self.tensorboard.item["train_lr"]["lr_pointnet"] = optimizer.param_groups[1]['lr']
            self.tensorboard.dump_tensorboard("train_lr", epoch)

    # BRIEF eval 
    @torch.no_grad()
    def _main_eval_branch(self, batch_idx, batch_data, test_loader, model,
                          stat_dict,
                          criterion, set_criterion, args):
        # Move to GPU
        batch_data = self._to_gpu(batch_data)
        inputs = self._get_inputs(batch_data)
        if "train" not in inputs:
            inputs.update({"train": False})
        else:
            inputs["train"] = False

        # STEP Forward pass
        end_points = model(inputs)

        for key in batch_data:
            assert (key not in end_points)
            end_points[key] = batch_data[key]
        _, end_points = self._compute_loss(
            end_points, criterion, set_criterion, args
        )
        for key in end_points:
            if 'pred_size' in key:
                end_points[key] = torch.clamp(end_points[key], min=1e-6)

        # Accumulate statistics and print out
        stat_dict = self._accumulate_stats(stat_dict, end_points)
        if (batch_idx + 1) % args.print_freq == 0:
            self.logger.info(f'Eval: [{batch_idx + 1}/{len(test_loader)}]  ')
            self.logger.info(''.join([
                f'{key} {float(stat_dict[key]) / (batch_idx + 1):.4f} \t'
                for key in sorted(stat_dict.keys())
                if 'loss' in key and 'proposal_' not in key
                and 'last_' not in key and 'head_' not in key
            ]))
        return stat_dict, end_points

    @torch.no_grad()
    def evaluate_one_epoch(self, epoch, test_loader,
                           model, criterion, set_criterion, args):
        """
        Eval grounding after a single epoch.

        Some of the args:
            model: a nn.Module that returns end_points (dict)
            criterion: a function that returns (loss, end_points)
        """
        return None
