# ------------------------------------------------------------------------
# BEAUTY DETR
# Copyright (c) 2022 Ayush Jain & Nikolaos Gkanatsios
# Licensed under CC-BY-NC [see LICENSE for details]
# All Rights Reserved
# ------------------------------------------------------------------------
# Parts adapted from Group-Free
# Copyright (c) 2021 Ze Liu. All Rights Reserved.
# Licensed under the MIT License.
# ---------------------------------------------------------------BeaUTyDETR_dks---------
"""Main script for language modulation."""

import os

# A training step peaks within ~0.5-2 GiB of the card capacity, and the CUDA
# caching allocator ends up holding a couple of GiB in blocks it cannot hand
# out again ("reserved but unallocated") once the sample sizes start to vary.
# That is what turns a tight but feasible batch into an out-of-memory error.
# Expandable segments make those blocks reusable. It only changes the
# allocator's virtual-memory mapping - kernels, dtypes and the order of every
# floating point operation are untouched, so training stays numerically
# identical. Overridable from the shell; must be set before the first CUDA
# allocation, hence before ``import torch``.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np
import torch
import torch.distributed as dist
import random
from torch.utils.data import default_collate

from main_utils import parse_option, BaseTrainTester
from models import PVGround
from datasets.joint_det_dataset import Joint3DDataset
from evaluation.grounding_evaluator import GroundingEvaluator

from pcdet.config import cfg_from_yaml_file
from pcdet.config import cfg as model_cfg
from prepare_data import DataProcessor

from tqdm import tqdm
import datetime


def voxel_collate(batch):
    """Collate samples whose voxel grids were built in the DataLoader workers.

    ``voxel_data`` holds variable-length arrays, so it is taken out before
    ``default_collate`` and merged with the OpenPCDet
    ``DataProcessor.collate_batch`` - the very same call that used to run inside
    the training loop. The resulting grids are identical, they are just built
    off the critical path, in parallel, in the workers.
    """
    voxel_list = [sample.pop('voxel_data', None) for sample in batch]
    out = default_collate(batch)
    if voxel_list and all(v is not None for v in voxel_list):
        voxel_batch = DataProcessor.collate_batch(voxel_list)
        for key, val in voxel_batch.items():
            if isinstance(val, np.ndarray) or key == 'batch_size':
                out[key] = val
    return out


class TrainTester(BaseTrainTester):
    """Train/test a language grounder."""

    # logger.
    def __init__(self, args, model_cfg=None, training=True):
        """Initialize."""
        super().__init__(args)
        self.model_cfg = model_cfg
        pc_range = np.asarray(model_cfg.DATA_CONFIG.POINT_CLOUD_RANGE) 
        num_point_features=len(model_cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.src_feature_list)
        self.data_processor = DataProcessor(model_cfg.DATA_PROCESSOR, pc_range, training, num_point_features)

    # BRIEF Initialize dataset.
    def get_datasets(self, args):
        """Initialize datasets."""

        dataset_dict = {}  # dict to use multiple datasets
        for dset in args.dataset:
            dataset_dict[dset] = 1
        if args.joint_det:
            dataset_dict['scannet'] = 10
        print('Loading datasets:', sorted(list(dataset_dict.keys())))

        # Voxelisation is done per sample inside the DataLoader workers (it used
        # to run serially in the training loop); the settings are the very same
        # ones this class keeps for the fallback path.
        voxelizer_kwargs = dict(
            voxelize=True,
            voxelizer_cfg=self.model_cfg.DATA_PROCESSOR,
            pc_range=np.asarray(self.model_cfg.DATA_CONFIG.POINT_CLOUD_RANGE),
            num_point_features=len(
                self.model_cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.src_feature_list
            ),
        )

        if args.eval:
            train_dataset = None
        else:
            train_dataset = Joint3DDataset(
                dataset_dict=dataset_dict,
                test_dataset=args.test_dataset,
                split='train' if not args.debug else 'val',
                use_color=args.use_color,
                overfit=args.debug,
                data_path=args.data_root,
                mirror_chirality_prob=getattr(args, 'mirror_chirality_prob', 0.0),
                view_synonym_prob=getattr(args, 'view_synonym_prob', 0.0),
                rel_synonym_prob=getattr(args, 'rel_synonym_prob', 0.0),
                bucket_b_d4_reflect=getattr(args, 'bucket_b_d4_reflect', False),
                bucket_c_exact_d4=getattr(args, 'bucket_c_exact_d4', False),
                scale_jitter=getattr(args, 'scale_jitter', 0.02),
                color_aug_v2=getattr(args, 'color_aug_v2', False),
                bbox_jitter=not getattr(args, 'dual_view', False),
                **voxelizer_kwargs
            )

        test_dataset = Joint3DDataset(
            dataset_dict=dataset_dict,
            test_dataset=args.test_dataset,
            split='val' if not args.eval_train else 'train',
            use_color=args.use_color,
            overfit=args.debug,
            data_path=args.data_root,
            wo_obj_name=args.wo_obj_name,
            **voxelizer_kwargs
        )
        return train_dataset, test_dataset

    def get_collate_fn(self):
        """Build the batch out of the per-worker voxel grids."""
        return voxel_collate

    def get_model(self, args):
        """Initialize the model."""
        num_input_channel = int(args.use_color) * 3
        num_class = 256 if args.use_soft_token_loss else 19

        ModelClass = eval(args.model)
        model = ModelClass(
            self.model_cfg,
            num_class=num_class,
            input_feature_dim=num_input_channel,
            num_queries=args.num_target,
            num_decoder_layers=args.num_decoder_layers,
            self_position_embedding=args.self_position_embedding,
            contrastive_align_loss=args.use_contrastive_align,
            pointnet_ckpt=args.pp_checkpoint,
            data_path=args.data_root,
            self_attend=args.self_attend,
        )
        params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f'Total parameters: {params:.2f}M')
        return model

    def _get_inputs(self, batch_data):
        if 'voxel_data' in batch_data:
            voxel_batch = DataProcessor.collate_batch(batch_data.pop('voxel_data'))
        elif 'voxels' in batch_data:
            voxel_batch = {
                key: batch_data[key]
                for key in ('voxels', 'points', 'voxel_coords', 'voxel_num_points')
            }
            voxel_batch['batch_size'] = batch_data['batch_size']
        else:
            voxel_list = []
            for pc in batch_data['point_clouds']:
                batch_dict = {'points': pc.cpu().numpy(), 'use_lead_xyz': True}
                voxel_list.append(self.data_processor.forward(batch_dict))
            voxel_batch = self.data_processor.collate_batch(voxel_list)
        for key, val in voxel_batch.items():
            if isinstance(val, np.ndarray):
                val = torch.from_numpy(val)
            if not isinstance(val, torch.Tensor):
                continue
            voxel_batch[key] = val.float().to(batch_data['point_clouds'].device)

        return {
            'voxels': voxel_batch['voxels'],
            'points': voxel_batch['points'],
            'voxel_coords': voxel_batch['voxel_coords'],
            'voxel_num_points': voxel_batch['voxel_num_points'],
            'batch_size': voxel_batch['batch_size'],
            'text': batch_data['utterances'],
            "superpoint": batch_data['superpoint'],
            "positive_map": batch_data.get('positive_map', None),
        }

    @torch.no_grad()
    def evaluate_one_epoch(self, epoch, test_loader,
                           model, criterion, set_criterion, args):
        """Eval grounding after a single epoch."""
        stat_dict = {}
        model.eval()
        if args.num_decoder_layers > 0:
            prefixes = ['last_', 'proposal_']
            prefixes += [f'{i}head_' for i in range(args.num_decoder_layers - 1)]
        else:
            prefixes = ['proposal_']

        evaluator = GroundingEvaluator(
            only_root=True, thresholds=[0.25, 0.5],
            topks=[1, 5, 10], prefixes=prefixes,
            logger=self.logger,
        )

        # NOTE Main eval branch
        test_loader = tqdm(test_loader, ascii=True)
        for batch_idx, batch_data in enumerate(test_loader):
            # note forward and compute loss
            stat_dict, end_points = self._main_eval_branch(     
                batch_idx, batch_data, test_loader, model, stat_dict,
                criterion, set_criterion, args
            )
            if evaluator is not None:
                for prefix in prefixes:
                    # note only consider the last layer
                    if prefix != 'last_':
                        continue

                    # evaluation
                    evaluator.evaluate(end_points, prefix)

        evaluator.synchronize_between_processes()
        if dist.get_rank() == 0:
            if evaluator is not None:
                # tensorboard eval socre
                s_25 = evaluator.dets[("last_", 0.25, 1, "bbs")] / max(evaluator.gts[("last_", 0.25, 1, "bbs")], 1)
                s_50 = evaluator.dets[("last_", 0.5,  1, "bbs")] / max(evaluator.gts[("last_", 0.5,  1, "bbs")], 1)
                c_25 = evaluator.dets[("last_", 0.25, 1, "bbf")] / max(evaluator.gts[("last_", 0.25, 1, "bbf")], 1)
                c_50 = evaluator.dets[("last_", 0.5,  1, "bbf")] / max(evaluator.gts[("last_", 0.5,  1, "bbf")], 1)
                self.tensorboard.item["val_score"]["soft_token_0.25"] = s_25
                self.tensorboard.item["val_score"]["soft_token_0.5"] = s_50
                self.tensorboard.item["val_score"]["contrastive_0.25"] = c_25
                self.tensorboard.item["val_score"]["contrastive_0.5"] = c_50
                self.tensorboard.dump_tensorboard("val_score", epoch)
                # tensorboard eval loss
                for key in self.tensorboard.item["val_loss"]:
                    self.tensorboard.item["val_loss"][key] = float(stat_dict[key]) / len(test_loader)
                self.tensorboard.dump_tensorboard("val_loss", epoch)

                evaluator.print_stats()
        return None


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    # huggingface
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # ------------------------------------------------------------------
    # Speed switches that leave the objective and the data untouched:
    #   * TF32 for the sparse 3D convs and the matmuls on Ampere+ (values are
    #     stored as fp32, the multiplications use the 10-bit-mantissa
    #     tensor-core path). Note the defaults of the two libraries differ:
    #     cudnn already runs TF32 unless told otherwise, while spconv and
    #     `matmul` default to strict fp32 - that is what gets enabled here.
    #   * cudnn auto-tuning picks the fastest convolution algorithm.
    # Set PERF_TF32=0 to leave every switch at the original defaults
    # (cudnn.allow_tf32=True, matmul=False, spconv=False, benchmark=False).
    # ------------------------------------------------------------------
    _fast_math = '0'
    if _fast_math:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True      # already the torch default
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            import spconv.constants as _spconv_constants
            # read on every sparse-conv call, so it is safe to set it here
            _spconv_constants.SPCONV_ALLOW_TF32 = True
        except ImportError:      # spconv unavailable -> nothing to enable
            pass

    opt = parse_option()

    # Prefer env vars set by torchrun / torch.distributed.launch
    if 'LOCAL_RANK' in os.environ:
        opt.local_rank = int(os.environ['LOCAL_RANK'])
    elif opt.local_rank < 0:
        opt.local_rank = 0

    # distributed
    torch.cuda.set_device(opt.local_rank)
    # A healthy all-reduce takes milliseconds, so this timeout only ever fires
    # when a rank is really stuck (dead DataLoader worker, a frozen process).
    # Failing after 10 minutes lets the launcher restart from the last
    # checkpoint instead of hanging for the 90 minutes it used to.
    nccl_timeout = int(os.environ.get('NCCL_TIMEOUT', '600'))
    # https://github.com/open-mmlab/mmcv/issues/1969#issuecomment-1304721237
    torch.distributed.init_process_group(
        backend='nccl', init_method='env://',
        timeout=datetime.timedelta(seconds=nccl_timeout)
    )
    
    # process_seed = opt.rng_seed + dist.get_rank()
    # seed_all(process_seed)
    # print(f'Random seed: {process_seed} (base={opt.rng_seed}, rank={dist.get_rank()})')

    cfg_from_yaml_file('wandb_config.yaml', model_cfg)

    train_tester = TrainTester(opt, model_cfg)
    ckpt_path = train_tester.main(opt)
