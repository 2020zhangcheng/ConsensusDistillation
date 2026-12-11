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
import os
import sys

_POINTNET2_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pointnet2'
)
if _POINTNET2_DIR not in sys.path:
    sys.path.append(_POINTNET2_DIR)

import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import RobertaModel, RobertaTokenizerFast
from .backbones.pv_backbone import pv_backbone
from .heads.prediction_heads import ClsAgnosticPredictHead
from .heads.spatial_encoding import (
    calc_pairwise_locs, PositionEmbeddingLearned
)
from .heads.query_generation import GumbelSampling
from .heads.text_decoder import SWA, FFN
from .heads.transformer_layers import (
    BiEncoder, BiEncoderLayer, BiDecoderLayer
)
from utils.scatter_util import scatter_mean
import pointnet2_utils


def _fp32_ctx():
    """Autocast-disabled context.

    The custom CUDA ops of the point cloud backbone (``query_ball_point`` /
    ``grouping_operation``) only accept ``float32``, so every block that calls
    them must run outside the AMP autocast region.
    """
    return torch.amp.autocast('cuda', enabled=False)


class PVGround(nn.Module):
    """Single-stage 3D visual grounder with superpoint mask and box prediction."""

    def __init__(self, model_cfg, num_class=256,
                 input_feature_dim=3,
                 num_queries=256,
                 num_decoder_layers=6, self_position_embedding='loc_learned',
                 contrastive_align_loss=True,
                 d_model=288, pointnet_ckpt=None, data_path=None,
                 self_attend=True):
        """Initialize layers."""
        super().__init__()

        self.num_queries = num_queries
        self.num_decoder_layers = num_decoder_layers
        self.self_position_embedding = self_position_embedding
        self.contrastive_align_loss = contrastive_align_loss

        self.out_norm = nn.LayerNorm(d_model)
        self.out_score = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        self.swa_layers = nn.ModuleList([])
        self.swa_ffn_layers = nn.ModuleList([])
        self.rel_encoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 288))
        for i in range(3):
            self.swa_layers.append(SWA(d_model, nhead=8, dropout=0.2))
            self.swa_ffn_layers.append(FFN(d_model, hidden_dim=128, dropout=0.2, activation_fn='relu'))

        self.backbone_net = pv_backbone(model_cfg)

        if input_feature_dim == 3 and pointnet_ckpt is not None:
            self.backbone_net.load_state_dict(torch.load(
                pointnet_ckpt
            ), strict=False)

        t_type = f'{data_path}roberta-base/'
        self.tokenizer = RobertaTokenizerFast.from_pretrained(t_type, local_files_only=True)
        self.text_encoder = RobertaModel.from_pretrained(t_type, local_files_only=True)
        for param in self.text_encoder.parameters():
            param.requires_grad = False

        self.text_projector = nn.Sequential(
            nn.Linear(self.text_encoder.config.hidden_size, d_model),
            nn.LayerNorm(d_model, eps=1e-12),
            nn.Dropout(0.1)
        )

        self.pos_embed = PositionEmbeddingLearned(3, d_model)
        bi_layer = BiEncoderLayer(
            d_model, dropout=0.1, activation="relu",
            n_heads=8, dim_feedforward=256,
            self_attend_lang=self_attend, self_attend_vis=self_attend,
        )
        self.cross_encoder = BiEncoder(bi_layer, 3)

        self.x_mask = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, 1),
            nn.ReLU(),
            nn.Conv1d(d_model * 2, d_model * 2, 1),
            nn.ReLU(),
            nn.Conv1d(d_model * 2, d_model, 1),
        )
        self.x_query = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, 1),
            nn.ReLU(),
            nn.Conv1d(d_model * 2, d_model * 2, 1),
            nn.ReLU(),
            nn.Conv1d(d_model * 2, d_model, 1),
        )
        self.super_grouper = pointnet2_utils.QueryAndGroup(radius=0.2, nsample=2, use_xyz=False, normalize_xyz=True)

        self.gumbel = GumbelSampling(288, 256)
        self.decoder_query_proj = nn.Conv1d(d_model, d_model, kernel_size=1)

        self.proposal_head = ClsAgnosticPredictHead(
            num_class, 1, num_queries, d_model,
            objectness=False, heading=False,
            compute_sem_scores=True
        )

        self.decoder = nn.ModuleList()
        for _ in range(self.num_decoder_layers):
            self.decoder.append(BiDecoderLayer(
                d_model, n_heads=8, dim_feedforward=256,
                dropout=0.1, activation="relu",
                self_position_embedding=self_position_embedding,
            ))

        self.prediction_heads = nn.ModuleList()
        for _ in range(self.num_decoder_layers):
            self.prediction_heads.append(ClsAgnosticPredictHead(
                num_class, 1, num_queries, d_model,
                objectness=False, heading=False,
                compute_sem_scores=True
            ))

        if contrastive_align_loss:
            self.contrastive_align_projection_image = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 64)
            )
            self.contrastive_align_projection_text = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 64)
            )

        self.init_bn_momentum()

    def _run_backbones(self, inputs):
        """Run visual and text backbones."""
        end_points = {}
        with _fp32_ctx():
            voxel_batch = self.backbone_net(inputs)
        end_points['seed_inds'] = voxel_batch['inds']
        end_points['seed_xyz'] = voxel_batch['point_coords']
        end_points['seed_features'] = voxel_batch['point_features']

        tokenized = self.tokenizer(
            inputs['text'], padding="longest", return_tensors="pt", max_length=256, truncation=True
        ).to(inputs['points'].device)

        encoded_text = self.text_encoder(**tokenized)
        text_feats = self.text_projector(encoded_text.last_hidden_state)
        text_attention_mask = tokenized.attention_mask.ne(1).bool()

        end_points['text_feats'] = text_feats
        end_points['text_attention_mask'] = text_attention_mask
        end_points['tokenized'] = tokenized
        return end_points, voxel_batch

    def _generate_queries(self, xyz, features, end_points):
        features = features.transpose(1, 2).contiguous()
        atten = self.gumbel(features)
        xyz_gumbel = torch.bmm(atten, xyz)
        features = torch.bmm(atten, features).transpose(1, 2).contiguous()

        end_points['query_points_xyz'] = xyz_gumbel
        end_points['query_points_feature'] = features
        return end_points

    def _seg_seeds_prediction(self, query, mask_feats, end_points, prefix=''):
        pred_mask_seeds = torch.einsum('bnd,bdm->bnm', query, mask_feats)
        end_points[f'{prefix}pred_mask_seeds'] = pred_mask_seeds
        return pred_mask_seeds

    def get_mask(self, query, mask_feats):
        pred_masks = torch.einsum('bnd,bmd->bnm', query, mask_feats)
        attn_masks = (pred_masks.sigmoid() < 0.5).bool()
        attn_masks[torch.where(attn_masks.sum(-1) == attn_masks.shape[-1])] = False
        attn_masks = attn_masks.detach()
        return pred_masks, attn_masks

    def prediction_head(self, query, superpoint_feats):
        query = self.out_norm(query)
        pred_scores = self.out_score(query)
        pred_masks, attn_masks = self.get_mask(query, superpoint_feats)
        return pred_scores, pred_masks, attn_masks

    def _encode_vision(self, points_xyz, points_features, text_feats, text_padding_mask,
                       end_points):
        """Cross-modal encoding of seed points and text tokens."""
        if points_xyz.size(1) != points_features.size(1):
            raise ValueError(
                f'xyz/feature length mismatch: {tuple(points_xyz.shape)} vs '
                f'{tuple(points_features.shape)}')
        spatial_point_xyz = calc_pairwise_locs(points_xyz)
        vis_feats, text_feats = self.cross_encoder(
            vis_feats=points_features.contiguous(),
            pos_feats=self.pos_embed(points_xyz).transpose(1, 2).contiguous(),
            padding_mask=torch.zeros(
                len(points_xyz), points_xyz.size(1)
            ).to(points_xyz.device).bool(),
            text_feats=text_feats,
            text_padding_mask=text_padding_mask,
            end_points=end_points,
            spatial_point_xyz=spatial_point_xyz
        )
        vis_feats = vis_feats.transpose(1, 2).contiguous()
        return vis_feats, text_feats

    def _queries_and_boxes(self, points_xyz, points_features, text_feats,
                           text_padding_mask, end_points):
        """Run query generation, proposal head, and iterative decoder layers."""
        if points_xyz.size(1) != points_features.size(-1):
            raise ValueError(
                f'xyz/feature length mismatch: {tuple(points_xyz.shape)} vs '
                f'{tuple(points_features.shape)}')

        end_points = self._generate_queries(points_xyz, points_features, end_points)
        cluster_feature = end_points['query_points_feature']
        cluster_xyz = end_points['query_points_xyz']
        query = self.decoder_query_proj(cluster_feature)
        query = query.transpose(1, 2).contiguous()
        if self.contrastive_align_loss:
            end_points['proposal_proj_queries'] = F.normalize(
                self.contrastive_align_projection_image(query), p=2, dim=-1
            )

        proposal_center, proposal_size = self.proposal_head(
            cluster_feature,
            base_xyz=cluster_xyz,
            end_points=end_points,
            prefix='proposal_'
        )
        base_xyz = proposal_center.detach().clone()
        base_size = proposal_size.detach().clone()
        query_mask = None
        query_last = None
        prefix = 'last_'

        for i in range(self.num_decoder_layers):
            prefix = 'last_' if i == self.num_decoder_layers - 1 else f'{i}head_'

            if self.self_position_embedding == 'none':
                query_pos = None
            elif self.self_position_embedding == 'xyz_learned':
                query_pos = base_xyz
            elif self.self_position_embedding == 'loc_learned':
                query_pos = torch.cat([base_xyz, base_size], -1)
            else:
                raise NotImplementedError

            query = self.decoder[i](
                query, points_features.transpose(1, 2).contiguous(),
                text_feats, query_pos,
                query_mask,
                text_padding_mask,
            )
            if self.contrastive_align_loss:
                end_points[f'{prefix}proj_queries'] = F.normalize(
                    self.contrastive_align_projection_image(query), p=2, dim=-1
                )

            base_xyz, base_size = self.prediction_heads[i](
                query.transpose(1, 2).contiguous(),
                base_xyz=cluster_xyz,
                end_points=end_points,
                prefix=prefix
            )
            base_xyz = base_xyz.detach().clone()
            base_size = base_size.detach().clone()

            query_last = query

        return cluster_xyz, query_last, prefix

    def forward(self, inputs):
        """Forward pass."""
        end_points, _ = self._run_backbones(inputs)
        points_xyz = end_points['seed_xyz'].contiguous()
        points_features = end_points['seed_features']
        text_feats = end_points['text_feats']
        text_padding_mask = end_points['text_attention_mask']
        end_points['coords'] = inputs['points'][..., 1:4].view(inputs['batch_size'], -1, 3).contiguous()

        seed_features, text_feats = self._encode_vision(
            points_xyz, points_features, text_feats, text_padding_mask, end_points)

        end_points['num_vis_tokens'] = int(points_xyz.size(1))
        end_points["text_memory"] = text_feats
        end_points['seed_features'] = seed_features

        if self.contrastive_align_loss:
            proj_tokens = F.normalize(
                self.contrastive_align_projection_text(text_feats), p=2, dim=-1
            )
            end_points['proj_tokens'] = proj_tokens

        mask_feats = self.x_mask(seed_features)
        superpoint = inputs['superpoint']
        end_points['superpoints'] = superpoint
        source_xzy = inputs['points'][..., 1:4].view(inputs['batch_size'], -1, 3).contiguous()
        super_features = []
        super_xyz_list = []
        with _fp32_ctx():
            for bs in range(source_xzy.shape[0]):
                super_xyz = scatter_mean(source_xzy[bs], superpoint[bs], dim=0).unsqueeze(0)
                super_xyz_list.append(super_xyz)
                grouped_feature, ball_idx = self.super_grouper(
                    points_xyz[bs].unsqueeze(0), super_xyz, mask_feats[bs].float().unsqueeze(0)
                )
                grouped_xyz = (points_xyz[bs])[ball_idx.long().squeeze(0)].unsqueeze(0)
                super_xyz_expand = super_xyz.unsqueeze(2)
                rel_coord = grouped_xyz - super_xyz_expand
                rel_feat = (self.rel_encoder(rel_coord)).permute(0, 3, 1, 2)
                grouped_feature = grouped_feature + rel_feat
                super_feature = F.max_pool2d(
                    grouped_feature, kernel_size=[1, grouped_feature.size(3)]
                ).squeeze(-1).squeeze(0)
                super_features.append(super_feature)

        _, query_last, prefix = self._queries_and_boxes(
            points_xyz, seed_features, text_feats, text_padding_mask, end_points)

        query_last = self.x_query(query_last.transpose(1, 2)).transpose(1, 2)

        text_query = text_feats
        prediction_masks = []
        sp_pred_masks = []
        adaptive_weight_lists = []

        for bs in range(points_xyz.shape[0]):
            bs_text_query = text_query[bs].unsqueeze(0)
            _, _, attn_masks = self.prediction_head(bs_text_query, super_features[bs].unsqueeze(0).transpose(1, 2))
            for i in range(3):
                bs_text_query, _, src_weight = self.swa_layers[i](
                    super_features[bs].unsqueeze(0).transpose(1, 2).transpose(0, 1),
                    bs_text_query.transpose(0, 1),
                    attn_mask=attn_masks,
                )
                bs_text_query = self.swa_ffn_layers[i](bs_text_query)
                _, _, attn_masks = self.prediction_head(bs_text_query, super_features[bs].unsqueeze(0).transpose(1, 2))
            src_weight = src_weight.softmax(1)
            src_weight = torch.where(torch.isnan(src_weight), torch.zeros_like(src_weight), src_weight)
            q_score = (src_weight * ~text_padding_mask[bs].unsqueeze(-1)).sum(-1)
            q_idx = q_score[0].argmax(dim=-1, keepdim=True)
            pred_scores, pred_masks, _ = self.prediction_head(
                bs_text_query[:, q_idx, :], super_features[bs].unsqueeze(0).transpose(1, 2)
            )
            prediction_masks.append(pred_masks.expand(1, 256, pred_masks.shape[-1]))
            adaptive_weight = torch.sigmoid(pred_scores.squeeze())
            adaptive_weight_lists.append(adaptive_weight)
            sp_pred_mask = self._seg_seeds_prediction(
                query_last[bs].unsqueeze(0),
                super_features[bs].unsqueeze(0),
                end_points=end_points,
                prefix=prefix
            ).squeeze(0)
            sp_pred_masks.append(sp_pred_mask)
        end_points['sp_last_pred_masks'] = sp_pred_masks
        end_points['last_pred_masks'] = prediction_masks
        end_points['adaptive_weights'] = adaptive_weight_lists
        end_points['super_xyz_list'] = super_xyz_list
        return end_points

    def init_bn_momentum(self):
        """Initialize batch-norm momentum."""
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.momentum = 0.1
