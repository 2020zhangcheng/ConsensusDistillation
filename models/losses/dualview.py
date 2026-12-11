"""Symmetry-equivariant multi-view 3D box consensus distillation.

Builds an EMA-teacher equivariant 3D box target across symmetry-paired views
using outside-target Pos score margin for view weighting and an OR + 0.50 IoU
quality gate, with zero reliance on masks, scene-graph slots, or distractor IDs.
"""

import torch
import torch.nn.functional as F

from .set_criterion import box_cxcyczwhd_to_xyzxyz, generalized_box_iou3d


def aabb_iou(pred, gt, eps=1e-9):
    """Axis-aligned 3D IoU of ``pred`` [B, Q, 6] against ``gt`` [B, 6]."""
    plo, phi = pred[:, :, :3] - pred[:, :, 3:] * 0.5, pred[:, :, :3] + pred[:, :, 3:] * 0.5
    glo, ghi = gt[:, None, :3] - gt[:, None, 3:] * 0.5, gt[:, None, :3] + gt[:, None, 3:] * 0.5
    lo, hi = torch.max(plo, glo), torch.min(phi, ghi)
    inter = (hi - lo).clamp(min=0).prod(-1)
    pvol = (phi - plo).clamp(min=0).prod(-1)
    gvol = (ghi - glo).clamp(min=0).prod(-1)
    return inter / (pvol + gvol - inter).clamp(min=eps)


def _extract_target_match_idx(end_points, gt_target, boxes, fallback_scores,
                              pos_thr=0.5):
    """Return matched query index for target slot 0 (prefer Hungarian matcher)."""
    batch_size = boxes.shape[0]
    device = boxes.device
    match_indices = end_points.get('last_match_indices')
    if match_indices is not None and len(match_indices) == batch_size:
        out = torch.zeros(batch_size, dtype=torch.long, device=device)
        for b, (src_idx, tgt_idx) in enumerate(match_indices):
            pos0 = (tgt_idx == 0).nonzero(as_tuple=False).squeeze(-1)
            if pos0.numel() > 0:
                out[b] = src_idx[pos0[0]].to(device=device, dtype=torch.long)
            else:
                ious = aabb_iou(boxes[b:b + 1], gt_target[b:b + 1])[0]
                out[b] = ious.argmax()
        return out

    ious = aabb_iou(boxes, gt_target)
    matched = ious >= pos_thr
    has_m = matched.any(dim=-1)
    sc = fallback_scores.masked_fill(~matched, float('-inf'))
    sc = torch.where(has_m.unsqueeze(-1), sc, torch.zeros_like(sc))
    q_m = sc.argmax(dim=-1)
    q_fb = ious.argmax(dim=-1)
    return torch.where(has_m, q_m, q_fb)


def _evaluator_pos_scores(end_points, prefix='last_'):
    """Detached Pos query scores matching GroundingEvaluator."""
    pmap = (end_points['positive_map'][:, 0] > 0).float()
    signed_w = pmap.clone()
    for key in ('modify_positive_map', 'pron_positive_map', 'rel_positive_map'):
        val = end_points.get(key)
        if val is not None:
            signed_w = signed_w + val[:, 0].float()
    other = end_points.get('other_entity_map')
    if other is not None:
        signed_w = signed_w - other[:, 0].float()

    logits = end_points[f'{prefix}sem_cls_scores'].detach().float()
    pos_probs = F.softmax(logits, dim=-1)
    if pos_probs.shape[-1] != signed_w.shape[-1]:
        pad = pos_probs.new_zeros(
            pos_probs.shape[0], pos_probs.shape[1], signed_w.shape[-1]
        )
        pad[..., :pos_probs.shape[-1]] = pos_probs
        pos_probs = pad
    s_pos = torch.einsum('bqt,bt->bq', pos_probs, signed_w)
    return s_pos.detach()


def apply_sym_to_boxes(boxes, sym_op):
    """Apply discrete D4 transform ``sym_op = (flip_x, flip_y, rot_k)`` to boxes.

    Matches ``_augment_dual`` order: optional axis flips first, then
    counter-clockwise rotation around +z by ``rot_k * 90`` degrees.
    """
    if sym_op is None:
        return boxes
    flip_x = sym_op[:, 0].bool()
    flip_y = sym_op[:, 1].bool()
    rot_k = sym_op[:, 2].long() % 4
    while flip_x.dim() < boxes.dim() - 1:
        flip_x = flip_x.unsqueeze(-1)
        flip_y = flip_y.unsqueeze(-1)
        rot_k = rot_k.unsqueeze(-1)

    cx = torch.where(flip_x, -boxes[..., 0], boxes[..., 0])
    cy = torch.where(flip_y, -boxes[..., 1], boxes[..., 1])
    cz = boxes[..., 2]
    dx = boxes[..., 3]
    dy = boxes[..., 4]
    dz = boxes[..., 5]

    ncx = torch.where(rot_k == 1, -cy, torch.where(rot_k == 2, -cx, torch.where(rot_k == 3, cy, cx)))
    ncy = torch.where(rot_k == 1, cx, torch.where(rot_k == 2, -cy, torch.where(rot_k == 3, -cx, cy)))
    swap = (rot_k == 1) | (rot_k == 3)
    ndx = torch.where(swap, dy, dx)
    ndy = torch.where(swap, dx, dy)
    return torch.stack([ncx, ncy, cz, ndx, ndy, dz], dim=-1)


def invert_sym_on_boxes(boxes, sym_op):
    """Exact inverse ``g^-1`` mapping transformed boxes back to clean view."""
    if sym_op is None:
        return boxes
    flip_x = sym_op[:, 0].bool()
    flip_y = sym_op[:, 1].bool()
    inv_k = (4 - (sym_op[:, 2].long() % 4)) % 4
    while flip_x.dim() < boxes.dim() - 1:
        flip_x = flip_x.unsqueeze(-1)
        flip_y = flip_y.unsqueeze(-1)
        inv_k = inv_k.unsqueeze(-1)

    cx = boxes[..., 0]
    cy = boxes[..., 1]
    cz = boxes[..., 2]
    dx = boxes[..., 3]
    dy = boxes[..., 4]
    dz = boxes[..., 5]

    rcx = torch.where(inv_k == 1, -cy, torch.where(inv_k == 2, -cx, torch.where(inv_k == 3, cy, cx)))
    rcy = torch.where(inv_k == 1, cx, torch.where(inv_k == 2, -cy, torch.where(inv_k == 3, -cx, cy)))
    swap = (inv_k == 1) | (inv_k == 3)
    rdx = torch.where(swap, dy, dx)
    rdy = torch.where(swap, dx, dy)

    ocx = torch.where(flip_x, -rcx, rcx)
    ocy = torch.where(flip_y, -rcy, rcy)
    return torch.stack([ocx, ocy, cz, rdx, rdy, dz], dim=-1)


def extract_box_only_view(end_points, neg_iou_thresh=0.25, pos_thr=0.5,
                          prefix='last_', is_teacher=True):
    """Extract target 3D box and (for teacher) outside-distractor score margin.

    Student mode (``is_teacher=False``) never reads ``sem_cls_scores``,
    ``proj_queries``, ``proj_tokens``, ``sp_last_pred_masks``,
    ``distractor_ids``, or ``all_bboxes``, keeping classification calibration
    and text representations 100% isolated from consensus gradients.
    """
    pred_boxes_live = torch.cat([
        end_points[f'{prefix}center'],
        end_points[f'{prefix}pred_size'].clamp(min=1e-6),
    ], dim=-1)
    boxes = pred_boxes_live.detach()
    gt_target = torch.cat([
        end_points['center_label'][:, 0],
        end_points['size_gts'][:, 0].clamp(min=1e-6),
    ], dim=-1).detach()
    pmap = end_points['positive_map'][:, 0]
    valid_tgt = (end_points['box_label_mask'][:, 0] > 0) & (pmap > 0).any(dim=-1)

    batch_size = boxes.shape[0]
    device = boxes.device
    b_arange = torch.arange(batch_size, device=device)

    if is_teacher:
        s_pos = _evaluator_pos_scores(end_points, prefix=prefix)
        q0 = _extract_target_match_idx(
            end_points, gt_target, boxes, s_pos, pos_thr=pos_thr
        )
        ious = aabb_iou(boxes, gt_target)
        out_mask = ious < float(neg_iou_thresh)
        has_out = out_mask.any(dim=-1)
        s_out = s_pos.masked_fill(~out_mask, float('-inf'))
        s_out_max = torch.where(
            has_out, s_out.max(dim=-1).values, torch.zeros_like(s_pos[:, 0])
        )
        margin = s_pos[b_arange, q0] - s_out_max
        top1_q = s_pos.argmax(dim=-1)
        top1_iou = aabb_iou(
            boxes[b_arange, top1_q].unsqueeze(1), gt_target
        ).squeeze(1)
        tgt_box = boxes[b_arange, q0].float()
        sym_op = end_points.get('dual_sym_op')
        if sym_op is None:
            sym_op = torch.zeros((batch_size, 3), dtype=torch.long, device=device)
        else:
            sym_op = sym_op.to(device=device, dtype=torch.long)
        return dict(
            tgt_box=tgt_box,
            gt_target=gt_target,
            sym_op=sym_op,
            margin=margin.detach(),
            top1_iou=top1_iou.detach(),
            usable=valid_tgt,
        )

    zero_scores = boxes.new_zeros((batch_size, boxes.shape[1]))
    q0 = _extract_target_match_idx(
        end_points, gt_target, boxes, zero_scores, pos_thr=pos_thr
    )
    tgt_box = pred_boxes_live[b_arange, q0].float()
    return dict(
        tgt_box=tgt_box,
        usable=valid_tgt,
    )


def build_box_only_consensus(v0, v1, usable_both, margin_temp=0.2, gate_iou=0.5):
    """Build symmetry-equivariant 3D box consensus with margin-based alpha."""
    temp = max(float(margin_temp), 1e-6)
    alpha = torch.sigmoid((v0['margin'] - v1['margin']) / temp)

    b0 = v0['tgt_box'].detach()
    b1_in_v0 = invert_sym_on_boxes(v1['tgt_box'].detach(), v1['sym_op'])
    b_bar_v0 = (alpha[:, None] * b0 + (1.0 - alpha[:, None]) * b1_in_v0).detach()
    b_bar_v1 = apply_sym_to_boxes(b_bar_v0, v1['sym_op']).detach()
    cons_box_iou = aabb_iou(b_bar_v0.unsqueeze(1), v0['gt_target']).squeeze(1)

    if gate_iou > 0:
        hit0 = v0['top1_iou'] > gate_iou
        hit1 = v1['top1_iou'] > gate_iou
        geo_ok = hit0 | hit1
        box_iou_ok = cons_box_iou >= gate_iou
        rescued_raw = hit0 ^ hit1
    else:
        geo_ok = usable_both
        box_iou_ok = usable_both
        rescued_raw = torch.zeros_like(usable_both)

    hit_box = usable_both & geo_ok & box_iou_ok
    rescued = hit_box & rescued_raw
    return dict(
        b_bar_v0=b_bar_v0,
        b_bar_v1=b_bar_v1,
        cons_box_iou=cons_box_iou.detach(),
        usable_base=usable_both,
        hit_box=hit_box,
        rescued=rescued,
        alpha=alpha.detach(),
        margin0=v0['margin'].detach(),
        margin1=v1['margin'].detach(),
    )


def box_only_consensus_loss(stu_view, cons_ref, valid_box, view_idx=0):
    """Compute equivariant 3D box consensus loss on matched target query q0."""
    zero_box = stu_view['tgt_box'].sum() * 0.0
    if valid_box is None or not bool(valid_box.any()):
        return zero_box

    b_tgt_all = (
        cons_ref['b_bar_v0'] if int(view_idx) == 0 else cons_ref['b_bar_v1']
    )
    sb = stu_view['tgt_box'][valid_box]
    tb = b_tgt_all[valid_box].detach()
    l1 = (
        F.l1_loss(sb[:, :3], tb[:, :3], reduction='none').sum(-1)
        + 0.5 * F.l1_loss(sb[:, 3:], tb[:, 3:], reduction='none').sum(-1)
    )
    giou = generalized_box_iou3d(
        box_cxcyczwhd_to_xyzxyz(sb),
        box_cxcyczwhd_to_xyzxyz(tb),
    ).diagonal()
    return (l1 + 0.2 * (1.0 - giou)).mean()
