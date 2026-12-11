"""Symmetry-equivariant multi-view consensus for mask, language, and 3D boxes.

Computes output-typed consensus distillation across two symmetry-related views:
- ``L_mask``: target superpoint mask consensus (BCE + Dice)
- ``L_lang``: 7-slot phrase semantic distribution KL (with optional target-only mode)
- ``L_box``: Top-K target-cluster 3D box equivariant consensus (L1 + GIoU)
"""

import torch
import torch.nn.functional as F

from .set_criterion import (
    _iou3d_par, box_cxcyczwhd_to_xyzxyz, generalized_box_iou3d,
)

_CAND_PAD = -2
_CAND_TARGET = -1


def aabb_iou(pred, gt, eps=1e-9):
    """Axis-aligned 3D IoU of ``pred`` [B, Q, 6] against ``gt`` [B, 6]."""
    plo, phi = pred[:, :, :3] - pred[:, :, 3:] * 0.5, pred[:, :, :3] + pred[:, :, 3:] * 0.5
    glo, ghi = gt[:, None, :3] - gt[:, None, 3:] * 0.5, gt[:, None, :3] + gt[:, None, 3:] * 0.5
    lo, hi = torch.max(plo, glo), torch.min(phi, ghi)
    inter = (hi - lo).clamp(min=0).prod(-1)
    pvol = (phi - plo).clamp(min=0).prod(-1)
    gvol = (ghi - glo).clamp(min=0).prod(-1)
    return inter / (pvol + gvol - inter).clamp(min=eps)


def _select_candidate_ids(boxes, all_boxes, obj_mask, distractor_ids, target_ids,
                          valid_tgt, q_scores, min_candidates=4,
                          iou_thresh=0.25):
    """Build per-sample candidate object IDs: target (slot 0) + distractors."""
    batch_size = boxes.shape[0]
    max_obj = all_boxes.shape[1]
    device = boxes.device
    boxes_d = boxes.detach()
    q_d = q_scores.detach()

    id_lists = []
    for b in range(batch_size):
        if not bool(valid_tgt[b]):
            id_lists.append([])
            continue
        tid = int(target_ids[b].item()) if target_ids is not None else -1
        chosen = [_CAND_TARGET]
        seen = {tid} if 0 <= tid < max_obj else set()
        if distractor_ids is not None:
            for raw_d in distractor_ids[b].tolist():
                d = int(raw_d)
                if 0 <= d < max_obj and bool(obj_mask[b, d]) and d not in seen:
                    chosen.append(d)
                    seen.add(d)
        need = max(0, int(min_candidates) - len(chosen))
        if need > 0:
            valid_idx = obj_mask[b].nonzero(as_tuple=False).squeeze(-1)
            others = [int(i) for i in valid_idx.tolist() if int(i) not in seen]
            if others:
                other_t = torch.tensor(others, dtype=torch.long, device=device)
                iou_o, _ = _iou3d_par(
                    box_cxcyczwhd_to_xyzxyz(boxes_d[b]),
                    box_cxcyczwhd_to_xyzxyz(all_boxes[b, other_t]),
                )
                matched_o = iou_o > iou_thresh
                has_mo = matched_o.any(dim=0)
                sc_o = q_d[b].unsqueeze(-1).expand_as(matched_o)
                sc_o = sc_o.masked_fill(~matched_o, float('-inf'))
                sc_o = torch.where(has_mo.unsqueeze(0), sc_o, torch.zeros_like(sc_o))
                best_o = sc_o.max(dim=0).values
                fb_o = q_d[b, iou_o.argmax(dim=0)]
                other_scores = torch.where(has_mo, best_o, fb_o)
                k_take = min(need, len(others))
                top_idx = other_scores.topk(k_take, dim=0).indices.tolist()
                for j in top_idx:
                    chosen.append(others[j])
        id_lists.append(chosen)

    max_k = max((len(c) for c in id_lists), default=1)
    max_k = max(max_k, 1)
    out_cand_ids = torch.full(
        (batch_size, max_k), _CAND_PAD, dtype=torch.long, device=device
    )
    for b, chosen in enumerate(id_lists):
        if chosen:
            out_cand_ids[b, :len(chosen)] = torch.tensor(
                chosen, dtype=torch.long, device=device
            )
    return out_cand_ids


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


def _evaluator_signed_scores(end_points, prefix='last_'):
    """Detached Pos and Sem query scores matching GroundingEvaluator."""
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

    proj_q = end_points[f'{prefix}proj_queries'].detach().float()
    proj_t = end_points['proj_tokens'].detach().float()
    seq_len = proj_t.shape[1]
    sim = torch.matmul(proj_q, proj_t.transpose(-1, -2)) / 0.07
    tokenized = end_points.get('tokenized')
    if tokenized is not None and 'attention_mask' in tokenized:
        attn = tokenized['attention_mask'][:, :seq_len].to(
            device=sim.device, dtype=torch.bool
        )
        has_attn = attn.any(dim=-1, keepdim=True).unsqueeze(1)
        sim = sim.masked_fill(~attn.unsqueeze(1), float('-inf'))
        sim = torch.where(has_attn, sim, torch.zeros_like(sim))
    sem_probs = F.softmax(sim, dim=-1)
    s_sem = torch.einsum('bqt,bt->bq', sem_probs, signed_w[:, :seq_len])
    return s_pos.detach(), s_sem.detach()


def build_7slot_masks(end_points, seq_len):
    """Partition valid tokens into 7 mutually exclusive phrase slots.

    Slots: {0: main, 1: mod, 2: pron, 3: rel, 4: other, 5: rest, 6: not_mentioned}.
    """
    pmap = end_points['positive_map'][:, 0, :seq_len] > 0
    batch_size = pmap.shape[0]
    device = pmap.device

    tokenized = end_points.get('tokenized')
    if tokenized is not None and 'attention_mask' in tokenized:
        attn = tokenized['attention_mask'][:, :seq_len].to(
            device=device, dtype=torch.bool
        )
    else:
        attn = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)

    slot6 = torch.zeros_like(attn)
    inds = (attn.sum(dim=1) - 1).clamp(min=0)
    b_idx = torch.arange(batch_size, device=device)
    has_tok = attn.any(dim=1)
    slot6[b_idx[has_tok], inds[has_tok]] = True
    slot6[b_idx[has_tok], (inds[has_tok] - 1).clamp(min=0)] = True

    avail = attn & ~slot6
    slot0 = pmap & avail

    def _next_slot(key, taken):
        val = end_points.get(key)
        if val is None:
            return torch.zeros_like(avail)
        return (val[:, 0, :seq_len] > 0) & avail & ~taken

    taken = slot0
    slot1 = _next_slot('modify_positive_map', taken)
    taken = taken | slot1
    slot2 = _next_slot('pron_positive_map', taken)
    taken = taken | slot2
    slot3 = _next_slot('rel_positive_map', taken)
    taken = taken | slot3
    slot4 = _next_slot('other_entity_map', taken)
    taken = taken | slot4
    slot5 = avail & ~taken

    slot_mask = torch.stack(
        [slot0, slot1, slot2, slot3, slot4, slot5, slot6], dim=1
    ).float()
    return slot_mask, attn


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


def extract_mask_lang_view(end_points, cand_obj_ids=None, min_candidates=4,
                           target_iou_thresh=0.5, iou_thresh=0.25,
                           prefix='last_', detach_visual=False,
                           box_cons_topk=4):
    """Extract target superpoint masks, 7-slot language distributions, and target boxes.

    Zero direct gradients reach ``last_sem_cls_scores`` or ``proj_tokens``.
    """
    proj_q = end_points[f'{prefix}proj_queries']
    proj_tok = end_points['proj_tokens'].detach().float()
    pred_boxes_live = torch.cat([
        end_points[f'{prefix}center'],
        end_points[f'{prefix}pred_size'].clamp(min=1e-6),
    ], dim=-1)
    boxes = pred_boxes_live.detach()
    pmap = end_points['positive_map'][:, 0]
    gt_target = torch.cat([
        end_points['center_label'][:, 0],
        end_points['size_gts'][:, 0].clamp(min=1e-6),
    ], dim=-1).detach()
    all_boxes = end_points['all_bboxes'].detach()
    obj_mask = end_points['all_bbox_label_mask'].bool()
    distractor_ids = end_points.get('distractor_ids')
    target_ids = end_points.get('target_id')

    batch_size = proj_q.shape[0]
    seq_len = proj_tok.shape[1]
    device = proj_q.device

    s_pos, s_sem = _evaluator_signed_scores(end_points, prefix=prefix)
    valid_tgt = (end_points['box_label_mask'][:, 0] > 0) & (pmap > 0).any(dim=-1)

    b_arange = torch.arange(batch_size, device=device)
    top1_pos_q = s_pos.argmax(dim=-1)
    top1_sem_q = s_sem.argmax(dim=-1)
    top1_iou_pos = aabb_iou(
        boxes[b_arange, top1_pos_q].unsqueeze(1), gt_target
    ).squeeze(1)
    top1_iou_sem = aabb_iou(
        boxes[b_arange, top1_sem_q].unsqueeze(1), gt_target
    ).squeeze(1)

    if cand_obj_ids is None:
        out_cand_ids = _select_candidate_ids(
            boxes, all_boxes, obj_mask, distractor_ids, target_ids,
            valid_tgt, s_sem, min_candidates=min_candidates,
            iou_thresh=iou_thresh,
        )
    else:
        out_cand_ids = cand_obj_ids.to(device=device, dtype=torch.long)

    cand_mask = out_cand_ids != _CAND_PAD
    max_k = out_cand_ids.shape[1]

    tgt_q = _extract_target_match_idx(
        end_points, gt_target, boxes, s_sem, pos_thr=target_iou_thresh
    )
    cand_q_idx = torch.zeros((batch_size, max_k), dtype=torch.long, device=device)
    cand_s_pos = boxes.new_zeros((batch_size, max_k))
    cand_s_sem = boxes.new_zeros((batch_size, max_k))

    k_box = max(1, int(box_cons_topk))
    box_cluster_idx = torch.zeros((batch_size, k_box), dtype=torch.long, device=device)
    box_cluster_mask = torch.zeros((batch_size, k_box), dtype=torch.bool, device=device)
    tgt_ious = aabb_iou(boxes, gt_target)

    for b in range(batch_size):
        n_cand = int(cand_mask[b].sum().item())
        if n_cand < 2 or not bool(valid_tgt[b]):
            continue
        q0 = tgt_q[b]
        cand_q_idx[b, 0] = q0
        if n_cand > 1:
            ids_rest = out_cand_ids[b, 1:n_cand]
            c_boxes = all_boxes[b, ids_rest]
            iou, _ = _iou3d_par(
                box_cxcyczwhd_to_xyzxyz(boxes[b]),
                box_cxcyczwhd_to_xyzxyz(c_boxes),
            )
            matched = iou >= iou_thresh
            has_match = matched.any(dim=0)
            sc = s_sem[b].unsqueeze(-1).expand_as(matched)
            sc = sc.masked_fill(~matched, float('-inf'))
            sc = torch.where(has_match.unsqueeze(0), sc, torch.zeros_like(sc))
            q_matched = sc.argmax(dim=0)
            q_fallback = iou.argmax(dim=0)
            cand_q_idx[b, 1:n_cand] = torch.where(has_match, q_matched, q_fallback)

        q_b = cand_q_idx[b, :n_cand]
        cand_s_pos[b, :n_cand] = s_pos[b, q_b]
        cand_s_sem[b, :n_cand] = s_sem[b, q_b]

        box_cluster_idx[b, 0] = q0
        box_cluster_mask[b, 0] = True
        if k_box > 1:
            extra_mask = tgt_ious[b] >= iou_thresh
            extra_mask[q0] = False
            n_extra = int(extra_mask.sum().item())
            if n_extra > 0:
                take = min(k_box - 1, n_extra)
                sc_extra = s_pos[b].masked_fill(~extra_mask, float('-inf'))
                top_extra = sc_extra.topk(take, dim=0).indices
                box_cluster_idx[b, 1:1 + take] = top_extra
                box_cluster_mask[b, 1:1 + take] = True

    usable = valid_tgt & (cand_mask.sum(dim=-1) >= 2)

    q_gather = proj_q[b_arange.unsqueeze(-1), cand_q_idx].float()
    if detach_visual:
        q_gather = q_gather.detach()
    slot_mask, attn = build_7slot_masks(end_points, seq_len)
    sim = torch.einsum('bkd,bld->bkl', q_gather, proj_tok) / 0.07
    has_attn = attn.any(dim=-1, keepdim=True).unsqueeze(1)
    sim = sim.masked_fill(~attn.unsqueeze(1), float('-inf'))
    sim = torch.where(has_attn, sim, torch.zeros_like(sim))
    tok_probs = F.softmax(sim, dim=-1)
    slot_probs = torch.einsum('bkl,bsl->bks', tok_probs, slot_mask)
    slot_probs = slot_probs / slot_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)

    sp_masks_raw = end_points['sp_last_pred_masks']
    tgt_sp_masks = []
    for b in range(batch_size):
        m_b = sp_masks_raw[b][cand_q_idx[b, 0]].float()
        if detach_visual:
            m_b = m_b.detach()
        tgt_sp_masks.append(m_b)

    tgt_box = pred_boxes_live[b_arange, cand_q_idx[:, 0]].float()
    box_cluster_boxes = pred_boxes_live[
        b_arange.unsqueeze(-1), box_cluster_idx
    ].float()
    if detach_visual:
        tgt_box = tgt_box.detach()
        box_cluster_boxes = box_cluster_boxes.detach()

    sym_op = end_points.get('dual_sym_op')
    if sym_op is None:
        sym_op = torch.zeros((batch_size, 3), dtype=torch.long, device=device)
    else:
        sym_op = sym_op.to(device=device, dtype=torch.long)

    return dict(
        cand_ids=out_cand_ids,
        cand_mask=cand_mask,
        cand_q_idx=cand_q_idx,
        cand_s_pos=cand_s_pos.detach(),
        cand_s_sem=cand_s_sem.detach(),
        slot_probs=slot_probs,
        tgt_sp_masks=tgt_sp_masks,
        tgt_box=tgt_box,
        gt_target=gt_target,
        sym_op=sym_op,
        box_cluster_boxes=box_cluster_boxes,
        box_cluster_mask=box_cluster_mask,
        usable=usable,
        top1_iou_pos=top1_iou_pos.detach(),
        top1_iou_sem=top1_iou_sem.detach(),
    )


def build_mask_lang_consensus(v0, v1, usable_both, cand_score_temp=0.1,
                              gate_iou=0.5):
    """Build posterior-weighted teacher consensus for L_mask, L_lang, and L_box."""
    m = v0['cand_mask']
    has_any = m.any(dim=-1, keepdim=True)

    def _cand_post(s0, s1):
        l0 = (s0 / cand_score_temp).masked_fill(~m, float('-inf'))
        l1 = (s1 / cand_score_temp).masked_fill(~m, float('-inf'))
        l0 = torch.where(has_any, l0, torch.zeros_like(l0))
        l1 = torch.where(has_any, l1, torch.zeros_like(l1))
        p0 = torch.where(m, F.softmax(l0, dim=-1), torch.zeros_like(l0))
        p1 = torch.where(m, F.softmax(l1, dim=-1), torch.zeros_like(l1))
        a0 = p0[:, 0] / (p0[:, 0] + p1[:, 0] + 1e-6)
        a1 = 1.0 - a0
        p_mix = a0[:, None] * p0 + a1[:, None] * p1
        top1_ok = p_mix.masked_fill(~m, -1.0).argmax(dim=-1) == 0
        return a0, a1, top1_ok

    a_pos_0, a_pos_1, cons_pos_ok = _cand_post(v0['cand_s_pos'], v1['cand_s_pos'])
    a_sem_0, a_sem_1, cons_sem_ok = _cand_post(v0['cand_s_sem'], v1['cand_s_sem'])

    r_bar = (
        a_sem_0[:, None, None] * v0['slot_probs'].detach()
        + a_sem_1[:, None, None] * v1['slot_probs'].detach()
    )
    r_bar = r_bar / r_bar.sum(dim=-1, keepdim=True).clamp(min=1e-9)

    m_bar = [
        (
            a_pos_0[b] * v0['tgt_sp_masks'][b].detach().sigmoid()
            + a_pos_1[b] * v1['tgt_sp_masks'][b].detach().sigmoid()
        ).detach()
        for b in range(len(v0['tgt_sp_masks']))
    ]

    b0 = v0['tgt_box'].detach()
    b1_in_v0 = invert_sym_on_boxes(v1['tgt_box'].detach(), v1['sym_op'])
    b_bar_v0 = (a_pos_0[:, None] * b0 + a_pos_1[:, None] * b1_in_v0).detach()
    b_bar_v1 = apply_sym_to_boxes(b_bar_v0, v1['sym_op']).detach()
    cons_box_iou = aabb_iou(b_bar_v0.unsqueeze(1), v0['gt_target']).squeeze(1)

    valid_rows = usable_both & (m.sum(dim=-1) >= 2)
    if gate_iou > 0:
        hit_p0 = v0['top1_iou_pos'] > gate_iou
        hit_p1 = v1['top1_iou_pos'] > gate_iou
        hit_s0 = v0['top1_iou_sem'] > gate_iou
        hit_s1 = v1['top1_iou_sem'] > gate_iou
        geo_pos_ok = hit_p0 | hit_p1
        geo_sem_ok = hit_s0 | hit_s1
        box_iou_ok = cons_box_iou >= gate_iou
        rescued_pos_raw = hit_p0 ^ hit_p1
        rescued_sem_raw = hit_s0 ^ hit_s1
    else:
        geo_pos_ok = valid_rows
        geo_sem_ok = valid_rows
        box_iou_ok = valid_rows
        rescued_pos_raw = torch.zeros_like(valid_rows)
        rescued_sem_raw = torch.zeros_like(valid_rows)

    hit_mask = valid_rows & cons_pos_ok & geo_pos_ok
    hit_lang = valid_rows & cons_sem_ok & geo_sem_ok
    hit_box = hit_mask & box_iou_ok
    return dict(
        cand_mask=m,
        cand_ids=v0['cand_ids'],
        r_bar=r_bar.detach(),
        m_bar=m_bar,
        b_bar_v0=b_bar_v0,
        b_bar_v1=b_bar_v1,
        cons_box_iou=cons_box_iou.detach(),
        usable_base=valid_rows,
        hit_mask=hit_mask,
        hit_lang=hit_lang,
        hit_box=hit_box,
        rescued_pos=hit_mask & rescued_pos_raw,
        rescued_sem=hit_lang & rescued_sem_raw,
        alpha_pos=a_pos_0.detach(),
        alpha_sem=a_sem_0.detach(),
    )


def mask_lang_consensus_loss(stu_view, cons_ref, valid_mask, valid_lang,
                             valid_box=None, view_idx=0, w_mask=0.5,
                             w_lang=0.25, w_box=0.0, lang_target_only=False):
    """Compute target mask (L_mask) + 7-slot KL (L_lang) + equivariant box (L_box)."""
    m_bar = cons_ref['m_bar']
    stu_masks = stu_view['tgt_sp_masks']
    zero_mask = stu_masks[0].sum() * 0.0
    if w_mask > 0 and bool(valid_mask.any()):
        mask_losses = []
        for b in range(len(stu_masks)):
            if not bool(valid_mask[b]):
                continue
            z_s = stu_masks[b].float()
            t_m = m_bar[b].float().detach().clamp(0.0, 1.0)
            bce = F.binary_cross_entropy_with_logits(z_s, t_m)
            p_s = z_s.sigmoid()
            dice = 1.0 - (2.0 * (p_s * t_m).sum() + 1.0) / (
                p_s.sum() + t_m.sum() + 1.0
            )
            mask_losses.append(bce + dice)
        loss_mask = torch.stack(mask_losses).mean()
    else:
        loss_mask = zero_mask

    zero_lang = stu_view['slot_probs'].sum() * 0.0
    if w_lang > 0 and bool(valid_lang.any()):
        r_t = cons_ref['r_bar'][valid_lang].detach().clamp(min=1e-7)
        r_s = stu_view['slot_probs'][valid_lang].clamp(min=1e-7)
        if lang_target_only:
            loss_lang = (r_t[:, 0] * (r_t[:, 0].log() - r_s[:, 0].log())).sum(
                dim=-1
            ).mean()
        else:
            cm = cons_ref['cand_mask'][valid_lang]
            kl_mat = (r_t * (r_t.log() - r_s.log())).sum(dim=-1)
            kl_mat = kl_mat.masked_fill(~cm, 0.0)
            denom_k = cm.sum(dim=-1).to(kl_mat.dtype).clamp(min=1.0)
            loss_lang = (kl_mat.sum(dim=-1) / denom_k).mean()
    else:
        loss_lang = zero_lang

    zero_box = stu_view['box_cluster_boxes'].sum() * 0.0
    if w_box > 0 and valid_box is not None and bool(valid_box.any()):
        b_tgt_all = (
            cons_ref['b_bar_v0'] if int(view_idx) == 0 else cons_ref['b_bar_v1']
        ).detach()
        b_tgt = b_tgt_all[valid_box]
        stu_b = stu_view['box_cluster_boxes'][valid_box]
        bmask = stu_view['box_cluster_mask'][valid_box]
        box_losses = []
        for b in range(stu_b.shape[0]):
            mb = bmask[b]
            if not bool(mb.any()):
                continue
            sb = stu_b[b, mb]
            tb = b_tgt[b:b + 1].expand_as(sb)
            l1 = (
                F.l1_loss(sb[:, :3], tb[:, :3], reduction='none').sum(-1)
                + 0.5 * F.l1_loss(sb[:, 3:], tb[:, 3:], reduction='none').sum(-1)
            )
            giou = generalized_box_iou3d(
                box_cxcyczwhd_to_xyzxyz(sb),
                box_cxcyczwhd_to_xyzxyz(tb),
            )[:, 0]
            box_losses.append((l1 + 0.2 * (1.0 - giou)).mean())
        loss_box = torch.stack(box_losses).mean() if box_losses else zero_box
    else:
        loss_box = zero_box

    total = w_mask * loss_mask + w_lang * loss_lang + w_box * loss_box
    return total, loss_mask.detach(), loss_lang.detach(), loss_box.detach()
