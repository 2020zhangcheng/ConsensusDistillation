# ------------------------------------------------------------------------
# Modification: EDA
# Created: 05/21/2022
# Author: Yanmin Wu
# E-mail: wuyanminmax@gmail.com
# https://github.com/yanmin-wu/EDA 
# ------------------------------------------------------------------------
# BEAUTY DETR
# Copyright (c) 2022 Ayush Jain & Nikolaos Gkanatsios
# Licensed under CC-BY-NC [see LICENSE for details]
# All Rights Reserved
# ------------------------------------------------------------------------
"""Dataset and data loader."""

import csv
from collections import defaultdict
import json
import os
import random
import re
from six.moves import cPickle

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import RobertaTokenizerFast

from data.model_util_scannet import ScannetDatasetConfig
from data.scannet_utils import read_label_mapping
from .visual_data_handlers import Scan

from .annotation_parsing import get_positive_map, Scene_graph_parse
from .data_augmentation import rot_x, rot_y, rot_z

NUM_CLASSES = 485
DC = ScannetDatasetConfig(NUM_CLASSES)
DC18 = ScannetDatasetConfig(18)
MAX_NUM_OBJ = 132

# Words that encode handedness from the viewer's point of view. A reflection
# across the YZ plane (x -> -x) turns "left" into "right", so a mirrored scene
# is only label-consistent if these words are swapped as well.
_CHIRALITY_WORDS = {
    'left': 'right', 'right': 'left',
    'leftmost': 'rightmost', 'rightmost': 'leftmost',
}
_CHIRALITY_RE = re.compile(r'\b(leftmost|rightmost|left|right)\b', re.I)

# Adverbial "right" modifiers (e.g. "right next to", "right behind",
# "right in front of") express immediacy/precision rather than handedness
# and must NOT be flipped to "left" unless preceded by a handedness cue.
_ADV_RIGHT_NEXT = frozenset({
    'next', 'behind', 'above', 'under', 'below', 'beside', 'near', 'by',
    'on', 'at', 'across', 'opposite', 'against', 'between', 'inside',
    'outside', 'underneath', 'over',
})
_HANDED_RIGHT_PREV = frozenset({
    'the', 'a', 'an', 'its', 'your', 'my', 'his', 'her', 'our', 'their',
    'far', 'top', 'bottom', 'front', 'back', 'upper', 'lower', 'from',
    'to', 'on',
})
_ADV_RIGHT_IN_FRONT_RE = re.compile(r'^in\s+front\b', re.I)
_ADV_RIGHT_NEXT_WORD_RE = re.compile(r'^([a-z]+)\b', re.I)
_PREV_TOKEN_RE = re.compile(r'([a-z]+|[^\s\w])\s*$', re.I)

# Words whose meaning depends on the viewer's frame of reference. A sentence
# containing any of them must not be rotated or reflected.
_VIEW_DEP_WORDS = frozenset({
    'front', 'behind', 'back', 'left', 'right', 'facing',
    'leftmost', 'rightmost', 'looking', 'across',
})

# Discrete D4 group actions encoded as (yz_flip, theta_z) applied in order:
# first optionally negate x (x -> -x), then rotate around +z by theta_z.
_D4_REFLECTIONS = ((True, 0.0), (True, 90.0), (True, 180.0), (True, 270.0))
_D4_NON_IDENTITY = (
    (False, 90.0), (False, 180.0), (False, 270.0),
    (True, 0.0), (True, 90.0), (True, 180.0), (True, 270.0),
)


def _iter_chirality_matches(caption):
    """Yield handedness regex matches, skipping adverbial uses of 'right'."""
    for match in _CHIRALITY_RE.finditer(caption):
        word_low = match.group(0).lower()
        if word_low == 'right':
            pm = _PREV_TOKEN_RE.search(caption[:match.start()])
            prev_tok = pm.group(1).lower() if pm else ''
            if prev_tok not in _HANDED_RIGHT_PREV:
                tail = caption[match.end():].lstrip()
                if _ADV_RIGHT_IN_FRONT_RE.match(tail):
                    continue
                nm = _ADV_RIGHT_NEXT_WORD_RE.match(tail)
                if nm and nm.group(1).lower() in _ADV_RIGHT_NEXT:
                    continue
        yield match


def _has_chirality_word(caption):
    """Return True if caption contains a true left/right handedness cue."""
    return any(_iter_chirality_matches(caption))


def _swap_chirality_words(caption):
    """Swap left/right words in a normalised caption.

    Returns the new caption plus the ``(start, old_length, new_length)`` edits,
    which the callers hand to ``_shift_char_span`` to move the parse's character
    spans along with the words (``left`` -> ``right`` grows by one character,
    the other way round it shrinks by one).
    """
    pieces = []
    shifts = []
    last = 0
    for match in _iter_chirality_matches(caption):
        word = match.group(0)
        replacement = _CHIRALITY_WORDS[word.lower()]
        pieces.append(caption[last:match.start()])
        pieces.append(replacement)
        shifts.append((match.start(), len(word), len(replacement)))
        last = match.end()
    pieces.append(caption[last:])
    return ''.join(pieces), shifts


def _map_span_start(pos, edits):
    """Map one character position through the rewrites."""
    delta = 0
    for start, old_len, new_len in edits:
        if pos >= start + old_len:
            delta += new_len - old_len
        elif pos > start:
            # inside a rewritten phrase: collapse onto its new start
            return start + delta
    return pos + delta


def _map_span_end(pos, edits):
    """Map an exclusive end position; a rewritten phrase is covered entirely."""
    delta = 0
    for start, old_len, new_len in edits:
        if pos <= start:
            break
        if pos < start + old_len:
            return start + delta + new_len
        delta += new_len - old_len
    return pos + delta


def _shift_char_span(span, edits):
    """Move a ``[start, end)`` character span to the rewritten caption.

    ``edits`` are ``(start, old_length, new_length)`` triples in caption order.
    A span that overlaps a rewritten phrase is widened to cover the whole
    replacement: the parse marks phrases that *contain* the rewritten words
    (``rel_char_span`` of "on the left of", the per-token spans of "in front
    of"), and those have to end up on the new wording instead of a stale slice.
    """
    start, end = int(span[0]), int(span[1])
    if end <= start:                       # padding row
        return [start, end]
    return [_map_span_start(start, edits), _map_span_end(end, edits)]

# Paraphrases for view-dependent words that are NOT handedness words. Every
# replacement below already occurs in the training set (ScanRefer train sentence
# counts: in front of 2690 / ahead of 14 / behind 1550 / in back of 6 /
# on the back of 38 / facing 1758 / looking at 27 / across from 323 /
# opposite ~15 as a preposition), and each pair means the same spatial relation,
# so the geometry, the boxes and the target stay valid.
_VIEW_SYNONYMS = {
    'in front of': ['ahead of'],
    'ahead of': ['in front of'],
    'behind': ['in back of'],
    'in back of': ['behind'],
    'on the back of': ['behind'],
    'facing': ['looking at'],
    'looking at': ['facing'],
    'facing toward': ['looking toward'],
    'looking toward': ['facing toward'],
    'facing towards': ['looking towards'],
    'looking towards': ['facing towards'],
    'across from': ['opposite'],
    'opposite': ['across from'],
}

# Longest phrase first, so "in front of" wins over "front", "on the back of"
# over "back", "across from" over "across" and "facing towards" over "facing".
# Hyphenated compounds ("front-facing") are excluded by the lookarounds.
_VIEW_SYN_RE = re.compile(
    r'(?<![a-z\-])(?:' + '|'.join(
        re.escape(k) for k in sorted(_VIEW_SYNONYMS, key=len, reverse=True)
    ) + r')(?![a-z\-])', re.I)

# "facing away from" is the opposite relation and "facing left/right" carries
# handedness, so neither may be rewritten here.
_VIEW_SYN_BLOCK_NEXT = {'facing': {'away', 'left', 'right'}}
# "opposite" is a relation only when it takes a determiner ("opposite the bed");
# "the opposite side / wall / corner" is a different construction.
_VIEW_SYN_NEED_NEXT = {'opposite': {'the', 'a', 'an', 'this', 'that'}}

# View-independent relations (bucket C). Only pairs that entail each other both
# ways are listed: "near"/"close to" (weaker than "next to") and "above" (allows
# a gap, unlike "on top of") would make the sentence disagree with the scene, so
# they are deliberately absent. Counts are ScanRefer-train occurrences in bucket
# C: next to 3106 / beside 200, under 946 / underneath 201 / beneath 72,
# between 1558 / in between 375, in the corner of 378 / at the corner of 98,
# on top of 652 / atop 42.
_REL_SYNONYMS = {
    'next to': ['beside'],
    'beside': ['next to'],
    'under': ['underneath', 'beneath'],
    'underneath': ['under'],
    'beneath': ['under'],
    'between': ['in between'],
    'in between': ['between'],
    'in the corner of': ['at the corner of'],
    'at the corner of': ['in the corner of'],
    'on top of': ['atop'],
    'atop': ['on top of'],
}

# Handedness phrases (bucket A), rewritten independently of the left/right word
# swap. All four surface forms are attested (to the left of 3615, on the left
# side of 675, on the left of 175; same on the right).
_CHIRAL_SYNONYMS = {
    'to the left of': ['on the left side of'],
    'on the left side of': ['to the left of'],
    'on the left of': ['to the left of'],
    'to the right of': ['on the right side of'],
    'on the right side of': ['to the right of'],
    'on the right of': ['to the right of'],
}

_REL_SYN_RE = re.compile(
    r'(?<![a-z\-])(?:' + '|'.join(
        re.escape(k) for k in sorted(_REL_SYNONYMS, key=len, reverse=True)
    ) + r')(?![a-z\-])', re.I)
_CHIRAL_SYN_RE = re.compile(
    r'(?<![a-z\-])(?:' + '|'.join(
        re.escape(k) for k in sorted(_CHIRAL_SYNONYMS, key=len, reverse=True)
    ) + r')(?![a-z\-])', re.I)


def _swap_table_synonyms(caption, prob, table, pattern):
    """Rewrite the phrases of ``table`` (no extra guards needed).

    Same contract as ``_swap_view_synonyms``: the probability is drawn once per
    caption, every match is rewritten if it fires, and the result is the new
    caption plus the ``(start, old_length, new_length)`` edits that move the
    parse's character spans.
    """
    if np.random.random() >= prob:
        return caption, []

    pieces, shifts, last = [], [], 0
    for match in pattern.finditer(caption):
        word = match.group(0)
        key = word.lower()
        replacements = table.get(key)
        if not replacements:
            continue
        new = str(np.random.choice(replacements))
        if word[0].isupper():
            new = new[0].upper() + new[1:]
        pieces.append(caption[last:match.start()])
        pieces.append(new)
        shifts.append((match.start(), len(word), len(new)))
        last = match.end()
    pieces.append(caption[last:])
    return ''.join(pieces), shifts



def _swap_view_synonyms(caption, prob):
    """Rewrite view-dependent phrases into corpus-attested synonyms.

    ``prob`` is drawn **once per caption**: either every eligible phrase of the
    sentence is rewritten or none is. Returns the new caption plus the
    ``(start, old_length, new_length)`` edits used to move the parse's character
    spans (``in front of`` -> ``ahead of`` shrinks by three characters, the other
    way round it grows by three). An empty list means "nothing was replaced",
    which the caller treats as a failed paraphrase.
    """
    if np.random.random() >= prob:
        return caption, []

    pieces = []
    shifts = []
    last = 0
    for match in _VIEW_SYN_RE.finditer(caption):
        word = match.group(0)
        key = word.lower()
        replacements = _VIEW_SYNONYMS.get(key)
        if not replacements:
            continue
        tail = caption[match.end():].lstrip(' ')
        nxt = tail.split(' ', 1)[0].strip('.,;:').lower() if tail else ''
        if nxt in _VIEW_SYN_BLOCK_NEXT.get(key, ()):
            continue
        need = _VIEW_SYN_NEED_NEXT.get(key)
        if need is not None and nxt not in need:
            continue
        new = str(np.random.choice(replacements))
        if word[0].isupper():
            new = new[0].upper() + new[1:]
        pieces.append(caption[last:match.start()])
        pieces.append(new)
        shifts.append((match.start(), len(word), len(new)))
        last = match.end()
    pieces.append(caption[last:])
    return ''.join(pieces), shifts


class Joint3DDataset(Dataset):
    """Dataset for 3D visual grounding on ScanRefer, NR3D, and ScanNet prompts."""

    def __init__(self, dataset_dict={'scanrefer': 1, 'scannet': 10},
                 test_dataset='scanrefer',
                 split='train', overfit=False,
                 data_path='./',
                 use_color=False,
                 wo_obj_name="None",
                 mirror_chirality_prob=0.0,
                 view_synonym_prob=0.0,
                 rel_synonym_prob=0.0,
                 bucket_b_d4_reflect=False,
                 bucket_c_exact_d4=False,
                 scale_jitter=0.02,
                 color_aug_v2=False,
                 bbox_jitter=True,
                 voxelize=False, voxelizer_cfg=None, pc_range=None,
                 num_point_features=6):
        """Initialize dataset for ScanRefer, NR3D, and ScanNet detection prompts."""
        self.dataset_dict = dataset_dict
        self.test_dataset = test_dataset
        self.split = split
        self.use_color = use_color
        self.overfit = overfit
        self.augment = self.split == 'train'
        self.data_path = data_path
        self.joint_det = (
            'scannet' in dataset_dict
            and len(dataset_dict.keys()) > 1
            and self.split == 'train'
        )
        self.wo_obj_name = wo_obj_name
        self.mirror_chirality_prob = float(mirror_chirality_prob)
        self.view_synonym_prob = float(view_synonym_prob)
        self.rel_synonym_prob = float(rel_synonym_prob)
        self.bucket_b_d4_reflect = bool(bucket_b_d4_reflect)
        self.bucket_c_exact_d4 = bool(bucket_c_exact_d4)
        self.scale_jitter = float(scale_jitter)
        self.color_aug_v2 = bool(color_aug_v2)
        # Disable box jitter during dual-view runs so view alignment stays exact.
        self.bbox_jitter = bool(bbox_jitter)
        self._view_augment = True
        self._item_seed = None

        self.voxelize = voxelize
        self.voxelizer_cfg = voxelizer_cfg
        self.pc_range = None if pc_range is None else np.asarray(pc_range)
        self.num_point_features = num_point_features
        self._voxelizer = None

        self.mean_rgb = np.array([109.8, 97.2, 83.8]) / 256

        self.label_map = read_label_mapping(
            'data/meta_data/scannetv2-labels.combined.tsv',
            label_from='raw_category',
            label_to='id'
        )
        self.label_map18 = read_label_mapping(
            'data/meta_data/scannetv2-labels.combined.tsv',
            label_from='raw_category',
            label_to='nyu40id'
        )
        self.label_mapclass = read_label_mapping(
            'data/meta_data/scannetv2-labels.combined.tsv',
            label_from='raw_category',
            label_to='nyu40class'
        )

        self.tokenizer = RobertaTokenizerFast.from_pretrained(f'{self.data_path}roberta-base/', local_files_only=True)

        print('Loading %s files, take a breath!' % split)

        if not os.path.exists(f'{self.data_path}/{split}_v3scans.pkl'):
            save_data(f'{data_path}/{split}_v3scans.pkl', split, data_path)
        self.scans = unpickle_data(f'{self.data_path}/{split}_v3scans.pkl')
        self.scans = list(self.scans)[0]

        self.superpoints = {}
        for scan in self.scans:
            superpoint = torch.load(os.path.join(f'{self.data_path}/superpoints', self.split, scan + "_superpoint.pth"), weights_only=False)
            self.superpoints[scan] = superpoint

        if self.split != 'train':
            self.annos = self.load_annos(test_dataset)
        else:
            self.annos = []
            for dset, cnt in dataset_dict.items():
                if cnt > 0:
                    _annos = self.load_annos(dset)
                    self.annos += (_annos * cnt)

    def load_annos(self, dset):
        """Load annotations of given dataset."""
        loaders = {
            'nr3d': self.load_nr3d_annos,
            'scanrefer': self.load_scanrefer_annos,
            'scannet': self.load_scannet_annos,
        }
        annos = loaders[dset]()
        if self.overfit:
            annos = annos[:128]
        return annos

    def load_nr3d_annos(self):
        """Load annotations of nr3d."""
        split = self.split
        if split == 'val':
            split = 'test'
        with open('data/meta_data/nr3d_%s_scans.txt' % split) as f:
            scan_ids = set(eval(f.read()))
        with open(self.data_path + 'ReferIt3D/nr3d.csv') as f:
            csv_reader = csv.reader(f)
            headers = next(csv_reader)
            headers = {header: h for h, header in enumerate(headers)}
            annos = [
                {
                    'scan_id': line[headers['scan_id']],
                    'target_id': int(line[headers['target_id']]),
                    'target': line[headers['instance_type']],
                    'utterance': line[headers['utterance']],
                    'dataset': 'nr3d'
                }
                for line in csv_reader
                if line[headers['scan_id']] in scan_ids
                and (
                    str(line[headers['correct_guess']]).lower() == 'true'
                    or split != 'test'
                )
            ]

        Scene_graph_parse(annos)

        for anno in annos:
            anno['distractor_ids'] = [
                ind
                for ind in range(len(self.scans[anno['scan_id']].three_d_objects))
                if self.scans[anno['scan_id']].get_object_instance_label(ind) == anno['target']
                and ind != anno['target_id']
            ][:32]

        return annos

    def load_scanrefer_annos(self):
        """Load annotations of ScanRefer."""
        _path = self.data_path + 'ScanRefer/ScanRefer_filtered'
        split = self.split
        if split in ('val', 'test'):
            split = 'val'
        with open(_path + '_%s.txt' % split) as f:
            scan_ids = [line.rstrip().strip('\n') for line in f.readlines()]
        with open(_path + '_%s.json' % split) as f:
            reader = json.load(f)
        if self.wo_obj_name != "None":
            with open(self.wo_obj_name) as f:
                reader = json.load(f)

        annos = [
            {
                'scan_id': anno['scene_id'],
                'target_id': int(anno['object_id']),
                'distractor_ids': [],
                'utterance': ' '.join(anno['token']),
                'target': ' '.join(str(anno['object_name']).split('_')),
                'dataset': 'scanrefer'
            }
            for anno in reader
            if anno['scene_id'] in scan_ids
        ]

        Scene_graph_parse(annos)

        scene2obj = defaultdict(list)
        sceneobj2used = defaultdict(list)
        for anno in annos:
            nyu_labels = [
                self.label_mapclass[
                    self.scans[anno['scan_id']].get_object_instance_label(ind)
                ]
                for ind in range(len(self.scans[anno['scan_id']].three_d_objects))
            ]
            labels = [DC18.type2class.get(lbl, 17) for lbl in nyu_labels]
            anno['distractor_ids'] = [
                ind
                for ind in range(len(self.scans[anno['scan_id']].three_d_objects))
                if labels[ind] == labels[anno['target_id']]
                and ind != anno['target_id']
            ][:32]
            if anno['target_id'] not in sceneobj2used[anno['scan_id']]:
                sceneobj2used[anno['scan_id']].append(anno['target_id'])
                scene2obj[anno['scan_id']].append(labels[anno['target_id']])

        for anno in annos:
            if anno['scan_id'] not in list(self.scans.keys()):
                continue

            nyu_labels = [
                self.label_mapclass[
                    self.scans[anno['scan_id']].get_object_instance_label(ind)
                ]
                for ind in range(len(self.scans[anno['scan_id']].three_d_objects))
            ]
            labels = [DC18.type2class.get(lbl, 17) for lbl in nyu_labels]
            anno['unique'] = (
                np.array(scene2obj[anno['scan_id']])
                == labels[anno['target_id']]
            ).sum() == 1
        return annos

    def load_scannet_annos(self):
        """Load annotations of scannet."""
        split = 'train' if self.split == 'train' else 'val'
        with open('data/meta_data/scannetv2_%s.txt' % split) as f:
            scan_ids = [line.rstrip() for line in f]

        annos = []
        for scan_id in scan_ids:
            if scan_id not in list(self.scans.keys()):
                continue

            scan = self.scans[scan_id]
            keep = np.array([
                self.label_map[
                    scan.get_object_instance_label(ind)
                ] in DC.nyu40id2class
                for ind in range(len(scan.three_d_objects))
            ])
            if keep.any():
                annos.append({
                    'scan_id': scan_id,
                    'target_id': [],
                    'distractor_ids': [],
                    'utterance': '',
                    'target': [],
                    'dataset': 'scannet'
                })
        if self.split == 'train':
            annos = [
                anno for a, anno in enumerate(annos)
                if a not in {965, 977}
            ]
        return annos

    def _sample_classes(self, scan_id):
        """Sample classes for the scannet detection sentences."""
        scan = self.scans[scan_id]
        sampled_classes = set([
            self.label_map[scan.get_object_instance_label(ind)]
            for ind in range(len(scan.three_d_objects))
        ])
        sampled_classes = list(sampled_classes & set(DC.nyu40id2class))
        if self.split == 'train' and self.random_utt:
            if len(sampled_classes) > 10:
                sampled_classes = random.sample(sampled_classes, 10)
            ret = [DC.class2type[DC.nyu40id2class[i]] for i in sampled_classes]
            random.shuffle(ret)
        else:
            ret = [
                'cabinet', 'bed', 'chair', 'couch', 'table', 'door',
                'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
                'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub',
                'other furniture'
            ]
        return ret

    def _create_scannet_utterance(self, sampled_classes):
        if self.split == 'train' and self.random_utt:
            neg_names = []
            while len(neg_names) < 10:
                _ind = np.random.randint(0, len(DC.class2type))
                if DC.class2type[_ind] not in neg_names + sampled_classes:
                    neg_names.append(DC.class2type[_ind])
            mixed_names = sorted(list(set(sampled_classes + neg_names)))
            random.shuffle(mixed_names)
        else:
            mixed_names = sampled_classes
        return ' . '.join(mixed_names)
    
    # BRIEF point cloud augmentation
    def _augment_small(self, pc, color, rng):
        """Small, view-independent perturbation, applied to *both* views.

        This runs before the dual-view transform and on the clean sample as
        well, so the pair differs only by the discrete reflection / quarter turn
        the consistency objective is about. ``rng`` is a dedicated stream
        (``RandomState(item_seed)``) - the mirror / paraphrase decisions consume
        the global one only for the augmented view, and the small stage has to be
        bit-identical for both.
        """
        augmentations = {}
        theta_x = (2*rng.rand() - 1) * 2.5
        augmentations['theta_x'] = theta_x
        pc[:, :3] = rot_x(pc[:, :3], theta_x)
        theta_y = (2*rng.rand() - 1) * 2.5
        augmentations['theta_y'] = theta_y
        pc[:, :3] = rot_y(pc[:, :3], theta_y)

        noise = rng.rand(len(pc), 3) * 5e-3
        augmentations['noise'] = noise
        pc[:, :3] = pc[:, :3] + noise

        augmentations['shift'] = rng.random((3,))[None, :] - 0.5
        pc[:, :3] += augmentations['shift']

        s = self.scale_jitter
        augmentations['scale'] = (1.0 - s) + (2.0 * s) * rng.random()
        pc[:, :3] *= augmentations['scale']

        if color is not None:
            color += self.mean_rgb
            if self.color_aug_v2:
                contrast = 0.85 + 0.30 * rng.random()
                brightness = (2.0 * rng.random() - 1.0) * 0.08
                c_mean = color.mean(axis=0, keepdims=True)
                color = (color - c_mean) * contrast + c_mean + brightness
                color *= 0.98 + 0.04 * rng.random((len(color), 3))
                np.clip(color, 0.0, 1.0, out=color)
            else:
                color *= 0.98 + 0.04 * rng.random((len(color), 3))
            color -= self.mean_rgb
        return pc, color, augmentations

    def _augment_dual(self, pc, rotate, mirror=False, mirror_x=False):
        """Discrete transform that separates the augmented view from the clean one.

        ``rotate`` is True only for bucket C: exactly 90/180/270 plus the two
        reflections (or uniformly over the 7 non-identity D4 elements when
        ``bucket_c_exact_d4`` is enabled). ``mirror_x`` is bucket B (view-dependent,
        no handedness word; optionally all 4 D4 reflections when
        ``bucket_b_d4_reflect`` is enabled) and ``mirror`` is bucket A, whose text
        has already been swapped. No jitter of any kind lives here - the small
        perturbations are applied to both views by ``_augment_small``.
        """
        augmentations = {}
        if rotate:
            if self.bucket_c_exact_d4:
                yz_flip, theta_z = _D4_NON_IDENTITY[np.random.randint(len(_D4_NON_IDENTITY))]
                augmentations['yz_flip'] = yz_flip
                augmentations['xz_flip'] = False
                if yz_flip:
                    pc[:, 0] = -pc[:, 0]
            else:
                theta_z = 90.0 * np.random.randint(1, 4)
                augmentations['yz_flip'] = np.random.random() > 0.5
                if augmentations['yz_flip']:
                    pc[:, 0] = -pc[:, 0]
                augmentations['xz_flip'] = np.random.random() > 0.5
                if augmentations['xz_flip']:
                    pc[:, 1] = -pc[:, 1]
        else:
            theta_z = 0.0

        if not rotate and mirror_x:
            if self.bucket_b_d4_reflect:
                yz_flip, theta_z = _D4_REFLECTIONS[np.random.randint(len(_D4_REFLECTIONS))]
                augmentations['yz_flip'] = yz_flip
                augmentations['xz_flip'] = False
                if yz_flip:
                    pc[:, 0] = -pc[:, 0]
            else:
                # Bucket B: left/right mirror only (front/behind is the y axis).
                pc[:, 0] = -pc[:, 0]
                augmentations['yz_flip'] = True
        if mirror:
            # Bucket A: the text already has left/right swapped.
            pc[:, 0] = -pc[:, 0]
            augmentations['chirality_flip'] = True
        augmentations['theta_z'] = theta_z
        pc[:, :3] = rot_z(pc[:, :3], theta_z)
        return pc, augmentations

    def _chirality_mirror(self, anno):
        """Decide whether to mirror the scene and rewrite left/right.

        Returns ``(anno, mirror)``. If the sentence mentions left/right the
        scene is reflected across the YZ plane with probability
        ``mirror_chirality_prob``; the words are swapped and the parse's
        character spans are moved by the same number of characters, so the
        token level supervision stays exactly where it was. The cached
        annotation is never modified - a shallow copy is returned instead.
        """
        if self.mirror_chirality_prob <= 0 or not self._augment_active:
            return anno, False

        caption = ' '.join(anno['utterance'].replace(',', ' ,').split())
        new_caption, shifts = _swap_chirality_words(caption)
        if not shifts:                      # no handedness word at all
            return anno, False
        if np.random.random() >= self.mirror_chirality_prob:
            return anno, False

        anno = dict(anno)
        anno['utterance'] = new_caption
        return self._move_anno_spans(anno, shifts), True

    def _move_anno_spans(self, anno, edits):
        """Copy the parse held by ``anno`` and move its character spans.

        Overlapping spans are merged: every token of "in front of" maps onto the
        same replacement, and keeping the duplicates would count those tokens
        several times in ``get_positive_map``'s sum.
        """
        def remap(spans):
            moved = [_shift_char_span(s, edits) for s in spans]
            return [list(s) for s in sorted({tuple(s) for s in moved})]

        nodes = anno.get('graph_node')
        if nodes:
            anno['graph_node'] = [dict(node) for node in nodes]
            for node in anno['graph_node']:
                for key in ('target_char_span', 'mod_char_span',
                            'pron_char_span', 'rel_char_span'):
                    spans = node.get(key)
                    if spans:
                        node[key] = remap(spans)

        auxi = anno.get('auxi_entity')
        if isinstance(auxi, dict) and auxi.get('target_char_span'):
            anno['auxi_entity'] = dict(auxi)
            anno['auxi_entity']['target_char_span'] = remap(auxi['target_char_span'])
        return anno

    def _view_synonym_rewrite(self, anno):
        """Paraphrase a view-dependent sentence with corpus-attested synonyms.

        Returns ``(anno, paraphrased)``. Text only: the scene, the boxes and the
        target are untouched because every replacement means the same relation.
        Sentences that mention left/right are skipped on purpose - those belong
        to the mirror augmentation, and rewriting them as well would handle one
        relation twice (``on the left of`` is exactly what the mirror swaps).

        The probability is drawn once per sample; if it fires, every eligible
        phrase of that sentence is rewritten, otherwise none is.
        """
        if self.view_synonym_prob <= 0 or not self._augment_active:
            return anno, False

        caption = ' '.join(anno['utterance'].replace(',', ' ,').split())
        if _has_chirality_word(caption):
            return anno, False

        new_caption, shifts = _swap_view_synonyms(caption, self.view_synonym_prob)
        if not shifts:
            return anno, False

        anno = dict(anno)
        anno['utterance'] = new_caption
        return self._move_anno_spans(anno, shifts), True

    def _rel_synonym_rewrite(self, anno):
        """Paraphrase relation words of buckets A and C.

        Bucket B (view-dependent) is handled by ``_view_synonym_rewrite``; the
        two are disjoint, so a sentence is only ever rewritten once. Text only:
        the target, the boxes and the geometry are untouched.
        """
        if self.rel_synonym_prob <= 0 or not self._augment_active:
            return anno
        if 'graph_node' not in anno:
            return anno

        caption = ' '.join(anno['utterance'].replace(',', ' ,').split())
        if _has_chirality_word(caption):
            new_caption, edits = _swap_table_synonyms(
                caption, self.rel_synonym_prob, _CHIRAL_SYNONYMS, _CHIRAL_SYN_RE)
        elif self._augment_nr3d(anno['utterance']):
            new_caption, edits = _swap_table_synonyms(
                caption, self.rel_synonym_prob, _REL_SYNONYMS, _REL_SYN_RE)
        else:
            return anno
        if not edits:
            return anno

        anno = dict(anno)
        anno['utterance'] = new_caption
        return self._move_anno_spans(anno, edits)

    def _voxelize(self, point_cloud):
        """Voxelise one cloud inside the DataLoader worker.

        The spconv generator is created lazily so every worker owns its own
        instance (the object must not be shared across processes). The input is
        the float32 cloud that is also returned as ``point_clouds``, i.e. exactly
        what the training loop used to voxelise, so the grid is identical.
        """
        if self._voxelizer is None:
            from prepare_data import DataProcessor
            self._voxelizer = DataProcessor(
                self.voxelizer_cfg, self.pc_range, True, self.num_point_features
            )
        return self._voxelizer.forward({
            'points': np.ascontiguousarray(point_cloud, dtype=np.float32),
            'use_lead_xyz': True,
        })

    def _get_pc(self, anno, scan, mirror=False):
        """Return a point cloud representation of the current scene."""
        color = scan.color - self.mean_rgb if self.use_color else None

        augmentations = {}
        if self.augment and self.split == 'train':
            rng = (np.random.RandomState(self._item_seed)
                   if self._item_seed is not None else np.random)
            pc, color, aug_small = self._augment_small(scan.pc, color, rng)
            augmentations.update(aug_small)
        if self._augment_active:
            rotate = (
                anno['dataset'] == 'scannet'
                or (
                    anno['dataset'] in ('nr3d', 'scanrefer')
                    and self._augment_nr3d(anno['utterance'])
                )
            )
            caption_norm = ' '.join(anno['utterance'].replace(',', ' ,').split())
            is_bucket_b = (not rotate) and not _has_chirality_word(caption_norm)
            pc, aug_dual = self._augment_dual(scan.pc, rotate, mirror,
                                              mirror_x=is_bucket_b)
            augmentations.update(aug_dual)
        if self.augment and self.split == 'train':
            scan.pc = pc

        point_cloud = scan.pc
        if color is not None:
            point_cloud = np.concatenate((point_cloud, color), 1)

        return point_cloud, augmentations

    def _get_token_positive_map(self, anno):
        """Return correspondence of boxes to tokens for ScanNet detection prompts."""
        caption = ' '.join(anno['utterance'].replace(',', ' ,').split())
        caption = ' ' + caption + ' '

        tokens_positive = np.zeros((MAX_NUM_OBJ, 2))
        cat_names = anno['target'] if isinstance(anno['target'], list) else [anno['target']]
        for c, cat_name in enumerate(cat_names):
            start_span = caption.find(' ' + cat_name + ' ')
            len_ = len(cat_name)
            if start_span < 0:
                start_span = caption.find(' ' + cat_name)
                len_ = len(caption[start_span + 1:].split()[0])
            if start_span < 0:
                start_span = caption.find(cat_name)
                orig_start_span = start_span
                while caption[start_span - 1] != ' ':
                    start_span -= 1
                len_ = len(cat_name) + orig_start_span - start_span
                while caption[len_ + start_span] != ' ':
                    len_ += 1

            end_span = start_span + len_
            assert start_span > -1, caption
            assert end_span > 0, caption
            tokens_positive[c][0] = start_span
            tokens_positive[c][1] = end_span

        tokenized = self.tokenizer.batch_encode_plus(
            [' '.join(anno['utterance'].replace(',', ' ,').split())],
            padding="longest", return_tensors="pt"
        )

        positive_map = np.zeros((MAX_NUM_OBJ, 256))
        modify_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        pron_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        other_entity_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        rel_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        auxi_entity_positive_map = np.zeros((MAX_NUM_OBJ, 256))

        gt_map = get_positive_map(tokenized, tokens_positive[:len(cat_names)])
        positive_map[:len(cat_names)] = gt_map
        return tokens_positive, positive_map, modify_positive_map, pron_positive_map, \
            other_entity_positive_map, auxi_entity_positive_map, rel_positive_map

    def _get_token_positive_map_by_parse(self, anno, auxi_box):
        """Get token position maps from parsed scene graph spans."""
        graph_node = anno["graph_node"]
        assert graph_node[0]['node_id'] == 0

        target_char_span = np.zeros((MAX_NUM_OBJ, 2))
        modify_char_span = np.zeros((MAX_NUM_OBJ, 2))
        pron_char_span = np.zeros((MAX_NUM_OBJ, 2))
        rel_char_span = np.zeros((MAX_NUM_OBJ, 2))
        main_entity_target = graph_node[0]['target_char_span']
        main_entity_modify = graph_node[0]['mod_char_span']
        main_entity_pron = graph_node[0]['pron_char_span']
        main_entity_rel = graph_node[0]['rel_char_span']

        other_target_char_span = np.zeros((MAX_NUM_OBJ, 2))
        other_entity_target = []
        if len(graph_node) > 1:
            for node in graph_node:
                if node["node_id"] != 0 and node["node_type"] == "Object":
                    for span in node['target_char_span']:
                        other_entity_target.append(span)

        num_t = num_m = num_p = num_o = num_r = 0
        for t, target in enumerate(main_entity_target):
            target_char_span[t] = target
            num_t = t + 1
        for m, modify in enumerate(main_entity_modify):
            modify_char_span[m] = modify
            num_m = m + 1
        for p, pron in enumerate(main_entity_pron):
            pron_char_span[p] = pron
            num_p = p + 1
        for o, other in enumerate(other_entity_target):
            other_target_char_span[o] = other
            num_o = o + 1
        for r, rel in enumerate(main_entity_rel):
            rel_char_span[r] = rel
            num_r = r + 1

        tokenized = self.tokenizer.batch_encode_plus(
            [' '.join(anno['utterance'].replace(',', ' ,').split())],
            padding="longest", return_tensors="pt"
        )

        target_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        modify_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        pron_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        other_entity_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        rel_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        gt_map_t = get_positive_map(tokenized, target_char_span[:num_t]).sum(axis=0)
        gt_map_m = get_positive_map(tokenized, modify_char_span[:num_m]).sum(axis=0)
        gt_map_p = get_positive_map(tokenized, pron_char_span[:num_p]).sum(axis=0)
        gt_map_o = get_positive_map(tokenized, other_target_char_span[:num_o]).sum(axis=0)
        gt_map_r = get_positive_map(tokenized, rel_char_span[:num_r]).sum(axis=0)

        target_positive_map[:1] = gt_map_t
        modify_positive_map[:1] = gt_map_m
        pron_positive_map[:1] = gt_map_p
        other_entity_positive_map[:1] = gt_map_o
        rel_positive_map[:1] = gt_map_r

        auxi_entity_positive_map = np.zeros((MAX_NUM_OBJ, 256))
        if auxi_box is not None:
            auxi_entity = anno["auxi_entity"]['target_char_span']
            num_a = 0
            auxi_entity_char_span = np.zeros((MAX_NUM_OBJ, 2))
            for a, auxi in enumerate(auxi_entity):
                auxi_entity_char_span[a] = auxi
                num_a = a + 1
            gt_map_a = get_positive_map(tokenized, auxi_entity_char_span[:num_a]).sum(axis=0)
            auxi_entity_positive_map[:1] = gt_map_a

        return target_char_span, target_positive_map, modify_positive_map, pron_positive_map, \
            other_entity_positive_map, auxi_entity_positive_map, rel_positive_map

    def _get_target_boxes(self, anno, scan):
        """Return gt boxes and masks to detect."""
        bboxes = np.zeros((MAX_NUM_OBJ, 6))
        if isinstance(anno['target_id'], list):
            tids = anno['target_id']
        else:
            tids = [anno['target_id']]
        point_instance_label = -np.ones(len(scan.pc))
        gt_masks = np.zeros((MAX_NUM_OBJ, len(scan.pc)), dtype=np.uint8)
        for t, tid in enumerate(tids):
            point_instance_label[scan.three_d_objects[tid]['points']] = t
            gt_masks[t][scan.three_d_objects[tid]['points']] = 1

        bboxes[:len(tids)] = np.stack([
            scan.get_object_bbox(tid).reshape(-1) for tid in tids
        ])
        bboxes = np.concatenate((
            (bboxes[:, :3] + bboxes[:, 3:]) * 0.5,
            bboxes[:, 3:] - bboxes[:, :3]
        ), 1)
        if self._augment_active and self.bbox_jitter:
            bboxes[:len(tids)] *= (0.95 + 0.1 * np.random.random((len(tids), 6)))
        bboxes[len(tids):, :3] = 1000

        box_label_mask = np.zeros(MAX_NUM_OBJ)
        box_label_mask[:len(tids)] = 1

        return bboxes, box_label_mask, point_instance_label, gt_masks

    def _get_scene_objects(self, scan):
        keep_ = np.array([
            self.label_map[
                scan.get_object_instance_label(ind)
            ] in DC.nyu40id2class
            for ind in range(len(scan.three_d_objects))
        ])[:MAX_NUM_OBJ]
        keep = np.array([False] * MAX_NUM_OBJ)
        keep[:len(keep_)] = keep_

        cid = np.array([
            DC.nyu40id2class[self.label_map[scan.get_object_instance_label(k)]]
            for k, kept in enumerate(keep) if kept
        ])
        class_ids = np.zeros((MAX_NUM_OBJ,))
        class_ids[keep] = cid

        all_bboxes = np.zeros((MAX_NUM_OBJ, 6))
        all_bboxes_ = np.stack([
            scan.get_object_bbox(k).reshape(-1)
            for k, kept in enumerate(keep) if kept
        ])
        all_bboxes_ = np.concatenate((
            (all_bboxes_[:, :3] + all_bboxes_[:, 3:]) * 0.5,
            all_bboxes_[:, 3:] - all_bboxes_[:, :3]
        ), 1)
        all_bboxes[keep] = all_bboxes_
        if self._augment_active and self.bbox_jitter:
            all_bboxes *= (0.95 + 0.1 * np.random.random((len(all_bboxes), 6)))

        return class_ids, all_bboxes, keep

    def _get_auxi_boxes(self, anno, class_ids, all_bboxes, all_bbox_label_mask, gt_bboxes):
        auxi_box = None

        if anno["dataset"] == "scannet":
            return auxi_box

        if anno["auxi_entity"] is not None:
            auxi_label_lemma = anno["auxi_entity"]["lemma_head"]
            if auxi_label_lemma in self.label_map:
                if self.label_map[auxi_label_lemma] not in list(DC.nyu40id2class.keys()):
                    return auxi_box

                cls_id = DC.nyu40id2class[self.label_map[auxi_label_lemma]]
                dis_min = 100
                target_box = gt_bboxes[0]
                for idx, mask in enumerate(all_bbox_label_mask):
                    if anno['target_id'] == idx or mask == False:
                        continue
                    if class_ids[idx] == cls_id:
                        dis = np.sum((target_box[:3] - all_bboxes[idx][:3]) ** 2)
                        if dis < dis_min:
                            dis_min = dis
                            auxi_box = all_bboxes[idx]
        return auxi_box

    @property
    def _augment_active(self):
        """True when this item should be augmented (train split, view 1)."""
        return self.augment and self.split == 'train' and self._view_augment

    # BRIEF data
    def __getitem__(self, index):
        """Build one sample.

        ``index`` is an int (augmented view, the historical behaviour), a
        ``(index, view)`` tuple or a ``(index, view, seed)`` tuple handed out by
        ``DualViewBatchSampler``. ``view=0`` builds the sample without any
        augmentation; the seed makes the whole item reproducible, which is what
        keeps both views on the same synthetic scannet prompt.
        """
        seed = None
        if isinstance(index, tuple):
            if len(index) == 3:
                index, view, seed = index
            else:
                index, view = index
        else:
            view = 1

        self._view_augment = bool(view)
        self._item_seed = seed
        if seed is None:
            try:
                return self._build_sample(index)
            finally:
                self._view_augment = True
                self._item_seed = None

        np_state, py_state = np.random.get_state(), random.getstate()
        np.random.seed(seed)
        random.seed(seed)
        try:
            return self._build_sample(index)
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)
            self._view_augment = True
            self._item_seed = None

    def _build_sample(self, index):
        """Build sample dictionary for input index."""
        language_dataset = self.test_dataset

        anno = self.annos[index]
        scan = self.scans[anno['scan_id']]
        scan.pc = np.copy(scan.orig_pc)
        superpoint = self.superpoints[anno['scan_id']]

        self.random_utt = False
        if anno['dataset'] == 'scannet':
            self.random_utt = self.joint_det and np.random.random() > 0.5
            sampled_classes = self._sample_classes(anno['scan_id'])
            utterance = self._create_scannet_utterance(sampled_classes)

            if not self.random_utt:
                anno['target_id'] = np.where(np.array([
                    self.label_map18[
                        scan.get_object_instance_label(ind)
                    ] in DC18.nyu40id2class
                    for ind in range(len(scan.three_d_objects))
                ])[:MAX_NUM_OBJ])[0].tolist()
            else:
                anno['target_id'] = np.where(np.array([
                    self.label_map[
                        scan.get_object_instance_label(ind)
                    ] in DC.nyu40id2class
                    and
                    DC.class2type[DC.nyu40id2class[self.label_map[
                        scan.get_object_instance_label(ind)
                    ]]] in sampled_classes
                    for ind in range(len(scan.three_d_objects))
                ])[:MAX_NUM_OBJ])[0].tolist()

            if not self.random_utt:
                anno['target'] = [
                    DC18.class2type[DC18.nyu40id2class[self.label_map18[
                        scan.get_object_instance_label(ind)
                    ]]]
                    if self.label_map18[
                        scan.get_object_instance_label(ind)
                    ] != 39
                    else 'other furniture'
                    for ind in anno['target_id']
                ]
            else:
                anno['target'] = [
                    DC.class2type[DC.nyu40id2class[self.label_map[
                        scan.get_object_instance_label(ind)
                    ]]]
                    for ind in anno['target_id']
                ]
            anno['utterance'] = utterance

        if self._augment_active:
            anno, mirror = self._chirality_mirror(anno)
            anno_paraphrased, _ = self._view_synonym_rewrite(anno)
            anno_paraphrased = self._rel_synonym_rewrite(anno_paraphrased)
        else:
            mirror, anno_paraphrased = False, anno

        point_cloud, augmentations = self._get_pc(anno, scan, mirror)
        anno = anno_paraphrased

        gt_bboxes, box_label_mask, point_instance_label, gt_masks = \
            self._get_target_boxes(anno, scan)

        class_ids, all_bboxes, all_bbox_label_mask = self._get_scene_objects(scan)
        auxi_box = self._get_auxi_boxes(anno, class_ids, all_bboxes, all_bbox_label_mask, gt_bboxes)

        if anno['dataset'] == 'scannet':
            tokens_positive, positive_map, modify_positive_map, pron_positive_map, \
                other_entity_map, auxi_entity_positive_map, rel_positive_map = self._get_token_positive_map(anno)
        else:
            tokens_positive, positive_map, modify_positive_map, pron_positive_map, \
                other_entity_map, auxi_entity_positive_map, rel_positive_map = self._get_token_positive_map_by_parse(anno, auxi_box)
        if auxi_box is None:
            auxi_box = np.zeros((1, 6))
        else:
            auxi_box = np.expand_dims(auxi_box, axis=0)

        _labels = np.zeros(MAX_NUM_OBJ)
        if not isinstance(anno['target_id'], int) and not self.random_utt:
            _labels[:len(anno['target_id'])] = np.array([
                DC18.nyu40id2class[self.label_map18[
                    scan.get_object_instance_label(ind)
                ]]
                for ind in anno['target_id']
            ])
        ret_dict = {
            'box_label_mask': box_label_mask.astype(np.float32),
            'center_label': gt_bboxes[:, :3].astype(np.float32),
            'sem_cls_label': _labels.astype(np.int64),
            'size_gts': gt_bboxes[:, 3:].astype(np.float32),
            'gt_masks': gt_masks,
            "scan_ids": anno['scan_id'],
            "point_clouds": point_cloud.astype(np.float32),
            "utterances": (
                ' '.join(anno['utterance'].replace(',', ' ,').split())
                + ' . not mentioned'
            ),
            "language_dataset": language_dataset,
            "anno_dataset": anno['dataset'],
            "tokens_positive": tokens_positive.astype(np.int64),
            "positive_map": positive_map.astype(np.float32),
            "modify_positive_map": modify_positive_map.astype(np.float32),
            "pron_positive_map": pron_positive_map.astype(np.float32),
            "other_entity_map": other_entity_map.astype(np.float32),
            "rel_positive_map": rel_positive_map.astype(np.float32),
            "auxi_entity_positive_map": auxi_entity_positive_map.astype(np.float32),
            "auxi_box": auxi_box.astype(np.float32),
            "target_id": (
                anno['target_id'] if isinstance(anno['target_id'], int)
                else anno['target_id'][0]
            ),
            "point_instance_label": point_instance_label.astype(np.int64),
            "all_bboxes": all_bboxes.astype(np.float32),
            "all_bbox_label_mask": all_bbox_label_mask.astype(np.bool),
            "distractor_ids": np.array(
                anno['distractor_ids']
                + [-1] * (32 - len(anno['distractor_ids']))
            ).astype(int),
            "is_view_dep": self._is_view_dep(anno['utterance']),
            "is_hard": len(anno['distractor_ids']) > 1,
            "is_unique": len(anno['distractor_ids']) == 0,
            "dual_sym_op": np.array([
                int(bool(augmentations.get('yz_flip', False)) ^ bool(augmentations.get('chirality_flip', False))),
                int(bool(augmentations.get('xz_flip', False))),
                int(round(float(augmentations.get('theta_z', 0.0)) / 90.0)) % 4,
            ], dtype=np.int64),
            "superpoint": torch.from_numpy(superpoint),
        }

        if self.voxelize:
            ret_dict['voxel_data'] = self._voxelize(ret_dict['point_clouds'])

        return ret_dict

    @staticmethod
    def _is_view_dep(utterance):
        """Return True if utterance contains view-dependent spatial cues."""
        rels = [
            'front', 'behind', 'back', 'left', 'right', 'facing',
            'leftmost', 'rightmost', 'looking', 'across'
        ]
        words = set(utterance.split())
        return any(rel in words for rel in rels)

    @staticmethod
    def _augment_nr3d(utterance):
        """Return True if utterance has no view-dependent words (safe for D4)."""
        words = set(re.findall(r'[a-z]+', utterance.lower()))
        return not (words & _VIEW_DEP_WORDS)

    def __len__(self):
        """Return number of utterances."""
        return len(self.annos)


def scannet_loader(iter_obj):
    """Load the scans in memory, helper function."""
    scan_id, scan_path = iter_obj
    print(scan_id)
    return Scan(scan_id, scan_path, True)


def save_data(filename, split, data_path):
    """Save all scans to pickle."""
    import multiprocessing as mp

    scan_path = data_path + 'scans/'
    with open('data/meta_data/scannetv2_%s.txt' % split) as f:
        scan_ids = [line.rstrip() for line in f]
    print('{} scans found.'.format(len(scan_ids)))

    n_items = len(scan_ids)
    n_processes = 4
    pool = mp.Pool(n_processes)
    chunks = int(n_items / n_processes)
    all_scans = dict()
    iter_obj = [(scan_id, scan_path) for scan_id in scan_ids]

    for i, data in enumerate(pool.imap(scannet_loader, iter_obj, chunksize=chunks)):
        all_scans[scan_ids[i]] = data
    pool.close()
    pool.join()

    print('pickle time')
    pickle_data(filename, all_scans)


def pickle_data(file_name, *args):
    """Use (c)Pickle to save multiple objects in a single file."""
    out_file = open(file_name, 'wb')
    cPickle.dump(len(args), out_file, protocol=2)
    for item in args:
        cPickle.dump(item, out_file, protocol=2)
    out_file.close()


_LEGACY_MODULE_PATHS = {
    'src.visual_data_handlers': 'datasets.visual_data_handlers',
}


class _ScanCompatUnpickler(cPickle.Unpickler):
    """Unpickler resolving the module paths stored in existing scan pickles."""

    def find_class(self, module, name):
        return super().find_class(_LEGACY_MODULE_PATHS.get(module, module), name)


def unpickle_data(file_name, python2_to_3=False):
    """Restore data previously saved with pickle_data()."""
    in_file = open(file_name, 'rb')
    unpickler = _ScanCompatUnpickler(
        in_file, **({'encoding': 'latin1'} if python2_to_3 else {})
    )

    size = unpickler.load()
    for _ in range(size):
        yield unpickler.load()
    in_file.close()
