"""Write conclusion.md: experiment configs + metric comparison (no conclusions)."""
import glob
import json
import os
import re
import statistics as stats

ROOT = '/work/imc_lab/c_zhang/3D_grounding'
OUT = os.path.join(ROOT, 'conclusion.md')

BASE_LOGS = [
    'logs/scanrefer/eval_full_fixed_noise_trial1/1795578820/log.txt',
    'logs/scanrefer/eval_full_fixed_noise_trial2/1795579311/log.txt',
]
ROI_LOGS = [
    'logs/persample_gt512_rerun1/console.log',
    'logs/persample_gt512_rerun2/console.log',
]

ALIGN = re.compile(
    r'last_ (position|semantic) alignment Acc(0\.\d+): '
    r'Top-1: ([0-9.]+), Top-5: ([0-9.]+), Top-10: ([0-9.]+)')
SECTIONS = {
    'mask_kiou': ['unique25', 'unique50', 'multi25', 'multi50',
                  'overall25', 'overall50'],
    'mask_mean': ['mask_pos', 'mask_sem'],
    'box_iou25': ['easy', 'hard', 'vd', 'vid', 'unique', 'multi'],
    'box_iou50': ['easy50', 'hard50', 'vd50', 'vid50', 'unique50', 'multi50'],
    'mask_identity': ['vd25', 'vd50', 'vid25', 'vid50',
                      'easy25', 'easy50', 'hard25', 'hard50'],
}
LOC = '定位'
SEG = '分割'
ORDER = [
    ('mask_kiou/overall25', 'mask@kiou overall25', SEG),
    ('mask_kiou/overall50', 'mask@kiou overall50', SEG),
    ('mask_kiou/unique25', 'mask@kiou unique25', SEG),
    ('mask_kiou/unique50', 'mask@kiou unique50', SEG),
    ('mask_kiou/multi25', 'mask@kiou multi25', SEG),
    ('mask_kiou/multi50', 'mask@kiou multi50', SEG),
] + [(f'box_pos@{t}_top{k}', f'box-position Acc{t} Top-{k}', LOC)
     for t in ('0.25', '0.50') for k in (1, 5, 10)] \
  + [(f'box_sem@{t}_top{k}', f'box-semantic Acc{t} Top-{k}', LOC)
     for t in ('0.25', '0.50') for k in (1, 5, 10)] \
  + [(f'mask_mean/{k}', f'mask@mean {k}', SEG)
     for k in SECTIONS['mask_mean']] \
  + [(f'box_iou25/{k}', f'box-iou@0.25 {k}', LOC)
     for k in SECTIONS['box_iou25']] \
  + [(f'box_iou50/{k}', f'box-iou@0.50 {k}', LOC)
     for k in SECTIONS['box_iou50']] \
  + [(f'mask_identity/{k}', f'mask@identity {k}', SEG)
     for k in SECTIONS['mask_identity']]


def parse(path):
    out, sec = {}, None
    for line in open(path, errors='ignore'):
        m = ALIGN.search(line)
        if m:
            mode = 'box_pos' if m.group(1) == 'position' else 'box_sem'
            thr = '0.25' if m.group(2) == '0.25' else '0.50'
            out[f'{mode}@{thr}_top1'] = 100 * float(m.group(3))
            out[f'{mode}@{thr}_top5'] = 100 * float(m.group(4))
            out[f'{mode}@{thr}_top10'] = 100 * float(m.group(5))
            continue
        if 'mask@mean iou' in line:
            sec = 'mask_mean'
            continue
        if 'mask@kiou' in line:
            sec = 'mask_kiou'
            continue
        if 'mask@identity' in line:
            sec = 'mask_identity'
            continue
        if 'iou@0.25' in line:
            sec = 'box_iou25'
            continue
        if 'iou@0.50' in line:
            sec = 'box_iou50'
            continue
        if sec is None:
            continue
        kv = re.search(r'([A-Za-z_]\w*)\s+([0-9.]+)\s*$', line)
        if kv and kv.group(1) in SECTIONS[sec]:
            out[f'{sec}/{kv.group(1)}'] = 100 * float(kv.group(2))
    missing = [k for k, _, _ in ORDER if k not in out]
    if missing:
        raise SystemExit(f'{path}: missing {missing}')
    return out


def config_of(path):
    d = os.path.dirname(os.path.join(ROOT, path))
    cfg = os.path.join(d, 'config.json')
    if not os.path.exists(cfg):
        cand = sorted(glob.glob(os.path.join(d, 'scanrefer', 'exp', '*',
                                             'config.json')))
        if not cand:
            return {}
        cfg = cand[-1]
    c = json.load(open(cfg))
    return {k: c.get(k) for k in
            ('batch_size', 'num_workers', 'roi', 'roi_selector',
             'roi_gt_margin', 'roi_points', 'rng_seed', 'debug')}


def table(rows, headers):
    lines = ['| ' + ' | '.join(headers) + ' |',
             '|' + '|'.join(['---'] * len(headers)) + '|']
    lines += rows
    return lines


def main():
    base = [parse(p) for p in BASE_LOGS]
    roi = [parse(p) for p in ROI_LOGS]
    bm = {k: stats.mean(x[k] for x in base) for k, _, _ in ORDER}
    rm = {k: stats.mean(x[k] for x in roi) for k, _, _ in ORDER}
    bsd = {k: stats.stdev([x[k] for x in base]) for k, _, _ in ORDER}
    rsd = {k: stats.stdev([x[k] for x in roi]) for k, _, _ in ORDER}
    cbase = config_of(BASE_LOGS[0])
    croi = config_of(ROI_LOGS[0])

    L = []
    L.append('# 实验配置与指标对比')
    L.append('')
    L.append('## 1. 实验配置')
    L.append('')
    L.append('| 项目 | Baseline | GT 框 +1m / 512 点 |')
    L.append('|---|---|---|')
    L.append('| 模型 | PVGround（`PV-Ground_ScanRefer_single.pth`） | 同左 |')
    L.append('| 数据 | ScanRefer val 全量 9508 条 | 同左 |')
    L.append('| 代码版本 | `remove noise`（0fb907c）之后：eval 时 Gumbel '
             '采样固定 `manual_seed(111)`、体素坐标确定性排序 | 同左 |')
    L.append('| ROI | 关闭（`roi=False`） | `roi_selector=gt_box`，'
             'GT 框每边外扩 `roi_gt_margin=1.0` m，FPS 采 512 点 |')
    L.append(f'| batch_size | {cbase.get("batch_size")} | {croi.get("batch_size")} |')
    L.append(f'| num_workers | {cbase.get("num_workers")} | {croi.get("num_workers")} |')
    L.append('| GPU | 2 卡 | 3 卡 |')
    L.append(f'| rng_seed | {cbase.get("rng_seed")} | {croi.get("rng_seed")} |')
    L.append(f'| debug | {cbase.get("debug")} | {croi.get("debug")} |')
    L.append('| 重复次数 | 2 | 2 |')
    L.append('')
    L.append('Baseline 日志：')
    L.append('')
    for p in BASE_LOGS:
        L.append(f'- `{p}`')
    L.append('')
    L.append('GT 框 +1m / 512 点日志：')
    L.append('')
    for p in ROI_LOGS:
        L.append(f'- `{p}`')
    L.append('')

    L.append('## 2. 指标分类')
    L.append('')
    L.append('| 级别 | 指标组 | 判定依据 | 说明 |')
    L.append('|---|---|---|---|')
    L.append('| 定位（box-level） | box-position Acc0.25/0.50 '
             'Top-1/5/10 | 三维预测框与 GT 框的三维 IoU | 按位置对齐分数'
             '（soft-token 分类分数）排序候选，前 k 个框中任一 IoU 超过阈值即命中 |')
    L.append('| 定位（box-level） | box-semantic Acc0.25/0.50 '
             'Top-1/5/10 | 同上（三维框 IoU） | 排序改用语义对齐分数'
             '（对比投影与短语 token 的相似度），判定仍是框 IoU |')
    L.append('| 定位（box-level） | box-iou@0.25 / @0.50 的 '
             'easy/hard/vd/vid/unique/multi | 同上（位置对齐、Top-1） | '
             '上述定位命中率在各子集上的拆分 |')
    L.append('| 分割（mask-level） | mask@mean pos / mask@mean sem | '
             '预测掩码与 GT 掩码的 IoU | 连续平均 IoU，不是阈值成功率；'
             'pos/sem 对应两套排序 |')
    L.append('| 分割（mask-level） | mask@kiou unique25/50、multi25/50、'
             'overall25/50 | 掩码 IoU > 0.25 / 0.50 | 掩码阈值成功率，'
             '按 unique / multiple / 全量拆分 |')
    L.append('| 分割（mask-level） | mask@identity vd/vid/easy/hard 25/50 | '
             '同上（掩码 IoU 阈值） | 掩码阈值成功率，按视角/难度拆分 |')
    L.append('')
    L.append('子集定义：unique = 场景内无同类干扰物（1419 条）；'
             'multiple = 有同类干扰物（8089 条）；easy = 干扰物 ≤ 1；'
             'hard = 干扰物 > 1；vd = 视角相关描述；vid = 视角无关描述。')
    L.append('')
    L.append('注：`box-position` 与 `box-semantic` 都是**定位**指标，'
             '区别只在候选排序依据，判定量都是三维框 IoU；'
             '`mask@mean` / `mask@kiou` / `mask@identity` 都是**分割**指标，'
             '前者的数值是平均 IoU，后两者是掩码 IoU 阈值成功率。')
    L.append('')

    L.append('## 3. Baseline 两次运行（%）')
    L.append('')
    rows = [f'| {lab} | {kind} | {base[0][k]:.4f} | {base[1][k]:.4f} | '
            f'{bm[k]:.4f} | {bsd[k]:.4f} |' for k, lab, kind in ORDER]
    L += table(rows, ['指标', '级别', 'Run1', 'Run2', '平均', '标准差'])
    L.append('')

    L.append('## 4. GT 框 +1m / 512 点两次运行（%）')
    L.append('')
    rows = [f'| {lab} | {kind} | {roi[0][k]:.4f} | {roi[1][k]:.4f} | '
            f'{rm[k]:.4f} | {rsd[k]:.4f} |' for k, lab, kind in ORDER]
    L += table(rows, ['指标', '级别', 'Run1', 'Run2', '平均', '标准差'])
    L.append('')

    L.append('## 5. 指标对比（两次平均，%）')
    L.append('')
    rows = [f'| {lab} | {kind} | {bm[k]:.4f} | {rm[k]:.4f} | '
            f'{rm[k] - bm[k]:+.4f} |' for k, lab, kind in ORDER]
    L += table(rows, ['指标', '级别', 'Baseline',
                      'GT 框 +1m / 512 点', 'Diff (pp)'])
    L.append('')

    text = '\n'.join(L) + '\n'
    with open(OUT, 'w') as f:
        f.write(text)
    print(f'saved to {OUT} ({len(L)} lines)')
    for k, lab, kind in ORDER[:6]:
        print(f'[{kind}] {lab}: {bm[k]:.4f} -> {rm[k]:.4f} '
              f'({rm[k] - bm[k]:+.4f})')


if __name__ == '__main__':
    main()
