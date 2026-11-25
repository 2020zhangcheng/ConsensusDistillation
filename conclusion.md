# 实验配置与指标对比

## 1. 实验配置

| 项目 | Baseline | GT 框 +1m / 512 点 |
|---|---|---|
| 模型 | PVGround（`PV-Ground_ScanRefer_single.pth`） | 同左 |
| 数据 | ScanRefer val 全量 9508 条 | 同左 |
| 代码版本 | `remove noise`（0fb907c）之后：eval 时 Gumbel 采样固定 `manual_seed(111)`、体素坐标确定性排序 | 同左 |
| ROI | 关闭（`roi=False`） | `roi_selector=gt_box`，GT 框每边外扩 `roi_gt_margin=1.0` m，FPS 采 512 点 |
| batch_size | 8 | 16 |
| num_workers | 2 | 8 |
| GPU | 2 卡 | 3 卡 |
| rng_seed | 111 | 111 |
| debug | False | False |
| 重复次数 | 2 | 2 |

Baseline 日志：

- `logs/scanrefer/eval_full_fixed_noise_trial1/1795578820/log.txt`
- `logs/scanrefer/eval_full_fixed_noise_trial2/1795579311/log.txt`

GT 框 +1m / 512 点日志：

- `logs/persample_gt512_rerun1/console.log`
- `logs/persample_gt512_rerun2/console.log`

## 2. 指标分类

| 级别 | 指标组 | 判定依据 | 说明 |
|---|---|---|---|
| 定位（box-level） | box-position Acc0.25/0.50 Top-1/5/10 | 三维预测框与 GT 框的三维 IoU | 按位置对齐分数（soft-token 分类分数）排序候选，前 k 个框中任一 IoU 超过阈值即命中 |
| 定位（box-level） | box-semantic Acc0.25/0.50 Top-1/5/10 | 同上（三维框 IoU） | 排序改用语义对齐分数（对比投影与短语 token 的相似度），判定仍是框 IoU |
| 定位（box-level） | box-iou@0.25 / @0.50 的 easy/hard/vd/vid/unique/multi | 同上（位置对齐、Top-1） | 上述定位命中率在各子集上的拆分 |
| 分割（mask-level） | mask@mean pos / mask@mean sem | 预测掩码与 GT 掩码的 IoU | 连续平均 IoU，不是阈值成功率；pos/sem 对应两套排序 |
| 分割（mask-level） | mask@kiou unique25/50、multi25/50、overall25/50 | 掩码 IoU > 0.25 / 0.50 | 掩码阈值成功率，按 unique / multiple / 全量拆分 |
| 分割（mask-level） | mask@identity vd/vid/easy/hard 25/50 | 同上（掩码 IoU 阈值） | 掩码阈值成功率，按视角/难度拆分 |

子集定义：unique = 场景内无同类干扰物（1419 条）；multiple = 有同类干扰物（8089 条）；easy = 干扰物 ≤ 1；hard = 干扰物 > 1；vd = 视角相关描述；vid = 视角无关描述。

注：`box-position` 与 `box-semantic` 都是**定位**指标，区别只在候选排序依据，判定量都是三维框 IoU；`mask@mean` / `mask@kiou` / `mask@identity` 都是**分割**指标，前者的数值是平均 IoU，后两者是掩码 IoU 阈值成功率。

## 3. 指标对比（两次平均，%）

| 指标 | 级别 | Baseline | GT 框 +1m / 512 点 | Diff (pp) |
|---|---|---|---|---|
| mask@kiou overall25 | 分割 | 60.8330 | 63.9485 | +3.1155 |
| mask@kiou overall50 | 分割 | 53.4918 | 57.4816 | +3.9898 |
| mask@kiou unique25 | 分割 | 89.5701 | 90.4158 | +0.8457 |
| mask@kiou unique50 | 分割 | 79.4926 | 80.4087 | +0.9161 |
| mask@kiou multi25 | 分割 | 55.7918 | 59.3066 | +3.5148 |
| mask@kiou multi50 | 分割 | 48.9306 | 53.4606 | +4.5300 |
| box-position Acc0.25 Top-1 | 定位 | 57.8570 | 61.8510 | +3.9940 |
| box-position Acc0.25 Top-5 | 定位 | 67.1115 | 69.8530 | +2.7415 |
| box-position Acc0.25 Top-10 | 定位 | 69.4835 | 71.7615 | +2.2780 |
| box-position Acc0.50 Top-1 | 定位 | 46.2240 | 49.4220 | +3.1980 |
| box-position Acc0.50 Top-5 | 定位 | 57.8565 | 60.0630 | +2.2065 |
| box-position Acc0.50 Top-10 | 定位 | 60.5700 | 62.6920 | +2.1220 |
| box-semantic Acc0.25 Top-1 | 定位 | 58.1410 | 61.6140 | +3.4730 |
| box-semantic Acc0.25 Top-5 | 定位 | 67.3330 | 69.7270 | +2.3940 |
| box-semantic Acc0.25 Top-10 | 定位 | 69.7200 | 71.7140 | +1.9940 |
| box-semantic Acc0.50 Top-1 | 定位 | 46.3875 | 49.3325 | +2.9450 |
| box-semantic Acc0.50 Top-5 | 定位 | 58.0720 | 60.1680 | +2.0960 |
| box-semantic Acc0.50 Top-10 | 定位 | 60.9910 | 62.6710 | +1.6800 |
| mask@mean mask_pos | 分割 | 46.6686 | 50.3107 | +3.6420 |
| mask@mean mask_sem | 分割 | 46.7010 | 50.1749 | +3.4739 |
| box-iou@0.25 easy | 定位 | 77.5380 | 79.8161 | +2.2782 |
| box-iou@0.25 hard | 定位 | 51.2132 | 55.1156 | +3.9023 |
| box-iou@0.25 vd | 定位 | 55.5716 | 58.6870 | +3.1154 |
| box-iou@0.25 vid | 定位 | 61.7225 | 65.6934 | +3.9709 |
| box-iou@0.25 unique | 定位 | 85.4827 | 87.1741 | +1.6913 |
| box-iou@0.25 multi | 定位 | 53.3440 | 57.1314 | +3.7873 |
| box-iou@0.50 easy50 | 定位 | 64.5484 | 66.4269 | +1.8785 |
| box-iou@0.50 hard50 | 定位 | 39.9015 | 43.2292 | +3.3277 |
| box-iou@0.50 vd50 | 定位 | 44.4103 | 46.9659 | +2.5555 |
| box-iou@0.50 vid50 | 定位 | 49.1438 | 52.6303 | +3.4865 |
| box-iou@0.50 unique50 | 定位 | 71.8816 | 72.4454 | +0.5638 |
| box-iou@0.50 multi50 | 定位 | 41.9149 | 45.2787 | +3.3638 |
| mask@identity vd25 | 分割 | 57.8833 | 60.6375 | +2.7542 |
| mask@identity vd50 | 分割 | 50.8217 | 54.6596 | +3.8378 |
| mask@identity vid25 | 分割 | 64.9459 | 68.5628 | +3.6169 |
| mask@identity vid50 | 分割 | 57.2148 | 61.4145 | +4.1997 |
| mask@identity easy25 | 分割 | 80.9353 | 82.2142 | +1.2790 |
| mask@identity easy50 | 分割 | 71.5428 | 73.8209 | +2.2782 |
| mask@identity hard25 | 分割 | 53.6540 | 57.4272 | +3.7732 |
| mask@identity hard50 | 分割 | 47.0454 | 51.6481 | +4.6027 |

