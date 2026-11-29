# 对称投票的计票规则改进（Borda 名次投票 + 平票处理）

- 只用 `res_sym/main_only`（8 视图 × free），无新增前向；基数是 **V1**，所有相对增益都按 V1 计算。
- 统计：`tools/stats.py`（McNemar 精确检验、按 scene bootstrap、三个 Δ 口径）；两折划分沿用 `res_layers/analysis/folds.json`。

## 0. 复现与平票诊断

### 0a V1 复现与平票规则

- V1 复现（按 SYM 选出的配置：fold0→K=3、fold1→K=4，τ=0.25，free，8 视图）：两折平均 **+1.223pp**、pooled +1.231pp、改对/改错 366/249。与 SYM 报告的 +1.223 / 366 / 249 一致。

平票代码（`tools/analyze_sym.py::select_votes`，V1 分支）：

```python
cnt = _count(votes, keep, K)
j = (cnt * 1e6 + (lp_o - lp_o.min(-1, keepdim=True).values)).argmax(-1)
```

即：先比票数；票数并列时，在**并列候选之间**取 **O 的池内分数（log-softmax）最高者**，不是直接退回 O 的 top-1。两者在 O 的 top-1 恰好也在并列集合里时等价（这是绝大多数情况，因为 O 的 top-1 在池内分数最高）；只有「O 的 top-1 票数严格更少、而其它候选并列第一」时才会不同。

### 0b V1 的得票结构

| 指标 | 数值 |
|---|---|
| 最高票数分布（0..5，5 表示 ≥5） | 0: 0 / 1: 263 / 2: 391 / 3: 798 / 4: 1332 / 5: 1306 |
| 平均最高票数 | 5.82 |
| 最高票并列的样本占比 | 8.75% |
| 并列样本上 V1 的 Acc@0.25 | 44.71% |
| 非并列样本上 V1 的 Acc@0.25 | 60.80% |
| 并列样本中 GT 在并列候选之内的比例（离线 oracle） | 66.95% |
| 弱共识（最高票 ≤3）占比 / Acc@0.25 | 15.27% / 27.62%（n=1452） |

按手性 / 非手性拆开：

| 子集 | n | 并列占比 | 并列样本 Acc@0.25 | 弱共识占比 | 平均最高票数 |
|---|---|---|---|---|---|
| chiral | 4240 | 9.88% | 42.48% | 20.24% | 5.42 |
| nonchiral | 5268 | 7.84% | 46.97% | 11.28% | 6.13 |

### 0c 名次信息的空间

在 V1 选错、且 GT 在 O 池内的 **1572** 条样本上：

- GT 在各视图中的平均名次（未进 top-4 记 5）：2.42 / 2.94 / 2.90 / 2.92 / 2.80 / 2.88 / 2.87 / 2.93（8 视图平均 2.83）
- GT 在 **≥4 个视图**里排进 top-2 的比例：53.94%
- GT 在 ≥6 个视图里排进 top-2 的比例：32.32%

### 0d V1 的完整指标（补上 SYM 报告缺的部分）

| 子集 | Acc@0.25 | Acc@0.50 |
|---|---|---|
| overall | 59.39 | 47.76 |
| 手性 | 55.85 | 44.95 |
| 非手性 | 62.24 | 50.02 |
| unique | 87.39 | 73.64 |
| multiple | 54.48 | 43.22 |

（unique/multiple 由 `res_sym/is_unique.npy` 重算，unique=1419 条，与数据集定义一致。）

## 1. 方法表

B1 = Borda 名次累加（权重形状见列）；B2 = 先按 V1 计 top-1 票，只有并列时用 Borda(linear) 破平。K∈{4,5}；权重形状 × K 均由两折 CV 选。「C-V1」是同一 K 下的 V1 计票（一致性检查），「B1-top1」是权重 (1,0,0,0)的 Borda（应等于 C-V1）。

| 方法 | 选中配置（折0/折1） | 相对 baseline 两折平均 | 相对 V1 两折平均 | 相对 V1 pooled | 相对 V1 手性 Δ | 相对 V1 非手性 Δ | 改对/改错（vs V1） | McNemar p | 95% CI（vs V1） | 与 V1 不同条数 |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 | half K=5 / steep K=4 | +1.467 | +0.244 | +0.252 | +0.377 | +0.152 | 113/89 | 0.105 | -0.00..+0.52 | 638 |
| B2 | linear K=4 / linear K=4 | +1.545 | +0.323 | +0.326 | +0.519 | +0.171 | 94/63 | 0.0164 | +0.10..+0.55 | 507 |
| C-V1 | None K=4 / None K=4 | +1.309 | +0.086 | +0.084 | +0.094 | +0.076 | 30/22 | 0.332 | -0.04..+0.20 | 135 |
| B1-top1 | top1 K=4 / top1 K=4 | +1.309 | +0.086 | +0.084 | +0.094 | +0.076 | 30/22 | 0.332 | -0.04..+0.20 | 135 |

（非手性 Δ 由 pooled 与手性净变化折算：net_nonchiral = net_total − net_chiral，分母 5268。）

各折（相对 V1 的 ΔAcc@0.25）：

| 方法 | 折0 | 折1 |
|---|---|---|
| B1 | -0.129 | +0.618 |
| B2 | +0.172 | +0.474 |
| C-V1 | +0.172 | +0.000 |
| B1-top1 | +0.172 | +0.000 |

Acc@0.50（相对 V1）：

| 方法 | 相对 V1 两折平均 Δ50 | pooled Δ50 | 手性 Δ50 |
|---|---|---|---|
| B1 | +0.255 | +0.263 | +0.354 |
| B2 | +0.226 | +0.231 | +0.472 |
| C-V1 | -0.022 | -0.021 | -0.071 |

### unique / multiple 拆分（绝对 Acc，括号内为相对 V1 的 Δpp）

| 方法 | unique @0.25 | unique @0.50 | multiple @0.25 | multiple @0.50 |
|---|---|---|---|---|
| B1 | 87.53 (+0.14) | 73.93 (+0.28) | 54.75 (+0.27) | 43.48 (+0.26) |
| B2 | 87.39 (+0.00) | 73.78 (+0.14) | 54.86 (+0.38) | 43.47 (+0.25) |
| C-V1 | 87.24 (-0.14) | 73.50 (-0.14) | 54.61 (+0.12) | 43.22 (+0.00) |
| V1 | 87.39 | 73.64 | 54.48 | 43.22 |

### 权重形状 × K（相对 V1 的 pooled ΔAcc@0.25，固定配置不做 CV）

| 方法/形状 | K=4 | K=5 |
|---|---|---|
| B1 权重(1,0,0,0) | +0.084 | -0.011 |
| B1 linear | +0.316 | +0.210 |
| B1 steep | +0.379 | +0.305 |
| B1 half | +0.305 | +0.316 |
| B2 | +0.326 | +0.189 |

（`B1 权重(1,0,0,0)` 应与同 K 的 V1 计票完全相同，用来验证实现；`B2` 使用 linear 权重，只在 top-1 票并列时生效。）

### 与 V1 不同的样本在 0b 得票结构中的分布

| 配置 | 与 V1 不同 | 其中并列 | 其中弱共识(≤3) | 最高票数分布 |
|---|---|---|---|---|
| B1|linear|K=4 | 843 | 418 | 501 | 1:119 / 2:140 / 3:242 / 4:274 / 5:68 |
| B1|linear|K=5 | 967 | 428 | 593 | 1:143 / 2:193 / 3:257 / 4:295 / 5:79 |
| B2|linear|K=4 | 497 | 394 | 343 | 1:103 / 2:108 / 3:132 / 4:137 / 5:17 |
| B2|linear|K=5 | 668 | 405 | 470 | 1:135 / 2:172 / 3:163 / 4:169 / 5:29 |

## 2. 对照

| 形状 | 平均 Acc@0.25 | 平均 Acc@0.50 | 多数票 vs V1 两折平均 | p |
|---|---|---|---|---|
| linear | 52.86% | 37.30% | -6.628 | 1.23e-67 |
| steep | 48.99% | 32.51% | -12.043 | 2.25e-164 |
| half | 50.16% | 34.08% | -10.474 | 9.3e-139 |

- **C-O**（只用 O 视图做线性 Borda）相对 V1 为 -1.231pp，相对 baseline 为 +0.000pp：即与原始 baseline 完全一致（实现自检通过）。
- **B1-top1 / C-V1**（权重 (1,0,0,0) 的 Borda = 同 K 的 V1 计票）：两者逐项相同（+0.086pp、30/22、p=0.332），确认 Borda 实现与 V1 一致；它们相对 V1 的 +0.086pp 只是 K=4 与 V1 折内 K=3/4 的差别。
- **C-shuffle**（每个视图内部把名次在 top-4 中随机打乱，20 次）用于检验「增益是否来自真实名次信息」。

## 3. 样例

最佳方法 `B2`（K=4）。每个候选给出与 GT 的 IoU、8 个视图各自给它的名次（0=该视图未匹配）、V1 票数与 Borda 分，`is_v1`/`is_pick` 标出 V1 与本次方法的选择。

### 改对 10 条

- `scene0077_00`："a black trash can . it is right in front of the door . . not mentioned"  IoU 0.000 → 0.827
  #1 IoU=0.00 ranks=[1,1,3,3,1,3,4,0] votes=3 borda=12.0*V1；#2 IoU=0.83 ranks=[2,2,2,1,3,2,1,1] votes=3 borda=18.0+；#3 IoU=0.51 ranks=[3,4,1,0,2,1,2,4] votes=2 borda=11.0；#4 IoU=0.00 ranks=[4,0,0,0,0,0,0,0] votes=0 borda=0.0
- `scene0088_00`："the chair is black and plastic . the chair is between two others . . not mentioned"  IoU 0.000 → 0.626
  #1 IoU=0.00 ranks=[1,1,0,2,1,1,2,4] votes=4 borda=16.0*V1；#2 IoU=0.63 ranks=[2,2,1,1,2,4,1,1] votes=4 borda=18.0+；#3 IoU=0.00 ranks=[3,0,2,4,3,2,3,0] votes=0 borda=7.0；#4 IoU=0.00 ranks=[4,0,0,0,0,0,0,0] votes=0 borda=0.0
- `scene0088_00`："in the right corner of the room is a black chair facing the large wooden table . it is one of many chairs of the same type . but it is the only one directly in the aforementioned corner and is the one closes to the far wall . . not mentioned"  IoU 0.000 → 0.799
  #1 IoU=0.00 ranks=[1,1,4,0,4,0,0,0] votes=2 borda=6.0*V1；#2 IoU=0.80 ranks=[2,4,1,3,1,4,0,0] votes=2 borda=9.0+；#3 IoU=0.00 ranks=[3,0,0,4,0,0,3,0] votes=0 borda=2.0；#4 IoU=0.00 ranks=[4,0,0,0,0,0,0,0] votes=0 borda=0.0
- `scene0095_00`："this is a brown chair . it is to the left of another chair . . not mentioned"  IoU 0.000 → 0.806
  #1 IoU=0.00 ranks=[1,3,4,0,4,0,4,0] votes=1 borda=4.0*V1；#2 IoU=0.00 ranks=[2,4,3,0,2,4,2,0] votes=0 borda=7.0；#3 IoU=0.81 ranks=[3,0,0,0,1,3,0,2] votes=1 borda=7.0+；#4 IoU=0.00 ranks=[4,2,0,0,0,0,0,4] votes=0 borda=2.0
- `scene0131_00`："this is a black keyboard . it is in front of a monitor . . not mentioned"  IoU 0.094 → 0.313
  #1 IoU=0.31 ranks=[1,4,0,3,3,3,0,3] votes=1 borda=7.0+；#2 IoU=0.09 ranks=[2,0,0,0,0,0,0,1] votes=2 borda=5.0*V1；#3 IoU=0.13 ranks=[3,0,0,0,2,0,0,2] votes=0 borda=5.0；#4 IoU=0.05 ranks=[4,0,0,0,1,0,0,0] votes=0 borda=3.0
- `scene0131_00`："this is a computer tower . it sets underneath the computer desk . . not mentioned"  IoU 0.000 → 0.797
  #1 IoU=0.00 ranks=[1,1,3,2,1,1,3,2] votes=4 borda=18.0*V1；#2 IoU=0.80 ranks=[2,2,1,1,2,2,1,1] votes=4 borda=20.0+；#3 IoU=0.40 ranks=[3,0,4,0,4,3,0,4] votes=0 borda=2.0；#4 IoU=0.39 ranks=[4,3,2,4,3,4,2,0] votes=0 borda=6.0
- `scene0131_00`："this is a computer tower . the tower is attached to the wall . . not mentioned"  IoU 0.000 → 0.267
  #1 IoU=0.00 ranks=[1,3,2,0,2,1,1,3] votes=3 borda=15.0*V1；#2 IoU=0.27 ranks=[2,1,1,2,1,2,3,2] votes=3 borda=18.0+；#3 IoU=0.31 ranks=[3,0,4,0,0,0,0,1] votes=1 borda=4.0；#4 IoU=0.00 ranks=[4,2,3,0,0,0,2,0] votes=0 borda=5.0
- `scene0131_00`："the monitor is sitting atop the desk . it is located to the left of the shelves . . not mentioned"  IoU 0.249 → 0.437
  #1 IoU=0.11 ranks=[1,2,3,2,4,3,4,3] votes=1 borda=10.0；#2 IoU=0.53 ranks=[2,4,4,0,3,4,3,2] votes=3 borda=6.0；#3 IoU=0.25 ranks=[3,1,2,0,1,2,2,1] votes=4 borda=16.0*V1；#4 IoU=0.44 ranks=[4,3,1,1,2,1,1,0] votes=0 borda=15.0+
- `scene0144_00`："this is a white dresser . it is to the right of a table . . not mentioned"  IoU 0.034 → 0.823
  #1 IoU=0.03 ranks=[1,4,3,1,2,1,1,3] votes=4 borda=16.0*V1；#2 IoU=0.82 ranks=[2,1,1,3,1,2,2,1] votes=4 borda=19.0+；#3 IoU=0.34 ranks=[3,0,4,0,3,0,4,0] votes=0 borda=2.0；#4 IoU=0.49 ranks=[4,0,0,4,4,0,0,2] votes=0 borda=2.0
- `scene0149_00`："there is a kitchen cabinet installed to the right of a dish washer . it has three drawers . . not mentioned"  IoU 0.125 → 0.317
  #1 IoU=0.12 ranks=[1,0,4,0,0,4,0,0] votes=1 borda=3.0*V1；#2 IoU=0.32 ranks=[2,0,0,0,4,3,1,3] votes=1 borda=7.0+；#3 IoU=0.00 ranks=[3,0,0,1,0,0,3,0] votes=1 borda=5.0；#4 IoU=0.00 ranks=[4,0,0,3,0,0,0,0] votes=0 borda=1.0

### 改错 10 条

- `scene0011_00`："this is a brown chair . it is to the right of another chair near the end of the table . . not mentioned"  IoU 0.741 → 0.000
  #1 IoU=0.74 ranks=[1,3,2,1,0,1,3,3] votes=3 borda=14.0*V1；#2 IoU=0.00 ranks=[2,0,0,4,3,0,0,0] votes=0 borda=3.0；#3 IoU=0.00 ranks=[3,2,1,3,1,0,1,2] votes=3 borda=15.0+；#4 IoU=0.00 ranks=[4,1,3,0,2,2,2,1] votes=2 borda=13.0
- `scene0025_00`："this is a long tan desk . it is located next to a black office chair . . not mentioned"  IoU 0.472 → 0.155
  #1 IoU=0.05 ranks=[1,0,2,0,2,4,1,3] votes=3 borda=11.0；#2 IoU=0.47 ranks=[2,4,4,1,3,1,3,1] votes=5 borda=13.0*V1；#3 IoU=0.14 ranks=[3,2,0,3,0,2,2,4] votes=0 borda=8.0；#4 IoU=0.15 ranks=[4,1,1,2,1,3,4,2] votes=0 borda=14.0+
- `scene0030_00`："this table is in front of a chalk board . it has seven chairs pushed under it . the chairs are blue and auburn in color . the table is light brown and rectangular . . not mentioned"  IoU 0.751 → 0.186
  #1 IoU=0.75 ranks=[1,3,3,1,3,1,2,1] votes=4 borda=17.0*V1；#2 IoU=0.19 ranks=[2,1,1,2,1,2,1,2] votes=4 borda=20.0+；#3 IoU=0.41 ranks=[3,2,2,3,2,0,0,3] votes=0 borda=9.0；#4 IoU=0.25 ranks=[4,0,4,0,0,0,0,0] votes=0 borda=0.0
- `scene0050_00`："this is a brown door . it is to the left of another door . . not mentioned"  IoU 0.647 → 0.000
  #1 IoU=0.65 ranks=[1,1,4,1,0,3,0,4] votes=3 borda=10.0*V1；#2 IoU=0.33 ranks=[2,2,0,2,4,4,0,0] votes=0 borda=6.0；#3 IoU=0.30 ranks=[3,3,0,0,0,0,0,0] votes=0 borda=2.0；#4 IoU=0.00 ranks=[4,4,1,4,1,1,1,1] votes=0 borda=15.0+
- `scene0088_00`："the chair is black and tall . the chair is on the right corner of the end of the table . . not mentioned"  IoU 0.787 → 0.000
  #1 IoU=0.79 ranks=[1,0,0,4,1,2,4,0] votes=2 borda=8.0*V1；#2 IoU=0.00 ranks=[2,1,2,2,3,3,3,2] votes=1 borda=14.0；#3 IoU=0.00 ranks=[3,3,3,3,0,0,2,1] votes=1 borda=9.0；#4 IoU=0.00 ranks=[4,2,1,1,0,1,1,3] votes=0 borda=15.0+
- `scene0088_00`："this is a black chair . it is facing another chair across the room . . not mentioned"  IoU 0.804 → 0.000
  #1 IoU=0.80 ranks=[1,4,3,0,1,3,2,3] votes=2 borda=11.0*V1；#2 IoU=0.00 ranks=[2,0,0,0,0,0,0,0] votes=0 borda=2.0；#3 IoU=0.00 ranks=[3,1,0,2,2,0,3,1] votes=2 borda=12.0+；#4 IoU=0.00 ranks=[4,0,0,0,3,0,0,2] votes=0 borda=3.0
- `scene0131_00`："this is a large whiteboard . it is to the left of a desk . . not mentioned"  IoU 0.437 → 0.000
  #1 IoU=0.44 ranks=[1,0,0,0,3,1,0,4] votes=2 borda=7.0*V1；#2 IoU=0.33 ranks=[2,0,0,4,2,3,0,0] votes=0 borda=5.0；#3 IoU=0.12 ranks=[3,0,0,0,1,0,4,0] votes=1 borda=4.0；#4 IoU=0.00 ranks=[4,1,1,2,0,4,1,1] votes=0 borda=14.0+
- `scene0131_00`："this is a black keyboard . it is in front of a rectangular monitor . . not mentioned"  IoU 0.374 → 0.217
  #1 IoU=0.37 ranks=[1,0,0,0,0,3,0,3] votes=1 borda=5.0*V1；#2 IoU=0.10 ranks=[2,0,0,0,2,0,0,1] votes=1 borda=7.0；#3 IoU=0.14 ranks=[3,0,0,0,3,0,0,2] votes=1 borda=4.0；#4 IoU=0.22 ranks=[4,0,4,0,1,1,0,4] votes=0 borda=6.0+
- `scene0131_00`："the computer tower is to the north of the entrance under the desk . the computer tower is a black rectangular prism . . not mentioned"  IoU 0.606 → 0.000
  #1 IoU=0.61 ranks=[1,1,2,3,1,2,4,4] votes=3 borda=14.0*V1；#2 IoU=0.00 ranks=[2,3,1,2,3,1,2,1] votes=3 borda=17.0+；#3 IoU=0.00 ranks=[3,2,4,1,2,3,1,2] votes=2 borda=14.0；#4 IoU=0.00 ranks=[4,0,0,0,0,0,0,0] votes=0 borda=0.0
- `scene0144_00`："this is a white door . it is to the right of a dresser . . not mentioned"  IoU 0.739 → 0.202
  #1 IoU=0.20 ranks=[1,0,1,3,0,1,3,4] votes=3 borda=11.0+；#2 IoU=0.48 ranks=[2,2,4,2,2,2,1,3] votes=1 borda=14.0；#3 IoU=0.74 ranks=[3,1,2,0,3,4,2,1] votes=4 borda=12.0*V1；#4 IoU=0.37 ranks=[4,3,3,1,1,0,4,2] votes=0 borda=10.0

## 4. 泄露自查

| 约束 | 结果 | 证据 |
|---|---|---|
| 1 不新增前向、不训练、不用外部模型 | 遵守 | 只读 `res_sym/main_only` 缓存；没有任何 GPU 前向 |
| 2 推理不用 GT | 遵守 | 计票只用预测框的匹配名次；GT 只用于离线评测与 0b/0c 诊断 |
| 3 只用名次，不用视图分数 | 遵守 | Borda 只用 1..K 的名次权重；唯一用到分数的地方是最终平票时按 O 的池内分数（与 V1 一致） |
| 4 匹配规则/τ/G′ 与 V1 一致 | 遵守 | 复用 V1 的 NMS 池、IoU≥0.25 匹配、8 视图 free；折内 K 沿用 V1 的 3/4（Borda 的 K∈{4,5} 作为新超参另做 CV） |
| 5 新超参两折 CV | 遵守 | 权重形状/K 在 A 折选、B 折测，再反过来 |
| 6 只报实测 | 遵守 | 所有表由 `res_sym/borda.json` 生成 |

## 5. 结论

**采纳 B2**：相对 V1 两折平均 +0.323pp（相对原始 baseline +1.545pp）、p=0.0164，优于 C-shuffle（-6.628pp）。
