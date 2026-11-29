# 锚点锁定 + 对称群投票（Anchor-Locked Symmetry Voting）

- 模型 / 数据 / 口径沿用前两次实验；ScanRefer val 全量 9508 条，手性 query 4240 条（44.59%）。
- 8 个视图 = R0/R90/R180/R270（绕 z 轴，场景坐标已近似居中）+ 各自的 x 镜像版本；镜像视图对手性 query 做文本互换。
- 两种模式：**free**（各视图自己选锚点）与 **lock**（复用 O 的 Gumbel 注意力矩阵，即同一组锚点身份）。

## 0. 前置检查

### 0a 上次 FLIP 报告的两折平均（已核对并修正）

核对结论：`avg_gain25_overall_pp` 的**不是**「多除了一次 2」，而是分子分母口径不一致——逐折的 Δ 用了「该折净变化 / 该折样本数」，而汇总时又用了「该折净变化 / 全量 9508」。按 PLAN 的三个口径重算：

- **两折平均** = (Δ_折A + Δ_折B)/2，Δ_折 = 100·(该折 Acc_new − 该折 Acc_base)；
- **pooled** = 100·(改对数 − 改错数)/9508；
- **子集 Δ** = 100·(子集 Acc_new − 子集 Acc_base)，分母 = 子集条数。

| 方法 | 旧报告（全量分母逐折平均） | 两折平均（PLAN 定义） | pooled | 手性子集 Δ | McNemar p | 改对/改错 | 95% CI（按 scene bootstrap） |
|---|---|---|---|---|---|---|---|
| M1 双翻平均 | +0.063 | +0.125 | +0.126 | +0.283 | 0.439 | 107/95 | -0.23 .. +0.47 |
| M2 一致性门控 | +0.074 | +0.146 | +0.147 | +0.330 | 0.358 | 107/93 | -0.20 .. +0.48 |
| M3 手性对比 | +0.058 | +0.113 | +0.116 | +0.259 | 0.434 | 87/76 | -0.18 .. +0.39 |
| M4 纯文本对比 | -0.068 | -0.137 | -0.137 | -0.307 | 0.0984 | 20/33 | -0.30 .. +0.02 |
| M5 双翻对比 | +0.121 | +0.240 | +0.242 | +0.542 | 0.073 | 87/64 | -0.04 .. +0.52 |
| C1 镜像 TTA | -0.147 | -0.293 | -0.294 | -0.660 | 0.0358 | 69/97 | -0.57 .. -0.01 |
| C2 换种子集成 | +0.000 | +0.000 | +0.000 | +0.000 | 1 | 0/0 | +0.00 .. +0.00 |
| C3 错误编辑 | -0.026 | -0.051 | -0.053 | -0.118 | 0.332 | 6/11 | -0.14 .. +0.03 |
| C4 非手性 M1 | +0.100 | +0.203 | +0.200 | +0.000 | 0.202 | 109/90 | -0.07 .. +0.46 |

结论：**M5 的两折平均应为 +0.24pp（不是 +0.121pp）**，pooled +0.242pp；而负结果的判定（≤ +0.2pp）在 PLAN 的新口径下不成立，M5 变成「介于两者之间」（+0.24pp，仍远低于 +0.5pp 的正结果线，McNemar 也不显著）。C1/C3 的负号、C2 的 no-op 均不变。**FLIP_REPORT.md 里的 +0.121 已按上表修正。**

### 0b 显著性检验（本次统一实现，见 `tools/stats.py`）

- McNemar 精确检验：对 (改对数 b, 改错数 c) 做 B(b+c, 0.5) 双侧检验；
- 按 scene 的 bootstrap（1000 次）给 ΔAcc 的 95% 百分位区间；
- 三个 Δ 口径统一由 `delta_table()` 计算，下文的每个方法都同时给出。

### 0c 推理时的 Gumbel 噪声

代码位置 `models/heads/query_generation.py:20-46`：eval 分支（`not self.training`）**确实加噪**——`generator.manual_seed(111)` 后采 `exponential_().log()` 的 Gumbel 噪声，再做 `softmax((logits+noise)/tau)`。所以默认推理不是确定性 top-k，而是「固定种子的加噪注意力」。

因此按 PLAN 的分支 2 处理：跑了 8 个种子（0..7）的 baseline。

| 种子 | Acc@0.25 | Acc@0.50 |
|---|---|---|
| 0 | 58.05 | 46.28 |
| 1 | 58.10 | 46.41 |
| 2 | 58.26 | 46.79 |
| 3 | 57.93 | 46.65 |
| 4 | 58.16 | 46.44 |
| 5 | 58.06 | 46.44 |
| 6 | 58.19 | 46.38 |
| 7 | 57.96 | 46.35 |

均值 ± 标准差 = 58.09 ± 0.11（@0.25）。默认种子 111 的 R0 是 58.16，正好落在 8 个种子的正常范围内（58.09 ± 0.11）。**注意：上次 FLIP 报告里「换种子掉 3.6pp」是口径错误**——它把种子视图的 query 索引套在 O 的 IoU 上（query 索引跨采样不可比）。用种子视图自己的框重算，s7/s13 是 57.52/57.81%（同子集 O 为 57.43%），几乎无差别。因此本次不再把换种子当作噪声底线，而是把它当作 C-seed 对照。**因此本次所有方法都在默认种子 111 上评估，并把 8 个种子的投票作为 C-seed 对照**（同等前向次数的随机集成），显著性检验对每个方法各做一次（默认种子）。

### 0d 训练时的旋转增强

`datasets/joint_det_dataset.py:444-470`（`_augment`）：

```python
theta_z = 90*np.random.randint(0, 4) + (2*np.random.rand() - 1) * 5
theta_x = (2*np.random.rand() - 1) * 2.5
theta_y = (2*np.random.rand() - 1) * 2.5
```

即有 **0/90/180/270°（±5°）绕 z 旋转**。但该分支只在 `rotate=True` 时执行，而 `_augment_nr3d` 会让含 left/right/front/behind 等词的句子直接 `rotate=False`（只剩 ±5°）。结论：**90° 旋转对非手性 query 是分布内，对手性 query 是分布外**；下文的视图筛选会分别看这两组的掉点。

### 0e 对称变换下的骨干索引一致性

| 视图 | 与 O 的 FPS 种子索引完全一致的比例 |
|---|---|
| R1 | 100.00% |
| R2 | 100.00% |
| R3 | 100.00% |
| R0M | 100.00% |
| R1M | 100.00% |
| R2M | 100.00% |
| R3M | 100.00% |

全部 100%：FPS 的起始点固定，且旋转/镜像保距，索引逐位相同。因此 lock 模式可以直接复用 O 的注意力矩阵，不需要重排；锚点坐标的误差只来自体素化量化（实测最近点距离 ~1e-4 m）。

### 0f 推理流程与注入点

数据流：`inputs.points` → 体素化 → PV-RCNN/VSA → `seed_xyz (B,1024,3)` + `seed_features (B,288,1024)`（FPS 索引 `seed_inds`）→ `GumbelSampling(features)` → **注意力矩阵 `attn (B,256,1024)`** → `query_points_xyz = attn @ seed_xyz`、`query_points_feature = attn @ features` → proposal head → 6 层 decoder。

**重要发现（与 PLAN 的假设不同）**：锚点不是离散的种子索引，而是 256×1024 的**软注意力权重**（每个 slot 是 1024 个种子的凸组合）。所以「锁定锚点索引」在本模型里等价于「锁定 O 的注意力矩阵」；由于 0e 证明种子索引逐位一致，两者在几何上等价。

注入点：`PVGround._generate_queries` 里 `atten = self.gumbel(features)` 改为可选的 `anchor_attn`（默认 None，走原路径），`forward` 从 `inputs['anchor_attn']` 读取。diff：

```diff
--- /tmp/pv_ground_orig.py	2026-11-29 11:50:03.642026085 +0800
+++ models/pv_ground.py	2026-11-29 11:50:03.730027404 +0800
@@ -289,11 +289,15 @@
         return end_points, voxel_batch
 
     # BRIEF generate query.
-    def _generate_queries(self, xyz, features, end_points):
+    def _generate_queries(self, xyz, features, end_points, anchor_attn=None):
         # features: [B, V, F]
         features = features.transpose(1, 2).contiguous()
-        # gumbel sampling
-        atten = self.gumbel(features)  # [B, num_queries, N]
+        # gumbel sampling (or a locked attention matrix from another view)
+        if anchor_attn is None:
+            atten = self.gumbel(features)  # [B, num_queries, N]
+        else:
+            atten = anchor_attn
+        end_points['query_attn'] = atten
         xyz_gumbel = torch.bmm(atten, xyz)  # (B, V, 3)
         features = torch.bmm(atten, features).transpose(1, 2).contiguous()  # (B, F, V)
                 
@@ -371,7 +375,8 @@
 
     def _queries_and_boxes(self, points_xyz, points_features, text_feats,
                            text_padding_mask, end_points,
-                           detected_feats=None, detected_mask=None):
+                           detected_feats=None, detected_mask=None,
+                           anchor_attn=None):
         """STEP 5-7 of the original pipeline (query generation -> decoder).
 
         Args:
@@ -386,7 +391,8 @@
                 f'{tuple(points_features.shape)}')
 
         # STEP 5. Query Points Generation
-        end_points = self._generate_queries(points_xyz, points_features, end_points)
+        end_points = self._generate_queries(points_xyz, points_features,
+                                           end_points, anchor_attn)
         cluster_feature = end_points['query_points_feature']    # (B, F=288, V=256)
         cluster_xyz = end_points['query_points_xyz']            # (B, V=256, 3)
         query = self.decoder_query_proj(cluster_feature)
@@ -1224,7 +1230,8 @@
         # STEP 5-7. Query generation + DETR decoder on the fused sequence
         cluster_xyz, query_last, prefix = self._queries_and_boxes(
             points_xyz, seed_features, text_feats, text_padding_mask, end_points,
-            detected_feats, detected_mask)
+            detected_feats, detected_mask,
+            anchor_attn=inputs.get('anchor_attn', None))
 
         # step Seg Prediction head
         query_last = self.x_query(query_last.transpose(1, 2)).transpose(1, 2)
```

回归测试 `tools/test_anchor_lock.py`（实测 PASS）：

```
[1] off (no key) vs off (None): bit identical = True
[3] query_attn shape=(4, 256, 1024) sum-over-seeds min/max=1.000000/1.000000
[2] self-lock (feed back own attn): bit identical = True
RESULT: PASS
```

## 1. 锁定诊断（Step 1.3）

| 视图/模式 | Acc@0.25 | Acc@0.50 | Acc@0.25 手性 | Acc@0.25 非手性 | 与 O 一致（非手性） | 同槽位 IoU 均值 | 中位数 | IoU>0.5 |
|---|---|---|---|---|---|---|---|---|
| R0/free | 58.16 | 46.41 | 54.50 | 61.10 | 100.00 | 1.000 | 1.000 | 100.0% |
| R0M/free | 57.99 | 46.25 | 54.20 | 61.05 | 74.03 | 0.060 | 0.000 | 6.2% |
| R0M/lock | 58.04 | 46.18 | 54.10 | 61.20 | 75.34 | 0.356 | 0.362 | 38.7% |
| R1/free | 57.17 | 45.57 | 52.78 | 60.71 | 69.86 | 0.042 | 0.000 | 4.3% |
| R1/lock | 57.50 | 45.70 | 53.07 | 61.07 | 70.54 | 0.310 | 0.276 | 30.9% |
| R1M/free | 57.47 | 45.33 | 53.18 | 60.91 | 71.07 | 0.070 | 0.000 | 7.4% |
| R1M/lock | 57.52 | 45.59 | 53.40 | 60.84 | 72.17 | 0.346 | 0.324 | 37.0% |
| R2/free | 57.78 | 45.85 | 53.44 | 61.28 | 69.08 | 0.020 | 0.000 | 2.1% |
| R2/lock | 58.15 | 46.05 | 54.46 | 61.12 | 70.98 | 0.352 | 0.339 | 38.1% |
| R2M/free | 57.91 | 45.80 | 53.73 | 61.28 | 73.82 | 0.072 | 0.000 | 7.3% |
| R2M/lock | 57.89 | 46.31 | 53.63 | 61.31 | 74.62 | 0.349 | 0.346 | 37.2% |
| R3/free | 57.69 | 46.08 | 53.77 | 60.84 | 71.01 | 0.042 | 0.000 | 4.4% |
| R3/lock | 57.54 | 45.73 | 53.51 | 60.78 | 71.49 | 0.312 | 0.281 | 31.1% |
| R3M/free | 57.38 | 45.69 | 52.95 | 60.95 | 70.37 | 0.069 | 0.000 | 7.3% |
| R3M/lock | 57.44 | 45.72 | 53.42 | 60.67 | 72.85 | 0.360 | 0.356 | 38.7% |
| SEED/0 | 58.05 | 46.28 | 54.72 | 60.75 | 91.52 | 0.334 | 0.178 | 36.1% |
| SEED/1 | 58.10 | 46.41 | 54.65 | 60.90 | 91.73 | 0.334 | 0.177 | 36.0% |
| SEED/2 | 58.26 | 46.79 | 54.88 | 60.99 | 91.81 | 0.334 | 0.178 | 36.1% |
| SEED/3 | 57.93 | 46.65 | 54.65 | 60.58 | 91.69 | 0.334 | 0.176 | 36.0% |
| SEED/4 | 58.16 | 46.44 | 54.86 | 60.82 | 91.62 | 0.334 | 0.177 | 36.1% |
| SEED/5 | 58.06 | 46.44 | 54.60 | 60.86 | 91.56 | 0.334 | 0.177 | 36.0% |
| SEED/6 | 58.19 | 46.38 | 54.62 | 61.07 | 91.35 | 0.333 | 0.174 | 35.9% |
| SEED/7 | 57.96 | 46.35 | 54.36 | 60.86 | 91.83 | 0.334 | 0.177 | 36.0% |

**机制判断（1.3.4）**：非手性 query 上 M 视图与 O 的 top-1 一致率，free vs lock：

| 视图 | free | lock | 变化 |
|---|---|---|---|
| R0M | 74.03% | 75.34% | +1.31pp |
| R1M | 71.07% | 72.17% | +1.10pp |
| R2M | 73.82% | 74.62% | +0.80pp |
| R3M | 70.37% | 72.85% | +2.49pp |

lock 后仍只有 75.34%：**不等变性主要来自 grounding 打分/decoder 阶段**，锚点只是次要来源。

**错误检测 AUC（1.3.5，离线诊断，不参与推理）**：

| 信号 | AUC（预测 O 的 top-1 正确） |
|---|---|
| 票数（free，其余 7 视图与 O 一致数） | 0.749 |
| 票数（lock） | 0.740 |
| O 的 top1−top2 分差 | 0.551 |
| O 的 top-1 分数 | 0.553 |
| 单镜像视图 R0M 与 O 一致（仅手性） | 0.656 |

（平均票数：free 4.65 / lock 4.73，满分 7。）

票数（其余 7 个视图与 O 的一致数）的 AUC 与输出分数（margin / top-1 分数）对比即可看出「对称不一致性」是否比模型自己的置信度更适合做错误检测；单视图 R0M 一致性是上次 D 视图的对应量。

## 2. 视图筛选（Step 1.4）

非手性 query 上各视图相对 O 的 Acc@0.25 下降（pp）：

| 视图/模式 | 掉点 |
|---|---|
| R0M|free | -0.057 |
| R0M|lock | +0.095 |
| R0M|noswap | +0.000 |
| R1M|free | -0.190 |
| R1M|lock | -0.266 |
| R1M|noswap | +0.000 |
| R1|free | -0.399 |
| R1|lock | -0.038 |
| R2M|free | +0.171 |
| R2M|lock | +0.209 |
| R2M|noswap | +0.000 |
| R2|free | +0.171 |
| R2|lock | +0.019 |
| R3M|free | -0.152 |
| R3M|lock | -0.437 |
| R3M|noswap | +0.000 |
| R3|free | -0.266 |
| R3|lock | -0.323 |
| SEED|0 | -0.324 |
| SEED|1 | -0.171 |
| SEED|2 | -0.076 |
| SEED|3 | -0.495 |
| SEED|4 | -0.248 |
| SEED|5 | -0.210 |
| SEED|6 | +0.000 |
| SEED|7 | -0.210 |

δ ∈ {0.5, 1, 2, ∞}pp 通过两折交叉验证选择；各方法表里的 `delta=` 是两个折分别选出的值（见配置列）。

## 3. 方法表（Step 2/4）

所有方法只在 O 的 NMS top-K 内选择，输出用 O 的框；整体 / 手性 / 非手性同时给出。三个 Δ 口径见 0a。

| 方法 | 两折平均 Δ25 | pooled Δ25 | 手性 Δ25 | 改对/改错 | McNemar p | 95% CI | 选中配置（折0 / 折1） |
|---|---|---|---|---|---|---|---|
| V1 | +1.223 | +1.231 | +1.344 | 366/249 | 2.72e-06 | +0.72..+1.75 | method=V1 mode=free delta=0.5 K=3 tau=0.25 / method=V1 mode=free delta=0.5 K=4 tau=0.25 |
| V2 | +0.976 | +0.978 | +1.368 | 317/224 | 7.36e-05 | +0.50..+1.48 | method=V2 mode=free delta=0.5 K=3 tau=0.25 m=1 / method=V2 mode=free delta=0.5 K=5 tau=0.25 m=2 |
| V3 | +0.239 | +0.242 | +0.377 | 371/348 | 0.412 | -0.27..+0.77 | method=V3 mode=lock delta=0.5 K=4 tau=0.25 / method=V3 mode=lock delta=0.5 K=2 tau=0.25 |
| V4 | +0.893 | +0.894 | +1.203 | 279/194 | 0.000108 | +0.46..+1.38 | method=V4 mode=free delta=0.5 K=3 tau=0.25 gamma=1.0 / method=V4 mode=lock delta=0.5 K=2 tau=0.25 gamma=0.75 |
| C-noswap | -0.473 | -0.473 | -1.061 | 133/178 | 0.0125 | -0.85..-0.11 | method=V1 mode=free delta=inf K=2 tau=0.5 / method=V1 mode=free delta=inf K=2 tau=0.25 |
| C-rot | +0.630 | +0.631 | +0.778 | 186/126 | 0.00081 | +0.26..+1.05 | method=V1 mode=lock delta=inf K=3 tau=0.25 / method=V1 mode=lock delta=inf K=2 tau=0.25 |
| C-mirror | +0.000 | +0.000 | +0.000 | 0/0 | 1 | +0.00..+0.00 | method=V1 mode=lock delta=inf K=2 tau=0.25 / method=V1 mode=lock delta=inf K=2 tau=0.25 |
| C-seed | -0.151 | -0.147 | -0.024 | 78/92 | 0.319 | -0.39..+0.10 | method=V1 mode=seed delta=inf K=3 tau=0.25 / method=V1 mode=seed delta=inf K=2 tau=0.25 |

C-free 的含义：方法表里的 free 模式行就是「锁定关闭」的同方法结果（V1/V2/V4 的 free 配置与 lock 配置在上表的配置列中可见），二者之差即锚点锁定本身的贡献。

### 超参敏感性（pooled Δ25 / pp，全量；tau=0.25, delta=0.5）

**V1：free vs lock（锚点锁定本身的贡献）**

| K | free | lock | lock−free |
|---|---|---|---|
| 2 | +1.115 | +1.083 | -0.032 |
| 3 | +1.262 | +1.178 | -0.084 |
| 4 | +1.315 | +1.220 | -0.095 |
| 5 | +1.220 | +1.083 | -0.137 |

**V2：K × m**

| K \ m | 1 | 2 | 3 |
|---|---|---|---|
| 2 | +1.115 | +0.978 | +0.663 |
| 3 | +1.262 | +1.052 | +0.694 |
| 4 | +1.315 | +1.094 | +0.736 |
| 5 | +1.220 | +1.136 | +0.694 |

**V4：K × γ**

| K \ γ | 0.5 | 0.75 | 1.0 |
|---|---|---|---|
| 2 | +0.789 | +0.978 | +1.115 |
| 3 | +0.883 | +1.052 | +1.262 |
| 4 | +0.831 | +1.167 | +1.315 |
| 5 | +0.673 | +1.136 | +1.220 |

**δ（视图筛选阈值）**：V1 free K=4 时，δ=0.5/1/2/∞ 的 pooled Δ25 分别为 +1.315 / +1.315 / +1.315 / +1.315。

### 超参敏感性（旧表）
各方法所有配置的 pooled Δ25 范围（同一实现，全域扫描）：

- V1: 两折平均 +1.223pp；折 Δ +0.860 / +1.585
- V2: 两折平均 +0.976pp；折 Δ +0.860 / +1.091
- V3: 两折平均 +0.239pp；折 Δ +0.108 / +0.371
- V4: 两折平均 +0.893pp；折 Δ +0.860 / +0.926

## 4. 样例

最佳方法：`V1`。每条给出 8 个视图（free 模式）的 top-1 框与 GT 的 IoU。

### 改对 10 条

- `scene0011_00`："this is a brown chair . it is to the left of another chair . . not mentioned"
  互换后："this is a brown chair . it is to the right of another chair . . not mentioned"  IoU 0.000 → 0.840；R0/free=0.00；R1/free=0.76；R2/free=0.93；R3/free=0.90；R0M/free=0.00；R1M/free=0.00；R2M/free=0.00；R3M/free=0.85
- `scene0011_00`："a brown chair . it is placed next to a table . in the right - to - left direction it is the third chair . . not mentioned"
  互换后："a brown chair . it is placed next to a table . in the left - to - right direction it is the third chair . . not mentioned"  IoU 0.000 → 0.868；R0/free=0.00；R1/free=0.87；R2/free=0.00；R3/free=0.00；R0M/free=0.00；R1M/free=0.00；R2M/free=0.85；R3M/free=0.85
- `scene0011_00`："this is a thin table . it is against the wall . . not mentioned"
  互换后："this is a thin table . it is against the wall . . not mentioned"  IoU 0.000 → 0.779；R0/free=0.00；R1/free=0.81；R2/free=0.87；R3/free=0.81；R0M/free=0.00；R1M/free=0.82；R2M/free=0.88；R3M/free=0.77
- `scene0011_00`："this is a brown chair . it is at the table . . not mentioned"
  互换后："this is a brown chair . it is at the table . . not mentioned"  IoU 0.000 → 0.869；R0/free=0.00；R1/free=0.84；R2/free=0.88；R3/free=0.00；R0M/free=0.80；R1M/free=0.00；R2M/free=0.00；R3M/free=0.90
- `scene0015_00`："there is an office chair . placed on the side of the wall . . not mentioned"
  互换后："there is an office chair . placed on the side of the wall . . not mentioned"  IoU 0.000 → 0.438；R0/free=0.00；R1/free=0.00；R2/free=0.48；R3/free=0.49；R0M/free=0.00；R1M/free=0.46；R2M/free=0.46；R3M/free=0.49
- `scene0015_00`："there is a black office chair . placed in the side of the wall . . not mentioned"
  互换后："there is a black office chair . placed in the side of the wall . . not mentioned"  IoU 0.000 → 0.447；R0/free=0.00；R1/free=0.00；R2/free=0.45；R3/free=0.49；R0M/free=0.00；R1M/free=0.47；R2M/free=0.50；R3M/free=0.47
- `scene0015_00`："this is a black chair . it is against the wall . . not mentioned"
  互换后："this is a black chair . it is against the wall . . not mentioned"  IoU 0.000 → 0.791；R0/free=0.00；R1/free=0.00；R2/free=0.84；R3/free=0.79；R0M/free=0.00；R1M/free=0.78；R2M/free=0.00；R3M/free=0.83
- `scene0015_00`："this is a polka dotted chair . it sets along the wall . . not mentioned"
  互换后："this is a polka dotted chair . it sets along the wall . . not mentioned"  IoU 0.000 → 0.779；R0/free=0.00；R1/free=0.79；R2/free=0.84；R3/free=0.00；R0M/free=0.76；R1M/free=0.00；R2M/free=0.69；R3M/free=0.82
- `scene0015_00`："the table is in the back left of the room . it is a lone table and there are chairs around it . . not mentioned"
  互换后："the table is in the back right of the room . it is a lone table and there are chairs around it . . not mentioned"  IoU 0.000 → 0.764；R0/free=0.00；R1/free=0.00；R2/free=0.74；R3/free=0.00；R0M/free=0.74；R1M/free=0.00；R2M/free=0.70；R3M/free=0.00
- `scene0019_00`："wooden door that is in the open position . the door is pushed against the wall and next to a waste basket . . not mentioned"
  互换后："wooden door that is in the open position . the door is pushed against the wall and next to a waste basket . . not mentioned"  IoU 0.000 → 0.610；R0/free=0.00；R1/free=0.41；R2/free=0.00；R3/free=0.68；R0M/free=0.71；R1M/free=0.33；R2M/free=0.68；R3M/free=0.43

### 改错 10 条

- `scene0011_00`："there is a large painting on the wall . there is a chair at the end of the table close to the painting , we are not talking about that share . we are talking about the other chair that is close to the trash can to the right side of the painting . it is brown and wooden . . not mentioned"
  互换后："there is a large painting on the wall . there is a chair at the end of the table close to the painting , we are not talking about that share . we are talking ab"  IoU 0.661 → 0.000；R0/free=0.66；R1/free=0.00；R2/free=0.00；R3/free=0.70；R0M/free=0.00；R1M/free=0.66；R2M/free=0.00；R3M/free=0.00
- `scene0011_00`："the chair is at the right end of the table . it is to the right of another chair . it is the last chair on this side of the table . . not mentioned"
  互换后："the chair is at the left end of the table . it is to the left of another chair . it is the last chair on this side of the table . . not mentioned"  IoU 0.786 → 0.000；R0/free=0.79；R1/free=0.00；R2/free=0.67；R3/free=0.00；R0M/free=0.00；R1M/free=0.60；R2M/free=0.00；R3M/free=0.00
- `scene0011_00`："there is a chair pushed up to the table . it is the second from the right . . not mentioned"
  互换后："there is a chair pushed up to the table . it is the second from the left . . not mentioned"  IoU 0.627 → 0.000；R0/free=0.63；R1/free=0.63；R2/free=0.00；R3/free=0.00；R0M/free=0.00；R1M/free=0.00；R2M/free=0.69；R3M/free=0.00
- `scene0011_00`："this is a rectangular refrigerator . it is to the left of a kitchen counter . . not mentioned"
  互换后："this is a rectangular refrigerator . it is to the right of a kitchen counter . . not mentioned"  IoU 0.370 → 0.198；R0/free=0.37；R1/free=0.00；R2/free=0.30；R3/free=0.66；R0M/free=0.51；R1M/free=0.50；R2M/free=0.19；R3M/free=0.00
- `scene0011_00`："there is a chair pulled up to the table . it is second from the right . . not mentioned"
  互换后："there is a chair pulled up to the table . it is second from the left . . not mentioned"  IoU 0.630 → 0.000；R0/free=0.63；R1/free=0.64；R2/free=0.00；R3/free=0.00；R0M/free=0.00；R1M/free=0.00；R2M/free=0.69；R3M/free=0.00
- `scene0015_00`："this is an armless checkerboard blue padded chair . it is facing the front of the class and is in between the 2nd and 3rd tables from the front on the side of the windows and is 2nd from the windows . . not mentioned"
  互换后："this is an armless checkerboard blue padded chair . it is facing the front of the class and is in between the 2nd and 3rd tables from the front on the side of t"  IoU 0.823 → 0.000；R0/free=0.82；R1/free=0.00；R2/free=0.00；R3/free=0.79；R0M/free=0.82；R1M/free=0.00；R2M/free=0.00；R3M/free=0.00
- `scene0025_00`："this is a silver and black monitor . it is the farthest left on a tan colored desk and closest to a whiteboard . . not mentioned"
  互换后："this is a silver and black monitor . it is the farthest right on a tan colored desk and closest to a whiteboard . . not mentioned"  IoU 0.664 → 0.000；R0/free=0.66；R1/free=0.00；R2/free=0.00；R3/free=0.00；R0M/free=0.00；R1M/free=0.00；R2M/free=0.00；R3M/free=0.00
- `scene0025_00`："this is a small dark sofa ; the sofa looks black . it is placed in the corner of a room . . not mentioned"
  互换后："this is a small dark sofa ; the sofa looks black . it is placed in the corner of a room . . not mentioned"  IoU 0.850 → 0.000；R0/free=0.85；R1/free=0.92；R2/free=0.00；R3/free=0.00；R0M/free=0.00；R1M/free=0.00；R2M/free=0.00；R3M/free=0.00
- `scene0025_00`："this is a gray computer monitor . it is located on a desk with a white computer monitor next to it . . not mentioned"
  互换后："this is a gray computer monitor . it is located on a desk with a white computer monitor next to it . . not mentioned"  IoU 0.676 → 0.000；R0/free=0.68；R1/free=0.00；R2/free=0.00；R3/free=0.70；R0M/free=0.00；R1M/free=0.80；R2M/free=0.00；R3M/free=0.00
- `scene0025_00`："the door is located to the right of the shelving . it is also located to the left of the couch . . not mentioned"
  互换后："the door is located to the left of the shelving . it is also located to the right of the couch . . not mentioned"  IoU 0.406 → 0.214；R0/free=0.41；R1/free=0.31；R2/free=0.33；R3/free=0.42；R0M/free=0.41；R1M/free=0.35；R2M/free=0.34；R3M/free=0.43

## 5. 泄露自查

| 约束 | 结果 | 证据 |
|---|---|---|
| 1 不训练/不改权重/不用外部模型 | 遵守 | 只做前向；文本互换是 `chiral_swap.py` 正则；模型改动只是默认关闭的锚点注入开关（回归测试逐位一致） |
| 2 推理不用 GT | 遵守 | 四类输入只改坐标/文本；手性判定只读文本；未读 object_id/ann_id/unique/view-dep 字段 |
| 3 锚点注入只用 O 自己的前向 | 遵守 | `anchor_attn` 来自同一 batch 的 R0 前向，不涉及 GT |
| 4 投票/匹配只用预测框 | 遵守 | IoU 匹配、NMS 池都基于预测框；τ_match∈{0.25,0.5} 是固定网格，由 CV 选择 |
| 5 两折 CV 选超参和视图子集 | 遵守 | `folds.json`（scene 均分，seed 0），δ/K/m/γ 都在选择折上定 |
| 6 只报实测 | 遵守 | 所有表由 `res_sym/*.json` 生成 |

## 6. 结论

**正结果**：V1 两折平均 +1.223pp，McNemar p=2.72e-06，比 C-noswap/C-seed 中较好的 -0.151pp 高 +1.374pp。机制判断：非手性 query 上镜像视图与 O 的一致率 free 74.03% → lock 75.34%（+1.31pp）。
