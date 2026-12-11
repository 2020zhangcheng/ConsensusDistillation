# 按输出类型分别做多视图共识蒸馏：设计文档 v2（已对齐 PV-Ground 代码）

> v2 相对 v1 的变化：设计已改写到你现有的训练流程上，包括 `DualViewBatchSampler`、A/B/C 三桶对称变换、双视图串行反传、Pos 与 Sem 两条打分路径、超点 mask 头，以及 ScanRefer + ScanNet 检测 prompt 的混合训练。
>
> 标注"⚠ 需确认"的地方，是我只根据你的流程描述做出的推断，没有看过对应代码。

---

## ★ v2.1 根据代码确认后的最终方案（与下文冲突时，以本节为准）

**1. 候选打分（L_id）：和 evaluator 严格一致，在概率空间做线性加减**
- 合成一个带符号的 token 权重向量：M(t) = m_main(binarized) + m_mod + m_pron + m_rel − m_other。它和 evaluator 使用的掩码、权重完全相同。
- Pos 路径：P(q,t) = softmax_t(`last_sem_cls_scores`)，s_pos(q) = Σ_t P(q,t)·M(t)。
- Sem 路径：P(q,t) = softmax_t(u_q·w_t / 0.07)，s_sem(q) 的形式相同（⚠ 需确认 Sem evaluator 的组合方式也是这样，否则照它的实际写法改）。
- s 可能为负，不能取 log。候选 logit 改为 z(o) = s(q_o) / T_s，T_s 初值 0.1；调到老师在 C 上的分布熵适中即可（监控）。
- 第 4.1 节的 v-safe / v-eval 两个版本作废。采用和 evaluator 一致的打分，它会经过 no_object 列，但梯度只落在候选 query（目标 + 干扰物）上，影响可控。监控 no_object 分数分布即可。
- 后续步骤不变：p_g = softmax_C(z) → 后验 α → 混合 → 锐化（T = 0.5）→ GT 安全阀 → KL。

**2. 跨视图对应**
- 目标 o\*：复用主 matcher 在 `last_` 层给出的下标。
- 干扰物：`d ∈ distractor_ids`，满足 0 ≤ d < 132 且 `all_bbox_label_mask[d]`，用 `all_bboxes[d]`（每个视图各取一份）和 `last_center` / `last_pred_size` 做框 L1 + GIoU 的 Hungarian 匹配，保留 IoU ≥ 0.25 的结果。
- 物理对应关系由 object_id 直接给出，**不需要做任何 g⁻¹**。

**3. 几何一致性：只做 L_mask，L_geo 删除**
- 使用 `sp_last_pred_masks[b]`，形状 [256, super_num]，超点在两个视图间严格对齐。
- 共识：m̄(o) = Σ_g α_g^pos · σ(m^T_g[k_g(o)])；学生损失为 Dice + BCE(σ(m^S_v[k_v(o)]), m̄(o))，权重 0.5。
- **不要用 `last_pred_masks`**：它的 256 行是同一个 mask 的复制。

**4. 物体–词相似度（L_lang）：用短语槽位实现**
- 槽位：{main, mod, pron, rel, other, rest, not_mentioned}。各 map 二值化后，按 main > mod > pron > rel > other 的优先级划分 token，剩下的归入 rest。
- 计算 softmax_t(u·w/τ) 后推前到 7 个槽位，用 α^sem 加权得到老师共识，做 KL，权重 0.25。
- 槽位与 evaluator 打分用的是同一套 map。两个视图各自由 `char_span` 重新计算，天然对齐，A 桶和 B 桶都适用。

**5. 实现顺序**：L_id(Pos) → 加 L_id(Sem) → 加 L_mask → 加 L_lang。每加一项跑一次，并和 Step-1 对照组比较。

---

## 0. 一句话概括，以及和现有代码的关系

> 你现在的 Step-1 双视图微调，本质上是**对称增强训练**：两个视图各自接受 GT 监督，彼此之间没有任何约束。v2 在这个基础上增加一个 **EMA 老师**和三项**以老师输出为目标的共识损失**。每个学生视图只和"老师在两个视图上得到的共识"对齐，所以**不需要两个视图的计算图同时存在**，你现有的串行 micro-batch 反传和显存峰值都可以保持不变。

一个顺带的好处：**现有的 Step-1 双视图微调，正好就是审稿人一定会要的"同轮数、同增强"对照组。**

---

## 1. 改动总览

| 模块 | 文件 | 改动 | 工作量 |
|---|---|---|---|
| 数据 | `joint_det_dataset.py` | ① 每个样本额外返回紧凑候选集 C 的实例 id 及其**在本视图下**的 GT 框；② `_augment_dual` 记录文本变换的对齐信息（第 5 节）；③ 返回本样本所属的桶 b 和所用的群元 g | 中 |
| 采样器 | `main_utils.py: DualViewBatchSampler` | 不变（K_T = 2）；扩展到多视图属于后续工作 | 无 |
| 模型 | `pv_ground.py` | 不变；确保输出字典里有 `last_sem_cls_scores`、`last_proj_queries`、`proj_tokens`、`last_center`、`last_pred_size`、`sp_last_pred_masks` | 很小 |
| 损失 | 新增 `consensus_criterion.py` | L_id（Pos 和 Sem 两条路径）、L_lang、L_mask / L_geo；Hungarian 匹配复用 `HungarianMatcher` 的代价函数 | 中 |
| 训练循环 | `main_utils.py` 第 811 行起 | 加入 EMA 老师；每步先让老师在两个视图上 no_grad 前向，得到共识目标，再对学生串行反传 | 中 |
| 评测 | evaluator | 增加**跨视图一致率**；TTE 按桶使用对应的子群（第 2 节） | 小 |

---

## 2. 视图与群：由句子决定的对称子群（建议作为论文贡献之一）

你的 A/B/C 分桶，在理论上可以这样表述：**每句话只对自己真正满足的对称子群 G_b 做共识**，而不是统一使用整个 D4。

| 桶 | 句子类型 | 子群 G_b | 文本变换 ψ_g | 这样设计的理由 |
|---|---|---|---|---|
| A | 含 left/right/leftmost/rightmost | {e, m_x} | left ↔ right 交换 | 镜像会翻转手性，文本同步交换后语义等价 |
| B | 含 front/behind/facing 等，但不含手性词 | {e, m_x}，或 D4 的 4 个反射元（`--bucket_b_d4_reflect`） | 恒等（另有同义改写，属于额外的文本增强） | 反射不改变 front/behind 关系；**不做旋转**，避免破坏"规范坐标系"这一先验 |
| C | 视角无关句 + ScanNet 检测句 | D4（`--bucket_c_exact_d4`，7 个非恒等元） | 恒等 | 句子不依赖视角，理论上对 D4 完全不变 |

对每个桶，Reynolds 平均只在对应的 G_b 上做：

$$
\bar f_b(x,t)=\frac{1}{|G_b|}\sum_{g\in G_b}\rho(g)^{-1}f\big(g\cdot x,\ \psi_g(t)\big).
$$

**v1 第 7 节的风险，大部分已经被这个分桶设计化解**：没有锚定物的 VD 句子（A、B 桶）不会经历旋转，因此不会出现"不可能完成的目标"。剩下的风险有两点：

1. **B 桶打开 D4 反射时**，对角线反射会交换 x 和 y 两个轴，比 m_x 更强地破坏规范坐标系。建议 B 桶默认只用 m_x，`--bucket_b_d4_reflect` 放进消融。
2. **分桶错误**：有些 VD 句子不含关键词，例如 "the third chair from the door"、"on the north side"，会被分进 C 桶，然后接受旋转共识。建议抽 200 条 C 桶句子人工检查，统计 VD 句子误分进 C 的比例；可以考虑把 "north/south/east/west"、"corner"、"first/second/third … from" 加入 B 桶的关键词。

**对应的消融（证明子群选择很重要）**：所有句子都用 D4，对比按桶选择子群。预期 VD 子集差异最大。这一项消融能直接支撑"由句子决定的子群"这个贡献点。

---

## 3. 跨视图的物体对应关系

### 3.1 紧凑候选集 C（只在 ScanRefer 样本上构造）

$$
\mathcal C=\{o^*\}\cup\{o:\ \text{cls}(o)=\text{cls}(o^*),\ o\neq o^*\}
$$

- 对应关系**由实例 id 直接给出**，不需要额外估计。两个视图的 GT 框都由变换后的 `scan.pc` 重新计算，实例 id 天然一致。
- ⚠ 需确认：dataset 中是否已经有整个场景的实例框和类别（joint_det 一般会有），能否按 `object_id` 取出同类物体。
- **ScanNet 检测 prompt**：没有"目标 vs 干扰物"的概念，**不加 L_id**。L_lang 和 L_mask 可以作用在它匹配上的物体上（放进消融），默认也不加。

### 3.2 query 匹配（每个视图、学生和老师各做一次，只在 `last_` 层）

- **为什么需要单独匹配**：现有的 `HungarianMatcher` 只匹配 GT 目标。在 ScanRefer 样本里，干扰物是**没有被匹配**的 query，会被 `eos_coef = 0.1` 压向 no_object。所以需要**额外做一次只看几何的匹配**，把 C 中的每个物体分配给一个 query。
- **代价**：沿用 `HungarianMatcher` 里的框 L1 + GIoU，不使用文本代价，避免语言偏向影响匹配。保留 IoU ≥ 0.25 的匹配。
- **目标 o\* 的 query**：直接复用主损失 matcher 在 `last_` 层给出的下标，保证 L_id 里的"目标"和主监督完全一致。⚠ 需确认 `set_criterion.py` 能否把 `indices` 暴露出来。
- **更稳健的替代方案**：如果 `sp_last_pred_masks` 是**每个 query 一个超点 mask**（⚠ 需确认，尺寸是 256 × N_sp 还是只有 1 个指代 mask），那么**超点 mask IoU** 比框 IoU 更适合做匹配。两个视图的超点 id 完全相同（前提见第 6.1 节），不受轴对齐框和变换的影响。
- 只有在两个视图里、学生和老师都匹配成功的物体才进入共识损失。如果 o\* 匹配失败，该样本跳过 L_id。

---

## 4. 损失 A：候选身份分布（不变，主损失），Pos 和 Sem 两条路径各做一次

你的评测同时报告 `Pos@`（基于 `sem_cls_scores`）和 `Sem@`（基于对比相似度），所以 L_id 在两条路径上各算一次。

### 4.1 候选打分

记 S\* 为 `positive_map` 中主目标的 token 位置（只取 main，不使用 0.6 / 0.2 / 0.2 / 0.1 的加权图，和 evaluator 保持一致，⚠ 需确认）。对视图 g 中的物体 o，k = k_g(o)。

- **Sem 路径**（`last_proj_queries`、`proj_tokens`，温度 τ = 0.07）：
$$
z^{\text{sem}}_g(o)=\log\sum_{j\in S^*}\exp\!\big(u_k^\top w_j/\tau\big)
$$
"not mentioned" 对应的 token 不在 S\* 里，所以不会对 eos 对齐产生梯度。

- **Pos 路径**（`last_sem_cls_scores` 的原始 logits ℓ），有两个版本：
  - **v-safe（默认）**：只在 span 列上做 logsumexp，**完全不经过第 256 列 no_object**：
  $$z^{\text{pos}}_g(o)=\log\sum_{j\in S^*}\exp(\ell_{k,j})$$
  - **v-eval（消融）**：和 evaluator 的排序量严格一致，如果 evaluator 用的是 256 维 softmax 之后 span 上的概率：
  $$z^{\text{pos}}_g(o)=\log\sum_{j\in S^*}\exp(\ell_{k,j})-\log\sum_{j=1}^{256}\exp(\ell_{k,j})$$
  这个版本会对候选 query 的 no_object logit 产生梯度。
  - ⚠ 需确认 evaluator 中 Pos 分数的具体定义。如果 v-safe 和 v-eval 的排序差别很小，用 v-safe。

候选分布：\(p_g(o)=\operatorname{softmax}_{o\in\mathcal C}(z_g(o)/T_c)\)，T_c = 1。

### 4.2 老师共识（K_T = 2：视图 0 和视图 1）

$$
\alpha_g=\frac{p^T_g(o^*)^{\beta}}{\sum_{g'\in\{0,1\}}p^T_{g'}(o^*)^{\beta}},\qquad
\bar q=\sum_g\alpha_g\,p^T_g,\qquad
q\propto\bar q^{\,1/T_s}
$$

- 取 β = 1，T_s = 0.5。
- Pos 和 Sem 两条路径**各自独立**计算 α 和 q，不相互混合，避免一条路径的错误影响另一条。
- **GT 安全阀**：如果 \(\arg\max q\neq o^*\)，屏蔽该样本在这条路径上的 L_id，并记录屏蔽比例。
- 注意：视图 0 并不是严格的恒等视图，它带有 `_augment_small` 的小扰动。这不影响理论，因为小扰动可以看成是在 g = e 附近采样。

### 4.3 损失

$$
\mathcal L_{\text{id}}=\sum_{\text{path}\in\{\text{pos},\text{sem}\}}\ \mathrm{KL}\big(q^{\text{path}}\,\|\,p^{S,\text{path}}_v\big)
$$

v 是当前正在反传的学生视图（串行进行，见第 7 节）。只在 |C| ≥ 2 的 ScanRefer 样本上计算，并按全局有效样本数 all-reduce 后归一化，和 `num_boxes` 的做法一致。

---

## 5. 损失 B：物体–词相似度（位置对齐后不变，主损失）

### 5.1 原理（同 v1）

约束的是**相似度**而不是特征：

$$
u^{(1)}_{k_1(o)}{}^{\top}w^{(1)}_{\pi(j)}=u^{(0)}_{k_0(o)}{}^{\top}w^{(0)}_{j},
$$

其中 π 是两个视图之间的 token 对齐关系。这样 `last_proj_queries` 本身可以变化，左右区分能力得以保留。

### 5.2 各桶的 token 对齐（v2 的主要工程改动）

| 桶 | 文本变化 | 对齐方式 |
|---|---|---|
| C | 无 | π = 恒等 |
| A | left ↔ right 等，**字符长度变化**，`char_span` 已经平移 | 基本是 token 级一一对应：RoBERTa 对 " left" 和 " right" 都是单 token，"leftmost" 和 "rightmost" 一般都切成 2 个 token。⚠ 需全量断言 token 数一致；不一致的样本改用 5.3 的方案 |
| B | `_view_synonym_rewrite` 会改变长度和词 | **不能逐 token 对齐**。用 5.3 的对齐矩阵，或者退回短语级对齐 |

### 5.3 通用对齐：概率质量推前

在 `_augment_dual` 和 `_view_synonym_rewrite` 里，记录每个**原始词**对应到新文本中的字符区间（你在平移 `char_span` 时实际上已经算过了，只需要保存下来）。再结合 tokenizer 的 `offsets_mapping`，构造两个视图共享的**词组划分** {W_1, …, W_M}：

- 例如 B 桶中 "behind" 被改写成 "in back of"：在视图 0 里这个词组是 1 个 token，在视图 1 里是 3 个 token，但它们属于同一个词组。
- 把"物体到 token"的分布推前到词组上：\(\tilde r_v(o)_m=\sum_{j\in W_m^{(v)}}r_v(o)_j\)。推前后的分布在两个视图之间是逐维对齐的。

**短语级兜底**（实现最简单，建议先做这个）：直接利用你已有的 5 个短语掩码，加上剩余 token，构成固定的 7 个槽位：

$$
\text{slots}=\{\text{main},\ \text{modify},\ \text{pron},\ \text{rel},\ \text{other\_entity},\ \text{rest},\ \text{not\_mentioned}\}
$$

- 推前后得到 7 维分布。它和分词方式无关，每个视图都由自己的 `char_span` 重新计算，天然对齐。
- 缺点是粒度较粗，丢失了"和哪一个 anchor 词更相关"的细节。
- 建议实现顺序：先上短语槽位版本，跑通、确认有收益后，再升级到词组版本，两者作为消融对比。

### 5.4 损失

$$
\bar r(o)=\sum_g\alpha^{\text{sem}}_g\,\tilde r^T_g(o),\qquad
\mathcal L_{\text{lang}}=\frac{1}{|\mathcal C'|}\sum_{o\in\mathcal C'}\mathrm{KL}\big(\bar r(o)\,\|\,\tilde r^S_v(o)\big)
$$

- α 复用 Sem 路径的视图后验，不做锐化。
- \(\mathcal C'\) = C，以及 GT 中能匹配上的 anchor 物体（可选）。

---

## 6. 损失 C：几何 / 分割（辅助）。v2 优先使用超点 mask

### 6.1 超点 mask：天然对齐的不变输出（推荐）

- **前提**：两个视图共用同一组 50,000 个点和同一份超点划分（你的 `item_seed` 采样机制很可能保证了这一点，⚠ 需确认：超点索引是按点继承的，不会在变换后重新计算）。
- 在这个前提下，**超点 mask 在任意 g 下都是严格不变的**：不需要 g⁻¹，没有轴对齐框外接放大的问题，也不受体素化差异的影响。这比框一致性干净得多。
- 损失：
$$
\bar m(o)=\sum_g\alpha^{\text{pos}}_g\,\sigma\big(m^T_{k_g(o)}\big),\qquad
\mathcal L_{\text{mask}}=\mathrm{Dice}\big(\sigma(m^S_{k_v(o)}),\ \bar m(o)\big)+\mathrm{BCE}\big(\cdot\big)
$$
- 如果 mask 头只输出**一个指代 mask**（不是每个 query 一个），就只对目标的 mask 做共识，公式不变。

### 6.2 框（备选；只有 mask 方案不可行时才用）

D4 下轴对齐框的精确变换，以场景中心为原点，覆盖你 B 桶和 C 桶用到的全部群元：

| g | 中心 | 尺寸 |
|---|---|---|
| 旋转 90° | (−c_y, c_x, c_z) | (s_y, s_x, s_z) |
| 旋转 180° | (−c_x, −c_y, c_z) | 不变 |
| 旋转 270° | (c_y, −c_x, c_z) | (s_y, s_x, s_z) |
| m_x（x → −x，沿 YZ 平面镜像） | (−c_x, c_y, c_z) | 不变 |
| m_y（y → −y，沿 XZ 平面镜像） | (c_x, −c_y, c_z) | 不变 |
| 对角反射（x ↔ y） | (c_y, c_x, c_z) | (s_y, s_x, s_z) |
| 反对角反射 | (−c_y, −c_x, c_z) | (s_y, s_x, s_z) |

- ⚠ 你的 `_augment_small` 带有 ±0.5 m 平移和缩放。g 是在小扰动**之后**作用的，所以 g⁻¹ 必须以小扰动之后的坐标系为准；视图 0 和视图 1 共用同一个 `item_seed`，平移量相同，可以直接抵消。务必写单元测试验证：g⁻¹(视图 1 的 GT 框) = 视图 0 的 GT 框。
- 定位和 v1 一样：权重小（λ = 0.1），必须消融；没有收益就删掉。

---

## 7. 接入串行 micro-batch 训练循环

### 7.1 每一步的顺序

```
(0) batch → 视图 0 的 micro-batch 和视图 1 的 micro-batch（同一组样本，同一个 item_seed）
(1) 老师 no_grad：分别在视图 0 和视图 1 上前向
    → 匹配 C（第 3.2 节）→ 计算 α^pos、α^sem、q^pos、q^sem、r̄、m̄（全部 detach，只保留候选相关的小张量）
(2) 学生在视图 0 上前向 → L_sup + λ·L_cons(视图 0 vs 共识目标) → (·/2).backward()   [在 model.no_sync() 下]
(3) 学生在视图 1 上前向 → L_sup + λ·L_cons(视图 1 vs 共识目标) → (·/2).backward()   [触发 AllReduce]
(4) clip_grad(0.1) → optimizer.step() → ema_update(teacher, student)
```

- 第 (1) 步的结果只依赖老师，第 (2)、(3) 步各自只依赖自己的计算图和固定的目标。所以和现有的串行反传**完全兼容，显存峰值不变**。
- 额外开销：两次 no_grad 前向，加上老师模型的一份参数。粗略估计每步耗时约为现在的 1.5 到 1.7 倍。
- 老师可以开 fp16 或 autocast 来降低开销。

### 7.2 伪代码（使用 PV-Ground 的输出键名）

```python
# ---- (1) teacher targets ----
with torch.no_grad():
    tgt = []
    for v in (0, 1):
        out_T = teacher(batch_view[v])
        mT = match_candidates(out_T["last_center"], out_T["last_pred_size"],          # or sp mask IoU
                              batch_view[v]["cand_boxes"], iou_thr=0.25,
                              target_idx=crit_indices_T[v])                             # reuse main matcher for o*
        tgt.append(dict(
            z_pos=cand_logits_pos(out_T["last_sem_cls_scores"], mT, batch_view[v]["positive_map"]),   # v-safe
            z_sem=cand_logits_sem(out_T["last_proj_queries"], out_T["proj_tokens"], mT,
                                  batch_view[v]["positive_map"], tau=0.07),
            r=slot_pushforward(token_dist(out_T["last_proj_queries"], out_T["proj_tokens"], mT, tau=0.07),
                               batch_view[v]["slot_maps"]),                              # 7 slots
            m=out_T["sp_last_pred_masks"][mT].sigmoid() if PER_QUERY_MASK else None,
            valid=mT.valid))
    cons = build_consensus(tgt, beta=1.0, Ts=0.5)   # alpha_pos, alpha_sem, q_pos, q_sem, r_bar, m_bar, masks

# ---- (2)(3) student, serial ----
for v in (0, 1):
    ctx = model.no_sync() if v == 0 else nullcontext()
    with ctx:
        out_S = model(batch_view[v])
        L_sup = criterion(out_S, batch_view[v])               # existing 7-layer loss
        mS = match_candidates(out_S["last_center"], out_S["last_pred_size"],
                              batch_view[v]["cand_boxes"], iou_thr=0.25, target_idx=crit_indices_S[v])
        L_cons = consensus_loss(out_S, mS, cons, batch_view[v],
                                w_id=0.5, w_lang=0.25, w_mask=0.5, n_valid=global_n_valid)
        ((L_sup + ramp(step) * L_cons) / 2).backward()

clip_grad_norm_(model.parameters(), 0.1); optimizer.step(); optimizer.zero_grad()
ema_update(teacher, model.module, m=ema_m(step))
```

### 7.3 超参数初值（结合你现有的损失尺度）

| 项 | 取值 | 说明 |
|---|---|---|
| L_id 权重 | Pos 0.5，Sem 0.5 | 和 `loss_ce` / `loss_sem_align` 的 0.5 同量级；只作用在 `last_` 层 |
| L_lang 权重 | 0.25 | |
| L_mask 权重 | 0.5（如果用框则为 0.1） | |
| ramp | 前 1/3 epoch 为 0，之后 1 个 epoch 内线性升到 1 | 等匹配率稳定（> 85%）后再打开 |
| EMA 动量 | 0.998 起步 | 你的学习率很小（1e-5）、微调轮数不多，0.999 的老师几乎等于初始模型。这本身不坏，但"老师随训练改进"这个卖点会变弱。0.998 和 0.9995 放进消融 |
| T_c / T_s / β | 1 / 0.5 / 1 | |
| 应用层 | 只用 `last_`；消融：`4head_` + `last_` | 全部 7 层都加，开销大、收益不确定 |
| 学习率、优化器、调度器 | 不变 | 保证和 Step-1 对照组可比 |

---

## 8. 风险清单（结合现有代码）

| 风险 | 表现 | 应对 |
|---|---|---|
| 干扰物 query 已经被 eos 压向 no_object | 在 Pos 路径上，干扰物的 span logit 普遍很低，q 太接近 one-hot，蒸馏几乎没有信息量 | 监控 q 的熵；必要时把 T_c 调到 2；或者把重点放在 Sem 路径上 |
| 分桶错误 | VD 句子被分进 C 桶，接受旋转共识，VD 子集掉点 | 第 2 节的人工抽检 + 扩充关键词 |
| B 桶的同义改写和 L_lang | 对齐出错，导致 L_lang 加入噪声 | 先用短语槽位版本 |
| 超点在两个视图间不一致 | L_mask 实际是在拿错位的 mask 做对比 | 单元测试：两个视图同一实例的超点集合必须相同 |
| 检测 prompt 占约 25% 的样本 | 共识损失在这部分样本上缺失，有效 batch 变小 | 按有效样本数归一化，不要按 batch 大小归一化 |
| 老师 ≈ 初始模型 | 共识只是在蒸馏初始模型的 TTE | 这样也说得通（等价于蒸馏 TTE），但要和"冻结老师"做消融，如实报告 |

---

## 9. 实验设计（结合你的指标）

### 9.1 主表（ScanRefer val，Pos 和 Sem 两套都报）

| 方法 | 推理开销 | Acc@0.25 / 0.5 | Unique | Multi | VD | VI | 一致率 |
|---|---|---|---|---|---|---|---|
| PV-Ground（预训练权重） | 1× | | | | | | |
| + Step-1 双视图微调（**对照组**） | 1× | | | | | | |
| + 按桶子群做 TTE（预训练模型） | 2×–8× | | | | | | |
| + 按桶子群做 TTE（Step-1 模型） | 2×–8× | | | | | | |
| + 冻结 TTE 老师做常规蒸馏 | 1× | | | | | | |
| **+ Ours** | **1×** | | | | | | |
| + Ours + TTE | 2×–8× | | | | | | |

- **一致率**：在样本所属的子群 G_b 中，所有视图都预测为同一个实例的样本比例。按实例 id 判定，或者按与 GT 实例的 IoU 判定。
- ⚠ 原来那个 3pp 是在**预训练模型**上测的。务必在 Step-1 模型上再测一次 TTE。如果 Step-1 之后 TTE 收益明显缩小，就要相应调整论文叙事：对称增强已经吃掉了一部分收益，共识蒸馏拿的是剩下的那部分。
- 至少再加 2–3 个基线（如 EDA、BUTD-DETR、3D-VisTA 一类），否则会被认为通用性不足。

### 9.2 消融

| # | 设置 | 用来证明什么 |
|---|---|---|
| 1 | L_id / L_lang / L_mask 逐项加入 | 各部分的贡献 |
| 2 | L_lang 换成 `last_proj_queries` 特征 cosine 一致性（你的原方案） | **约束相似度优于约束特征**（A 桶和 VD 子集上差异应该最明显） |
| 3 | α：均匀 vs 后验 | 后验加权有效 |
| 4 | 去掉锐化 / T_s ∈ {0.3, 0.5, 0.7}，同时画熵曲线 | 防止坍缩 |
| 5 | Pos 路径：v-safe vs v-eval；Pos 和 Sem 各自单独 vs 同时用 | no_object 校准和两条路径的关系 |
| 6 | 所有句子都用 D4 vs 按桶选择子群；B 桶 m_x vs D4 反射 | **由句子决定的子群** |
| 7 | L_lang：短语槽位 vs 词组推前 | 对齐粒度 |
| 8 | L_mask vs L_geo（框） | 天然对齐的 mask 优于框 |
| 9 | 老师：EMA（0.998 / 0.9995）vs 冻结 | 老师随训练改进是否有用 |
| 10 | 候选集：C / C + anchor / 所有 query | 紧凑候选集可以避免稀释 |

### 9.3 分析图

1. 训练中候选分布的熵曲线：朴素一致性和本方法对比。
2. 测试时对场景做连续旋转（0°–360°，只对 C 桶句子）：基线和本方法的精度曲线。
3. 按桶统计的一致率柱状图：A / B / C 三桶，基线 vs Step-1 vs Ours。
4. 失败案例分析。

---

## 10. 论文叙事

贡献点建议改写为：

1. **发现**：即使经过对称增强训练（也就是你的 Step-1），3DVG 模型在对称变换下仍然不一致。原因是增强只要求每个视图各自答对，从不要求不同视图选中同一个物体。
2. **方法**：
   - (i) 由句子决定的对称子群 G_b；
   - (ii) 按输出类型分别做 Reynolds 共识：候选身份不变、物体–词相似度在位置对齐下不变、超点 mask 天然不变；
   - (iii) 后验加权和锐化，替代朴素平均；
   - (iv) 以老师输出为目标的蒸馏，可以接入串行反传，**训练显存不增加，推理开销为零**。
3. **结果**：在多个基线上，单次前向的表现超过按桶子群做的 TTE，并且两者可以互补。

---

## 11. 动手前的检查清单（具体到你的代码）

- [ ] evaluator 中 Pos 分数的精确定义：256 维 softmax 之后的 span 概率，还是 1 − p(no_object)？据此选择 v-safe 或 v-eval
- [ ] evaluator 中 S\* 用的是 main 的 `positive_map`，还是加权图？
- [ ] `sp_last_pred_masks` 的尺寸：每个 query 一个，还是只有一个指代 mask？
- [ ] 两个视图之间，50,000 个点的采样和超点索引是否完全一致？（单元测试）
- [ ] g⁻¹(视图 1 的 GT 框) 是否等于视图 0 的 GT 框？对每种群元都测一遍
- [ ] A 桶：全量断言交换前后 token 数一致，统计不一致的比例
- [ ] A 桶中歧义的 "right"（如 "right next to"）有没有被错误交换？抽 200 句检查
- [ ] 改造 `_augment_dual` / `_view_synonym_rewrite`，保存词级的字符对齐信息
- [ ] dataset 能否按 `object_id` 返回同类干扰物的实例框（两个视图分别计算）？
- [ ] `set_criterion` 能否暴露 `last_` 层的匹配下标？
- [ ] 在 **Step-1 模型**上测一次按桶子群的 TTE 收益
- [ ] 训练监控：候选匹配率、α 的熵、安全阀屏蔽比例、q 的熵、no_object 分数分布、各桶的一致率
