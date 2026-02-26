# New_Repo_Opt: NFA-ODE 与基线模型的异常检测与对比评估框架（优化版）

## 0. 严格模式（必须遵守）
- 本仓库已切换为 **Simple-only** 用法：不再做任何历史兼容 remap。
- NFA checkpoint 加载使用 `strict=True`，参数键名或结构不一致会直接报错退出。
- 结论：训练与测试必须使用同一套模型代码与同构 checkpoint；若不一致，请重新导出正确 checkpoint，而不是在测试端做兼容转换。

## 1. 研究背景与目标
本仓库面向**跳变系统（Jump Systems）**中的在线异常检测问题，围绕以下核心问题展开：

1. 在“状态转移方向（direction）”与“转移时机（timing）”两个维度上，模型能否形成一致的统计判定准则。
2. 当真实系统出现**前置跳转（early transition）**或**滞后跳转（late transition）**时，模型对异常时机偏移的检测灵敏度是否足够高。
3. 在保证误报率可控（fixed-FPR）条件下，NFA-ODE 是否相较传统统计模型与简化神经模型具备更强的在线检测能力。

本仓库实现了四类模型统一对比：
- `NFA-ODE`（使用预训练最优权重）
- `B1-SemiMarkov`（半马尔可夫统计基线）
- `B2-DiscreteEncoder`（GRU/Transformer + 双头）
- `B3-NaiveODE`（单层 ODE + 转移头）

并组织两类核心实验：
- **Experiment B**：异常检测与时机灵敏度评估
- **Experiment D**：绝对时移扰动下的在线灵敏度评估
- **Experiment C**：综合性能对比与消融指标汇总

相较原 `new_repo`，本优化版重点落实三项改进：
1. NFA 推理切换为“历史后验 + 当前段预测”的序列级流程，避免纯段级独立打分。
2. Experiment B 改为同转移对下的纯时机异常（timing-only）评估，突出前置/滞后灵敏度差异。
3. Experiment D 新增自适应绝对偏移尺度（基于 `tau_median`），提升跨数据尺度可比性。

---

## 2. 数据集与任务定义
- 数据路径：`/data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38`
- 划分：`train / val / test_negative`
- 文件格式：每个样本为 `.npz`，包含 `t, sensors, state, changed_idx, trans_from, trans_to, trans_loose_neg_mask`

仓库在 `data/loader.py` 中将序列重构为**段级转移事件样本**：
\[
\mathcal{E}_k = (\mathbf{X}_k, s_k, s_{k+1}, \tau_k, y_k^{neg})
\]
其中：
- \(\mathbf{X}_k\)：当前段信号片段（默认 `Sensor 2..9`）
- \(s_k\)：当前状态
- \(s_{k+1}\)：下一状态
- \(\tau_k\)：该段驻留时长
- \(y_k^{neg}\in\{0,1\}\)：是否属于稀有负样本转移
- 事件切片边界与训练保持一致：`changed_idx` 视为“上一状态段最后一个索引”，事件段为 `[prev_idx, changed_idx+1)`（右开区间）。

---

## 3. 模型体系

### 3.1 NFA-ODE（对比主模型）
- 实现文件：`models/nfa_ode_seq_wrapper.py`
- 通过封装 `train_with_prob_heads.py` 的模型构建逻辑，实现**序列级**后验 + 预测两阶段推理（先 `forward_posterior` 聚合历史，再 `forward_prediction` 评分当前段）。
- 当前实验默认使用**预训练最优模型**，避免重复训练：
  - `--nfa-checkpoint /data/Code/cooling/results/nfa_npz_retrain_h10_logits_prior/best_model.pt`
- 代码会自动读取 checkpoint 结构参数（如 `history_len`, `k_h`）并进行状态映射对齐。
- checkpoint 权重加载为严格模式（`strict=True`），不做 `Ly/cell <-> decoder/gru` 等兼容重命名。
- NFA 驻留时间头为 2-component LogNormal MDN，参数布局为 `[log_pi(2), mu(2), sigma(2)]`。

### 3.2 B1 Semi-Markov（统计基线）
- 转移矩阵：经验频次估计
- 驻留分布：按状态独立 Weibull MLE 拟合
- 不使用段内连续信号特征，作为纯统计参照。

### 3.3 B2 Discrete Encoder + Dual Heads
- 编码器：GRU 或 Transformer（`d_model=64, n_layers=2`）
- 预测头：
  - 转移头（Softmax）
  - 驻留头（Weibull 参数）

### 3.4 B3 Naive ODE
- 单层 ODE 风格编码器
- 仅转移预测头，无驻留时间建模
- 用于验证“仅有方向预测”时对时机异常的敏感性上限。

---

## 4. Experiment B：异常检测与时机灵敏度（重点）

## 4.1 异常评分定义
对每个转移事件 \(k\) 定义：
\[
\mathcal{A}^{dir}_k = -\log P(s_{k+1}\mid s_k,\mathbf{X}_k)
\]
\[
\mathcal{A}^{time}_k = -\log p_\tau(\tau_k\mid s_k,\mathbf{X}_k)
\]
\[
\mathcal{A}_k = \mathcal{A}^{dir}_k + \mathcal{A}^{time}_k
\]
其中 B3 无驻留头时，\(\mathcal{A}^{time}_k=0\)。
对 NFA-ODE，\(\mathcal{A}^{time}_k\) 按 LogNormal MDN 在 \(z=\log\tau\) 域计算，且包含 Jacobian 项 \(-\log\tau\)。

## 4.2 阈值校准（Fixed-FPR）
- 参考集：`val`（正常分布）
- 在参考集正常样本上，以分位数方式设定阈值 \(T_\beta\)，使得误报率受控于 \(\beta\)：
\[
T_\beta = Q_{1-\beta}(\mathcal{A}_{normal}^{val})
\]

## 4.3 时机灵敏度重设计
为避免仅凭 PR-AUC 难以区分 Naive ODE 与 NFA-ODE，本实验显式构造“时间偏移”情景：

- 前置跳转：\(\tau' = \alpha\tau,\ \alpha<1\)
- 滞后跳转：\(\tau' = \alpha\tau,\ \alpha>1\)

默认扰动系数：
- early：`[0.60, 0.75, 0.90]`
- late：`[1.10, 1.25, 1.50]`

### 4.3.1 扰动强度定义（Experiment B）
Experiment B 的扰动强度基于比例系数 \(\alpha\) 定义：
- early（前置）强度：\(\delta_{early}=1-\alpha\)，\(\alpha<1\)。
- late（滞后）强度：\(\delta_{late}=\alpha-1\)，\(\alpha>1\)。

因此：
- \(\alpha=0.90\Rightarrow \delta_{early}=0.10\)（提前 10%）；
- \(\alpha=1.25\Rightarrow \delta_{late}=0.25\)（延后 25%）。

`exp_B_timing_only_sensitivity.png` 中横轴即上述强度（early/late 分开绘制）。

在固定阈值 \(T_\beta\) 下计算检测率变化，输出：
- `timing_only_early_auc`
- `timing_only_late_auc`
- `timing_only_sensitivity_index`（平均增益）

> 该设计直接检验模型对“跳转早/晚”的异常响应能力，是区分 NFA-ODE 与 Naive ODE 的核心证据链。

## 4.4 Experiment B 输出文件
- `exp_B_timing_only_metrics.csv`：模型级汇总指标（含 sensitivity index）
- `exp_B_timing_only_detail.csv`：不同扰动强度下的检测率与 pair-AUC 明细
- `exp_B_timing_only_sensitivity.png`：前置/滞后灵敏度曲线
- `exp_B_timing_only_pair_auc.png`：各扰动点 pair-AUPRC 曲线
- `exp_B_anomaly_metrics.csv`：兼容旧脚本的别名输出（与 `exp_B_timing_only_metrics.csv` 同内容）

## 4.5 Experiment B 指标计算说明（逐项）
以下指标对应 `exp_B_timing_only_metrics.csv` 与 `exp_B_timing_only_detail.csv` 列名。

### 4.5.1 基础打分与阈值
- `mean_dir_score`：\(\frac{1}{N}\sum_k \mathcal{A}^{dir}_k\)，其中 \(\mathcal{A}^{dir}_k=-\log P(s_{k+1}\mid s_k,\mathbf{X}_k)\)。
- `mean_time_score`：\(\frac{1}{N}\sum_k \mathcal{A}^{time}_k\)，其中 \(\mathcal{A}^{time}_k=-\log p_\tau(\tau_k\mid s_k,\mathbf{X}_k)\)。
- `threshold_beta`：在参考正常集分数 \(\{\mathcal{A}_k\}\) 上取 \(1-\beta\) 分位数：
  \[
  T_\beta = Q_{1-\beta}(\{\mathcal{A}_k\}_{k=1}^N).
  \]
- `baseline_detection_rate`：正常参考集在阈值下被判为异常的比例（经验误报率）：
  \[
  r_0 = \frac{1}{N}\sum_k \mathbb{I}[\mathcal{A}_k \ge T_\beta].
  \]

### 4.5.2 扰动后检测率指标（detail 表）
- `detection_rate`：某一扰动强度（factor）下样本分数 \(\mathcal{A}'_k\) 的异常判定比例：
  \[
  r(\delta)=\frac{1}{N}\sum_k \mathbb{I}[\mathcal{A}'_k(\delta)\ge T_\beta].
  \]
- `delta_vs_baseline`：相对基线检测率增益：
  \[
  \Delta r(\delta)=r(\delta)-r_0.
  \]
- `pair_auroc`、`pair_auprc`：把“正常参考分数”与“该扰动分数”拼接成二分类对（0=normal,1=shifted）后计算 AUROC/AUPRC。
  该指标衡量特定扰动强度下，分数分布可分性。

### 4.5.3 灵敏度汇总指标（metrics 表）
- `timing_only_early_auc`：在 early factors 上，以扰动幅值 \(x=1-\alpha\) 为横轴、`detection_rate` 为纵轴，做归一化曲线面积：
  \[
  \mathrm{AUC}_{early}=\frac{1}{x_{max}-x_{min}}\int y_{early}(x)\,dx.
  \]
- `timing_only_late_auc`：在 late factors 上，以扰动幅值 \(x=\alpha-1\) 为横轴的归一化曲线面积，定义同上。
- `timing_only_sensitivity_index`：所有扰动点 \(\Delta r(\delta)\) 的平均值：
  \[
  \mathrm{SI}=\frac{1}{M}\sum_{m=1}^M \Delta r(\delta_m).
  \]
  SI 越大，表示在固定误报约束下对时机偏移越敏感。

### 4.5.4 指标优劣方向与原因
- `mean_dir_score`：越低越好（\(\downarrow\)）。其本质是方向预测 NLL，值越小表示对真实下一状态赋予更高概率。
- `mean_time_score`：越低越好（\(\downarrow\)）。其本质是时机分布 NLL，值越小表示驻留时间建模更贴近观测。
- `threshold_beta`：无统一“越高/越低越好”结论。该值主要受分数尺度影响，用于校准固定误报率，不宜跨模型直接比较绝对大小。
- `baseline_detection_rate`：在 fixed-FPR 设定下应接近 \(\beta\)。偏离过大通常意味着分位数估计波动或样本量影响。
- `detection_rate`（扰动后）：越高越好（\(\uparrow\)），表示对异常扰动检出能力更强。
- `delta_vs_baseline`：越高越好（\(\uparrow\)），表示在同等阈值下，相对正常基线的检测增益更大。
- `pair_auroc`、`pair_auprc`：越高越好（\(\uparrow\)），表示“正常 vs 扰动”分数可分性更强；AUPRC 对类不平衡更敏感。
- `timing_only_early_auc`、`timing_only_late_auc`：越高越好（\(\uparrow\)），表示随扰动增强，检测率整体上升更显著。
- `timing_only_sensitivity_index`：越高越好（\(\uparrow\)），表示平均检测率增益更大。

---

## 5. Experiment C：综合对比与消融
实现文件：`experiments/model_comparison.py`

### 5.1 当前仓库可直接执行的消融实验
Experiment C 在当前实现中不是“单一对比表”，而是由四类模型构成的**结构化消融组**。每组消融对应一个明确的待证目标（hypothesis）：

1. **Ablation-A：无段内信号建模（B1）**
   - 对照：`NFA-ODE` vs `B1-SemiMarkov`
   - 变化：B1 不使用 \\(\\mathbf{X}_k\\)，仅基于状态频次与状态条件 Weibull。
   - 目标：证明“仅靠离散状态统计”不足以支撑高质量的转移与时机联合判定，段表征是必要的。

2. **Ablation-B：离散编码器替换连续动力学（B2）**
   - 对照：`NFA-ODE` vs `B2-DiscreteEncoder`
   - 变化：以 GRU/Transformer 编码替代 ODE 动力学，保持双头预测框架。
   - 目标：证明连续时间动力学建模在变长段与实时场景下的优势，而不仅是“有双头就够”。

3. **Ablation-C：去除驻留时间分布建模（B3）**
   - 对照：`NFA-ODE` vs `B3-NaiveODE`
   - 变化：B3 仅预测转移方向，不建模 Weibull 驻留时间。
   - 目标：证明时机分布建模对异常前置/滞后检测灵敏度的贡献（与 Experiment B 强关联）。

4. **Ablation-D：简化 ODE 结构（B3）**
   - 对照：`NFA-ODE` vs `B3-NaiveODE`
   - 变化：B3 为单层 Naive ODE，缺少 NFA-ODE 的完整结构表达能力。
   - 目标：验证完整动力学结构相对简化 ODE 的必要性，特别是在稳定性与泛化指标上。

> 说明：Ablation-C 与 Ablation-D 在实现上共享 B3，但对应的是两个不同科学问题：  
> C 关注“是否建模时机分布”，D 关注“动力学结构是否足够表达复杂演化”。

### 5.2 Experiment C 指标体系（用于支撑上述消融结论）
评估指标包括：
- 转移预测：`Top-1 Accuracy`, `Macro-F1`
- 驻留时间：`MAE`, `MAPE`, `NLL`（无驻留头时为 NaN）
- 变长稳定性：`len_stability_acc_std`

输出：
- `results/exp_C_comparison.csv`

### 5.3 Experiment C 指标计算说明（逐项）
以下指标对应 `exp_C_comparison.csv` 列名。

- `top1_acc`：\(\frac{1}{N}\sum_k \mathbb{I}[\arg\max_j \hat{p}_{k,j}=s_{k+1}]\)。
- `macro_f1`：按类别分别计算 F1 后取算术平均（`sklearn.metrics.f1_score(..., average="macro")`）。
- `tau_mae`：若模型有驻留头，
  \[
  \mathrm{MAE}=\frac{1}{N}\sum_k |\hat{\tau}_k-\tau_k|.
  \]
  其中：
  - 对 `NFA-ODE`（Stage 3, 2-Component MDN），在 log 尺度使用
    \[
    \hat{\tau}_k=\sum_{i=1}^2 \pi_{k,i}\exp\!\left(\mu_{k,i}+\tfrac12\sigma_{k,i}^2\right).
    \]
  - 对 Weibull 头模型（如 B1/B2），\(\hat{\tau}_k\) 为 Weibull 期望 \( \lambda_k\Gamma(1+1/\kappa_k)\)。
- `tau_mape_percent`：
  \[
  \mathrm{MAPE}(\%)=\frac{100}{N'}\sum_{\tau_k>0}\left|\frac{\hat{\tau}_k-\tau_k}{\tau_k}\right|.
  \]
- `tau_nll`：
  - 对 `NFA-ODE`（Stage 3, MDN）：在 \(z_k=\log(\tau_k)\) 空间计算 LogNormal 混合密度
    \[
    \mathrm{NLL}=\frac{1}{N}\sum_k -\log\sum_{i=1}^2 \exp\left(\log \pi_{k,i} + \log \mathcal{N}(\log\tau_k;\mu_{k,i},\sigma_{k,i})-\log\tau_k\right),
    \]
    使用 `logsumexp` 保证数值稳定。
  - 对 Weibull 头模型：使用
    \[
    \mathrm{NLL}=\frac{1}{N}\sum_k -\log p_{\text{Weibull}}(\tau_k;\kappa_k,\lambda_k).
    \]
- `len_stability_acc_std`：按样本段长分位数切成 4 个长度区间，分别计算每个区间 Top-1 Accuracy，再取这 4 个准确率的标准差。该值越小，表示长度变化下性能越稳定。

### 5.4 指标优劣方向与原因
- `top1_acc`：越高越好（\(\uparrow\)）。正确分类比例更高表示转移预测更准确。
- `macro_f1`：越高越好（\(\uparrow\)）。对各类别等权平均，能更好反映小类状态的识别质量。
- `tau_mae`：越低越好（\(\downarrow\)）。平均绝对误差更小，代表驻留时间点估计更准。
- `tau_mape_percent`：越低越好（\(\downarrow\)）。相对误差更小，表示跨不同时间尺度的相对精度更高。
- `tau_nll`：越低越好（\(\downarrow\)）。概率分布拟合更好，对不确定性建模更合理。
- `len_stability_acc_std`：越低越好（\(\downarrow\)）。不同长度段上的准确率波动更小，鲁棒性更强。

### 5.5 各消融与“待证目标”的指标映射建议
建议在论文中将“结论-证据”对应写清楚：

1. **证明段特征必要性（Ablation-A）**
   - 重点看：`Top-1`, `Macro-F1`, `tau_nll`
   - 预期：NFA-ODE 明显优于 B1，说明仅状态统计不足。

2. **证明连续动力学价值（Ablation-B）**
   - 重点看：`len_stability_acc_std` + `Top-1/Macro-F1`
   - 预期：NFA-ODE 在变长稳定性更优或更稳健。

3. **证明时机建模必要性（Ablation-C）**
   - 重点看：Experiment B 的 `timing_only_sensitivity_index`、`timing_only_early_auc`、`timing_only_late_auc`
   - 预期：NFA-ODE 显著优于 B3；C 的核心证据主要来自 B。

4. **证明完整结构必要性（Ablation-D）**
   - 重点看：`Top-1`, `Macro-F1`, `len_stability_acc_std`，并辅以 Experiment B 灵敏度曲线
   - 预期：NFA-ODE 在多指标上形成一致优势，而非单点偶然领先。

---

## 6. Experiment D：绝对偏移扰动（新增）
为更贴近在线监测场景，本实验在保留 Experiment B 比例缩放的同时，新增**绝对时间偏移**机制。

### 6.1 扰动机制定义
1. **前置跳转（early_abs）**
   - 语义：当前阶段中途被切掉，尚未执行完即切入下一状态。
   - 实现：对段尾做绝对时长截断，令 \\(\\tau' = \\tau - \\Delta t\\)（并同步裁剪段内序列）。

2. **滞后跳转（late_abs）**
   - 语义：达到最终状态后，状态值带小扰动继续维持一段时间，造成阶段延长。
   - 实现：在段尾追加 \\(\\Delta t\\) 时长的平台数据，值为末值 + 小随机扰动（高斯噪声）。

### 6.1.1 扰动强度定义（Experiment D）
Experiment D 的扰动强度使用绝对时间偏移 \(\Delta t\)（秒）：
- early_abs：从段尾截去 \(\Delta t\)；
- late_abs：在段尾附加 \(\Delta t\)。

为便于跨数据尺度比较，还可使用归一化强度：
\[
\rho=\frac{\Delta t}{\mathrm{median}(\tau_{ref})}.
\]

当使用自适应偏移时（默认）：
\[
\Delta t \in \{0.1,0.2,0.4\}\times \mathrm{median}(\tau_{ref}),
\]
即 \(\rho\in\{0.1,0.2,0.4\}\)。
`exp_D_absolute_offset_sensitivity.png` 的横轴是 `offset_seconds`（绝对强度 \(\Delta t\)）。

### 6.2 评估流程
1. 用 `val` 正常样本计算基线分数并按固定误报率 \\(\\beta\\) 校准阈值 \\(T_\\beta\\)；
2. 对同一参考样本施加 early_abs / late_abs 扰动；
3. 在固定阈值下评估检测率变化，输出灵敏度曲线与汇总指标。

### 6.3 输出文件
- `exp_D_absolute_offset_metrics.csv`：每模型汇总指标
- `exp_D_absolute_offset_detail.csv`：各偏移量下检测率明细
- `exp_D_absolute_offset_sensitivity.png`：前置/滞后绝对偏移灵敏度曲线

### 6.4 建议关注指标
- `abs_early_sensitivity_auc`
- `abs_late_sensitivity_auc`
- `abs_offset_sensitivity_index`

这些指标直接回答：“在固定误报率约束下，模型对**绝对时间偏移**异常的响应增益是否充分”。  
相较仅看 PR-AUC，这一实验更能揭示 NFA-ODE 与 Naive ODE 在实时时机感知上的差异。

### 6.5 Experiment D 指标计算说明（逐项）
以下指标对应 `exp_D_absolute_offset_metrics.csv` 与 `exp_D_absolute_offset_detail.csv` 列名。

### 6.5.1 阈值与基线
- `tau_median_seconds`：参考正常集 \(\{\tau_k\}\) 的中位数，供自适应偏移量生成使用：
  \[
  \Delta t \in \{0.1,0.2,0.4\}\times \mathrm{median}(\tau).
  \]
- `threshold_beta`：与 Experiment B 相同，取参考正常分数的 \(1-\beta\) 分位数。
- `baseline_detection_rate`：参考正常集在该阈值下的异常判定比例（经验误报率）。

### 6.5.2 偏移强度下指标（detail 表）
- `offset_seconds`：本次 absolute shift 的绝对偏移时长 \(\Delta t\)（秒）。
- `shift_type`：
  - `early_abs`：截断段尾，缩短驻留时长；
  - `late_abs`：段尾追加平台并叠加小噪声，延长驻留时长。
- `detection_rate`：
  \[
  r(\Delta t)=\frac{1}{N}\sum_k \mathbb{I}[\mathcal{A}^{shift}_k(\Delta t)\ge T_\beta].
  \]
- `delta_vs_baseline`：\(r(\Delta t)-r_0\)，其中 \(r_0\) 为 `baseline_detection_rate`。
- `pair_auroc`、`pair_auprc`：正常分数与该 \(\Delta t\) 偏移分数组成二分类对后的 AUROC/AUPRC。

### 6.5.3 灵敏度汇总（metrics 表）
- `abs_early_sensitivity_auc`：以 `offset_seconds` 为横轴、`detection_rate` 为纵轴，对 `early_abs` 曲线计算归一化面积。
- `abs_late_sensitivity_auc`：对 `late_abs` 曲线同样计算归一化面积。
- `abs_offset_sensitivity_index`：全部绝对偏移点 `delta_vs_baseline` 的平均值。该值越大，表示模型对绝对时移异常越敏感。

### 6.5.4 指标优劣方向与原因
- `tau_median_seconds`：无统一“越高/越低越好”结论。该值是数据尺度统计量，用于生成自适应偏移量，不是性能指标。
- `threshold_beta`：无统一“越高/越低越好”结论。其角色与 Experiment B 相同，仅用于 fixed-FPR 校准。
- `baseline_detection_rate`：应接近 \(\beta\)，用于检查阈值校准是否稳定。
- `detection_rate`（偏移后）：越高越好（\(\uparrow\)），表示对绝对时移异常更敏感。
- `delta_vs_baseline`：越高越好（\(\uparrow\)），表示相对正常基线有更强检测提升。
- `pair_auroc`、`pair_auprc`：越高越好（\(\uparrow\)），表示正常与绝对偏移样本的分数分离更明显。
- `abs_early_sensitivity_auc`、`abs_late_sensitivity_auc`：越高越好（\(\uparrow\)），表示随偏移量增加，检测响应整体更强。
- `abs_offset_sensitivity_index`：越高越好（\(\uparrow\)），表示平均检测增益更高。

---

## 7. 论文写作中的“目标指标与评估目标”建议

建议在论文中将评估目标明确分为三层：

1. **判别性能目标（Detection Performance）**
   - 在 timing-only 正负对（正常 vs 偏移）上提升 pair-AUROC/pair-AUPRC，且在固定误报率 \(\beta\) 下取得更高检测率。

2. **灵敏度目标（Timing Sensitivity）**
   - 在 early/late 扰动场景下，NFA-ODE 的检测率增长应更显著；
   - `timing_only_sensitivity_index`、`timing_only_early_auc`、`timing_only_late_auc` 应优于 B3。

3. **稳健性目标（Robustness under Variable-Length Dynamics）**
   - 在变长段分布中维持较高转移精度与较低稳定性波动（`len_stability_acc_std`）。

如果论文需要给出“成功判据”，可采用：
- `pair_auprc` 与 `timing_only_sensitivity_index` 的双维排名；
- 在不显著牺牲 `Top-1/Macro-F1` 的前提下，优先比较时机灵敏度指标。

---

## 8. 运行方式

```bash
python /data/Code/cooling/new_repo_opt_compat/main.py \
  --dataset-root /data/Code/cooling/data/DC/DC_loose_rebuild_V35_V38 \
  --results-dir /data/Code/cooling/new_repo_opt_compat/results \
  --nfa-checkpoint /data/Code/cooling/results/nfa_npz_retrain_h10_logits_prior/best_model.pt \
  --b2-encoder gru \
  --beta 0.05 \
  --expb-early-factors 0.60,0.75,0.90 \
  --expb-late-factors 1.10,1.25,1.50 \
  --expd-adaptive-ratios 0.10,0.20,0.40 \
  --expd-late-noise-scale 0.01 \
  --log-every-batches 10
```

如需手工指定 Experiment D 绝对偏移量，可覆盖：
`--expd-early-offsets 0.05,0.10,0.20 --expd-late-offsets 0.05,0.10,0.20`

快速反馈模式（只跑 Experiment C，对比当前模型与基线）：
```bash
python /data/Code/cooling/new_repo_opt_compat/main.py \
  --only-exp-c \
  --reuse-baselines \
  --reuse-baselines-strict \
  --no-save-baselines \
  --results-dir /data/Code/cooling/new_repo_opt_compat/results_fast
```

---

## 9. 基线模型保存与复用（新增）
为提升复现效率，B1/B2/B3 现已支持 checkpoint 保存与直接复用：

### 9.1 默认保存行为
- 每次运行结束后默认保存：
  - `baseline_ckpts/b1_semimarkov.pt`
  - `baseline_ckpts/b2_discrete.pt`
  - `baseline_ckpts/b3_naiveode.pt`
- 默认目录：`<results-dir>/baseline_ckpts`

### 9.2 复用已有基线模型
```bash
python /data/Code/cooling/new_repo_opt_compat/main.py \
  --results-dir /data/Code/cooling/new_repo_opt_compat/results \
  --reuse-baselines
```

严格模式（要求三者都已存在）：
```bash
python /data/Code/cooling/new_repo_opt_compat/main.py \
  --results-dir /data/Code/cooling/new_repo_opt_compat/results \
  --reuse-baselines \
  --reuse-baselines-strict
```

自定义 checkpoint 路径：
```bash
python /data/Code/cooling/new_repo_opt_compat/main.py \
  --b1-checkpoint /path/to/b1.pt \
  --b2-checkpoint /path/to/b2.pt \
  --b3-checkpoint /path/to/b3.pt \
  --reuse-baselines
```

关闭保存（仅本次临时运行）：
```bash
python /data/Code/cooling/new_repo_opt_compat/main.py --no-save-baselines
```

---

## 10. 日志机制（解决长实验无反馈）
仓库已在训练与评估阶段提供简洁进度日志：
- 每个模型在 `exp_B/exp_C` 均会输出 `predict start/progress/done`
- `--log-every-batches` 控制日志粒度

典型输出形式：
- `[NFA-ODE/exp_B_opt_ref] predict progress: event=300/2400`
- `[exp_B_opt] model=NFA-ODE done: sens_idx=...`
- `[exp_C] model=B2-gru done: top1=..., macro_f1=..., tau_nll=...`
- `[exp_D_opt] model=NFA-ODE done: index=...`

---

## 11. 复现实验与论文图表映射建议
- 图（比例时机灵敏度）：`exp_B_timing_only_sensitivity.png`
- 图（比例扰动 pair-AUPRC）：`exp_B_timing_only_pair_auc.png`
- 图（绝对偏移灵敏度）：`exp_D_absolute_offset_sensitivity.png`
- 表（实验 B 指标）：`exp_B_timing_only_metrics.csv`（兼容别名：`exp_B_anomaly_metrics.csv`）
- 表（实验 D 指标）：`exp_D_absolute_offset_metrics.csv`, `exp_D_absolute_offset_detail.csv`
- 表（实验 C 主对比）：`exp_C_comparison.csv`

建议在正文中强调：
> “PR-AUC 仅描述静态可分性，而 timing-sensitivity 指标直接量化模型对实时跳变偏移的响应能力；该指标更符合在线监测任务的物理与工程需求。”

---

## 12. 当前实现边界
- NFA-ODE 当前默认使用预训练权重进行评估（不重复训练）。
- B2/B3 默认尽可能使用 CUDA（若环境可用）。
- 实验 B 采用比例缩放扰动，实验 D 采用绝对偏移扰动；两者可互补用于静态可分性与实时敏感性分析。
- 实验 D 当前在 `val` 正常样本上进行绝对偏移扰动评估（阈值与样本域一致，便于固定 FPR 比较）。
