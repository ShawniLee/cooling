训练说明（AJ‑MIMO 带概率头）
==============================

本仓库在原有 “Cooling” 代码基础上增加了两类概率头（转移概率、停留时间），并提供了完整的训练脚本 `train_with_prob_heads.py` 用于在新的液压直流泵数据集上训练模型。

数据准备
--------
1. 先从 [Hydraulic‑EoL‑Testing](https://github.com/boschresearch/Hydraulic-EoL-Testing) 仓库中下载 `Generation A/DC` 文件夹下的所有 ``.zip`` 数据。目录结构示例：

   ```
   /your/path/DC/
     ├── V35/
     │   ├── Pump_A_DC35_0.zip
     │   ├── Pump_A_DC35_1.zip
     │   └── …
     ├── V36/
     │   └── …
     └── V38/
         └── …
   ```

2. 每个 ``.zip`` 包含一份 CSV，列名包括 `t`、`Sensor 1` … `Sensor 9` 以及 `State`。脚本默认使用 `Sensor 2..9` 共 8 个通道作为输入特征，`Sensor 1` 作为预测目标，`State` 为离散状态标签。

环境配置
--------
确保已安装下列 Python 包（示例命令）：

```bash
pip install torch pandas numpy
```

如果未安装 ``torchdiffeq``，脚本会自动启用简易的欧拉积分器。为了更准确的梯度计算，建议安装 `torchdiffeq`：

```bash
pip install torchdiffeq
```

由于本项目依赖 ``cooling-master`` 目录下的 aj_ode 模块，脚本会自动将该目录加入 ``sys.path``，无需额外配置。

训练脚本使用
--------------

在项目根目录运行：

```bash
python3 train_with_prob_heads.py \
    --data-dir /your/path/DC \
    --epochs 10 \
    --lr 1e-3 \
    --gamma1 1.0 \
    --gamma2 1.0 \
    --cuda
```

参数说明：

- ``--data-dir``：存放 DC 数据集 ``.zip`` 文件的目录；支持包含子目录。 (必需)  
- ``--epochs``：训练轮数，默认 5。
- ``--lr``：学习率，默认 1e-3。
- ``--gamma1``：重建损失权重 (MSE)，默认 1.0。
- ``--gamma2``：概率头损失权重 (交叉熵 + LogNormal-MDN NLL)，默认 1.0。
- ``--history-len``：用于 posterior 初始化的历史步长，默认 10。
- ``--batch-size``：每个 mini-batch 的序列数，默认 8。
- ``--bucket-size-multiplier``：按长度分桶时的池大小系数（`pool=batch_size*multiplier`），默认 20。
- ``--k-h``：隐藏维度，与 AJ_ODENets 的 ``k_expand_in`` 应一致，默认 20。
- ``--state-emb-dim``：离散状态嵌入维度，默认 8。
- ``--cuda``：若存在可用 GPU，启用 CUDA 训练。
- ``--amp``：在 CUDA 上启用混合精度训练，以提升吞吐并降低显存占用。

训练过程说明
--------------

* 脚本按 mini-batch 训练（默认 ``batch_size=8``），并使用“按长度分桶 + padding + mask”减少无效计算。每个 batch 的核心步骤如下：
  1. **Posterior 初始化**：截取前 ``history_len`` 步历史输入与输出，调用 `model.forward_posterior` 获取 ODE 隐状态初始值；
  2. **前向预测**：对剩余序列调用 `model.forward_prediction`，获得连续输出 `y_pred`、转移概率矩阵 `trans_probs` 和 MDN 时间参数 `tau_params=[log_pi(2), mu(2), sigma(2)]`；
  3. **损失计算**：
     - 重建损失：使用均方误差 (MSE) 计算 `y_pred` 与真实输出之差；
     - 转移损失：根据离散状态序列计算哪些时间步发生了状态切换，将目标状态作为标签，对应时间步的 `trans_probs` 使用交叉熵；
     - 停留时间损失：在状态切换处计算前一段的停留时长，使用 `MixtureLogNormalNLL` 在 `log(tau)` 域计算 2 分量 LogNormal 混合的负对数似然；
  4. **权重求和**：总损失为 `gamma1 * MSE + gamma2 * (CE + NLL)`；按需求调整 `gamma1`、`gamma2`。

* 该脚本为示例性质，默认按每个序列独立训练。可根据需要改写为批量训练或增加验证逻辑。

文件说明
--------

- ``train_with_prob_heads.py``：主训练脚本，实现数据加载、模型构建、标签生成与损失计算。  
- ``test_new_dataset.py``：简单的前向测试脚本，用于检查模型在单个 DC 样本上的预测输出与概率头形状。  
- ``aj_ode/odes_stationary.py``、``aj_ode/model_aj.py``：已根据新论文要求添加概率头并调整输出结构。  

如有疑问或需要进一步自定义训练流程，请根据代码中的注释自行调整。
