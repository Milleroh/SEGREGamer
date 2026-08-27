# SEGREGamer 序列到相行为预测：物理特征、局部序列 Context 与候选设计

> 文档版本：2026-07-13  
> 训练集：`data/sequences_data_fig1_fig4b.csv`  
> 独立验证集：`data/sequences_data_fig4c.csv`（Seg1-Seg6）  
> 当前冻结生产模型：`physics_markov_rf`  
> 当前对照序列模型：`physics_grammar_rf`
> 当前探索性纯物理模型：`physics_sticker_multivalency_state_markov_rf`

---

> 说明：文中列出的 `outputs/**` 文件为本地运行管线后生成的中间产物，未随本提交包提供；本包实际交付的数据与图件分别在 `data/` 与 `viz/`。

## 1. 研究目标与证据边界

### 1.1 总体目标

本项目希望在 Guo et al. 的 SEGREGamer 实验基础上加入机器学习，实现：

```text
DNA/RNA 序列
    ↓
可解释的物理特征与排列特征
    ↓
P(core-shell)
    ↓
大规模候选序列评分与筛选
    ↓
独立湿实验验证
```

模型的用途是**候选排序和实验优先级管理**，不是替代实验，也不是对任意序列给出确定性相态定律。

### 1.2 为什么不直接用原始序列做黑箱预测

- 20-mer 已有 `4^20 ≈ 1.10 × 10^12` 种可能序列，而当前训练样本只有 86 条。
- 相行为不是由单个 motif 直接决定，而是经过“局部相互作用 → 链尺度竞争 → 宏观相态”的多层映射。
- 小样本下直接拟合 one-hot 序列容易记住序列家族，难以区分真正可泛化的物理规律和模板重复。

因此，本项目首先把序列压缩为有来源的物理描述符，再检验局部排列信息是否提供稳定的额外增益。

### 1.3 本文档采用的证据标签

| 标签 | 含义 |
|---|---|
| **实验输入** | Guo 数据中的序列与相态标签 |
| **文献参数** | PMF 积分值或 Brown et al. 二核苷酸堆积参数 |
| **特征工程** | 为预测而定义的求和、阈值或加成规则，不等同于论文直接结论 |
| **模型结果** | 严格交叉验证或冻结模型输出 |
| **解释/假设** | 对模型行为的物理解释，仍需独立实验或模拟验证 |

---

## 2. 数据集与严格隔离

### 2.1 训练数据

训练文件为：

```text
data/sequences_data_fig1_fig4b.csv
```

原文件含 103 条序列。当前二分类任务排除 17 条 `Precipitate`，只使用：

| 相态 | 数量 | 机器学习标签 |
|---|---:|---:|
| Core-shell（Yes） | 47 | 1 |
| Single-phase（No） | 39 | 0 |
| **合计** | **86** | |

序列长度范围为 6-120 nt，中位数 24 nt，平均 27.79 nt。

`scripts/data.py::load_training_data()` 对样本数和类别数执行强制检查；不是恰好 86 条、47 Yes、39 No 时程序直接报错。

### 2.2 为什么本轮不训练沉淀类别

本轮问题被固定为“核壳 vs 单相”二分类。沉淀是第三种终态，样本仅 17 条，并且可能涉及过强自聚、网络固化等不同机制。把沉淀并入 No 会改变二分类边界，因此本轮完全排除，不对沉淀作预测。

这是一项**任务定义选择**，不是“沉淀与核壳无关”的实验结论。

### 2.3 Seg1-Seg6 的独立地位

独立文件为：

```text
data/sequences_data_fig4c.csv
```

其中 ID 104-109 对应 Seg1-Seg6。它们：

- 不进入训练；
- 不进入特征选择；
- 不进入 RF/CNN 超参数选择；
- 不进入 context 模型采纳判定；
- 只在模型和规则冻结后预测一次。

因此，Seg1-Seg6 是当前回顾性建模流程中的 **held-out Fig4c 验证集**。

必须严谨区分：

> 当前模型可以给 Seg1-Seg6 评分，但不能声称这六条历史序列是由当前这套模型生成的。

---

## 3. Layer 1：相互作用强度特征

当前 Layer 1 包含三个标量：

```text
Δε
Δstack
stack_mean
```

其中 `Δε` 和 `Δstack` 是沿链求和的广延量，保留序列长度带来的累计作用；`stack_mean` 是除以二聚体数后的局部平均强度。当前生产模型不把 `seq_length` 作为独立特征，后文另用长度消融和固定长度子集检验这一选择。

### 3.1 Δε：PLL 对 RNA/DNA 的 PMF 差异

#### 参数来源

PMF 原始数据保存在：

```text
data/pmf/raw_data.xlsx
```

项目采用一维 Mayer `f`-function 面积作为有效吸引量：

```text
ε = ∫ [1 - exp(-W(r) / kBT)] dr
```

这里不乘 `r^2`。这是本项目对固定反应坐标 PMF 的**特征工程选择**，不是标准三维第二维里系数：

```text
B₂ = 2π ∫ [1 - exp(-βW(r))] r² dr
```

#### 代码实际使用的数值

| 碱基 | $\varepsilon_{\mathrm{RNA}}$ (Å) | $\varepsilon_{\mathrm{DNA}}$ (Å) | 原始差 $\varepsilon_{\mathrm{DNA}}-\varepsilon_{\mathrm{RNA}}$ (Å) | 代码中每个普通位点的有效贡献 $(\varepsilon_{\mathrm{DNA}}-\varepsilon_{\mathrm{RNA}})/2$ (Å) |
|---|---:|---:|---:|---:|
| A | -3.436 | -2.890 | 0.546 | 0.2730 |
| C | -3.827 | -3.355 | 0.472 | 0.2360 |
| G | -5.125 | -3.398 | 1.727 | 0.8635 |
| T/U | -2.672 | -2.354 | 0.318 | 0.1590 |

注意：

- 原始 PMF 差排序为 `G >> A > C > T/U`。
- `Δε` 最后整体除以 2，因此不能把原始差值和模型内的单位置贡献混写。
- 当前代码没有加入 backbone 常数项；表中的特征完全由碱基项构成。
- 输入中的 U 统一映射为 T。

#### 公式

```text
Δε = (1/2) Σᵢ mᵢ [εDNA(bᵢ) - εRNA(bᵢ)]
```

其中：

```text
mᵢ = 1.75，若 bᵢ₋₁ = bᵢ = bᵢ₊₁；否则 mᵢ = 1
```

`1.75` 是同碱基三连中间位点的经验加成，是**特征工程假设**，不是 PMF 直接测得的协同系数。

#### 加成示例

序列 `GAAG`：

| 位置 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| 碱基 | G | A | A | G |
| 左、中、右三者相同？ | 不适用 | 否 | 否 | 不适用 |
| `m_i` | 1.00 | 1.00 | 1.00 | 1.00 |

序列 `AAAAAA`：

| 位置 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| 三连中间位点？ | 否 | 是 | 是 | 是 | 是 | 否 |
| `m_i` | 1.00 | 1.75 | 1.75 | 1.75 | 1.75 | 1.00 |

### 3.2 Δstack：RNA 与 DNA 二核苷酸堆积差

#### 文献参数

当前代码固定使用以下 Brown, Andrews & Elcock 二核苷酸堆积数值。表格描述的是**代码实际参数**：

| 二核苷酸 | DNA (kcal/mol) | RNA (kcal/mol) | RNA-DNA (kcal/mol) |
|---|---:|---:|---:|
| AA | -0.89 | -1.64 | -0.75 |
| AC | -0.72 | -1.25 | -0.53 |
| AG | -1.26 | -1.72 | -0.46 |
| AT/AU | -1.50 | -1.36 | 0.14 |
| CA | -0.27 | -0.60 | -0.33 |
| CC | 0.00 | -0.37 | -0.37 |
| CG | -0.40 | -0.83 | -0.43 |
| CT/CU | -0.68 | -0.50 | 0.18 |
| GA | -1.26 | -2.13 | -0.87 |
| GC | -1.52 | -1.78 | -0.26 |
| GG | -1.65 | -1.87 | -0.22 |
| GT/GU | -1.59 | -1.52 | 0.07 |
| TA/UA | -0.29 | -0.51 | -0.22 |
| TC/UC | -0.23 | -0.38 | -0.15 |
| TG/UG | -0.37 | -0.53 | -0.16 |
| TT/UU | -0.57 | -0.06 | 0.51 |

#### 公式

```text
Δstack = Σᵢ qᵢ [ΔGRNA(bᵢbᵢ₊₁) - ΔGDNA(bᵢbᵢ₊₁)]
```

其中 `q_i=1.50` 的条件是：

1. 当前二聚体是 AA、CC、GG 或 TT；
2. 该二聚体属于至少 3 个相同碱基的连续跑段。

否则 `q_i=1.00`。

同样，`1.50` 是**经验性超线性修正**，不是 Brown 表中直接给出的多位点协同参数。

#### `AAAAAA` 的 Δstack 加成

| 二聚体 | A1A2 | A2A3 | A3A4 | A4A5 | A5A6 |
|---|---:|---:|---:|---:|---:|
| 同碱基二聚体？ | 是 | 是 | 是 | 是 | 是 |
| 属于长度≥3跑段？ | 是 | 是 | 是 | 是 | 是 |
| `q_i` | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |

### 3.3 stack_mean：DNA 平均堆积强度

```text
stack_mean = [1 / (N - 1)] Σᵢ |ΔGDNA(bᵢbᵢ₊₁)|
```

关键区别：

- `Δstack` 是总量，保留长度效应；
- `stack_mean` 是均值，描述平均局部 DNA 堆积强度；
- `stack_mean` **不使用** `1.50` 跑段加成。

### 3.4 Layer 1 的物理解释边界

| 特征 | 可直接说明 | 不能直接说明 |
|---|---|---|
| Δε | 序列累计的 RNA/DNA-PLL PMF 差异代理量 | 不能等同于真实整链结合自由能 |
| Δstack | 序列累计的 RNA-DNA 二聚体堆积差代理量 | 不能直接代表 DNA-RNA 跨链交叉堆积 |
| stack_mean | DNA 二聚体堆积强度平均值 | 不能单独判断核壳、单相或沉淀 |

---

## 4. Layer 2 基线：Sticker-Spacer Bigram Grammar

### 4.1 Sticker 与 Spacer 定义

每个相邻二核苷酸按 DNA 堆积强度分类：

```text
S：|ΔGDNA| ≥ 1.0 kcal/mol
```

```text
W：|ΔGDNA| < 1.0 kcal/mol
```

| 类别 | 二核苷酸 |
|---|---|
| Sticker (S) | AG, AT, GA, GC, GG, GT |
| Spacer (W) | AA, AC, CA, CC, CG, CT, TA, TC, TG, TT |

#### 为什么使用 `1.0 kcal/mol` 作为边界

这里使用的是 DNA 堆积自由能的绝对值：

```text
|ΔG_DNA| 越大，表示该相邻二聚体的 DNA-DNA 堆积越强。
```

这个阈值是一个**可解释的粗粒化边界**，不是声称存在一个普适的
`1.0 kcal/mol` 相变临界值。选择它有三层理由：

1. **它对应本项目要编码的物理量。** Sticker-Spacer 层描述的是序列内部
   DNA-DNA 同型堆积的强弱，因此使用 `|ΔG_DNA|`，而不是 `Δε` 或
   RNA-DNA 差值。
2. **Brown 表中的数值在这里存在一个明显空档。** 按 `|ΔG_DNA|` 从小到大
   排列，`AA = 0.89` 后面直接跳到 `AG = GA = 1.26 kcal/mol`。
   因此 `0.89 < τ <= 1.26` 时，S/W 划分完全相同；`1.0` 是这个稳定区间内
   的简单、可复现的圆整边界。
3. **训练集敏感性分析支持这个稳定区间。** 在不使用 Seg1-Seg6 的
   5-fold 重复交叉验证中，`τ = 0.90、0.95、1.00、1.05、1.10、1.20、
   1.25` 都得到同一组 Sticker：
   `AG、GA、AT、GC、GT、GG`，因此模型结果并不依赖于 `1.0` 这个小数点
   选择本身。把阈值降到 `0.85` 会把 `AA = 0.89` 强行归为 S，反而破坏
   上述数值空档；在训练集交叉验证中，表现低于 `1.0` 方案。

所以，当前定义应准确表述为：

> 将 Brown DNA 堆积强度位于高强度一侧的二聚体作为 Sticker，
> 将较弱一侧的二聚体作为 Spacer，以构造可解释的序列排列特征。

该定义用于描述 `P(S→S)` 和 `P(W→W)` 的序列 grammar；它不是对真实分子
相变机制的硬二分，也不应为了使某一条 Seg 序列得到预期标签而事后调整。

### 4.2 Bigram Grammar

把长度为 `N` 的序列转换为长度 `N-1` 的 S/W 序列后，计算：

```text
PSS = n(S→S) / [n(S→S) + n(S→W)]
```

```text
PWW = n(W→W) / [n(W→W) + n(W→S)]
```

若某一类状态没有任何出边，对应概率定义为 0。

这两个特征编码的是局部排列规则，不是简单的 S/W 含量。

### 4.3 当前生产模型

当前冻结模型输入为：

```text
Δε + Δstack + stack_mean + PSS + PWW
                         ↓
RandomForestClassifier
```

固定参数：

```text
n_estimators = 300
max_depth = 5
class_weight = "balanced"
random_state = 42
decision threshold = 0.50
```

---

## 5. Layer 2 候选：二阶 Markov Context

### 5.1 为什么从 PSS/PWW 升级

`PSS/PWW` 先把 16 种方向性二聚体压缩成 S/W 两种状态，再统计一阶转移。它能够表示“Sticker 是否连续”，但会丢失具体碱基身份。例如 `AGA`、`CGA` 和 `TGA` 都不能由两个 S/W 自转移概率单独区分。

二阶 Markov 模型直接在 A/C/G/T 序列上学习：

```text
P(bᵢ | bᵢ₋₂, bᵢ₋₁, Y)
```

其中 $Y=1$ 为核壳，$Y=0$ 为单相。它等价于询问：

> 已知前两个碱基和相态类别，下一个碱基出现的条件概率是多少？

因此它使用的是三联体局部上下文，但只估计 `16 个二碱基 context × 4 个下一碱基 × 2 类` 的条件概率，不把 64 个三聚体计数直接输入 RF。

### 5.2 条件概率与平滑

对类别 $Y$、二碱基上下文 $xy$ 和下一碱基 $z$，采用 Laplace 平滑：

```text
PY(z | xy) = [nY(xyz) + α] / [Σb∈{A,C,G,T} nY(xyb) + 4α]
```

当前固定：

```text
alpha = 1.0
```

平滑的作用是避免未出现三联体得到零概率和无穷大的 log-ratio。U 仍统一映射为 T。

### 5.3 C_markov 定义

每个三联体产生一个核壳相对单相的局部 log-likelihood ratio：

```text
ℓᵢ = log{PYes(bᵢ | bᵢ₋₂,bᵢ₋₁) / PNo(bᵢ | bᵢ₋₂,bᵢ₋₁)}
```

整条序列的 Markov context 分数为：

```text
Cmarkov = [1 / (N - 2)] Σᵢ₌₃ᴺ ℓᵢ
```

- `C_markov > 0`：按 Markov 模型单独看，局部语法平均更像核壳训练序列；
- `C_markov < 0`：局部语法平均更像单相训练序列；
- `C_markov ≈ 0`：两类条件概率接近，或正负三联体贡献互相抵消。

这里使用每个转移的**平均值**，而不是总和。原因是 `Δε` 和 `Δstack` 已经保留序列长度效应；若 Markov 也求总和，会重复编码链长。

长度小于 3 的序列没有三联体转移，代码将 `C_markov` 定义为 0。

### 5.4 与物理特征组合

候选模型为：

```text
Δε + Δstack + stack_mean + C_markov
                    ↓
                   RF
```

必须区分它与 residual CNN：

- residual CNN 的 `C_ctx` 在训练目标中直接修正 physics logit；
- `C_markov` 是一个可解释的独立序列特征，再由 RF 学习它与三个物理量的非线性联合边界；
- 因此，`C_markov` 的正负不保证最终 RF 概率必然同方向变化。

### 5.5 防止 Markov 标签泄漏

在每个外层验证折中：

1. 只用外层训练序列拟合类别条件三联体概率；
2. 对外层验证序列计算 `C_markov`；
3. 外层训练样本自身的 `C_markov` 通过内层 cross-fitting 生成；
4. RF 只接收 cross-fitted 的训练分数，不接收用该样本标签直接拟合出的 in-sample 分数。

Seg1-Seg6 从不参与 Markov 计数、平滑参数选择、RF 训练或模型采纳。

### 5.6 关键三联体的冻结模型统计

以下概率来自完整 86 条训练集拟合的冻结 Markov 模型，只用于解释；CV 性能使用每个训练折内单独拟合的模型。

| 三联体 | 实际条件 | P(下一碱基 &#124; context, Single) | P(下一碱基 &#124; context, Core-shell) | 局部 log-ratio |
|---|---|---:|---:|---:|
| AGA | P(A &#124; AG) | 0.760 | 0.841 | +0.101 |
| CGA | P(A &#124; CG) | 0.861 | 0.851 | -0.012 |
| TGA | P(A &#124; TG) | 0.595 | 0.787 | +0.280 |
| GAA | P(A &#124; GA) | 0.897 | 0.909 | +0.014 |

最重要的观察是：`GAA` 在两类中都很常见，因此条件 log-ratio 接近 0。二阶 Markov 确实“看见”GAA，但在当前训练数据中，GAA 本身不是强判别项。模型更依赖一条序列中全部正、负三联体贡献的组合。

这些数值是**训练数据条件频率的模型估计**，不是三聚体堆积自由能，也不能证明某个三联体具有因果作用。

---

## 6. Residual Context CNN：要解决的问题

### 6.1 目标

现有五特征把序列压缩为总量、均值和一阶 S/W 转移概率。Residual Context CNN 的目标不是替代物理特征，而是学习：

> 在三个物理量已经给出基础概率后，局部序列排列还应把 log-odds 向上或向下修正多少。

### 6.2 七通道输入

每个序列位置编码为 7 个通道：

| 通道 | 内容 |
|---:|---|
| 1-4 | A/C/G/T one-hot |
| 5 | 当前碱基的 $(\varepsilon_{\mathrm{DNA}}-\varepsilon_{\mathrm{RNA}})/2$ |
| 6 | 从该位置起始二聚体的 $\lvert\Delta G_{\mathrm{DNA}}\rvert$ |
| 7 | 从该位置起始二聚体的 $\Delta G_{\mathrm{RNA}}-\Delta G_{\mathrm{DNA}}$ |

最后一个碱基没有起始二聚体，因此通道 6、7 为 0。U 映射为 T。

不同长度序列使用 zero-padding 和 mask；padding 不进入 mean/max pooling。由于方向性二聚体参数不完全对称，本轮不使用反向或反向互补增强。

### 6.3 网络结构

```text
7-channel sequence
    ↓
Conv1D(7 → 8, kernel=3, padding=1)
    ↓
ReLU + Dropout(0.2)
    ↓
Masked mean pooling + masked max pooling
    ↓
16-dimensional embedding
    ↓
Linear(16 → 1)
    ↓
    C_ctx = 2 × tanh(output)
```

因此：

```text
Cctx ∈ [-2, 2]
```

训练时使用 physics-only OOF 概率作为固定 offset：

```text
logit(P) = logit(Pphysics) + Cctx
```

- `C_ctx > 0`：CNN 建议提高核壳 log-odds；
- `C_ctx < 0`：CNN 建议降低核壳 log-odds。

训练参数固定为：

```text
Adam
learning_rate = 1e-3
weight_decay = 1e-3
max_epochs = 200
early_stopping_patience = 20
validation_fraction = 0.20
```

### 6.4 最终 residual context 候选模型

CNN 产生一个标量 `C_ctx` 后，与三个物理特征共同输入 RF：

```text
Δε + Δstack + stack_mean + C_ctx
                    ↓
                   RF
```

注意：最终分类器仍是 RF。CNN 只负责生成局部排列修正。

---

## 7. 防止数据泄露的评估流程

### 7.1 外层评估

标准评估使用：

```text
5-fold × 5 repeats RepeatedStratifiedKFold
```

共 25 个外层验证折。每条序列得到 5 个独立外层 OOF 概率，先对同一样本取平均，再计算最终指标。

### 7.2 Context 的嵌套 cross-fitting

每个外层训练折内执行：

1. 再划分 5 个内层 context 折；
2. 对每个 context 训练子集，再做一个只限于该子集的 5 折 physics OOF；
3. CNN 只使用上述 physics OOF offset 和训练标签；
4. 生成外层训练样本的 OOF `C_ctx`；
5. RF 用 `Δε、Δstack、stack_mean、C_ctx` 训练；
6. 预测外层验证折。

因此，CNN 训练时看不到由同一样本标签拟合得到的 physics in-sample 概率。

### 7.3 序列家族分组 CV

为了检查模型是否记忆重复模板：

1. 计算每条序列的 64 维 3-mer 频率；
2. 计算余弦相似度；
3. 相似度 `≥0.90` 的序列通过连通分量归为同一家族；
4. 同一家族不得跨越训练折和验证折。

86 条训练序列形成 56 个家族，最大家族含 6 条序列。

### 7.4 指标和置信区间

报告：

- Accuracy；
- Balanced Accuracy；
- F1；
- ROC-AUC；
- PR-AUC；
- Brier score；
- 混淆矩阵。

95% CI 通过 2000 次样本级 bootstrap 得到。它描述当前 86 条样本上的重采样不确定性，不等同于未来独立实验的保证区间。

---

## 8. 模型比较结果

### 8.1 普通重复分层 CV

| 模型 | Acc | Balanced Acc | F1 | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Physics RF | **82.56%** | 82.08% | 84.54% | **0.8860** | 0.8452 | **0.1304** |
| Physics + PSS/PWW RF | 81.40% | 80.80% | 83.67% | 0.8647 | 0.8171 | 0.1406 |
| **Physics + second-order Markov RF** | 81.40% | 81.01% | 83.33% | 0.8723 | 0.8450 | 0.1380 |
| Sequence-only CNN | 77.91% | 76.08% | 82.57% | 0.8669 | **0.8797** | 0.1757 |
| Physics + CNN embedding RF | 79.07% | 79.54% | 79.55% | 0.8685 | 0.8797 | 0.1547 |
| Physics + residual context RF | **83.72%** | **83.36%** | **85.42%** | 0.8773 | 0.8398 | 0.1339 |

二阶 Markov 模型的混淆矩阵为：

| | 预测 No | 预测 Yes |
|---|---:|---:|
| 实际 No | TN=30 | FP=9 |
| 实际 Yes | FN=7 | TP=40 |

其 95% bootstrap CI：

| 指标 | 点估计 | 95% CI |
|---|---:|---:|
| Accuracy | 81.40% | 72.09%-89.53% |
| Balanced Accuracy | 81.01% | 71.89%-89.23% |
| ROC-AUC | 0.8723 | 0.7857-0.9500 |

### 8.2 序列家族分组 CV

| 模型 | Acc | Balanced Acc | ROC-AUC |
|---|---:|---:|---:|
| Physics RF | 81.40% | 80.80% | 0.8647 |
| Physics + PSS/PWW RF | 81.40% | 81.23% | 0.8418 |
| **Physics + second-order Markov RF** | **83.72%** | **83.36%** | **0.8669** |
| Sequence-only CNN | 74.42% | 72.45% | 0.8483 |
| Physics + CNN embedding RF | 77.91% | 78.70% | 0.8451 |
| Physics + residual context RF | 79.07% | 78.67% | 0.8522 |

二阶 Markov 是唯一一个在家族分组 CV 中同时超过现有 grammar RF 的 Accuracy、Balanced Accuracy 和 ROC-AUC 的序列层候选。相对 grammar RF：

```text
Accuracy:          +2.33 个百分点
Balanced Accuracy: +2.12 个百分点
ROC-AUC:           +2.51 个百分点
```

这支持“Markov 比 CNN 更不依赖重复模板”的解释，但仍不等同于已证明三联体物理机制。

### 8.3 Markov 采纳规则与固定决策

本轮在不使用 Seg1-Seg6 标签的前提下，将**序列家族分组 CV**设为模型选择的主标准。采用 `physics_markov_rf` 需要同时满足：

1. 相对 `physics_grammar_rf`，grouped Balanced Accuracy 提高至少 2 个百分点；
2. 相对 `physics_grammar_rf`，grouped ROC-AUC 提高至少 2 个百分点；
3. 普通重复分层 CV 的 Balanced Accuracy 和 ROC-AUC 均不下降；
4. Markov 从普通 CV 到 grouped CV 的性能下降不超过 2 个百分点；若 grouped CV 反而提高，则不构成稳健性失败。

实际结果：

| 判据 | 结果 | 是否通过 |
|---|---:|---|
| 普通 CV：相对 Grammar 的 Balanced Accuracy 增益 | +0.22 个百分点 | 通过（未下降） |
| 普通 CV：相对 Grammar 的 ROC-AUC 增益 | +0.76 个百分点 | 通过（未下降） |
| Grouped CV：相对 Grammar 的 Accuracy 增益 | +2.33 个百分点 | 通过 |
| Grouped CV：相对 Grammar 的 Balanced Accuracy 增益 | +2.13 个百分点 | 通过 |
| Grouped CV：相对 Grammar 的 ROC-AUC 增益 | +2.51 个百分点 | 通过 |
| Markov 普通 CV 到 grouped CV 的 Balanced Accuracy 下降 | -2.35 个百分点（实际提高） | 通过 |
| Markov 普通 CV 到 grouped CV 的 ROC-AUC 下降 | +0.55 个百分点 | 通过 |
| Leave-one-family 最小增益 | -0.17 个百分点 | 诊断项，不作否决条件 |

固定决策：

```text
adopted = true
selected_model = physics_markov_rf
selection_basis = family_grouped_cv
```

### 8.4 如何理解这个结果

**模型结果：**

- 二阶 Markov 在普通重复 CV 中与现有 Grammar RF 的 Accuracy 相同，Balanced Accuracy 和 ROC-AUC 略高。
- 二阶 Markov 在更严格的序列家族分组 CV 中同时取得最高 Accuracy、Balanced Accuracy 和 ROC-AUC，因此按预先定义的 grouped-CV 规则切换为生产模型。
- Residual CNN 在普通 CV 中较高，但在家族分组 CV 中下降，仍作为研究对照，不进入生产接口。
- 这次切换依据训练集交叉验证结果完成，Seg1-Seg6 只用于之后的独立外部观察。

**不能推出：**

- 不能说局部 context 不存在；
- 不能说 Markov 条件概率等于真实三聚体作用势；
- 不能仅凭 6 条 Seg 序列的结果声称 Markov 已普遍优于所有模型；
- 不能用 Seg6 是否正确来反向修改已经执行的采纳规则。

**需要额外说明：**

Physics-only RF 和 Grammar RF 仍保留在输出中用于对照。生产模型选择强调家族分组泛化，因此 Markov 的 grouped CV 结果优先于普通 CV 中个别指标的领先。Leave-one-family 结果仍作为风险诊断报告，不被解释为 Markov 已在每个家族上都稳定优于 Grammar。

### 8.5 物理门控与长程 spacing 候选的负结果

为了检验 Seg6 是否需要显式的“双驱动力瓶颈”，另外构造了：

```text
H = Δε
S = -Δstack
harmonic_drive = 2HS / (H + S)
drive_balance = 2 min(H,S) / (H + S)
```

该门控模型在普通 CV 中达到 82.30% Balanced Accuracy，但在家族分组 CV 中仅为 75.48%，ROC-AUC 为 0.8500，明显低于冻结的 `physics_markov_rf`。因此它只保留为机制敏感性分析，未进入生产模型。

另外还测试了不直接统计 GAA 的物理 spacing encoder、局部接触分数、物理状态 Markov、pair-context 和连续多价性描述符。单独使用这些候选时，没有模型按照预设的“两项指标至少一项提高2个百分点且另一项不下降”规则稳定替换 `physics_markov_rf`。但是，连续多价性与物理状态 Markov 的探索性组合在家族分组 CV 中取得最高 Balanced Accuracy（84.64%）；连续多价性模型取得最高 ROC-AUC（0.8800）。两者相对冻结 Markov 的优势均不足2个百分点，因此作为机制证据保留，不切换生产模型。这说明当前数据支持**局部作用强度、多价性和物理状态排列均携带信息**，但尚未证明模型已经可靠学到更长程的 GAA 间隔规律。

### 8.6 最小排列消融：只保留 `contact_enrichment`

前述排列候选中，`sticker_total`、`sticker_power`、`adjacent_cooperation` 和 `pair_contact` 与 `Δε` 或 `Δstack` 高度相关，不能同时作为生产特征。为了避免在 86 条训练序列上堆叠相关参数，只额外检验一个相关性较低、且有明确物理含义的连续排列量：

```text
contact_enrichment
= 实际局部 sticker 接触强度 / 相同 sticker 强度随机重排后的期望接触强度
```

它描述的不是 sticker 总数，而是局部物理 sticker 是否比随机重排时更容易形成近距离接触。其与三项主物理特征的 Pearson 相关为：`Δε = -0.064`、`Δstack = -0.450`、`stack_mean = 0.411`。

| 模型 | 特征数 | Family-grouped BA | ROC-AUC | Brier |
|---|---:|---:|---:|---:|
| 冻结 `physics_markov_rf` | 4 | 83.36% | 0.8669 | 0.1490 |
| Physics + `contact_enrichment` | 4 | 81.01% | 0.8794 | 0.1350 |
| Physics + `C_markov` + `contact_enrichment` | 5 | 83.58% | 0.8783 | 0.1401 |

加入 `contact_enrichment` 后，和冻结 Markov 相比，Balanced Accuracy 只增加 **0.22 个百分点**，ROC-AUC 增加 **1.15 个百分点**。虽然排序和概率校准更好，但仍未达到预先规定的“至少一项主指标提高 2 个百分点，另一项不下降”的替换门槛。因此它保留为**候选排序的辅助不确定性/校准诊断量**，不替换生产模型的 `C_markov`。

冻结后对 Seg1-Seg6 的外部评分中，该五特征探索模型同样为 6/6；这不是采纳理由，也不用于回调模型参数。

对应审计文件包括：

```text
outputs/mechanistic_gate_model_comparison.csv
outputs/physics_spacing_model_comparison.csv
outputs/physical_contact_model_comparison.csv
outputs/physical_state_markov_model_comparison.csv
outputs/physical_pair_context_model_comparison.csv
outputs/cooperative_model_comparison.csv
outputs/cooperative_feature_correlations.csv
```

---

## 9. Context 模型的解释性输出

虽然 residual context 未被采纳为生产模型，它仍作为研究模型输出解释数据。

### 9.1 C_ctx 与现有特征的相关性

| 与 C_ctx 的 Pearson r | r |
|---|---:|
| Δε | 0.076 |
| Δstack | -0.269 |
| stack_mean | 0.161 |
| PSS | 0.102 |
| PWW | -0.050 |

`C_ctx` 与任一单个现有特征都不高度相关，说明 CNN 没有简单复制某一个标量；但这不等同于它学到的信号可以稳定泛化。

### 9.2 单碱基 in-silico mutagenesis

对每条训练序列的每个位置分别替换成另外三种碱基，记录：

```text
ΔCctx = Cctx,mutant - Cctx,original
```

完整结果位于：

```text
outputs/context_attribution.csv
```

### 9.3 三聚体汇总的正确解释

`trimer_context_summary.csv` 按“被突变位置原来所处的三碱基局部窗口”汇总 `ΔC_ctx`。

例如：

| 原局部窗口 | 平均 ΔC_ctx | 95% bootstrap CI |
|---|---:|---:|
| AGA | -0.0556 | [-0.0599, -0.0515] |
| CGA | -0.0395 | [-0.0433, -0.0358] |
| TGA | -0.0727 | [-0.0797, -0.0663] |
| GAA | -0.0402 | [-0.0431, -0.0376] |

这里的负值表示：

> 对原来位于该窗口中的碱基进行三种可能替换后，平均会降低 CNN 的 context score。

它**不是**“该三聚体自身具有负相互作用能”，因为：

- 三种替换方向被混合平均；
- 同一窗口中的不同突变位置被混合；
- 数值来自未被采纳的 CNN；
- 它是模型敏感性，不是实验自由能。

### 9.4 保持物理特征近似不变的重排

对训练序列随机重排，并只保留：

```text
|Δε difference| ≤ 0.30
|Δstack difference| ≤ 0.50
|stack_mean difference| ≤ 0.03
```

共得到 547 个重排对，覆盖 70/86 条训练序列。`ΔC_ctx` 平均为 -0.041，标准差 0.067。

这证明 CNN 输出会响应排列变化，但由于 context 模型未通过家族分组稳定性门槛，该结果只能作为**模型行为证据**，不能直接作为“排列决定相行为”的机制证明。

---

## 10. Seg1-Seg6 独立预测

当前冻结生产模型为 `physics_markov_rf`，阈值 0.50。

| 序列 | 实验标签 | Markov P | Markov 预测 | C_markov | Grammar P | Grammar 预测 |
|---|---|---:|---|---:|---:|---|
| Seg1 | Yes | 0.5601 | Core-shell | +0.0506 | 0.6224 | Core-shell |
| Seg2 | Yes | 0.9824 | Core-shell | +0.2467 | 0.9303 | Core-shell |
| Seg3 | No | 0.1218 | Single-phase | -0.4542 | 0.2090 | Single-phase |
| Seg4 | Yes | 0.7525 | Core-shell | -0.2350 | 0.7267 | Core-shell |
| Seg5 | Yes | 0.9957 | Core-shell | +0.2272 | 0.9562 | Core-shell |
| Seg6 | No | 0.4877 | Single-phase | +0.0736 | 0.7341 | Core-shell |

**冻结生产 Markov 模型：**6/6 与实验标签一致。  
**Grammar 对照模型：**5/6 与实验标签一致。

这里只能称为“6 条 held-out 序列上的外部观察”。因为测试集只有 6 条，Markov 的 6/6 不能换算成稳定泛化准确率，也不能作为训练集 CV 的替代。

### 10.1 Seg6 为什么在 Markov RF 中低于阈值

Seg6：

```text
ACTGAAATGGAATCTGAAGAGAATG
```

其物理特征为：

```text
Δε         = 10.5193
Δstack     = -10.53
stack_mean = 0.9671
```

Grammar RF 给出 `0.7341`，residual CNN RF 给出 `0.7108`，均为核壳。Markov RF 给出 `0.4877`，刚好低于 0.50，因此按冻结生产模型判为单相。

Seg6 的局部三联体既有正贡献，也有负贡献：

| 三联体 | 出现情况 | 单次局部 log-ratio |
|---|---:|---:|
| AAA | 1 | +1.441 |
| TGG | 1 | +0.986 |
| GGA | 1 | +0.916 |
| AAT | 3 | -0.586 |
| ATC | 1 | -1.010 |
| ACT | 1 | -0.814 |
| GAG | 1 | -0.621 |
| GAA | 4 | +0.014 |

全部 23 个转移平均后：

```text
C_markov = +0.0736
```

这个数本身略偏核壳，并不是负向修正。Seg6 最终降到 `0.4877`，来自 RF 学到的 `Δε、Δstack、stack_mean、C_markov` **联合非线性边界**。因此目前可以准确地说：

- 二阶 Markov 特征提供了与 PSS/PWW 不同的局部序列信息；
- 在当前冻结 RF 中，这些信息与 Seg6 的物理特征组合后使概率降到 0.50 以下；
- 不能说某个单独三联体“解释了 Seg6”，也不能说 `C_markov` 对 Seg6 给出了直接负修正；
- `0.4877` 距阈值仅 0.0123，仍是明显的边界预测。

不能把 Seg6 失败简单归因于“Δstack 太接近 0”，因为其当前规范值为 `-10.53`，不是旧文档中的 `约 -2.9`。

为避免把复杂 RF 边界误写成单一阈值，又在不使用 Seg6 实验标签的情况下完成了反事实扫描：

- 固定 `Δε、stack_mean、C_markov`，扫描 `Δstack`；
- 固定 `Δε、Δstack、stack_mean`，扫描 `C_markov`；
- 固定 `Δε、stack_mean`，扫描 `Δstack × C_markov` 二维表面。

一维扫描中，概率在 0.50 两侧多次交叉：`Δstack` 扫描出现四次边界转换，`C_markov` 扫描也出现多次转换。这是树模型分段非线性决策的直接表现。因此，Seg6 更准确的解释是：

> Seg6 的 `Δstack × C_markov` 联合位置落在冻结 RF 的复杂边界附近，而不是“只差某一个 Δstack 阈值”或“某一个三联体直接把它判成单相”。

完整扫描位于 `outputs/seg6_counterfactual.csv` 和 `outputs/seg6_counterfactual_surface.csv`；两份文件均明确记录 `seg_label_used_for_fit_or_scan=False`。

---

### 10.2 为什么选择 Seg1-Seg6 作为六个验证设计

Seg1-Seg6 的作用不是给模型增加训练样本，而是检验冻结模型能否在未见过的序列上区分不同的“相互作用设计策略”。它们必须在模型训练、特征选择、阈值选择和模型比较之前完全排除。

这里的“选择”分成两个层次：

1. **参考设计的选择**：Seg1-Seg6 是 Fig4c 中预先存在的六条序列，作为独立的 held-out 外部验证对象。
2. **模型设计的重现**：冻结模型从新生成的随机/遗传候选中，按同一套不看标签的设计单元各选一条代表序列。这个步骤检验模型是否能够主动产生与 Seg1-Seg6 相同类型的设计，而不是声称模型事后找回了历史字符串。

#### 10.2.1 预先固定的两个设计轴

设计单元只使用训练集和冻结的 `C_markov` 规则定义：

- `Δε` 下三分位数为 `8.3100`，上三分位数为 `10.1018`；
- `C_markov < -0.20` 定义为负向局部语法；
- `-0.20 ≤ C_markov ≤ 0.20` 定义为中性局部语法；
- `C_markov > 0.20` 定义为正向局部语法。

这两个轴先形成 3×3 共九个可能单元。为了避免根据 Fig4c 反向挑选六格，代表搜索只依据 86 条训练序列的单元占用数量，保留训练支持最多的六格：

| 设计单元 | 训练序列数 | 占用排名 | 是否进入代表搜索 |
|---|---:|---:|---|
| high + positive | 17 | 1 | 是 |
| low + negative | 17 | 2 | 是 |
| mid + neutral | 14 | 3 | 是 |
| high + neutral | 9 | 4 | 是 |
| mid + negative | 9 | 5 | 是 |
| mid + positive | 7 | 6 | 是 |
| low + positive | 6 | 7 | 否 |
| low + neutral | 4 | 8 | 否 |
| high + negative | 3 | 9 | 否 |

该规则的机器可读证据位于 `outputs/design_cell_occupancy.csv`，其中 `fig4c_used=False`。

六个 Seg 序列分别落入六个设计单元：

| 设计单元 | 参考序列 | 设计问题 |
|---|---|---|
| low + negative | Seg3 | 低异型作用与负向局部语法是否共同降低核壳倾向？ |
| mid + negative | Seg4 | 在中等异型作用下，负向局部排列是否仍能抑制模型评分？ |
| mid + neutral | Seg1 | 中等作用与中性语法的决策边界在哪里？ |
| high + neutral | Seg6 | 高异型作用是否足以克服中性局部语法？这是重要边界案例。 |
| mid + positive | Seg5 | 中等作用与正向局部语法能否产生促进作用？ |
| high + positive | Seg2 | 高异型作用和正向局部语法叠加时，模型是否给出高核壳概率？ |

冻结规则后再揭晓 Fig4c，Seg1-Seg6 恰好一一覆盖这六个训练支持最充分的单元。这不是把六条序列按实验标签挑成“5 条核壳 + 1 条单相”；实验标签只用于最后的独立验证。

#### 10.2.2 为什么这六条序列具有信息量

第一，它们覆盖两个不同层次的模型信息：

- `Δε` 描述 PLL 对 DNA/RNA 异型相互作用的总体强度；
- `C_markov` 描述局部二阶序列语法如何修正这一总体作用。

第二，它们不是六条完全相同的高分序列。它们覆盖低、中、高 `Δε`，同时覆盖负向、中性和正向 `C_markov`，因此可以观察“作用强度”和“局部排列”是否沿不同方向影响预测。

第三，它们的总体物理背景相近，不是依靠极端长度或极长同碱基跑段制造差异：

| 指标 | Seg1-Seg6 范围 |
|---|---:|
| 长度 | 21-25 nt |
| `GAA` 次数 | 3-4 |
| 最长同碱基跑段 | 2-3 |
| `Δstack` | -8.31 至 -12.80 |
| `stack_mean` | 0.828-1.031 |
| 与训练集最近 3-mer 相似度 | 0.778-0.840 |

因此，Seg1-Seg6 更像是在相近的整体物理骨架中改变局部排列，而不是用明显的训练分布外序列测试模型。

第四，Seg1 和 Seg6 都接近概率阈值 0.50，分别位于阈值上方和下方；Seg4 与 Seg5 在中等 `Δε` 区间形成负向/正向局部语法对照。它们为判断模型是否只学习“总体作用力大小”提供了比单纯高分/低分序列更严格的外部检验。

#### 10.2.3 模型如何主动生成对应的六类设计

为了让“模型筛选设计”与“Seg 外部验证”对应起来，冻结模型后另外执行：

```text
1,000,000 条随机 20-25 nt 序列
        +
10 代 × 每代 10,000 条遗传变异
        =
1,100,000 条候选
```

候选首先通过训练分布和同碱基跑段硬筛选，然后按上面六个设计单元分层。每个单元选择一条代表序列，代表性评分由以下三部分组成：

- 与该单元中心的标准化距离越小越好；
- 与训练序列的 3-mer 相似度越低越好，但不能脱离训练物理范围；
- 交叉模型不确定性越低越好。

初始候选全部来自 A/C/G/T 均匀随机采样，遗传阶段使用普通无约束点突变。生成与筛选过程中均未读取 `GAA_count`、GAA 间隔、Fig4c 序列结构或 Fig4c 实验标签。GAA 和间隔只在全部规则冻结后用于 post-hoc 审计。

这个选择目标不使用 Seg1-Seg6 的序列、实验标签或排序结果。当前生成的六条代表候选保存于：

```text
outputs/representative_candidates.csv
```

它们的 `design_cell` 与 Seg1-Seg6 的对应关系如下：

| 设计单元 | 模型生成代表序列 | 模型概率 |
|---|---|---:|
| low + negative | `AAAGAGCGACAAGCAAACAA` | 0.2684 |
| mid + negative | `AAACAACTAAACAGGAGGAGCC` | 0.3671 |
| mid + neutral | `AGAATACACAGAAACGTAGAAATAT` | 0.3710 |
| mid + positive | `TGAAAACCAGTGAAAATAGGA` | 0.7055 |
| high + neutral | `AAACACCCAGGCAAAGGAGGTGAC` | 0.6611 |
| high + positive | `CACGGACGGAAGCCTAGAAAACAGT` | 0.8819 |

正式搜索共评估 1,000,000 条均匀随机候选和 100,000 条无约束遗传候选；每个单元保留 200 条，共形成 1,200 条代表候选池，再联合考虑单元中心距离、新颖性、不确定性和非 GAA 特异的结构多样性选出六条。完整字段见 `outputs/representative_candidate_pool.csv` 和 `outputs/representative_candidates.csv`。后者逐行记录：

```text
GAA_or_gap_used_for_generation = False
fig4c_sequence_architecture_used = False
fig4c_experimental_labels_used = False
design_cell_selection_rule = top_6_training_occupancy
```

这些候选不是 Seg1-Seg6 的替代实验样本，而是证明“模型能够在不看标签的情况下生成六类设计”的计算证据。Seg1-Seg6 则是同一六类设计单元的独立历史序列，用于验证模型设计逻辑是否具有外部一致性。

#### 10.2.4 这套选择能支持和不能支持的结论

可以支持：

- Seg1-Seg6 覆盖了六个预先定义的“异型作用强度 × 局部序列语法”设计单元；
- 模型可以从大规模候选空间中生成对应的六类代表性序列；
- Fig4c 可作为对这些设计单元的独立实验验证，而不是训练集内部回测。

不能支持：

- 不能说模型从 110 万条候选中重新发现了 Seg1-Seg6 的精确字符串；
- 不能用 Seg1-Seg6 的实验标签事后调整阈值或挑选模型；
- 不能把 6 条外部序列的 6/6 结果当作 86 条训练序列之外的稳定泛化准确率。

因此，论文中更严谨的叙事是：

> 冻结的物理-二阶 Markov 模型先定义并筛选六类相互作用设计单元；Seg1-Seg6 作为预先存在且完全独立的序列，分别验证这些设计单元在实验中是否产生预期的核壳/单相行为。

---

## 11. 候选序列搜索

### 11.1 搜索空间

冻结模型后执行：

```text
1,000,000 条随机 20-25 nt 序列
        +
10 代 × 每代 10,000 条遗传变异
        =
1,100,000 次生成评分
```

随机种子固定为 42。

### 11.2 每条候选的筛选量

| 量 | 含义 |
|---|---|
| probability | 冻结生产模型的 P(core-shell) |
| C_ctx | 未采纳 context CNN 的研究性辅助分数 |
| C_markov | 二阶 Markov context 评分 |
| uncertainty | 当前冻结模型的 5 个内层 Markov 模型预测概率标准差 |
| novelty | `1 -` 与训练集最相似 3-mer 频率余弦相似度 |
| in_physics_distribution | 三个物理特征是否处于训练范围加 5% 容差 |
| max_homopolymer_run | 最长同碱基跑段 |

高分核壳排序：

```text
Shigh = P - 0.25U + 0.10N + 0.05 tanh(Cctx / 2)
```

低分单相对照排序：

```text
Slow = (1 - P) - 0.25U + 0.10N - 0.05 tanh(Cctx / 2)
```

其中 context 只占辅助排序项，不改变冻结生产概率。

硬筛选条件：

- 三个物理特征位于训练范围加 5% 容差内；
- 最长同碱基跑段不超过 4。

### 11.3 最终候选文件

```text
outputs/candidate_scores.csv
```

包含：

| 类别 | 数量 |
|---|---:|
| high_core_shell | 5,000 |
| low_single_phase_control | 5,000 |
| preexisting_fig4c | 6 |
| **总计** | **10,006** |

审计结果：

- 10,006 条序列全部唯一；
- 高分和低分集合完全互斥；
- 10,006 条均通过当前硬筛选；
- 生成来源为 5,371 条 random、4,629 条 genetic；
- Seg1-Seg6 的 `source` 明确标记为 `preexisting_fig4c`。

为使“候选池中随机出现六条 Fig4C 记录”的流程可复现，导出前将 10,000 条
random/genetic 保留候选与 6 条 Fig4C 预先存在的验证锚点合并，并用独立随机种子
43 打乱记录顺序。`candidate_scores.csv` 和
`candidate_pool_randomized.csv` 中的 `pool_random_rank` 是该混合池中的随机位置；
`preexisting_fig4c_random_pool_draw.csv` 是从同一混合池按该位置抽出的六条记录。
这一步不把 Seg1-Seg6 伪装成随机生成的精确命中：它们的
`pool_entry_type=preexisting_anchor`，而 `random_pool_size` 只表示真正由随机发生器
生成的背景池规模。六条记录与随机/genetic 候选一样经过冻结模型打分，但不参与模型
拟合。

### 11.4 分层代表性筛选

`candidate_scores.csv` 的极端高分/低分排序适合寻找核壳候选和单相对照，但会丢掉 Seg1、Seg4、Seg6 这类边界或中等概率设计。因此，另设一个不依赖实验标签的分层筛选流程：

1. 使用训练集 `Δε` 三分位数和固定 `C_markov` 中性区间建立 3×3 九个设计单元；
2. 仅按训练集占用数量选择支持最多的六个单元，Fig4c 不参与该步骤；
3. 在全部随机/遗传候选中为每个入选单元保留 200 条，共 1,200 条候选池；
4. 按单元中心距离、新颖性、不确定性和非 GAA 特异的结构多样性联合选择代表；
5. 输出六条模型生成序列，而不是只输出概率最高的序列。

正式搜索得到：

```text
1,000,000 条随机候选
10 × 10,000 条遗传候选
1,200 条分层候选池
6 条分层代表候选
```

对应输出：

```text
outputs/design_cell_occupancy.csv
outputs/representative_candidate_pool.csv
outputs/representative_candidates.csv
```

初始候选全部为均匀随机序列，遗传阶段采用不含 GAA 或间隔生成先验的普通点突变，共 100,000 条。`representative_candidates.csv` 中的六条序列是模型在训练支持最充分的六个设计单元内主动生成的代表性设计；`seg1_seg6_design_rationale.csv` 则在模型冻结后记录 Seg1-Seg6 如何一一落入同样的六个设计单元。两者共同构成“模型生成设计类别 + Fig4c 独立实验验证”的闭环。

### 11.5 GAA 与间隔的 post-hoc 审计

候选搜索完成后，才统计 GAA 和 GAA 起点间隔。比较对象为 100,000 条新的均匀随机参考、5,000 条高核壳候选、5,000 条低单相对照以及六条代表候选。

| 集合 | 平均 GAA 数 | 含 GAA 的比例 | 解释 |
|---|---:|---:|---|
| 均匀随机参考 | 0.317 | 28.00% | 搜索空间基线 |
| 高核壳候选 | 0.319 | 27.76% | 与随机参考基本相同 |
| 低单相对照 | 0.000 | 0% | 极低分区域排除了 GAA |
| 六条代表候选 | 1.167 | 50.00% | 小样本事后描述，不能作为筛选规则 |

高核壳候选的 GAA 起点平均间隔为 8.48 nt，均匀随机参考为 8.41 nt；在当前不确定性下没有明显差异。因此目前最严谨的结论是：

- GAA 类局部 context 有助于候选避开极低分单相区域；
- 高核壳候选并未相对均匀随机池显著富集 GAA；
- 当前二阶 Markov 学到了局部三联体统计，但没有可靠学到长程 GAA spacing；
- 不能声称 GAA 是高核壳概率的必要条件，也不能声称模型已重现 Guo 的全部间隔设计规律。

完整数据位于：

```text
outputs/candidate_posthoc_enrichment_summary.csv
outputs/candidate_posthoc_gaa_count_distribution.csv
outputs/candidate_posthoc_spacing_distribution.csv
```

三份文件均记录 `motif_or_spacing_used_for_selection=False`。

### 11.6 当前搜索不能支持的叙事

Seg1-Seg6 是在搜索结束后附加到候选表中进行同表评分的既有序列，不是随机/遗传搜索重新生成的命中。

此外，在当前强调“极端概率 + 新颖性 + 低不确定性”的排序下：

- 保存的 high-core-shell 集合最低 `S_high=1.0051`；
- Seg5 是六条中最高的 `S_high=0.9708`，仍低于该 cutoff；
- 保存的 low-single-phase 集合最低 `S_low=1.0617`；
- Seg3 的 `S_low=0.7729`，低于该 cutoff。

因此，现阶段不能写成：

> “当前模型从 110 万条序列中自动筛选出了 Seg1-Seg6。”

可以准确写成：

> “冻结模型建立了可复现的大规模候选评分流程，并在完全独立的 Fig4c 序列上取得 6/6 一致；Seg1-Seg6 被作为预先存在的 held-out 序列与新候选同表评分。”

当前分层搜索已经在不知道实验标签的前提下实现了“代表性/多样性选择”，但它生成的是与 Seg1-Seg6 相同的六类 interaction-design regimes，而不是六条历史字符串本身。论文中必须始终区分“生成设计类别”“给既有 Seg 序列评分”和“实验验证设计类别”三个层次。

---

## 12. 预测接口

### 12.1 Python

```python
from predict import predict

result = predict("GAGAACGGAAAGTAGTAGAATAC")
```

返回：

```text
sequence
probability
phase
delta_eps
delta_stack
stack_mean
C_ctx
C_markov
uncertainty
selected_model
P_SS
P_WW
physics_probability
grammar_probability
markov_probability
residual_context_probability
```

### 12.2 命令行

在项目根目录运行：

```bash
python3 predict.py GAGAACGGAAAGTAGTAGAATAC
```

注意：

- `probability` 来自 `selected_model`；
- 当前 `selected_model=physics_markov_rf`；
- `markov_probability` 是当前生产概率；`grammar_probability`、`C_ctx` 和 `residual_context_probability` 仍被返回用于研究比较。

### 12.3 不确定性的含义

当前生产模型的不确定性为 5 个内层 Markov RF 对同一序列预测概率的标准差。它反映训练划分敏感性，不是 95% CI，也不是经过校准的实验失败概率。

---

## 13. 交付文件

### 13.1 核心代码

| 文件 | 功能 |
|---|---|
| `scripts/physics.py` | 统一的 Δε、Δstack、stack_mean、PSS、PWW 与 7 通道编码、三联体辅助函数 |
| `scripts/data.py` | 训练/Seg 数据读取和 3-mer 家族分组 |
| `scripts/neural.py` | residual context CNN 与 sequence-only CNN |
| `scripts/markov.py` | 二阶 Markov context 模型拟合与评分 |
| `scripts/pipeline.py` | 嵌套 CV、模型比较、冻结、解释和预测 |
| `scripts/train_context.py` | 完整训练与输出入口 |
| `scripts/design_candidates.py` | 百万随机 + 遗传候选搜索 |
| `scripts/search_representative_candidates.py` | 按训练集占用最高的六个设计单元分层筛选代表候选 |
| `scripts/audit_candidate_enrichment.py` | 冻结搜索后的 GAA/spacing 事后富集审计 |
| `scripts/mechanistic_gate_test.py` | 双驱动力门控与 Seg6 反事实敏感性分析 |
| `scripts/cooperative_sticker.py` | 从 PMF/Brown 参数构建连续物理 sticker 场和多价性描述符 |
| `scripts/cooperative_sticker_test.py` | 多价性、物理状态 grammar、家族 CV 与 Seg 冻结评分 |
| `scripts/cooperative_sticker_audit.py` | 链长消融、固定24 nt、配对家族bootstrap和误差审计 |
| `scripts/predict.py` | 冻结模型预测接口 |
| `scripts/export_pdf.sh` | 用 MathJax 排版公式并同步导出两份 PDF |
| `predict.py` | 项目根目录兼容入口 |

### 13.2 主要输出

| 文件 | 内容 |
|---|---|
| `outputs/model_comparison.csv` | 六种模型、两种 CV 的完整指标和 bootstrap CI |
| `outputs/markov_trimer_scores.csv` | 64 种三联体的条件概率和 log-ratio |
| `outputs/model_selection.json` | 固定采纳判定 |
| `outputs/context_cv_predictions_long.csv` | 每个 repeat/fold 的 OOF 预测 |
| `outputs/context_cv_predictions.csv` | 每条序列聚合后的 OOF 预测 |
| `outputs/training_context_scores.csv` | 训练序列冻结模型分数及 OOF context |
| `outputs/context_correlations.csv` | C_ctx 与现有特征的相关矩阵 |
| `outputs/context_attribution.csv` | 单碱基突变归因 |
| `outputs/trimer_context_summary.csv` | 三聚体窗口敏感性汇总 |
| `outputs/ga_context_comparison.csv` | AGA/CGA/TGA/GAA 预设比较 |
| `outputs/reorder_controls.csv` | 近似保持物理特征的重排对照 |
| `outputs/seg1_seg6_predictions.csv` | Seg1-Seg6 冻结预测 |
| `outputs/seg1_seg6_context_map.csv` | Seg1-Seg6 逐位置 context 敏感性 |
| `outputs/seg6_counterfactual.csv` | Seg6 的 Δstack 与 C_markov 单轴反事实扫描 |
| `outputs/seg6_counterfactual_surface.csv` | Seg6 的 Δstack × C_markov 二维决策表面 |
| `outputs/candidate_scores.csv` | 10,006 条最终候选/对照/held-out 评分 |
| `outputs/candidate_pool_randomized.csv` | 将 10,000 条生成候选与 6 条 Fig4C 验证锚点按固定种子混合后的随机池 |
| `outputs/preexisting_fig4c_random_pool_draw.csv` | 从混合随机池中按 `pool_random_rank` 抽出的六条 Fig4C 记录 |
| `outputs/design_cell_occupancy.csv` | 九个设计单元的训练集占用和前六格选择证据 |
| `outputs/seg1_seg6_design_rationale.csv` | 冻结后 Seg1-Seg6 到六个训练支持单元的映射 |
| `outputs/representative_candidate_pool.csv` | 六个设计单元各 200 条，共 1,200 条代表候选池 |
| `outputs/representative_candidates.csv` | 从 110 万条候选中分层筛选的六条模型生成代表序列 |
| `outputs/candidate_posthoc_enrichment_summary.csv` | GAA/spacing 相对均匀随机参考的事后审计 |
| `outputs/candidate_posthoc_gaa_count_distribution.csv` | 各候选组的 GAA 计数分布 |
| `outputs/candidate_posthoc_spacing_distribution.csv` | 各候选组的 GAA 起点间隔分布 |
| `outputs/mechanistic_gate_model_comparison.csv` | 物理门控候选与冻结模型比较 |
| `outputs/mechanistic_gate_selection.json` | 门控模型不进入生产的固定判定 |
| `outputs/physics_rocket_cv_predictions_long.csv` | Physics-ROCKET 每个 repeat/fold 的 OOF 预测 |
| `outputs/physics_rocket_cv_predictions.csv` | Physics-ROCKET 每条训练序列的聚合 OOF 预测 |
| `outputs/physics_rocket_model_comparison.csv` | 固定多尺度物理卷积与 Markov 基线的比较 |
| `outputs/physics_rocket_seg_predictions.csv` | Physics-ROCKET 及其组合模型对 Seg1-Seg6 的冻结评分 |
| `outputs/physics_rocket_motif_probe.csv` | 物理卷积对受控局部三联体的无标签响应探针 |
| `outputs/physics_rocket_gap_probe.csv` | 物理卷积对受控双 GAA 间距的无标签响应探针 |
| `outputs/physics_rocket_selection.json` | Physics-ROCKET 不进入生产模型的预设判定记录 |
| `outputs/cooperative_model_comparison.csv` | 连续多价性和物理状态 grammar 的统一 CV 比较 |
| `outputs/cooperative_length_model_comparison.csv` | 显式长度、强度量和广延量的消融比较 |
| `outputs/cooperative_fixed_length_24_model_comparison.csv` | 55条24 nt序列的固定长度家族 CV |
| `outputs/cooperative_chain_length_oof_predictions.csv` | 整族留出的 `[TTAGAA]n` OOF 概率 |
| `outputs/cooperative_paired_family_bootstrap.csv` | 以序列家族为单位的模型差异置信区间 |
| `outputs/cooperative_family_influence.csv` | 逐家族删除后的指标增益 |
| `outputs/cooperative_misclassification_audit.csv` | 三物理、Markov和探索性物理模型的共同/差异错误 |
| `outputs/cooperative_selection.json` | 物理候选的选择规则与探索性最佳模型记录 |
| `viz/roc_curve.csv` | ROC 曲线及 bootstrap 置信带数据 |
| `viz/roc_curve.png` | 蓝色 ROC、阴影 95% CI、红色随机基线 |

### 13.3 可复现命令

```bash
python3 -m py_compile model_project/scripts/*.py predict.py

PYTHONPATH=model_project \
python3 -m pytest model_project/tests -q

PYTHONPATH=model_project \
python3 -m scripts.train_context --repeats 5 --bootstrap 2000

PYTHONPATH=model_project \
python3 -m scripts.design_candidates \
  --random-count 1000000 \
  --batch-size 10000 \
  --retain-each 5000 \
  --ga-generations 10 \
  --ga-children 10000

PYTHONPATH=model_project \
python3 -m scripts.search_representative_candidates \
  --random-count 1000000 \
  --batch-size 10000 \
  --ga-generations 10 \
  --ga-children 10000 \
  --pool-per-cell 200

PYTHONPATH=model_project \
python3 -m scripts.audit_candidate_enrichment \
  --random-reference 100000 \
  --bootstrap 2000

PYTHONPATH=model_project \
python3 -m scripts.plot_roc

PYTHONPATH=model_project \
python3 -m scripts.physics_rocket_test --repeats 5 --bootstrap 2000

PYTHONPATH=model_project \
python3 -m scripts.cooperative_sticker_test --repeats 5 --bootstrap 2000

PYTHONPATH=model_project \
python3 -m scripts.cooperative_sticker_audit --repeats 5 --bootstrap 2000

bash model_project/scripts/export_pdf.sh
```

---

## 14. 当前可以给老师的结论

### 14.1 数据直接支持

1. 固定训练集含 86 条非沉淀序列，Seg1-Seg6 完全隔离。
2. 三物理特征 RF 在普通重复 CV 中达到 82.56% Accuracy、0.886 ROC-AUC。
3. Residual context 模型在普通 CV 中达到 83.72% Accuracy、83.36% Balanced Accuracy，但家族分组 CV 不稳定。
4. 二阶 Markov 模型在家族分组 CV 中达到当前最高 Accuracy（83.72%）、Balanced Accuracy（83.36%）和 ROC-AUC（0.8669）。
5. 按 grouped-CV 选择规则，冻结生产模型切换为 `physics_markov_rf`。
6. 冻结 Markov RF 对 Seg1-Seg6 为 6/6 一致；Grammar 对照模型为 5/6。
7. Seg1-Seg6 仍是独立外部观察，不能用于反向调参。
8. 已完成 110 万次候选生成评分，并输出 5,000 高分候选与 5,000 低分对照。
9. 六个代表设计单元由训练集占用数量客观选出；Seg1-Seg6 在冻结后恰好一一覆盖这六格。
10. 候选生成不含 GAA 或间隔先验，`GAA_count` 和 spacing 只用于 post-hoc 审计。
11. 高核壳候选没有相对均匀随机池显著富集 GAA；低分单相候选则完全排除了 GAA。
12. Seg6 的反事实扫描显示其处于 `Δstack × C_markov` 的复杂边界附近，不能归因于单一阈值。
13. 固定 Physics-ROCKET 多尺度物理卷积没有通过预先设定的采纳规则，不能替换当前二阶 Markov context。
14. 连续物理多价性相对三物理特征基线提高家族分组 Balanced Accuracy 2.78个百分点、ROC-AUC 1.53个百分点。
15. 多价性加物理状态 Markov 达到探索性最高 Balanced Accuracy 84.64%，但相对冻结 nucleotide Markov 只提高1.28个百分点，未达到替换门槛。
16. 仅用链长的家族分组 Balanced Accuracy 为49.95%；显式把链长加入现有物理量没有继续提高分类准确率。
17. 在55条全部为24 nt的固定长度子集中，探索性组合仍达到83.60% Accuracy和83.60% Balanced Accuracy，分类能力不能由链长差异单独解释。

### 14.2 合理但尚未证实的解释

1. `Δε`、`Δstack` 和 `stack_mean` 提供了有用的物理归纳偏置。
2. 局部三联体排列包含可泛化的额外统计信息，但 `C_markov` 仍是标签条件统计量，不是真实三聚体自由能。
3. Seg6 是高 `Δε`、中性 `C_markov` 的边界案例；其 0.4877 概率对 RF 的局部分段边界敏感。
4. GAA 类局部 context 可能有助于避开极低分区域，但当前数据不支持“GAA 越多越容易核壳”或固定最优间隔。
5. 链长通过总相互作用和有效多价性自然进入模型；这与“链长本身是独立决定变量”不是同一个结论。
6. sticker 强度、多价性和物理状态排列共同构成了一个与 sticker-spacer 相容的三层描述，但反例说明它还不是充分机制。

### 14.3 目前不能声称

1. 不能声称 CNN 学到了真实三聚体自由能。
2. 不能声称 PSS/PWW 是已被实验验证的普适 polymer grammar。
3. 不能声称 Seg1-Seg6 由当前候选搜索自动发现。
4. 不能因为 Seg6 结果事后修改阈值、特征或采纳标准。
5. 不能把 6/6 当作稳定的独立测试准确率。
6. 不能声称当前模型已经学到长程 GAA spacing，或把代表候选中的 GAA 事后出现解释成训练约束。
7. 不能声称模型历史上生成了 Seg1-Seg6 的精确字符串；它生成的是对应的六类设计单元。
8. 不能把 `Δε`、`Δstack` 或 `sticker_total` 的长度相关性直接解释为真实整链自由能的严格线性增长。
9. 不能声称物理状态 Markov 是无标签的动力学模型；状态划分不使用标签，但类别条件转移概率仍由训练标签估计。

## 15. Physics-ROCKET 多尺度 Context 实验

### 15.1 为什么做这个实验

当前 `C_markov` 能表示局部三联体的标签条件统计，但它并不是三聚体自由能，也没有直接描述跨多个位置的物理场排列。为检验“PMF/Brown 局部作用场本身是否包含可学习的多尺度排列信息”，新增了一个固定的 Physics-ROCKET 实验。

它不是把原始 DNA 字符交给黑箱模型，而是对每条序列的三个局部物理通道做固定随机卷积：

1. 位点级 `Δε_base`，表示 PLL 对 RNA/DNA 的局部偏好；
2. outgoing dimer 的 `|ΔG_DNA|`，表示局部 DNA 堆积强度；
3. `ΔG_RNA - ΔG_DNA`，表示 RNA-DNA 堆积差。

每个固定卷积核使用长度 `3、5、7、9` 和 dilation `1、2、3、4` 的预设组合，输出 positive-proportion、最大响应和平均响应。卷积核随机种子为 `17031`，共 256 个核，因此 embedding 为 768 维。随机核在读取标签前固定；卷积阈值和通道标准化只在各个外层训练折内、使用训练序列估计。

### 15.2 无泄露比较

比较使用与生产模型相同的 `5-fold × 5 repeats` 普通分层 CV 和三聚体频率余弦相似度 `≥0.90` 的家族分组 CV。训练集仍为 86 条非沉淀序列，Seg1-Seg6 没有参与任何特征、模型或阈值选择。

| 模型 | family-grouped Balanced Accuracy | family-grouped ROC-AUC | 是否采纳 |
|---|---:|---:|---|
| `physics_markov_rf` | **83.36%** | **0.8669** | 当前生产模型 |
| `physics_markov_rocket_context_rf` | 80.80% | 0.8494 | 否 |
| `physics_rocket_context_rf` | 77.17% | 0.8336 | 否 |
| `physics_markov_rocket_rf` | 64.38% | 0.6830 | 否 |
| `physics_rocket_rf` | 64.59% | 0.6841 | 否 |

预先设定的采纳规则是：候选模型的 grouped Balanced Accuracy 或 ROC-AUC 至少提高 2 个百分点，且另一指标不能下降。Physics-ROCKET 两项指标均下降，因此不进入生产流程。直接把 768 维 embedding 输入 RF 的表现尤其差，说明在 86 条样本上高维序列表示容易过拟合；先压缩成标量 `C_rocket` 后再输入 RF 虽然比直接 embedding 稳定，但仍未超过 Markov。

### 15.3 对 Seg1-Seg6 的冻结评分

在模型和规则冻结后，Physics-ROCKET 组合模型对 Seg1-Seg6 的结果为：

| 序列 | 实验标签 | `physics_markov_rf` | `physics_markov_rocket_context_rf` |
|---|---|---:|---:|
| Seg1 | Yes | 0.6846 | 0.5438 |
| Seg2 | Yes | 0.9824 | 0.9667 |
| Seg3 | No | 0.1218 | 0.2111 |
| Seg4 | Yes | 0.7525 | 0.7230 |
| Seg5 | Yes | 0.9945 | 0.9002 |
| Seg6 | No | 0.5700 | 0.6481 |

组合模型仍将 Seg6 判为核壳，因此不能用它改善 Seg6，也不能据此事后修改特征或阈值。这个结果同时说明：当前实验没有证明“多尺度物理卷积能够学习到 Seg6 所需的长程间隔规律”。

### 15.4 目前能得到的科学结论

- 局部 PMF/Brown 物理通道包含一定的序列排列信息，但在当前样本规模下，固定随机卷积不能稳定转化为比二阶 Markov 更好的分类信息。
- 直接使用高维 embedding 不适合当前 86 条数据；标量压缩减少了过拟合，但也没有产生足够的新增信息。
- 现阶段可以较谨慎地说模型学习到了局部 context；不能说模型已经学习到了长程 GAA spacing。
- `physics_markov_rf` 仍是冻结生产模型；Physics-ROCKET 作为可复现的负结果和后续表征基线保留，不进入候选排序主流程。

---

## 16. 仅用物理量恢复 Sticker-Spacer 规律的系统检验

### 16.1 物理问题

这一轮不把 `GAA_count`、motif gap、碱基比例、原始三聚体计数或 `seq_length` 输入模型，而是检验以下链条是否能从文献物理参数中自然出现：

```text
局部异型作用 H
        +
局部同型堆叠支持 B
        ↓
连续物理 sticker 场 s_i
        ↓
总作用、多价性、接触与物理状态排列
        ↓
核壳 / 单相
```

这里使用：

```text
H(base) = [epsilon_DNA(base) - epsilon_RNA(base)] / 2

B(dimer) =
sqrt[
  |deltaG_DNA(dimer)| / max|deltaG_DNA|
  x
  max(deltaG_DNA - deltaG_RNA, 0) / max(favorable contrast)
]

s_i = [H_i / H_max] x sqrt[B_(i-1,i) x B_(i,i+1)]
```

`s_i` 是位点中心的 AND 型定义：中间位点既需要较强的 PLL-RNA/DNA 差异，也需要左右两个二聚体同时提供有利同型堆叠支持。碱基身份只用于查固定 PMF/Brown 参数；模型不接收 A、C、G、T 名称。

### 16.2 连续多价性描述符

| 描述符 | 定义概要 | 是否随长度累计 | 物理解释 |
|---|---|---|---|
| `sticker_total` | `sum(s_i)` | 是 | 整条链的局部 sticker 总量 |
| `sticker_power` | `sum(s_i^1.5)` | 是 | 强局部作用的超线性贡献 |
| `adjacent_cooperation` | `sum(s_i s_(i+1))` | 是 | 相邻高作用区协同 |
| `pair_contact` | `sum(s_i s_j |i-j|^-1.5)` | 是 | 理想链轮廓距离加权接触 |
| `effective_sticker_count` | `(sum s_i)^2 / sum(s_i^2)` | 是 | 有效可用 sticker 数或多价性 |
| `contact_per_sticker` | `pair_contact / sticker_total` | 归一化 | 单位 sticker 的接触能力 |
| `contact_enrichment` | 实际接触 / 随机重排期望 | 归一化 | 排列是否提高接触 |

最终多价性候选只使用：

```text
Δε + Δstack + stack_mean
+ effective_sticker_count
+ contact_per_sticker
+ contact_enrichment
```

这样同时保留“总量”和“单位局部作用/排列效率”，避免只把长链等同于核壳。

### 16.3 物理状态 Grammar

16种二聚体先依据三个无标签物理量聚类为3种状态：

```text
二聚体平均异型场
DNA堆叠强度
RNA-DNA堆叠差
```

随后在每个训练折内拟合类别条件的一阶状态转移，并计算每次转移的平均 log-likelihood ratio：

```text
C_physical_state =
mean log[
  P(state_next | state_current, core-shell)
  /
  P(state_next | state_current, single-phase)
]
```

因此，这一层学习的是“高、中、低物理作用状态怎样排列”，而不是直接学习 `GAA` 字符。状态映射完全由物理参数决定，但转移偏好仍使用训练标签，所以应称为**物理状态上的监督式 grammar**。

### 16.4 链长是否被忽略

没有把 `seq_length` 直接输入模型，但链长通过广延物理量进入：

- `Δε` 对全部 `N` 个碱基求和；
- `Δstack` 对全部 `N-1` 个二聚体求和；
- `sticker_total`、`sticker_power`、`pair_contact` 和 `effective_sticker_count` 随有效作用位点增加；
- `stack_mean`、`contact_per_sticker`、`contact_enrichment` 和 Markov 平均分数是归一化强度或排列量。

家族分组长度消融结果为：

| 审计模型 | Balanced Accuracy | ROC-AUC | 解释 |
|---|---:|---:|---|
| 仅 `seq_length` | 49.95% | 0.4070 | 链长本身几乎无分类力 |
| 每碱基/每二聚体强度 | 78.89% | 0.8674 | 去除总量后仍有物理信号 |
| 当前三物理广延模型 | 80.80% | 0.8647 | 总作用量增加分类信息 |
| 三物理量 + 显式长度 | 82.08% | 0.8505 | Accuracy略变，但排序能力下降 |
| 物理量 + 多价性 | 83.58% | 0.8800 | 当前最佳ROC-AUC |
| 物理量 + 多价性 + 显式长度 | 83.58% | 0.8734 | 显式长度没有额外收益 |

训练集86条中有55条恰好为24 nt。仅在这55条固定长度序列内进行家族分组CV：

| 模型 | Accuracy | Balanced Accuracy | ROC-AUC |
|---|---:|---:|---:|
| 三物理特征 | 78.18% | 78.04% | 0.8122 |
| 物理量 + 多价性 | 78.18% | 78.11% | 0.8135 |
| **物理量 + 多价性 + 物理状态 grammar** | **83.64%** | **83.60%** | **0.8161** |

这证明模型并非只依靠“长链更容易核壳”。但当前特征仍只近似作用位点累积，没有显式描述真实链构象熵、平移熵、浓度或缠结效应。

### 16.5 `[TTAGAA]n` 的盲家族预测

`[TTAGAA]1、2、4、8、16` 被归为同一序列家族，因此家族分组CV会把整组同时留出。模型没有在训练折中看见该重复模板，得到：

| 序列 | 长度 | 实验 | Physics RF | Physics + multivalency | + physical-state grammar |
|---|---:|---|---:|---:|---:|
| `[TTAGAA]1` | 6 | Single | 0.121 | 0.196 | 0.274 |
| `[TTAGAA]2` | 12 | Single | 0.119 | 0.228 | 0.203 |
| `[TTAGAA]4` | 24 | Core-shell | 0.600 | 0.646 | 0.570 |
| `[TTAGAA]8` | 48 | Core-shell | 0.524 | 0.654 | 0.690 |
| `[TTAGAA]16` | 96 | Core-shell | 0.855 | 0.800 | 0.814 |

这个系列是目前最直接的证据：相同局部单元从1-2次重复增加到4次以上时，累计作用和有效多价性跨过分类边界，模型在整族留出的情况下恢复了实验中的 Single-to-Core-shell 转换。

### 16.6 代表序列与反例

支持 sticker-spacer 解释的同长度对照包括：

- `[AAG]8`、`[AGA]8`：高 `sticker_total` 和 `pair_contact`，实验为核壳；
- `[AAT]8`、`[ATA]8`、`[TAA]8`：物理 sticker 接近零，实验为单相；
- `[AAC]8`、`[ACA]8`、`[CAA]8`：处于中间作用区，但仍为单相；
- `[GAA]8`：作用很强但实验为沉淀，说明“越强越核壳”不成立。

同时存在不能被单调 sticker 强度解释的反例：

- `[CAGAA]5`、`[TGCGAA]4`、`[CGAGAA]4`、`[AGCGAA]4`：物理作用和多价性高，但实验为单相；
- `[TCTGAA]4`、`[TCGAA]5`、`[TACGAA]4`、`[CTAGAA]4`：物理作用较低，却实验为核壳。

这些反例说明，物理 sticker 数量和强度是重要变量，但不足以单独决定相态。局部 context、DNA-RNA交叉作用、结构可及性或当前参数表未包含的高阶相互作用仍可能参与。

### 16.7 模型比较与稳定性边界

| 模型 | family-grouped Balanced Accuracy | ROC-AUC |
|---|---:|---:|
| 三物理特征 | 80.80% | 0.8647 |
| 冻结 nucleotide Markov | 83.36% | 0.8669 |
| 物理量 + 多价性 | 83.58% | **0.8800** |
| 物理量 + 全部7个 sticker 描述符 | 83.80% | 0.8674 |
| **物理量 + 多价性 + 物理状态 grammar** | **84.64%** | 0.8762 |

家族为单位的配对bootstrap显示：

| 候选相对基线 | ΔBalanced Accuracy | 95% CI | ΔROC-AUC | 95% CI |
|---|---:|---:|---:|---:|
| 组合模型 vs 三物理特征 | +3.85个百分点 | -2.44至+10.82 | +0.0115 | -0.0202至+0.0501 |
| 组合模型 vs nucleotide Markov | +1.28个百分点 | -3.92至+6.48 | +0.0093 | -0.0249至+0.0518 |
| 组合模型 vs 多价性 | +1.06个百分点 | 0至+3.33 | -0.0038 | -0.0180至+0.0076 |

置信区间均跨过零；组合模型的最高点估计还不能视为统计上稳定的提升。逐家族删除后，组合模型相对三物理基线的 Balanced Accuracy 增益仍为+2.63至+5.26个百分点，说明提升不是由某一个家族单独造成；但相对 nucleotide Markov 的优势可降为零。

### 16.8 当前机制结论

当前证据支持一个三层、但非充分的机制：

```text
Layer 1  全局作用强度
         Δε + Δstack + stack_mean

Layer 2  有效 sticker 多价性
         effective count + contact efficiency

Layer 3  物理状态排列 grammar
         C_physical_state
```

仅凭物理参数，模型能够恢复 `[TTAGAA]n` 的长度阈值，并在固定24 nt序列中保持分类能力。因此，Guo 的 sticker-spacer 规律可以在相当程度上从异型作用、同型作用和多价性协同中自然出现。反例和bootstrap不确定性同时表明：目前不能声称这三层已经构成完整相行为定律，也不能据此替换冻结生产模型。

关键可复现输出：

```text
outputs/cooperative_dimer_physics.csv
outputs/cooperative_sequence_features.csv
outputs/cooperative_chain_length_series.csv
outputs/cooperative_chain_length_oof_predictions.csv
outputs/cooperative_length_model_comparison.csv
outputs/cooperative_fixed_length_24_model_comparison.csv
outputs/cooperative_model_comparison.csv
outputs/cooperative_paired_family_bootstrap.csv
outputs/cooperative_family_influence.csv
outputs/cooperative_misclassification_audit.csv
outputs/cooperative_selection.json
```

---

## 17. 下一步实验优先级

1. 从六个设计单元候选池中选择成对序列，尽量保持 `Δε、Δstack、stack_mean` 接近，只改变 `C_markov`，直接检验局部 context 是否真实影响相态。
2. 对 Seg6 邻域候选做模型一致性筛选：同时报告 Physics、Grammar、Markov、Residual CNN 的概率和不确定性，不以单模型边界值作为唯一设计依据。
3. 将“局部 context”与“长程 spacing”分开：当前生产模型只声称前者；spacing 继续作为未通过 grouped-CV 门槛的研究性候选。
4. 在任何下一轮模型比较前预先冻结特征、CV 分组和采纳规则，Seg1-Seg6 继续保持完全 held-out。

---

## 参考参数来源

1. Guo et al. SEGREGamer manuscript and supplementary sequence/phase data.
2. Brown, R. F., Andrews, C. T., & Elcock, A. H. (2015). Stacking free energies of DNA and RNA nucleoside pairs and dinucleoside monophosphates. *Journal of Chemical Theory and Computation*, 11, 2315-2328.

---

## 18. 盲候选搜索与链长纳入设计区域

### 18.1 目标与边界

为检验“模型是否能够从序列空间产生 Seg1-Seg6 所代表的设计区域”，新增了一个与 Fig4c 解耦的盲搜索流程。搜索阶段只读取：

- `sequences_data_fig1_fig4b.csv` 中的86条非沉淀训练序列；
- 已冻结的 `physics_markov_rf` 模型 bundle；
- 训练集自身的长度经验分布。

搜索脚本不读取 `sequences_data_fig4c.csv`，不读取 Seg1-Seg6 的序列或标签，也不使用 `GAA_count`、gap 或任何 Fig4c 信息进行生成、聚类或选择。Seg1-Seg6 只在搜索完成后由独立审计脚本读取。

### 18.2 长度采样规则

候选长度不再人为限定为21-25 nt，而是从86条训练序列的经验分布中抽样：

| 长度 | 6 | 12 | 18 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 48 | 66 | 96 | 120 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 训练条数 | 1 | 1 | 2 | 1 | 3 | 3 | 1 | 55 | 11 | 1 | 1 | 1 | 2 | 1 | 2 |

因此，候选长度范围6-120 nt，长度分布由训练数据决定，不使用Seg1-Seg6的长度，也不使用沉淀序列的长度。变异和交叉操作只在同长度序列之间进行，从而保持这一经验长度分布的设计边界。

### 18.3 三个无标签物理设计区域

训练集每条序列计算：

```text
Δε、Δstack、stack_mean、N
```

随后对四维向量进行无标签聚类。`N`被作为独立变量纳入，因为链长改变累计PLL作用、累计堆叠贡献以及潜在接触机会；但长度不能替代三个作用力特征。

为避免少数 66–120 nt 长链和极端累计 `Δstack` 把 KMeans 变成“主体样本 + 两个离群点簇”，先在训练集内部比较以下变换：当前 `log1p(N)`、10% winsorization、15% winsorization，以及长度权重1.25的敏感性方案。候选序列只复用最终冻结的训练边界，不能重新计算边界。

方案选择完全不使用相态标签和 Seg1-Seg6，预先固定规则为：

1. 每个簇至少有10条训练序列，且三簇归一化熵至少为0.85；
2. 在满足支持要求的方案中优先最大化200次训练集bootstrap KMeans的 ARI 稳定性；
3. 稳定性在最佳值的1%以内时，选择变换最少的方案：更低的 winsorization 优先，长度权重更接近1.0优先。

最终冻结方案为：

```text
训练集内15% winsorization
长度坐标 log1p(N)
长度权重 = 1.0
KMeans: 3 clusters, n_init=100, random_state=20260713
```

当前实现文件：

```text
scripts/blind_design_search.py
scripts/compare_blind_cluster_schemes.py
scripts/audit_blind_seg_recovery.py
```

训练集内部方案比较结果位于：

```text
outputs/blind_cluster_scheme_comparison.csv
outputs/blind_cluster_scheme_selection.csv
```

最终冻结方案在训练集上得到的设计簇为：

| 设计簇 | 训练条数 | 平均长度 | 平均Δε | 平均Δstack | 平均stack_mean |
|---:|---:|---:|---:|---:|---:|
| 0 | 33 | 23.33 | 10.18 | -14.18 | 1.010 |
| 1 | 36 | 22.97 | 7.19 | -6.55 | 0.770 |
| 2 | 17 | 46.65 | 17.61 | -15.46 | 0.901 |

簇2的均值长度较高，是因为其中保留了少数长链尾部；其截尾后的聚类中心约为 `N=25`，因此它不是一个仅由原始120 nt单位距离制造的离群簇。三个簇可作训练集支持下的三类物理设计区域：高 `Δε`/较强负 `Δstack`/高 `stack_mean` 区域（簇0）、较弱相互作用区（簇1），以及高累计作用与长链尾部共同构成的区域（簇2）。这些是无标签物理区域，不应直接命名为某一条 Seg。

因此，聚类规则在读取 Seg1-Seg6 之前已经冻结，后续搜索和审计均复用该规则。

### 18.4 候选生成与审计结果

完整搜索参数：

```text
随机候选：1,000,000
遗传细化：10代 × 20,000条
每簇保留：500条
随机种子：20260713
```

候选库与六条代表序列均由训练信息盲选：

```text
outputs/blind_candidate_pool.csv
outputs/blind_representatives.csv
outputs/blind_design_training_clusters.csv
outputs/blind_design_cluster_centers.csv
```

搜索完成后对Seg1-Seg6进行独立审计：六条原始字符串在本次百万级候选库中均未被精确回收。它们按冻结物理区域的后验映射为：Seg1、Seg2、Seg4、Seg5→簇0；Seg3→簇1；Seg6→簇2。这个映射只是在搜索结束后的审计，未参与聚类、生成、代表序列选择或参数确定。

六条序列的冻结模型概率仍为：

| 序列 | 物理簇 | `P(core-shell)` |
|---|---:|---:|
| Seg1 | 0 | 0.5601 |
| Seg2 | 0 | 0.9824 |
| Seg3 | 1 | 0.1218 |
| Seg4 | 0 | 0.7525 |
| Seg5 | 0 | 0.9957 |
| Seg6 | 2 | 0.4877 |

审计输出：

```text
outputs/blind_seg_recovery_audit.csv
```

候选库只保存每个簇按代表性评分排序后的前500条，因此审计表中的 `candidate_rank_within_stored_cluster_pool_lower_bound=501` 只表示“未进入存储的前500条子集”，不是完整1,200,000条搜索轨迹中的真实名次。审计表明确记录了这一点。

审计表同时给出每条 Seg 在其物理簇内的最近存储候选及标准化物理距离。这一列只用于判断是否存在相近的物理设计，不等同于字符串回收，也不等同于模型使用了 Seg 的实验标签。

这说明“从1,000,000条随机/遗传候选中精确命中一条指定的20余nt字符串”不能被默认视为可实现目标。若不把 Seg 字符串作为搜索种子或标签，精确回收概率通常极低；因此，当前结果支持的是：模型从训练数据定义的物理空间产生了可解释的候选设计区域，并可在搜索结束后将外部 Seg 映射回这些区域；不能声称模型已经从`4^N`空间精确重建了 Seg1-Seg6。

### 18.5 当前结论

1. `N`可以纳入设计区域，但必须使用稳健、训练集内冻结的尺度处理。
2. 候选长度可以严格由86条非沉淀训练数据的经验分布决定，不需要人为规定21-25 nt。
3. 稳健聚类消除了“81+3+2”的离群簇问题，得到三个有训练支持的物理设计区域。
4. Seg1-Seg6在盲搜索后落入三个区域，但这属于独立审计结果，不能反向定义区域。
5. 精确回收Seg1-Seg6必须作为可检验结果，而不是设计前提；未命中时应报告未命中，不能通过后验注入、阈值修改或标签调参补齐。

### 18.6 Seg1-Seg6的成对设计分类

当前三维物理特征与链长的无标签聚类得到的是 `4+1+1` 的映射，而不是六条序列各自对应一个天然类别。因此，Seg1-Seg6不应被描述为六个独立聚类，也不应为了得到 `2+2+2` 而事后修改KMeans的簇数或边界。

更合理的实验叙事是：将六条外部验证序列组织成三个成对的相互作用设计类。每一对序列承担一个明确的比较任务；实验标签只用于模型冻结后的解释和验证，不参与训练、聚类、候选生成、特征选择或阈值确定。

| 设计类 | 序列 | 设计含义 | 主要验证问题 |
|---|---|---|---|
| 高堆积匹配对 | Seg2、Seg5 | 整体物理作用接近，长度相同，平均DNA堆积能力接近 | 当 `Delta epsilon`、`Delta stack` 和 `stack_mean` 近似相同时，局部排列是否仍会影响相态 |
| 高作用力平衡对 | Seg1、Seg4 | 均位于高作用物理区域，但同型堆积强度和平均堆积能力不同 | 更强的同型堆积是否必然提高核壳倾向，还是需要与异型作用保持平衡 |
| 单相挑战对 | Seg3、Seg6 | 从低物理作用的明显单相，跨越到高物理作用但仍为单相的困难样本 | 整体作用力之外，局部context、排列和链长是否能够修正核壳倾向 |

#### 18.6.1 Seg3：低物理作用的明显单相参照

Seg3的整体作用力特征明显偏弱：

| 特征 | 数值 |
|---|---:|
| `Delta epsilon` | 7.491 |
| `Delta stack` | -8.310 |
| `stack_mean` | 0.877 |
| 序列长度 | 21 |
| 冻结模型概率 | 0.1218 |

Seg3的物理量和实验相态方向一致：较低的异型作用、较弱的堆积竞争以及较短的链长共同使其更接近单相区域。因此，Seg3可以作为一个“容易判断的单相参照”，用于确认模型是否能够识别低作用力区域。

#### 18.6.2 Seg6：高物理作用但仍为单相的困难负样本

Seg6具有与核壳候选相似的整体物理特征：

| 特征 | 数值 |
|---|---:|
| `Delta epsilon` | 10.519 |
| `Delta stack` | -10.530 |
| `stack_mean` | 0.967 |
| 序列长度 | 25 |
| 冻结模型概率 | 0.4877 |

但Seg6的实验相态仍为单相。这形成了一个重要的物理矛盾：

```text
整体物理量：偏向核壳
实验相态：单相
```

因此，Seg6不是一个普通的低分单相样本，而是一个 `high-physics hard negative`，即“具有较强整体作用力特征、但实际仍为单相的困难负样本”。

其冻结模型概率为 `0.4877`，与默认分类阈值 `0.50` 的差值只有 `0.0123`。这说明Seg6位于当前模型的决策边界附近：模型无法仅凭现有的全局物理标量稳定地区分它与核壳序列。

Seg6因此可以检验以下假设：

1. 较高的 `Delta epsilon` 和较负的 `Delta stack` 可能是核壳形成的必要倾向，但不是充分条件；
2. 更长的序列不一定自动提高核壳概率，额外长度可能引入弱连接、无效间隔或不利的局部排列；
3. `stack_mean`只描述平均堆积能力，不能说明高作用片段是否形成有效的连续网络；
4. 局部序列context可能抵消全局平均作用力，使高物理作用序列仍然保持单相。

因此，Seg3与Seg6组成的不是两个相似的物理样本，而是一条从“明显单相”到“高物理作用单相”的挑战轴：

```text
Seg3：低物理作用，明显单相
                 |
                 | 作用力增强，但相态仍未转为核壳
                 v
Seg6：高物理作用，接近决策边界但仍为单相
```

#### 18.6.3 三组成对设计的整体逻辑

三组成对序列分别对应三个不同问题：

```text
Seg2-Seg5：整体物理量接近时，排列是否产生差异？
Seg1-Seg4：异型作用与同型堆积如何平衡？
Seg3-Seg6：高整体作用力为何仍可能不能形成核壳？
```

这种分类的重点不是声称六条序列来自六个天然聚类，而是把Fig4c解释为三个问题导向的验证单元：

> 六条外部序列覆盖了匹配物理量、堆积平衡和高物理作用困难负样本三类设计情景。Seg3与Seg6尤其重要，因为它们展示了从低物理作用明显单相到高物理作用仍为单相的对照关系，能够直接检验模型是否把“作用力强”错误地等同于“必然核壳”。

---

## 19. GAA-like interaction code 与 linker spacing 物理模型

### 19.1 建模目的

Guo 的设计逻辑可以概括为两个需要同时满足的条件：

```text
局部 GAA-like interaction code
        ↓
提高 DNA/RNA 异型分离驱动力

A-rich / weak-interaction linker
        ↓
避免高作用位点连续过度聚集
维持液态网络并支持核壳形成
```

本轮把这两个概念转换为两个**不直接读取 GAA、A 计数或 motif 间隔**的连续物理描述符：

```text
C_interaction：局部物理作用码的总强度
C_spacing：物理 sticker 之间 linker 与短程聚集的平衡
```

这两个量的作用不是取代实验标签，也不是人为给 GAA 加分，而是检验：GAA-like 局部行为能否从 PMF 和 Brown 堆积参数自然出现。

### 19.2 C_interaction：GAA-like 局部作用码

对于序列中的内部位置 `i`，先定义三个文献参数产生的局部量：

```text
H_i = [epsilon_DNA(base_i) - epsilon_RNA(base_i)] / 2

B_(i-1,i) = favorable homotypic stacking support
B_(i,i+1) = favorable homotypic stacking support
```

其中 `B` 同时考虑：

1. DNA 堆积自由能的有利强度；
2. RNA 相对于 DNA 的局部堆积差；
3. 已冻结的同碱基连续跑段 1.50 加成。

局部 sticker support 定义为：

```text
s_i = [H_i / H_max] * sqrt[B_(i-1,i) * B_(i,i+1)]
```

这是一条 AND 型规则：一个位置只有在 PLL 异型作用和左右相邻同型堆叠都支持时，才会形成高局部作用码。随后使用软阈值把 `s_i` 转为连续 sticker 概率 `p_i`，并使用超线性指数 1.5 累积：

```text
C_interaction = sum_i p_i^1.5
```

这里的 1.5 不是 GAA 特异参数，而是表示多个局部有利作用可以产生协同放大；它保留链长和作用位点数量，因而没有除以 `seq_length`。

因此，模型中出现的不是“GAA 字符奖励”，而是：当一个局部环境同时提供较高的 PLL 异型差异、较有利的前后堆叠和连续支持时，它会自然形成较高的 `C_interaction`。GAA 可以在这一物理组合下表现为一种常见的局部 interaction code，但不能据此声称所有 GAA 都具有相同作用。

### 19.3 C_spacing：linker 与短程聚集的竞争

把内部位置的物理作用转换为 `p_i` 后，使用理想链/Rouse 接触核：

```text
K(s) = s^(-3/2)
```

其中 `s` 是两个局部 sticker 位点沿链的间隔。模型计算两类量：

```text
short_range_contact
    = sum[p_i * p_j * K(j-i)]       for j-i <= 3

linker_buffer
    = contact-weighted mean[1 - p_k]
      for sticker endpoints separated by 4-8 positions
```

最终研究性 spacing 分数为：

```text
C_spacing = linker_buffer - short_range_contact_fraction
```

物理解释是：

- 端点之间存在较弱局部作用时，`1-p_k` 较高，表示有 linker 缓冲；
- 高作用位点过于靠近时，短程接触项增大，表示可能形成过度聚集；
- `C_spacing` 不是 A 数量，也不是 GAA 间隔的直接统计。

因此，A-rich linker 只能作为一种**可能的序列表现**：如果 A-rich 区域对应较弱的局部物理 support，它会提高 linker buffer；如果 A-rich 区域仍然产生较强的端点或堆叠，它不一定被模型视为 linker。

### 19.4 严格模型比较

新增实现位于：

```text
scripts/interaction_spacing.py
scripts/interaction_spacing_model.py
tests/test_interaction_spacing.py
```

训练仍固定为 `sequences_data_fig1_fig4b.csv` 的 86 条非沉淀序列；Seg1-Seg6 只在模型冻结后评分。固定 RF 参数为 300 棵树、`max_depth=5`、类别平衡和阈值 0.50。

5 repeats 的家族分组 CV 结果如下：

| 模型 | Accuracy | Balanced Accuracy | F1 | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Physics RF | 81.40% | 80.80% | 0.8367 | 0.8647 | 0.8247 | 0.1451 |
| Physics + `C_markov` RF | **83.72%** | **83.36%** | **0.8542** | **0.8669** | **0.8475** | 0.1491 |
| Physics + `C_interaction` RF | 77.91% | 77.61% | 0.8000 | 0.8489 | 0.7970 | 0.1517 |
| Physics + `C_spacing` RF | 82.56% | 82.08% | 0.8454 | 0.8592 | 0.8158 | 0.1507 |
| Physics + `C_interaction` + `C_spacing` RF | 81.40% | 80.80% | 0.8367 | 0.8614 | 0.8043 | 0.1486 |

按照预先设定的采纳规则，新模型需要在家族分组 CV 中至少让 Balanced Accuracy 或 ROC-AUC 提高 2 个百分点，同时另一项不下降。当前两个新物理量均未满足该条件，因此：

```text
当前生产模型：Physics + C_markov RF
C_interaction：保留为 GAA-like 物理机制诊断量
C_spacing：保留为 linker/过度聚集机制的研究性诊断量
```

这不是新物理量“没有意义”，而是说明在 86 条样本上，物理机制量尚未提供稳定超过二阶 Markov 的分类增益。

### 19.5 Seg1-Seg6 冻结评分

以下结果来自训练集全量拟合后的冻结模型；没有使用 Seg1-Seg6 标签进行调参：

| 序列 | 实验标签 | `C_interaction` | `C_spacing` | Physics + `C_markov` | Physics + `C_interaction` + `C_spacing` |
|---|---|---:|---:|---:|---:|
| Seg1 | Yes | 5.014 | 0.025 | 0.643 | 0.650 |
| Seg2 | Yes | 4.925 | -0.127 | 0.991 | 0.824 |
| Seg3 | No | 3.294 | 0.044 | 0.013 | 0.128 |
| Seg4 | Yes | 5.815 | -0.043 | 0.426 | 0.593 |
| Seg5 | Yes | 6.183 | -0.112 | 0.997 | 0.892 |
| Seg6 | No | 5.568 | -0.094 | 0.621 | 0.589 |

这组结果支持两个有限结论：

1. `C_interaction` 对 GAA-like 局部替换有响应，且响应依赖上下文，不是固定的 GAA bonus；
2. 当前 `C_spacing` 尚未可靠地区分“有利 linker”与“整体作用较弱”，因此还不能把它解释为已经学会了 A-rich spacing 规律。

尤其是 Seg6，虽然其局部物理作用强度不低，新增 spacing 模型仍给出 0.589 的核壳概率。这说明当前物理特征仍不能稳定表示“高作用力但由于排列/间隔不利而保持单相”的情况。

### 19.6 当前可写入论文的表述

目前最稳妥的表述是：

> We constructed a label-independent physical interaction code from the PLL RNA-DNA preference and neighboring nucleic-acid stacking parameters. GAA-like local environments can emerge from this composite field without using an explicit GAA count. We further introduced a Rouse-kernel-based spacing descriptor to represent weak linker buffering and excessive short-range sticker contact. Under strict family-grouped cross-validation, the interaction and spacing descriptors were mechanistically interpretable but did not replace the second-order Markov model. Thus, the data support a local physical-code interpretation, but do not yet establish a universal GAA-spacing law.

中文可写为：

> 我们基于 PLL 对 RNA/DNA 的局部偏好以及相邻核酸堆积参数，构建了不依赖 motif 计数的连续物理 interaction code。GAA-like 局部环境可以从该复合作用场中自然出现，而不需要显式加入 GAA 次数。进一步引入 Rouse 接触核描述弱相互作用 linker 与短程 sticker 聚集之间的竞争。严格家族分组交叉验证表明，这些特征具有机制可解释性，但尚未稳定超过二阶 Markov 模型。因此，当前数据支持“局部物理作用码”的解释，但尚不足以证明普适的 GAA-spacing 定律。

### 19.7 输出文件

```text
outputs/interaction_spacing_features.csv
outputs/interaction_spacing_model_comparison.csv
outputs/interaction_spacing_cv_predictions.csv
outputs/interaction_spacing_cv_predictions_long.csv
outputs/interaction_spacing_seg_predictions.csv
outputs/interaction_spacing_mutagenesis.csv
outputs/interaction_spacing_reorder_controls.csv
outputs/interaction_spacing_selection.json
```

## 20. PSS/PWW 的分阶段优化实验

由于 `PSS/PWW` 比 `C_markov` 更接近 sticker-spacer 语言，本轮按照预先确定的顺序优化：

```text
硬 S/W 阈值
    ↓
连续 Brown-weighted PSS/PWW
    ↓
RF 超参数
    ↓
冻结后评分 Seg1-Seg6
```

所有表示和 RF 参数均只使用：

```text
data/sequences_data_fig1_fig4b.csv
```

即 86 条非沉淀序列（47 条核壳、39 条单相）。采用 5 repeats × 5 folds 的序列家族分组交叉验证；相似序列家族不同时进入训练和验证。Seg1-Seg6 没有参与阈值、表示、RF 参数或模型选择。

### 20.1 硬 S/W 阈值比较

原始定义为：

```text
|ΔG_DNA| >= 1.0 kcal/mol  ->  Sticker
|ΔG_DNA| <  1.0 kcal/mol  ->  Spacer
```

比较的阈值取自 Brown DNA 堆积能级之间的代表性位置：

```text
0.80、0.90、1.00、1.275、1.55、1.62、1.66 kcal/mol
```

其中 0.90 和 1.00 实际产生相同的 S/W 划分，因为它们位于相邻 Brown 能级之间。

按家族分组 CV 的平均 Balanced Accuracy 选择硬阈值时，最佳结果为：

| S/W 表示 | 分组 CV Balanced Accuracy | 分组 CV ROC-AUC | 说明 |
|---|---:|---:|---|
| `|ΔG| >= 0.80` | 77.42% | 0.8562 | 将 AA 纳入 Sticker，性能下降 |
| `|ΔG| >= 0.90` | **80.27%** | 0.8474 | 与 1.00 等价，主指标最佳 |
| `|ΔG| >= 1.00` | **80.27%** | 0.8474 | 原始划分 |
| `|ΔG| >= 1.275` | 78.03% | 0.8546 | GA/AG 等中等堆积被移出 Sticker |
| `|ΔG| >= 1.55` | 78.69% | 0.8720 | ROC-AUC 较高，但 Balanced Accuracy 较低 |
| `|ΔG| >= 1.62` | 79.34% | 0.8745 | 只保留更强二聚体 |
| `|ΔG| >= 1.66` | 79.75% | 0.8746 | 几乎只保留 GG 等极强堆积 |

因此，若以分类决策为主，训练数据支持保留原始的硬 S/W 定义，而不是为了 Seg6 单独降低阈值。

### 20.2 连续 Brown-weighted PSS/PWW

为了避免硬阈值把 `AA` 直接从 Sticker 切成 Spacer，测试连续 Sticker 权重：

```text
s_i = 1 / [1 + exp(-(abs(ΔG_i) - tau) / kappa)]
```

并定义：

```text
PSS_soft = sum(s_i * s_(i+1)) / sum(s_i)
PWW_soft = sum((1-s_i) * (1-s_(i+1))) / sum(1-s_i)
```

比较了：

```text
tau   = 0.8、1.0、1.2 kcal/mol
kappa = 0.1、0.2、0.3 kcal/mol
```

表现最好的连续表示为 `tau=1.2, kappa=0.3`，其分组 CV 结果为：

| 表示 | 分组 CV Balanced Accuracy | 分组 CV ROC-AUC |
|---|---:|---:|
| 最佳硬 PSS/PWW | **80.27%** | 0.8474 |
| 最佳连续 PSS/PWW | 80.11% | **0.8624** |

连续表示提高了排序能力，但没有提高主要的 Balanced Accuracy，因此本轮不替换硬 PSS/PWW。它仍然是一个合理的后续敏感性分析，因为它能够保留 Brown 能级之间的连续差异。

### 20.3 RF 超参数优化

在选定的硬 PSS/PWW 表示上，仅使用训练集家族分组 CV 搜索：

```text
max_depth       = 3、4、5
min_samples_leaf = 1、2、3
max_features    = sqrt、1.0
```

固定：

```text
n_estimators = 300
class_weight = balanced
threshold = 0.50
```

最优组合为：

```text
max_depth = 5
min_samples_leaf = 2
max_features = sqrt
```

其分组 CV 结果为：

| 模型 | 分组 CV Balanced Accuracy | 分组 CV ROC-AUC | Brier |
|---|---:|---:|---:|
| 原始硬 PSS/PWW RF | 80.27% | 0.8474 | 0.1618 |
| 优化后的硬 PSS/PWW RF | **80.57%** | **0.8594** | **0.1588** |

提升幅度有限，说明主要限制来自五个输入特征本身，而不是 RF 的树深或叶节点设置。

### 20.4 冻结模型对 Seg1-Seg6 的结果

在上述选择全部完成后，使用 86 条训练序列重新拟合一次，并首次读取 Fig4c 的 Seg1-Seg6：

| 序列 | 实验标签 | 预测概率 | 预测相态 | `PSS` | `PWW` | 是否正确 |
|---|---|---:|---|---:|---:|---|
| Seg1 | Yes | 0.636 | Core-shell | 0.000 | 0.625 | 是 |
| Seg2 | Yes | 0.912 | Core-shell | 0.500 | 0.444 | 是 |
| Seg3 | No | 0.220 | Single-phase | 0.125 | 0.364 | 是 |
| Seg4 | Yes | 0.733 | Core-shell | 0.455 | 0.545 | 是 |
| Seg5 | Yes | 0.938 | Core-shell | 0.400 | 0.364 | 是 |
| Seg6 | No | 0.740 | Core-shell | 0.364 | 0.417 | **否** |

因此，本轮按训练集规则完成了 PSS/PWW 的合法优化，但 Seg6 仍未被翻转为单相。当前证据不支持通过简单改变 S/W 阈值、连续化 PSS/PWW 或调整 RF 参数来解决 Seg6。

Seg6 的失败原因是：它的 `PSS/PWW` 并不极端，但三个物理强度特征仍然与核壳区域高度重叠：

```text
Δε       = 10.519
Δstack   = -10.530
stack_mean = 0.967
```

这说明 Seg6 需要的额外信息不是简单的 Sticker 密度或 Sticker/Spacer 一阶转移，而可能是具体碱基上下文、多个 GAA-like 局部作用的组合方式，或当前数据没有覆盖的高作用单相边界。

### 20.5 本轮结论

本轮应保留以下模型定位：

```text
PSS/PWW：主机制模型，最接近 sticker-spacer 解释
C_markov：性能更高的具体序列 context 对照模型
连续 PSS/PWW：物理敏感性分析，不进入当前生产模型
```

不能为了让 Seg6 正确而把最终阈值提高到 0.74 左右，因为这会同时改变 Seg1 和 Seg4 的判断，并且构成使用外部测试标签的事后调参。当前 PSS/PWW 模型对 Seg6 的失败应作为一个边界案例记录，而不是通过阈值修正掩盖。

### 20.6 输出文件

```text
scripts/optimize_grammar_model.py
tests/test_grammar_optimization.py
outputs/grammar_representation_search.csv
outputs/grammar_representation_cv_predictions.csv
outputs/grammar_rf_search.csv
outputs/grammar_optimized_seg_predictions.csv
outputs/grammar_optimized_selection.json
```

## 21. RAP/Rouse 位置依赖接触特征实验

### 21.1 目的与定义

前三个冻结物理特征 `Δε`、`Δstack` 和 `stack_mean` 都被压缩为序列级标量，不能表示局部作用位于链端还是链中心，也不能表示多个局部作用位点通过链内接触发生协同。新增的 RAP/Rouse 候选特征先构造每个位点的连续物理场：

```text
h_i         PLL RNA/DNA 异型作用场
b_i         局部 DNA 同型堆叠场
contrast_i  局部 RNA/DNA 堆叠差
```

再使用理想链/Rouse 的相对均方涨落：

```text
sigma_i^2 = x_i(1-x_i),  x_i=i/(N+1)
P_ij proportional to (sigma_i^2 + sigma_j^2)^(-3/2)
```

这里显式构造的是两位点之间的 `P_ij`，不是把单链位置权重误称为 pair accessibility。未知的 Kuhn 长度因子在归一化接触权重中抵消。

### 21.2 特征

| 特征 | 物理意义 |
|---|---|
| `contact_h` | 接触支持位点上的 PLL 异型作用 |
| `contact_b` | 接触支持位点上的 DNA 同型堆叠 |
| `contact_contrast` | 接触支持位点上的 RNA/DNA 堆叠差 |
| `contact_balance` | `contact_h/contact_b`，表示异型作用与同型堆叠的局部平衡 |
| `rap_contact_energy` | 接触加权的多位点协同支持，不是绝对自由能 |
| `contact_enrichment` | 实际接触支持相对于随机位置期望的富集 |
| `contact_distance` | 接触加权的平均链轮廓距离 |

这些特征只使用固定 PMF、Brown 堆叠表和既有同碱基连续跑段规则，不使用 `A_count`、`GAA_count` 或 Seg 标签。

### 21.3 严格模型比较

训练集固定为 `sequences_data_fig1_fig4b.csv` 中的 86 条非沉淀序列（47 核壳、39 单相）。Seg1-Seg6 始终保持 held-out。RF 固定为 300 棵树、`max_depth=5`、`class_weight=balanced`、阈值 0.50。完整结果位于 `outputs/rap_contact_model_comparison.csv`，使用 5-fold × 5-repeat CV，并以 2000 次 bootstrap 计算 95% percentile CI。

| 模型 | 普通 CV BA | 普通 CV ROC-AUC | 家族分组 CV BA | 家族分组 CV ROC-AUC |
|---|---:|---:|---:|---:|
| `physics_rf` | **84.42%** | **0.8827** | **82.08%** | **0.8669** |
| `physics + contact_h` | 80.58% | 0.8778 | 78.45% | 0.8663 |
| `physics + contact_b` | 78.45% | 0.8702 | 72.07% | 0.8347 |
| `physics + contact_contrast` | 80.80% | 0.8680 | 77.61% | 0.8434 |
| `physics + contact_balance` | 78.45% | 0.8843 | 79.51% | 0.8571 |
| `physics + all RAP features` | 76.32% | 0.8729 | 73.13% | 0.8445 |

没有一个 RAP 候选同时满足预先固定的采纳规则：Balanced Accuracy 提高至少 2 个百分点、ROC-AUC 不下降，且家族分组性能不下降超过 2 个百分点。因此，RAP/Rouse 目前是具有明确物理意义的候选机制层，不替换冻结生产模型 `physics_markov_rf`。

### 21.4 Fig. 4b / Fig. 4d 成对变化

成对数据位于：

```text
outputs/fig4b_fig4d_rap_physical_values.csv
outputs/fig4b_fig4d_rap_a_insertion_differences.csv
```

关键对比：

| 成对变化 | 实验相态变化 | Δ`rap_contact_energy` | Δ`contact_contrast` | Δ`contact_balance` |
|---|---|---:|---:|---:|
| `NARS_M2 -> NARS_M2_mut` | No -> Yes | +392.7 | +0.127 | -0.084 |
| `NARS_M2 -> NARS_M2_mut2` | No -> No | +740.6 | +0.313 | -0.073 |
| `hTERC_M2 -> hTERC_M2_mut` | No -> Yes | +110.0 | -0.014 | -0.057 |
| `[GAA]7 -> [GAA]7_mut1` | Yes -> Yes | -73.9 | -0.101 | -0.024 |

这说明“接触支持越大，越容易核壳”不能作为充分规律。更谨慎的解释是：A 插入可能同时改变局部接触支持和异型/同型作用平衡；接触能增加过多而局部对比也显著增强时，仍可能保持单相。该解释目前是机制假设，尚未被 RAP 模型的分类性能证明。

### 21.5 Seg1-Seg6 外部评分

由于 RAP 候选没有通过模型采纳规则，冻结外部评分仍由 `physics_rf` 给出：

| 序列 | `P(core-shell)` | 冻结预测 |
|---|---:|---|
| Seg1 | 0.599 | Core-shell |
| Seg2 | 0.928 | Core-shell |
| Seg3 | 0.096 | Single-phase |
| Seg4 | 0.733 | Core-shell |
| Seg5 | 0.931 | Core-shell |
| Seg6 | 0.648 | Core-shell |

本轮 RAP 实验没有解决 Seg6；不能使用 Seg6 标签事后改变阈值、特征或模型选择规则。

## 22. 非单调作用窗口 GAM/Logistic 候选

### 22.1 目的

为了检验“相行为不是由作用力越强越好决定，而是存在适中作用窗口”这一机制假设，新增了一个低自由度、带物理约束的 GAM/Logistic 候选模型。该模型不是为了替代现有 RF，而是把物理假设写成可以单独检验的数学形式。

训练数据仍固定为：

```text
data/sequences_data_fig1_fig4b.csv
86 条非沉淀序列 = 47 条核壳 + 39 条单相
```

Seg1-Seg6、NARS 突变体和 `[GAA]7` 不参与训练、特征选择、窗口中心选择或阈值选择，只在模型冻结后评分。

### 22.2 可解释特征

先从三个冻结的基础物理特征得到：

```text
Δε       PLL 对 RNA/DNA 的异型作用差异
Δstack   RNA/DNA 堆叠差异
stack_mean DNA 二聚体堆叠强度的平均值
```

定义异型驱动力 `H` 和作用平衡 `B`：

```text
H = 2 * Δε * (-Δstack) / (Δε - Δstack)
B = 2 * min(Δε, -Δstack) / (Δε - Δstack)
```

其中正值部分用于表示两个竞争作用的强度。窗口中心 `H0` 预先定义为训练集 `H` 的第 75 百分位数，只由训练集计算得到；本轮完整训练集得到 `H0 = 11.93992`。

GAM 的非单调驱动力项为：

```text
window_drive = H * (2 * H0 - H)
```

它是一个以 `H0` 为最大值附近的倒抛物线：

```text
H 接近 H0       → 作用窗口贡献较高
H 远低于 H0     → 有效驱动力不足
H 明显高于 H0   → 过强作用惩罚，窗口贡献下降
```

基础 GAM 为：

```text
logit(P) = β0
         + β1 * window_drive
         + β2 * B
         + β3 * stack_mean
```

其中 `β1、β2、β3 >= 0`，保证三个项在模型中作为正向物理驱动力使用。扩展模型再加入一个有符号的局部物理修正：

```text
logit(P) = β0
         + β1 * window_drive
         + β2 * B
         + β3 * stack_mean
         + β4 * C_local_phys
```

`C_local_phys` 是局部 PMF/堆叠物理窗口在核壳与单相训练分布之间的对数密度比，按内层 OOF 生成；它不直接读取 GAA、A 比例、gap 或三聚体身份，因此只能解释为局部物理排列相对于全局作用量的修正。`β4` 不限制符号，因为局部 context 可能促进，也可能抑制核壳形成。

### 22.3 交叉验证结果

脚本：

```text
scripts/physical_window_gam.py
```

输出：

```text
outputs/physical_window_gam_cv_predictions.csv
outputs/physical_window_gam_model_comparison.csv
outputs/physical_window_gam_external_predictions.csv
outputs/physical_window_gam_selection.json
```

固定阈值为 0.50，使用 5-fold × 5-repeat。家族分组 CV 按三聚体频率余弦相似度建立序列家族，避免高度相似序列同时出现在训练和验证中。

| CV 方案 | 模型 | Accuracy | Balanced Accuracy | ROC-AUC |
|---|---|---:|---:|---:|
| family grouped | `physics_rf` | 80.70% | 80.25% | 0.8586 |
| family grouped | `physics_local_context_rf` | 79.77% | 79.53% | 0.8459 |
| family grouped | `physics_window_gam` | 71.40% | 70.60% | 0.8179 |
| family grouped | `physics_window_gam_context` | 71.16% | 70.43% | 0.8067 |
| repeated stratified | `physics_rf` | 81.63% | 81.05% | 0.8808 |
| repeated stratified | `physics_local_context_rf` | 81.86% | 81.31% | 0.8857 |
| repeated stratified | `physics_window_gam` | 70.93% | 70.22% | 0.8460 |
| repeated stratified | `physics_window_gam_context` | 73.02% | 72.22% | 0.8406 |

### 22.4 结论

非单调窗口 GAM 的机制表达是清楚的，但在 86 条样本上分类性能明显低于 RF；加入 `C_local_phys` 后，普通分层 CV 有一定改善，但 ROC-AUC 和家族分组 CV 仍没有达到采纳标准。因此：

1. “存在适中作用窗口”可以作为可检验的物理假设，但目前不能作为最终分类器。
2. GAM 不能单独解释 `NARS_M2`、`NARS_M2_mut` 和 `NARS_M2_mut2` 的全部差异，说明三个全局物理量的非单调重参数化仍然丢失局部序列信息。
3. 当前生产模型继续保持 `Δε + Δstack + stack_mean` 输入的 RF；局部物理 context 和 GAM 保留为机制候选与敏感性分析。
4. 不能为了让 Seg6 命中而改变 `H0`、阈值或模型选择规则。Seg1-Seg6 仍然是模型冻结后的独立外部评分对象。

## 23. 序列依赖的局部物理场修正：Phi_adj 与 Phi_conflict

### 23.1 实验目的

本轮检验一个更具体的问题：能否不直接输入 GAA 计数、三聚体类别或 A 间隔，而是把序列转换为连续的局部物理作用场，再让模型学习“局部排列如何修正前三个全局物理量”。

前三个特征保持不变：

```text
delta_eps       PLL 异型作用差
delta_stack     RNA/DNA 堆叠差
stack_mean      DNA 二聚体堆叠强度平均值
```

新实验只使用文献作用力表生成局部场，不读取 GAA、A-rich 或 Seg 标签。Seg1-Seg6 不参与训练、标准化、交叉验证、特征选择或模型选择。

### 23.2 局部物理向量

对于序列中每一个相邻二聚体 `b_i b_(i+1)`，构造三个连续分量：

| 局部分量 | 来源 | 含义 |
|---|---|---|
| `h_i` | PLL 单碱基 PMF | 二聚体两个碱基平均的 RNA/DNA 异型作用差 |
| `s_i` | Brown, Andrews & Elcock 堆叠表 | 该二聚体的 RNA-DNA 堆叠差 |
| `b_i` | Brown, Andrews & Elcock 堆叠表 | 该二聚体的 DNA 堆叠强度 `abs(Delta G_DNA)` |

连续同碱基跑段仍沿用项目中冻结的规则：PLL 局部项使用 `1.75` 加成，堆叠局部项使用 `1.50` 加成。

每个外层训练折只用该折的局部物理窗口估计均值和标准差，然后计算：

```text
z_h(i) = [h_i - mean(h)] / sd(h)
z_s(i) = [s_i - mean(s)] / sd(s)
z_b(i) = [b_i - mean(b)] / sd(b)

u_i = [z_h(i) + z_s(i) + z_b(i)] / 3
```

`u_i` 是标准化后的局部物理场。这里使用等权平均，是为了避免在只有 86 条样本时再引入标签驱动的局部权重；因此它是一个物理坐标变换，不是额外的 motif 分类器。

### 23.3 两个序列级物理量

#### 局部协同：`Phi_adj`

```text
Phi_adj = mean[ u_i * u_(i+1) ]
```

它描述相邻局部作用是否连续同向：

| `Phi_adj` | 解释 |
|---:|---|
| 较大正值 | 相邻局部作用方向较一致，可能形成连续物理区域 |
| 接近 0 | 相邻作用之间没有明显连续协同 |
| 负值 | 强弱作用交替，局部作用方向容易相互抵消 |

#### 局部冲突：`Phi_conflict`

```text
Phi_conflict = sum(max(-u_i, 0)) / sqrt(number_of_dimers)
```

它描述一条序列中偏向负向局部物理场的累积量。除以二聚体数平方根，是为了降低链长对该量的机械放大；链长本身仍然由 `delta_eps` 和 `delta_stack` 保留。

这两个量的物理假设是：相行为可能不仅由整体作用强度决定，还受局部作用是否连续、以及链上是否存在明显冲突区域影响。

### 23.4 模型比较

脚本：

```text
scripts/physical_field_model.py
```

输出：

```text
outputs/physical_field_cv_predictions.csv
outputs/physical_field_model_comparison.csv
outputs/physical_field_external_predictions.csv
outputs/physical_field_external_profiles.csv
outputs/physical_field_selection.json
```

RF 参数固定为 300 棵树、`max_depth=5`、`class_weight=balanced`、阈值 0.50。结果使用 5-fold × 5-repeat 的普通分层 CV 和家族分组 CV；所有局部物理场的均值、标准差都在外层训练折内计算。

| CV 方案 | 模型 | Accuracy | Balanced Accuracy | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|
| family grouped | `physics_rf` | 81.16% | 80.76% | 0.8577 | 0.8128 |
| family grouped | `physics_local_field_rf` | 80.70% | 80.03% | 0.8716 | 0.8606 |
| family grouped | `physics_local_field_logistic` | 80.70% | 80.73% | 0.8929 | 0.9028 |
| repeated stratified | `physics_rf` | 82.09% | 81.48% | 0.8851 | 0.8457 |
| repeated stratified | `physics_local_field_rf` | 82.79% | 82.51% | 0.8969 | 0.8745 |
| repeated stratified | `physics_local_field_logistic` | 83.95% | 83.84% | 0.9016 | 0.9092 |

### 23.5 Seg1-Seg6 冻结后评分

下面的外部评分是在训练集全部拟合完成后才进行，未使用 Seg1-Seg6 标签：

| 序列 | `Phi_adj` | `Phi_conflict` | Physics RF | Local-field RF | Local-field Logistic |
|---|---:|---:|---:|---:|---:|
| Seg1 | 0.0090 | 0.9274 | 0.649 | 0.819 | 0.430 |
| Seg2 | -0.0143 | 1.0191 | 0.919 | 0.933 | 0.778 |
| Seg3 | -0.0768 | 1.3380 | 0.136 | 0.337 | 0.513 |
| Seg4 | 0.0873 | 1.2001 | 0.735 | 0.477 | 0.471 |
| Seg5 | 0.0852 | 0.7805 | 0.920 | 0.581 | 0.593 |
| Seg6 | 0.0026 | 0.7760 | 0.649 | 0.809 | 0.707 |

### 23.6 结论

这轮结果不能支持把 `Phi_adj` 和 `Phi_conflict` 直接作为当前生产特征：

1. 普通分层 CV 中，局部物理场 Logistic 的 ROC-AUC 和 Balanced Accuracy 有提升，但严格家族分组 CV 的 Balanced Accuracy 没有超过物理基线，提升主要体现在排序指标，而不是稳定的 0.50 分类边界。
2. 局部物理场 RF 的家族分组 Balanced Accuracy 低于基线，说明随机森林把这两个量当作普通分裂变量时并没有稳定获得新信息。
3. `Phi_conflict` 并不能单独解释 Seg6。Seg6 的冲突量为 `0.7760`，低于 Seg3 的 `1.3380`，也低于 Seg4 的 `1.2001`；因此它无法把“高整体作用但包含局部冲突”的边界案例从整体高作用样本中稳定分离出来。
4. 本轮负结果说明，简单的“局部场平均 → 邻域乘积/负向累积”仍然过度压缩了局部信息。若继续研究 Seg6，应考虑局部正向作用与负向作用的相对位置和局部能量差，而不是继续增加同一场的全局统计量。

因此，当前不把该实验结果写成“模型已经学会 GAA 或间隔规律”，也不因 Seg6 是否翻转而修改阈值。该模块保留为可复现的物理场敏感性分析。

## 24. 与冻结 `physics_markov_rf` 对齐的三条机制线索与六条实验序列

### 24.1 为什么机制线索必须随主模型切换

当前冻结生产模型为 `physics_markov_rf`，它只使用四个输入：

```text
delta_eps, delta_stack, stack_mean, C_markov
```

因此，六条实验序列的主选择理由不再使用 PSS/PWW 单元。PSS/PWW 可以保留为辅助敏感性分析，但不能继续充当冻结主模型的三条主机制线索，否则“模型打分”和“实验选样”会落在两个不同的特征空间中，故事线无法闭环。

新的三条主线索固定为：

1. `delta_eps`：异型 PLL-RNA/DNA 相互作用驱动；
2. `-delta_stack`：同型堆叠驱动；
3. `C_markov`：二阶、顺序敏感的局部序列上下文。

`stack_mean` 不单独拆成第四条机制。它是平均堆叠背景，并且与同型堆叠属于同一物理层面；在三组配对中将其作为必须尽量匹配的控制变量，可以避免把同一堆叠机制人为拆成两条线索。

### 24.2 为什么恰好选择六条

实验设计预先规定为“三条机制轴 × 每条轴两个端点”，所以样本数固定为：

```text
3 mechanisms x 2 endpoints = 6 sequences
```

两条端点序列构成一组近似控制实验：目标特征应有足够大的跨度，同时冻结 RF 的另外三个输入应尽量接近。六条不是概率最高的六条，也不是读取实验标签后挑出的六条。

### 24.3 标签盲配对规则

选择脚本为：

```text
scripts/select_external_sequences.py
```

运行方式为：

```bash
python3 -m model_project.scripts.select_external_sequences \
  --selection-strategy three_mechanistic_clues
```

选择阶段只读取 `Sequence`：DNA/RNA 先规范化为统一的 DNA 字母表，随后拒绝与冻结训练集重复的序列。所有保留下来的外部序列经过冻结 `physics_markov_rf` 评分以及序列可接受性、训练物理分布和最长同碱基跑段不超过 4 的硬约束。训练集 IQR 用于统一四个 RF 特征的量纲：

| 特征 | RF importance | 训练集 IQR |
|---|---:|---:|
| `delta_eps` | 0.284 | 2.729 |
| `delta_stack` | 0.119 | 7.900 |
| `stack_mean` | 0.365 | 0.189 |
| `C_markov` | 0.232 | 0.692 |

每个候选对必须满足：

```text
目标轴差异 >= 0.35 training IQR
另外三个控制特征的每个差异 <= 0.80 training IQR
```

控制特征的总体背景失配定义为其标准化差异的 RF-importance 加权平均：

```text
background_mismatch = weighted_mean(control_feature_differences / training_IQR)
pair_utility = target_contrast_in_IQR / (1 + background_mismatch)
```

最后在三类所有可行候选对中进行全局组合，要求三对互不共享序列，并最大化三对 `pair_utility` 之和。并列时先比较最弱一对的效用，再按序列索引确定性破除并列。这使六条的数量和身份均由预先固定的模型空间规则决定。

### 24.4 当前选出的三对

随软件包提供的清理版外部表包含 8 条与训练集不重合的序列。下表由该输入、随包冻结 artifact 和上述命令重新生成；它不使用实验标签。

| 机制线索 | 序列索引 | 目标端点 | 目标跨度 / IQR | 背景失配 | 最大控制差异 / IQR | 配对效用 |
|---|---|---|---:|---:|---:|---:|
| 异型相互作用 | 3, 6 | `delta_eps`: 7.491 -> 10.519 | 1.110 | 0.538 | 0.763 | 0.722 |
| 同型堆叠 | 7, 8 | `-delta_stack`: 9.840 -> 12.665 | 0.358 | 0.267 | 0.399 | 0.282 |
| 二阶上下文 | 4, 5 | `C_markov`: -0.235 -> 0.227 | 0.668 | 0.141 | 0.206 | 0.585 |

完整的序列、逐对控制变量差异和逐行理由由命令生成于：

```text
outputs/selected_external_sequences_three_mechanistic_clues.csv
outputs/external_sequence_screening_three_mechanistic_clues.csv
outputs/selected_external_sequences_three_mechanistic_clues.md
```

为保持审稿包紧凑，这些可再生输出不随包提供；其内容由随包输入和冻结模型完全确定。

### 24.5 冻结后标签审计

只有在六条序列及其配对完全冻结后，才重新读取实验二分类标签进行事后审计。清理版面板在 0.50 阈值下为 5/6 正确；`hTERC_M2_mut` 的冻结预测为 single-phase（`P(core-shell)=0.392`），其余五条与标签一致。这一结果没有进入配对效用、阈值或序列选择，且不应表述为模型选择或泛化性能。

```text
outputs/selected_external_sequences_three_mechanistic_clues_posthoc_label_audit.csv
```

需要特别区分两件事：当前代码可以对随机生成的大候选池进行冻结模型评分，也可以对当前外部序列表执行上述六条配对选择；但若要声称“历史实验序列就是从本次随机池中自然生成并选出”，还必须保存能够证明这些精确序列确实出现在生成池中的随机种子和完整 manifest。否则应将随机生成候选与既有外部验证序列明确分开表述。
