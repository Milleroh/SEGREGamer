# Physics + C_markov RF：DNA 序列到核壳相行为的预测模型

更新时间：2026-07-13  
模型名称：`Physics + C_markov RF`  
模型标识：`physics_markov_rf`

## 1. 总体目标

本项目希望建立一个从 DNA 序列出发、预测 DNA/RNA 相行为的可解释模型，并进一步将模型用于盲序列搜索：

```text
DNA sequence
    ↓
Δε、Δstack、stack_mean、C_markov
    ↓
Random Forest
    ↓
P(core-shell)
    ↓
在 4^N 序列空间中筛选候选序列
    ↓
选择代表性设计并进行实验验证
```

最终采用的四个输入特征为：

1. `Δε`：PLL 对 RNA/DNA 的局部作用差异；
2. `Δstack`：RNA/DNA 相邻碱基堆积作用差异；
3. `stack_mean`：整条 DNA 序列的平均 DNA 堆积强度；
4. `C_markov`：二阶局部序列 Context 对核壳/单相倾向的修正。

模型形式为：

```text
X(sequence) = [Δε, Δstack, stack_mean, C_markov]
P(core-shell) = RandomForest(X)
```

本模型不直接输入 `GAA_count`、`gap_mean`、`gap_sd` 或 `A_fraction`。这些序列现象如果确实具有物理意义，应当由作用参数和局部 Context 自然产生，而不是作为经验变量直接写入模型。

## 2. 数据与独立性

### 2.1 训练集

训练文件：

[sequences_data_fig1_fig4b.csv](/Users/ou/Documents/Guo/model_project/data/sequences_data_fig1_fig4b.csv)

只保留非沉淀样本：

| 相态 | 标签 | 数量 |
|---|---:|---:|
| 核壳结构（Core-shell） | 1 / Yes | 47 |
| 单相（Single-phase） | 0 / No | 39 |
| 合计 |  | 86 |

沉淀（Precipitate）不进入本轮二分类器。当前模型只回答：

> 在非沉淀样本中，给定序列更倾向于形成核壳结构，还是保持单相？

### 2.2 Seg1-Seg6 外部集

外部文件：

[sequences_data_fig4c.csv](/Users/ou/Documents/Guo/model_project/data/sequences_data_fig4c.csv)

Seg1-Seg6 不参与训练、特征定义、参数选择、阈值选择、模型比较或候选排序。只有在训练集模型和所有参数冻结后，才对它们进行一次评分。

## 3. 三个连续物理特征

实现文件：

[physics.py](/Users/ou/Documents/Guo/model_project/scripts/physics.py)

### 3.1 Δε：PLL-RNA/DNA 作用差异

代码为每个碱基保存 RNA 和 DNA 两个局部作用值。对整条序列分别求出 RNA 总作用和 DNA 总作用：

```text
Δε = (total_DNA - total_RNA) / 2
```

含义：

- `Δε` 较大：该序列累积的 RNA/DNA 作用差异较大；
- `Δε` 较小：异型作用差异较弱；
- `Δε` 是总异型作用倾向，不是单独的相行为判据。

连续同碱基的内部位置使用固定 `1.75` 加成：

```text
AAA、CCCC、GGG、TTTT 等连续跑段内部位置：multiplier = 1.75
其他位置：multiplier = 1.00
```

这表示连续同碱基排列可能带来协同作用，但没有直接创建 `AAA_count` 特征。

### 3.2 Δstack：RNA/DNA 堆积差异

对所有相邻二聚体 `b_i b_(i+1)` 读取 RNA 和 DNA 堆积参数：

```text
Δstack = total_RNA_stack - total_DNA_stack
```

例如 `GAAG` 被拆为：

```text
GA, AA, AG
```

每一个二聚体分别贡献自己的 RNA/DNA 堆积差，而不是只判断是否出现 `GAA`。

同碱基二聚体只有在连续同碱基跑段中才使用 `1.50` 加成：

```text
AAAAAA → AA, AA, AA, AA, AA
```

这 5 个 `AA` 都属于同碱基跑段，因此都乘以 `1.50`；普通单个 `AA` 不自动加成。

`Δstack` 表示 RNA 与 DNA 堆积竞争的累积差异。它与 `Δε` 的区别是：`Δε` 关注 PLL 与单个残基的差异，`Δstack` 关注相邻核苷酸之间的堆积差异。

### 3.3 stack_mean：DNA 整体堆积强度

```text
stack_mean = mean(abs(ΔG_DNA(b_i b_(i+1))))
```

它回答：

> 这条 DNA 序列整体上具有多强的相邻碱基堆积能力？

三个物理特征的分工为：

| 特征 | 表示内容 |
|---|---|
| `Δε` | PLL-RNA/DNA 异型作用差异 |
| `Δstack` | RNA/DNA 堆积竞争 |
| `stack_mean` | DNA 内部平均堆积强度 |

`Δstack` 和 `stack_mean` 都来自二聚体，但不等价：前者比较 RNA 与 DNA，后者只描述 DNA 内部的平均堆积强度。

## 4. C_markov：二阶局部序列 Context

### 4.1 为什么需要 Context

前三个特征最后都被压缩为序列级标量。它们知道整条序列累积了多少作用力，却不能充分表示局部作用如何排列。

两个序列可能有相近的：

```text
Δε、Δstack、stack_mean
```

但其中一个序列的强局部作用可能集中在相似的三联体环境中，另一个序列的强作用可能被不同邻居打断。因此需要一个特征描述前三个物理量没有编码的局部 Context。

### 4.2 二阶 Markov 的定义

这里的“二阶”表示：预测下一个碱基时使用前面两个碱基作为条件：

```text
P(b_i | b_(i-2), b_(i-1), phase)
```

每个三联体 `XYZ` 被写成：

```text
XY → Z
```

DNA 只有 A、C、G、T，因此共有 `4 × 4 × 4 = 64` 种三联体状态。

实现文件：

[markov.py](/Users/ou/Documents/Guo/model_project/scripts/markov.py)

### 4.3 类别条件概率

在训练数据中分别统计核壳组和单相组的三联体转移：

```text
count_core(XY, Z)
count_single(XY, Z)
```

使用 Laplace 平滑 `α = 1.0`：

```text
P_core(Z | XY)
  = [count_core(XY, Z) + α]
    / [Σz count_core(XY, z) + 4α]

P_single(Z | XY)
  = [count_single(XY, Z) + α]
    / [Σz count_single(XY, z) + 4α]
```

平滑可以避免某个三联体在某一类中没有出现时产生无穷大的比值。

### 4.4 单个三联体的 Context 贡献

```text
context_log_odds(XYZ)
  = log[ P_core(Z | XY) / P_single(Z | XY) ]
```

- 正值：该 Context 在核壳样本中相对更常见；
- 负值：该 Context 在单相样本中相对更常见；
- 接近 0：该 Context 在两类之间区分力弱。

它表示的是当前训练数据中的类别相关性，不应直接解释为某个三联体独立决定相行为。

### 4.5 一条序列的 C_markov

对序列中所有连续三联体的局部 log-odds 求平均：

```text
C_markov
  = 1 / (N - 2)
    × Σ(i = 3 ... N)
      log[ P_core(b_i | b_(i-2), b_(i-1))
           / P_single(b_i | b_(i-2), b_(i-1)) ]
```

其中 `N` 是序列长度。除以 `N - 2` 是为了让 `C_markov` 表示平均局部 Context 偏好，而不是再次简单重复计算链长。

因此四个特征共同保留：

```text
Δε、Δstack       → 物理作用总量和链长累积
stack_mean        → DNA 平均堆积强度
C_markov          → 局部排列 Context
```

### 4.6 C_markov 与 GAA、A-rich linker

`C_markov` 不直接输入 `GAA_count`，也不规定 GAA 永远是正向 sticker。它通过 `XGA`、`GAA`、`GAX` 等局部 Context 的类别条件差异，学习相同 `GA` 或 `GAA` 在不同邻域中的不同统计倾向。

因此，当前模型对 GAA 的严谨表述是：

> GAA-like interaction code 可以由堆积物理量和局部 Context 的组合自然出现，但 `C_markov` 本身是统计 Context 特征，不是独立测得的三联体势能。

A-rich linker 也不是直接的 `A_fraction` 或 `gap_mean`。如果 A-rich 区域改变了相邻二聚体的堆积强度和三联体 Context，模型可能通过 `Δstack`、`stack_mean` 和 `C_markov` 对其产生响应。但当前模型没有单独证明某个 A-rich 间隔长度一定最优。

## 5. 最终分类器：Random Forest

### 5.1 输入输出

```text
输入：[delta_eps, delta_stack, stack_mean, C_markov]
输出：P(core-shell)
```

分类阈值固定为：

```text
P(core-shell) >= 0.50 → Core-shell
P(core-shell) <  0.50 → Single-phase
```

### 5.2 RF 参数

```text
n_estimators = 300
max_depth = 5
class_weight = balanced
random_state = 42
n_jobs = -1
```

`max_depth=5` 限制树的复杂度，降低小样本过拟合风险；`class_weight=balanced` 处理 47:39 的类别数量差异。

实现和验证流程：

[pipeline.py](/Users/ou/Documents/Guo/model_project/scripts/pipeline.py)

## 6. 防止数据泄露的验证流程

### 6.1 序列家族分组 CV

普通随机划分可能把高度相似的序列同时放入训练和验证。主结果采用以下家族分组：

1. 计算每条序列的 3-mer 频率向量；
2. 计算序列之间的余弦相似度；
3. 相似度 `≥ 0.90` 的序列归入同一近邻家族；
4. 同一家族不同时进入训练折和验证折；
5. 使用 `5 folds × 5 repeats` 评估。

这检验的是模型对未见过的相似序列家族能否泛化，而不是能否记住训练模板。

### 6.2 C_markov 的交叉拟合

每个外层验证折中，不能用外层验证样本参与 `C_markov` 估计。实际流程为：

```text
外层训练集
    ↓
内层 CV 估计 C_markov
    ↓
得到外层训练样本的 OOF C_markov
    ↓
用四特征训练 RF
    ↓
预测外层验证折
```

这样，外层验证序列的 `C_markov` 只由外层训练数据计算，避免验证标签泄露。最终全量拟合时，才用 86 条训练序列建立完整的 Markov 表，并在参数冻结后评分 Seg1-Seg6。

## 7. 模型比较

结果文件：

[model_comparison.csv](/Users/ou/Documents/Guo/model_project/outputs/model_comparison.csv)

序列家族分组 CV 结果：

| 模型 | 输入 | Accuracy | Balanced Accuracy | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Physics RF | `Δε + Δstack + stack_mean` | 81.40% | 80.80% | 0.8367 | 0.8647 | 0.8247 | 0.1451 |
| Physics + PSS/PWW RF | 三个物理特征 + `PSS/PWW` | 81.40% | 81.23% | 0.8298 | 0.8418 | 0.7838 | 0.1618 |
| Physics + C_markov RF | 三个物理特征 + `C_markov` | **83.72%** | **83.36%** | **0.8542** | **0.8669** | **0.8475** | 0.1491 |
| Sequence-only CNN | 序列直接输入 CNN | 74.42% | 72.45% | 0.8000 | 0.8483 | 0.8774 | 0.1834 |

相对于三个物理特征基线，加入 `C_markov` 后：

```text
Accuracy：          81.40% → 83.72%
Balanced Accuracy： 80.80% → 83.36%
ROC-AUC：           0.8647 → 0.8669
```

因此当前数据支持一个有限结论：

> 二阶局部序列 Context 为三个物理特征提供了少量互补信息，且在序列家族分组 CV 中表现优于 PSS/PWW 版本。

但不能把 `C_markov` 直接称为普适三联体势能，也不能仅凭该结果断言任意 GAA 或 linker 都决定相行为。

## 8. Seg1-Seg6 冻结评分

结果文件：

[seg1_seg6_predictions.csv](/Users/ou/Documents/Guo/model_project/outputs/seg1_seg6_predictions.csv)

模型在 86 条训练序列上全量拟合、参数冻结后评分：

| 序列 | 实验标签 | `Δε` | `Δstack` | `stack_mean` | `C_markov` | P(core-shell) | 预测 |
|---|---|---:|---:|---:|---:|---:|---|
| Seg1 | Yes | 9.577 | -11.550 | 0.828 | 0.051 | 0.560 | Core-shell |
| Seg2 | Yes | 10.201 | -11.160 | 1.031 | 0.247 | 0.982 | Core-shell |
| Seg3 | No | 7.491 | -8.310 | 0.877 | -0.454 | 0.122 | Single-phase |
| Seg4 | Yes | 9.961 | -12.800 | 0.980 | -0.235 | 0.752 | Core-shell |
| Seg5 | Yes | 9.739 | -12.130 | 1.019 | 0.227 | 0.996 | Core-shell |
| Seg6 | No | 10.519 | -10.530 | 0.967 | 0.074 | 0.488 | Single-phase |

冻结模型对 Seg1-Seg6 的结果为 `6/6`。这不是训练准确率，也不是模型选择依据，而是模型冻结后对 Fig. 4c 设计进行的一次外部评分。

Seg6 是一个重要边界样本：它的整体物理作用较强，但 `C_markov` 接近中性，最终概率位于 0.50 阈值附近：

```text
Seg6:
Δε         = 10.519
Δstack     = -10.530
stack_mean = 0.967
C_markov   = 0.074
P(core-shell) = 0.488
```

这说明模型没有使用“总作用力越强，就一定是核壳”的简单规则，而是允许“物理作用较强但局部 Context 不支持核壳”的序列被判为单相。

## 9. 盲序列搜索中的角色

模型冻结后，可在由训练数据长度分布确定的 `4^N` 搜索空间中生成候选序列。由于不能完全枚举，可使用随机采样、Monte Carlo 或遗传算法：

```text
生成候选序列
    ↓
计算 Δε、Δstack、stack_mean
    ↓
用训练集建立的 Markov 表计算 C_markov
    ↓
四特征输入 RF
    ↓
按 P(core-shell) 和不确定性筛选
    ↓
聚类并保留代表性候选
```

建议至少保留三类候选：

1. 高物理作用且 `C_markov` 正向的核壳候选；
2. 低物理作用且 `C_markov` 负向的单相对照；
3. 高物理作用但 `C_markov` 中性或负向的边界候选。

这样验证的是物理强度、局部排列及其组合，而不是单纯验证某个 motif。

## 10. 可复现文件

- [physics.py](/Users/ou/Documents/Guo/model_project/scripts/physics.py)：序列标准化、`Δε`、`Δstack`、`stack_mean`；
- [markov.py](/Users/ou/Documents/Guo/model_project/scripts/markov.py)：二阶 Markov Context；
- [pipeline.py](/Users/ou/Documents/Guo/model_project/scripts/pipeline.py)：CV、RF 训练和冻结预测；
- [data.py](/Users/ou/Documents/Guo/model_project/scripts/data.py)：数据读取和序列家族分组；
- [model_comparison.csv](/Users/ou/Documents/Guo/model_project/outputs/model_comparison.csv)：模型比较；
- [seg1_seg6_predictions.csv](/Users/ou/Documents/Guo/model_project/outputs/seg1_seg6_predictions.csv)：外部冻结评分；
- [markov_trimer_scores.csv](/Users/ou/Documents/Guo/model_project/outputs/markov_trimer_scores.csv)：64 种三联体 Context 统计；
- [physics_markov_rf_schematic.svg](/Users/ou/Documents/Guo/model_project/outputs/physics_markov_rf_schematic.svg)：模型示意图。

## 11. 当前结论与限制

可用于论文或汇报的核心表述：

> 我们构建了一个由三个连续物理作用特征和一个二阶序列 Context 特征组成的核壳预测模型。三个物理特征分别表示 PLL-RNA/DNA 作用差异、RNA/DNA 堆积竞争以及 DNA 内部平均堆积强度；二阶 Markov 特征则描述局部三联体排列在核壳与单相样本之间的相对偏好。在排除沉淀样本并采用序列家族分组交叉验证后，Physics + C_markov RF 达到 83.72% Accuracy、83.36% Balanced Accuracy 和 0.8669 ROC-AUC。对未参与训练和模型选择的 Seg1-Seg6 进行冻结评分时，六条序列均与实验标签一致。

需要保留的限制：

- 样本量只有 86 条，性能置信区间仍然较宽；
- `C_markov` 是类别条件的统计 Context，不等同于独立测得的三联体势能；
- 当前结果支持 GAA-like 局部作用码“可以自然出现”，但不证明 GAA 是普适且充分的核壳决定因素；
- 当前结果支持局部排列具有补充信息，但没有单独证明 A-rich linker 的最优长度；
- Seg1-Seg6 的 `6/6` 是冻结后的外部验证结果，不能反过来用于选择特征、阈值或 RF 参数。

