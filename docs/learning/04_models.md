# 4. Ridge 与 LightGBM：原理和实现边界

配套[第 12 章](12_models_validation_lab.md)与[阶段 3 Notebook](../../notebooks/03_models_validation.ipynb)进一步展开 Ridge 路径、手算树分裂与提升更新、官方接口和验证选择；全部为明确的合成机制实验。

阅读定位：MLFT §11.2，书页 255–258；§12.2，书页 290–295。前者解释收缩和尺度，后者解释逐步修正和树的复杂度，见[参考索引 J11/J12](reference_index.md)。

时间分区、训练段预处理、官方 Ridge/LightGBM 适配和固定开发验证代码已实现。阶段4提供六规格最终拟合、模型与预处理持久化、严格输入预测及 B0/B1 基准；阶段5–7提供统计、回测、联合冻结和受控测试。2026-12-07的真实云端实验 [`stock-ranking-02`](../../results/stock-ranking-02/README.md)已记录192项主线开发拟合、六规格最终拟合和固定测试；本地独立重训尚无运行证据。本章及配套 Notebook 的合成例子用于解释机制，与该次真实成绩分开。

最终拟合的完整推导、边界、手算和练习见[第 13 章](13_final_fit_persistence.md)，文件/API/操作契约见[技术指南](../final_fit_guide.md)，可运行步骤见[阶段 4 Notebook](../../notebooks/04_final_fit_persistence.ipynb)。

## 4.1 使用官方库还是从零实现

| 部分 | 正式实现方式 | 学习时需要掌握或实现的内容 |
| --- | --- | --- |
| Ridge | `sklearn.linear_model.Ridge` | 推导目标函数，手写小型 NumPy 解并核对库结果 |
| LightGBM | `lightgbm.LGBMRegressor` | 理解梯度提升、树与复杂度参数；正式实验使用维护成熟的实现 |
| 数据与实验流程 | 项目代码 | 特征、标签、分区、训练期预处理、搜索记录与结果比较 |
| 评价与回测 | 项目代码，可调用基础数值函数 | 定义正确的样本、时点、成本、统计量与不确定性 |
| Powell 后训练 | 项目实现训练逻辑 | 实现固定为 NumPy CPU float64，表达奖励、SPSA、解析策略梯度和对照方法，不新增 PyTorch 依赖 |

这些模型库的 API 是当前进程中的函数接口。`fit(X, y)` 在当前机器上学习参数，`predict(X)` 在当前机器上计算输出；它们没有调用一个远程预训练预测服务，也不需要模型服务密钥。数据下载才需要网络。

采用库实现并不意味着研究工作只剩两次函数调用。定义样本、处理时间边界、控制选择次数和保证比较公平，决定了模型结果能否被解释。

## 4.2 Ridge 学习什么

设一行特征为 $x_j$，目标收益为 $y_j$。线性预测为 $b+x_j^T\beta$，其中 b 是截距， $\beta$ 是各特征系数。Ridge 求解：

```math
\min_{b,\beta}\frac1n\sum_{j=1}^n(y_j-b-x_j^T\beta)^2
+\lambda\|\beta\|_2^2.
```

第一项要求拟合收益；第二项惩罚过大的系数，减少模型为解释噪声而产生的剧烈变化。截距不惩罚。增大 lambda 通常使系数收缩，但不会保证未来表现一定更好。

特征尺度会影响系数惩罚的含义：用“元”或“万元”表示同一个变量，会改变拟合它所需的系数大小。因此正式 Ridge 流程在训练期裁剪后标准化，再将同一变换应用于未来数据。

## 4.3 从最小化目标到矩阵解

令 $X_c=X-\bar X$、 $y_c=y-\bar y$，先中心化以分离不受惩罚的截距。对系数求导并令其为零：

$$
(X_c^TX_c+n\lambda I)\hat\beta=X_c^Ty_c,
\qquad \hat b=\bar y-\bar X\hat\beta.
$$

实际计算使用线性方程求解器，不显式构造逆矩阵。对这个已经固定的二次目标，求得最优解后继续用同一数据和同一目标训练，不应被宣传为一个新的算法优势。

scikit-learn 使用平方误差**求和**加 `alpha * ||beta||²`，而本协议写的是平方误差**平均**。所以每个 fold 必须令 `alpha = n_train * lambda`，不能在训练样本数变化后仍混用两种口径。

对照 MLFT 书页 255 的目标，需要注意原书这里使用误差求和，因此它的 $\lambda_{book}$ 对应本项目库参数 alpha，而不是平均损失协议的 lambda。不能直接复制原书图里的数值网格。

用奇异值分解还能理解收缩：若中心化设计矩阵 $X_c=UDV^T$，奇异值为 $d_j$，则系数解在该方向使用 $d_j/(d_j^2+n\lambda)$，拟合值相对于 OLS 的收缩比例为 $d_j^2/(d_j^2+n\lambda)$。所以正则项加在 $X_c^TX_c$ 的特征值 $d_j^2$ 上，不能把它写成在 X 的奇异值上直接加 lambda。这解释了相关特征造成的弱方向为何更容易被压缩。

下面完整例子演示带截距的参数核对，可直接在 Python 3.12 项目环境运行。X 是小型教学输入，不包含真实行情，也没有模拟完整的 fold 内预处理：

```python
import numpy as np
from sklearn.linear_model import Ridge

X = np.array([[1., 0.], [0., 1.], [2., 1.], [1., 3.], [-1., 2.]])
y = np.array([0.02, 0.01, -0.01, 0.03, 0.00])
lam = 0.1
n, p = X.shape
Xc = X - X.mean(axis=0)
yc = y - y.mean()

beta = np.linalg.solve(Xc.T @ Xc + n * lam * np.eye(p), Xc.T @ yc)
intercept = y.mean() - X.mean(axis=0) @ beta
reference = Ridge(alpha=n * lam, fit_intercept=True, solver="svd").fit(X, y)

np.testing.assert_allclose(beta, reference.coef_, atol=1e-12, rtol=1e-10)
np.testing.assert_allclose(intercept, reference.intercept_, atol=1e-12, rtol=1e-10)
np.testing.assert_allclose(intercept + X @ beta, reference.predict(X), atol=1e-12, rtol=1e-10)
print("Ridge matrix solution matches scikit-learn")
```

## 4.4 Ridge 为什么与 MAP 有关

假设误差服从方差为 $\sigma^2$ 的高斯分布，系数先验为 $N(0,\tau^2I)$。最大化后验等价于最小化负对数后验，忽略与参数无关的常数后得到：

```math
\sum_j(y_j-b-x_j^T\beta)^2+
\frac{\sigma^2}{\tau^2}\|\beta\|_2^2.
```

因此求和损失口径的 alpha 对应 $\sigma^2/\tau^2$，本项目平均损失口径的 lambda 对应 $\sigma^2/(n\tau^2)$。这是解释正则化的一组建模假设，不表示金融误差已经被证明独立且高斯；MAP 点估计也不等同于完整的后验预测分布。

## 4.5 LightGBM 怎样增加表达能力

线性模型给每个特征固定系数；树可以表达阈值与交互，例如某个信号在高波动和低波动时采用不同规则。梯度提升将多棵树逐步相加：

$$
f_m(x)=f_{m-1}(x)+\eta h_m(x).
$$

在平方损失下，下一棵树的学习方向可以理解为当前预测残差。LightGBM 的真实实现还包括梯度/Hessian 统计、直方图分裂搜索、叶子优先生长和正则化等细节，不能把一个几行的残差拟合例子等同于完整 LightGBM。

书页 292–293 还介绍 GOSS 和 EFB。它们属于库可提供的机制，不能仅凭使用 `LGBMRegressor` 就声称某次运行已启用 GOSS；正式实验以锁定版本和显式参数为准。本项目使用回归目标。虽然评价排序，但不把 LightGBM 偷换为排名学习目标，否则两种基线同时改变了模型结构与训练目标。

三个主要复杂度参数是：

- `num_leaves`：一棵树可形成多少个叶子区域。
- `min_child_samples`：叶子至少需要多少观测，约束非常细碎的划分。
- `n_estimators`：提升迭代次数，决定累计多少棵树。

固定搜索网格为 `2 × 2 × 2 = 8` 个组合。学习率 0.05，CPU、固定种子和确定性选项按主协议设置；不额外启用 early stopping，以免增加未记录的验证选择。

## 4.6 模型参数与超参数

Ridge 的系数由训练数据估计，lambda 由预定验证流程选择。LightGBM 的分裂与叶子值由训练过程产生，叶子上限等参数由预定搜索选择。最终测试集不参与任何一类选择。

每种模型与三个特征组分别选择配置，共 `2 × 3 × 8 × 4 = 192` 次验证拟合。选择指标为四个验证 fold 合并后按周等权的平均 Rank IC；不能取四个年度的最好配置再把结果拼起来冒充一个固定模型。

需要区分三个数量：一共有六个“模型 × 特征组”规格，每个规格有八个候选，因此是 48 个候选；每个候选要经历四个验证 fold，才构成 192 个拟合任务。列出这份任务清单不等于这些模型已经训练过，也不包含将来六个选定规格的最终重训。

平局先相对于该规格的最高有效分数判断：差距不超过 `1e-6` 的候选进入同一比较范围，再按预定简洁性排序。Ridge 选更大的 lambda；LightGBM 依次选更少叶子、更多叶节点最小样本、较少树。不能把一串两两接近的分数逐个串起来扩大平局范围，也不能临时用 MSE 或测试成绩打破平局。

预定基准包括零收益预测、20 日动量排序和同资格股票池等权组合。比较对象越清楚，才越能解释新增复杂度到底带来了什么。

## 4.7 对照官方示例，理解哪些设置属于本项目

MLFT 第 11 章 `02_regularization_paths.py` 的 `winsorize_train_test` 与 `cross_validate` 在每个 fold 用训练行估计 1%/99% 阈值，再 `fit_transform` 训练特征、`transform` 验证特征（[M11](reference_index.md)）。本项目已在 [preprocessing.py](../../src/stockrank/preprocessing.py) 和 [folds.py](../../src/stockrank/folds.py) 实现这一信息边界，并保存阈值和标准化参数；模型接口消费这些固定输入，不在验证数据上重拟合预处理。阶段 4 的最终拟合另在合法最终训练段重估预处理，并用 [persistence.py](../../src/stockrank/persistence.py) 联合保存模型状态；这不是直接复用某个开发 fold 的 scaler。

官方该章指南的例子是 100 ETF、21 日标签和 8 folds。本项目的周度美股、四 folds、lambda 网格及 `alpha=n*lambda` 来自自己的研究协议，不能连同原案例参数一起照搬。比较正则化数值时，应先确认目标是误差求和还是平均、样本权重和特征尺度是否相同。

MLFT 第 12 章还介绍多种 GBM、Optuna、排名目标和深度表格模型。它们说明可选择的方法，不意味着本项目已经采用全部方法。课程主线以 Ridge 与平方损失 LightGBM 作受控比较；若要增加 ranking objective、early stopping 或新的搜索工具，应先登记新的问题与验证预算。

Powell §12.2.3 的 linear decision rule 是对参数线性的函数，输入可以包含非线性变换。因而“线性评分器 + 人工特征”并不要求每个特征都只是原始价格；后训练的核心是固定这组输入与函数形式，改变优化目标与系数，避免把多个变化混为一种方法收益。

## 4.8 预处理拟合与模型拟合分别发生在哪里

`FoldPreprocessor.fit` 学习的是训练特征的分位数、均值和方差；它不接收收益标签作为拟合目标，也不产生 Ridge 系数或 LightGBM 树。[fit_model](../../src/stockrank/models.py) 才把已选训练行的 `x_train` 与原始小数收益 `label` 交给官方模型库。它只接收训练输入，不接收验证标签、early-stopping 集或测试数据。

同一个 fold 和特征组的两个模型输入按下面的顺序产生：

| 步骤 | Ridge | LightGBM |
| --- | --- | --- |
| 样本 | 同一组通过时间与资格过滤的 `row_id` | 同左 |
| 截尾 | 训练行拟合 1%/99% 线性插值阈值 | 复用相同阈值 |
| 尺度变换 | 训练行截尾后拟合 `StandardScaler`，方差为 `ddof=0` | 直接使用截尾值 |
| 验证输入 | 使用已保存参数变换，不能再 `fit` | 使用同一组训练阈值变换 |
| 标签 | 保持小数收益，不截尾、不标准化 | 同左 |

[第 3 章的手算例子](03_features_labels_splits.md)说明：训练值 `[0, 10, 20, 30, 40]` 固定阈值后，验证值 `100` 只能被截为 `39.6`，不会抬高训练阈值。常数及近似常数规则也记录在训练状态中，不根据验证数据重新判定。

F1/F2/F3 分别保存有序特征列及预处理参数，但共享训练行，避免把增加特征与更换样本混在一起。验证行中缺失标签的记录仍保留为预测输入；评价时单独记录缺失，不把它们伪装成已经可计算误差的样本。

加载这些输入使用 `folds.load_fold(..., model="ridge")` 或 `model="lightgbm"`，这个加载动作不会训练对应模型，也不会重新估计预处理统计。随后显式调用模型适配器才会拟合系数或树。真实实验或本地复现应使用已核验的固定输入与对应代码版本，按[完整研究步骤](../reproduction_report_guide.md)记录选择、冻结、拟合和测试的先后关系。

## 4.9 模型接口怎样约束一次拟合

当前 [models.py](../../src/stockrank/models.py) 提供三个实际入口：

| 入口 | 做什么 | 不应误解成什么 |
| --- | --- | --- |
| `candidate_grid("ridge")` / `candidate_grid("lightgbm")` | 返回八个固定候选，每项带 `candidate_id` 和 `parameters` | 没有执行训练，也不根据验证结果扩展网格 |
| `fit_model(model, parameters, x_train, y_train)` | 核对注册参数、有限数值及标签索引，再调用官方库拟合 | 不接收验证集做 early stopping，不重新估计预处理 |
| `FittedModel.predict(x)` | 按训练时固定的列名和顺序预测，并检查输出形状及有限性 | 不允许通过少列、换序、缺失预测改变比较样本 |

返回的 `FittedModel` 留存模型类型、训练行数、列顺序、实际生效参数与库版本。比如某一 fold 有 100 条训练行，归一化 lambda 为 0.1，则实际传给 Ridge 的 alpha 为 10；下一折若有 150 条训练行，同一个 lambda 对应 alpha 15。这两个 alpha 不同，但平均损失口径下的惩罚强度保持不变。

LightGBM 的叶子数、叶节点最小样本与树数来自固定八项网格；学习率、随机种子、CPU 确定性和线程设置也被登记。未知参数、擅自改学习率或启用另一套搜索不会被当成同一个已注册候选。训练异常需要进入实验失败记录，不能靠悄悄更换参数绕过。

这些内存对象用于模型拟合及开发验证，本身不是完整可分发包。阶段 4 通过独立持久化层保存模型、预处理、元数据与恢复证据；该实现的合成检查也不等于已产生正式真实股票模型。

## 4.10 四折验证怎样留下完整记录

[validation.py](../../src/stockrank/validation.py) 的 `validation_plan()` 只列出 192 项任务，不读取行情、不拟合模型；`run_validation(folds_path)` 才执行固定搜索。运行时从经过验证的 fold 包加载训练输入及冻结预处理，按共同 `row_id` 对齐验证预测，并使用[第 5 章](05_evaluation_backtest.md)的共同评价规则。

```bash
# 只查看固定预算，不开始训练
python -m stockrank.cli plan-validation
# 机制练习使用合成 fold 包；validate 本身会执行全部拟合
python -m stockrank.cli validate --folds data/folds/<合成分区目录>
python -m stockrank.cli verify-validation --validation artifacts/validation/<运行目录>
```

上述 `validate` 会实际拟合候选模型；不能把它当作仅检查文件格式的命令。真实开发运行同样需要核验已恢复或新登记的数据和代码版本，并按完整研究 SOP 执行。`stock-ranking-02` 的真实192项拟合由其运行记录证明，不能由这里的合成示例推出。

运行包保留以下证据：

| 文件或目录 | 用来核对什么 |
| --- | --- |
| `plan.json`、`trials.json` | 192 个预定任务和逐项状态、参数、训练数量、耗时、警告与失败原因 |
| `common/<年份>/evaluation_mask.csv` | 每年所有候选共同的 IC/MSE 评价样本及原因 |
| `fits/<任务>/predictions.csv`、`weekly_metrics.csv` | 成功任务的逐行预测和逐周指标，包含资格与缺失记录 |
| `candidate_summary.json` | 正常汇总时的 48 个候选、四轮完整性、有效性、分数与原因 |
| `selection.json` | 六个规格各自的胜者或失败，明确最终模型仍未拟合 |
| `inputs/folds/`、`manifest.json` | 完整固定输入副本、来源和输出哈希、依赖与代码版本 |

这里有三层状态：一次拟合任务可以 `completed`，但候选可能因某周预测全常数而 `invalid`；六个规格都选出有效候选后，整个选择才是 `completed`。某个规格全失败时应保留失败报告，不把空结果当成研究成功。

无效候选可能仍有部分 fold 的 MSE、周表和预测。这些只作附带完成折数及有效周数的诊断，不能拿部分数据的均值与完整候选比较，也不能用它们绕过 Rank IC 的选择失败。

任务开始前先登记全部计划。运行中断时保留已完成记录，当前任务标为取消，其余标为未运行，不产生完整成功的选择。`verify_validation` 检查包的哈希、输入来源、任务清单与状态一致性，不重跑模型，也不把“文件完整”解释成“预测有效”或“策略盈利”。该包目前保存预测与选择记录，不保存可重新加载的最终模型权重。

## 4.11 从六规格选择到最终预测函数

[verify_selection](../../src/stockrank/validation.py) 根据原面板与保存预测重新核对周指标、48 候选和六个胜者；[fit_final_models](../../src/stockrank/final_fit.py) 才在最终合法训练行上重估三组预处理并拟合六个模型。它不再搜索新设置，也不平均四个 fold 的系数。内部跨年训练行可以保留，但标签退出/成熟时点不能跨入 2024。

对 Ridge，选中的 lambda 保持不变，实际 alpha 按新的 `n_train*lambda` 计算；最终样本数变大时 alpha 变化，是保持平均损失口径而非重新选参数。LightGBM 则保持选定的叶子数、叶最小样本和树数设置，重新学习树。阶段 4 不继续训练 V4 模型，也不读取测试表现决定停止位置。

恢复后的完整函数包含裁剪、必要的标准化、系数/树与特征顺序。`LoadedModel.predict` 接收**尚未做模型预处理的工程特征表**，先严格校验列名/顺序，再使用冻结状态变换；不能先按测试数据重算 scaler，也不能把已经标准化的矩阵再传入导致重复变换。底层 `FittedModel.predict` 与恢复接口的输入空间不同：前者接收已完成模型预处理的矩阵，后者负责整个冻结变换。

B0 的零输出用于收益 MSE；B1 使用原始 `ret_20` 排序，历史 20 日收益不是未来一周收益预测，因此不将它放入收益 MSE 比较。两者都在无标签时可产生合格信号的分数，B2 等权组合留给回测阶段。该阶段 `predict` 命令只保存开发面板预测，不评分或解封测试。

一个小反例有助于检查是否理解了联合函数：训练阈值把特征 100 裁到 39.6，标准化后约 1.4084；给定标准坐标系数 0.02、截距 0.01，正确输出约 0.03817，直接乘原值却是 2.01。详细手算、加载与重训的区别、版本和容差边界见[第 13 章](13_final_fit_persistence.md)，不能只保存一串权重就认为原模型已完整交付。

## 自检与参考

1. 将例子中的 `alpha=n*lam` 错写成 `alpha=lam`，为什么系数通常会改变？
2. 为什么正确调用官方模型库仍然可能产生数据泄漏？
3. 为什么不能用“LightGBM 更复杂”提前宣布它会胜出？

- [scikit-learn Ridge API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [LightGBM LGBMRegressor API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html)
- [LightGBM 参数说明](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
- 本项目[主开发计划第 8 节](../research_development_plan.md)规定具体网格与平局规则；实现时按锁定版本核对 API。

[下一章：评价与回测](05_evaluation_backtest.md)
