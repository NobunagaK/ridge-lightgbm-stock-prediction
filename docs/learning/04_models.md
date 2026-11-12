# 4. Ridge 与 LightGBM：原理和实现边界

阅读定位：MLFT §11.2，书页 255–258；§12.2，书页 290–295。前者解释收缩和尺度，后者解释逐步修正和树的复杂度，见[参考索引 J11/J12](reference_index.md)。

正式 `models.py` 与实验搜索尚未实现。本章给出实现时要遵守的公式，以及可在当前依赖环境中运行的独立教学例子；例子不属于真实股票实验结果。

## 4.1 使用官方库还是从零实现

| 部分 | 正式实现方式 | 学习时需要掌握或实现的内容 |
| --- | --- | --- |
| Ridge | `sklearn.linear_model.Ridge` | 推导目标函数，手写小型 NumPy 解并核对库结果 |
| LightGBM | `lightgbm.LGBMRegressor` | 理解梯度提升、树与复杂度参数；正式实验使用维护成熟的实现 |
| 数据与实验流程 | 项目代码 | 特征、标签、分区、训练期预处理、搜索记录与结果比较 |
| 评价与回测 | 项目代码，可调用基础数值函数 | 定义正确的样本、时点、成本、统计量与不确定性 |
| Powell 后训练 | 项目实现训练逻辑 | 用 NumPy/PyTorch 表达奖励、SPSA、策略梯度和对照方法 |

这些模型库的 API 是当前进程中的函数接口。`fit(X, y)` 在当前机器上学习参数，`predict(X)` 在当前机器上计算输出；它们没有调用一个远程预训练预测服务，也不需要模型服务密钥。数据下载才需要网络。

采用库实现并不意味着研究工作只剩两次函数调用。定义样本、处理时间边界、控制选择次数和保证比较公平，决定了模型结果能否被解释。

## 4.2 Ridge 学习什么

设一行特征为 $x_j$，目标收益为 $y_j$。线性预测为 $b+x_j^T\beta$，其中 b 是截距，$\beta$ 是各特征系数。Ridge 求解：

$$
\min_{b,\beta}\frac1n\sum_{j=1}^n(y_j-b-x_j^T\beta)^2
+\lambda\|\beta\|_2^2.
$$

第一项要求拟合收益；第二项惩罚过大的系数，减少模型为解释噪声而产生的剧烈变化。截距不惩罚。增大 lambda 通常使系数收缩，但不会保证未来表现一定更好。

特征尺度会影响系数惩罚的含义：用“元”或“万元”表示同一个变量，会改变拟合它所需的系数大小。因此正式 Ridge 流程在训练期裁剪后标准化，再将同一变换应用于未来数据。

## 4.3 从最小化目标到矩阵解

令 $X_c=X-\bar X$、$y_c=y-\bar y$，先中心化以分离不受惩罚的截距。对系数求导并令其为零：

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

$$
\sum_j(y_j-b-x_j^T\beta)^2+
\frac{\sigma^2}{\tau^2}\|\beta\|_2^2.
$$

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

预定基准包括零收益预测、20 日动量排序和同资格股票池等权组合。比较对象越清楚，才越能解释新增复杂度到底带来了什么。

## 4.7 对照官方示例，理解哪些设置属于本项目

MLFT 第 11 章 `02_regularization_paths.py` 的 `winsorize_train_test` 与 `cross_validate` 在每个 fold 用训练行估计 1%/99% 阈值，再 `fit_transform` 训练特征、`transform` 验证特征（[M11](reference_index.md)）。这是本项目应保留的信息边界。正式代码还需保存裁剪阈值、scaler 和模型，使之后的预测重放同一变换。

官方该章指南的例子是 100 ETF、21 日标签和 8 folds。本项目的周度美股、四 folds、lambda 网格及 `alpha=n*lambda` 来自自己的研究协议，不能连同原案例参数一起照搬。比较正则化数值时，应先确认目标是误差求和还是平均、样本权重和特征尺度是否相同。

MLFT 第 12 章还介绍多种 GBM、Optuna、排名目标和深度表格模型。它们说明可选择的方法，不意味着本项目已经采用全部方法。本轮仍以 Ridge 与平方损失 LightGBM 作受控比较；若要增加 ranking objective、early stopping 或新的搜索工具，应先登记新的问题与验证预算。

Powell §12.2.3 的 linear decision rule 是对参数线性的函数，输入可以包含非线性变换。因而“线性评分器 + 人工特征”并不要求每个特征都只是原始价格；后训练的核心是固定这组输入与函数形式，改变优化目标与系数，避免把多个变化混为一种方法收益。

## 自检与参考

1. 将例子中的 `alpha=n*lam` 错写成 `alpha=lam`，为什么系数通常会改变？
2. 为什么正确调用官方模型库仍然可能产生数据泄漏？
3. 为什么不能用“LightGBM 更复杂”提前宣布它会胜出？

- [scikit-learn Ridge API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [LightGBM LGBMRegressor API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html)
- [LightGBM 参数说明](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
- 本项目[主开发计划第 8 节](../research_development_plan.md)规定具体网格与平局规则；实现时按锁定版本核对 API。

[下一章：评价与回测](05_evaluation_backtest.md)
