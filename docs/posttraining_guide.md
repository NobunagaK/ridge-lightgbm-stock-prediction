# 阶段 E 工程指南：后训练、验证选择、恢复与冻结预测

本指南说明实际接口、输入输出、预算、恢复条件和故障定位。原理、完整推导、手算、反例及练习见[第 14 章深入讲义](learning/14_powell_posttraining.md)；逐步实验见 [08_powell_extension.ipynb](../notebooks/08_powell_extension.ipynb)。[阶段 E 展开计划](stage_e_development_plan.md)负责范围与验收，[扩展协议](powell_prediction_posttraining_research_plan.md)负责研究口径，四者分别维护。

阶段 E 是 Ridge/LightGBM 课程主线之外的研究扩展，顺序为 **4 → E → 5 → 6 → 7**。登记的方法、对照与预算完整实现，效果由实验检验，不预设成功。以下命令描述接口；真实云端实验 `stock-ranking-02` 已完成，结果和证据见[实验索引](../results/stock-ranking-02/README.md)，本地独立重训证据尚未提供。方法定义、合成检查和市场结果分别登记。阶段7主线/E联合冻结和测试入口已合入main，验收证据按版本单独登记；见[完整工程指南](reproduction_report_guide.md)。复核问题、源码/文档证据与待验边界统一登记在[阶段 E 审核清单](stage_e_review_checklist.md)，修复已落盘和复验通过分别记录。

## 1. 运行环境与三种计算用途

使用仓库锁定的 Python 3.12 环境、NumPy CPU float64 和已有 scikit-learn Ridge；不增加 PyTorch、GPU 或新绘图库依赖。绘图在 Notebook 内核中完成，计算通过项目环境调用正式接口。环境设置保持 `uv.lock`，不要为了运行本章把依赖自动升级到最新版。

```bash
uv sync --frozen --system-certs
source .venv/bin/activate
python -m stockrank.cli plan-posttraining
```

`plan-posttraining` 只打印登记计划，不读行情、不拟合、不产生实验成绩。资源估算先看调用数和数据规模，再用合成实验测量实际耗时；15 个参数不代表整套验证只执行 15 次计算，也不能预先保证一两分钟完成。

| 用途 | 范围 | 能得出什么 |
| --- | --- | --- |
| 18 步阶段 E Notebook | 手算、机制检查、五组小闭环、恢复与负例；明确合成水印 | 学习原理、核对接口和计算行为 |
| CLI `--teaching` | 保留完整 144 条核心曲线、四节点、18 条消融和最终种子；更新预算为正式值的 1/8 | 小预算合成端到端工程检查 |
| 正式研究 | 完整登记预算和真实固定开发快照 | 依照冻结协议产生研究证据，不能由合成运行代替 |

`--teaching` 要求来源面板清单明确写有 JSON 布尔值 `synthetic: true`。不能把真实数据改名为 synthetic，也不能仅在命令旁注“教学”就绕过来源要求。Notebook 五组机制例子的预算更小，不能把它与 CLI 的完整教学网格混为一谈。教学与研究的 `purpose`/`mode` 随产物传递，教学选择不会升级成正式参数选择。

## 2. 源码职责与公共 API

| 文件 | 核心职责与接口 |
| --- | --- |
| [splits.py](../src/stockrank/posttraining/splits.py) | `split_posttraining(panel, validation_year)`；A/B/V/C-SUP 窗口、成熟标签、逐行 membership |
| [initialization.py](../src/stockrank/posttraining/initialization.py) | `fit_reference`、`fit_supervised_control`、`verify_reference`、`Reference`、`transformed_panel`；内部八 lambda、全段重拟合、d0 与同折来源绑定 |
| [policy.py](../src/stockrank/posttraining/policy.py) | `LinearPolicy`；归一化评分、收益预测、固定参考、Gaussian score 与 KL |
| [rewards.py](../src/stockrank/posttraining/rewards.py) | `Week`、`rank_ic`、`weeks_from_panel`；平均秩、只读真实标签秩缓存和完整周资格 |
| [spsa.py](../src/stockrank/posttraining/spsa.py)、[policy_gradient.py](../src/stockrank/posttraining/policy_gradient.py) | 纯数组奖励梯度估计；不解析日期、不自行选超参数 |
| [optimizers.py](../src/stockrank/posttraining/optimizers.py)、[controls.py](../src/stockrank/posttraining/controls.py) | 全梯度裁剪、Adam、C-RANK 成对损失 |
| [trainer.py](../src/stockrank/posttraining/trainer.py) | `CurveConfig`、`run_curve`、`load_checkpoint`；单曲线状态机、三个 RNG、更新与成本账本 |
| [protocol.py](../src/stockrank/posttraining/protocol.py) | `posttraining_plan`、`ablation_plan`；登记曲线、节点、种子和预算 |
| [persistence.py](../src/stockrank/posttraining/persistence.py) | `save_policy`、`load_policy`、`verify_policy`；预测包，不能替代训练 checkpoint |
| [artifacts.py](../src/stockrank/posttraining/artifacts.py) | 有限 JSON、输入副本、来源指纹、顶层清单及目录库存 |
| [ledger.py](../src/stockrank/posttraining/ledger.py) | 先登记后计算的验证、诊断和重试事件；中断未知成本与重复工作留档 |
| [measurement.py](../src/stockrank/posttraining/measurement.py) | 每次运行的分段墙钟、跨恢复汇总和进程峰值 RSS；硬中止尾部不冒充已知 |
| [diagnostics.py](../src/stockrank/posttraining/diagnostics.py) | `diagnostic_plan`、`run_diagnostics`、`verify_diagnostics`；已知关系、完整打乱训练标签后的重新训练与原验证标签评价 |
| [runner.py](../src/stockrank/posttraining/runner.py) | 开发搜索、重算选择、最终 17 个预测器、开发预测与包级核验 |
| [cli.py](../src/stockrank/posttraining/cli.py) | 九个终端命令；调用相同正式接口，不另建教学算法 |

包级接口如下；返回的 `Path` 指向新建运行目录，`verify_*` 返回核验后的清单，不重新拟合模型。

```python
from stockrank.posttraining.runner import (
    run_posttraining, verify_posttraining,
    fit_final_posttraining, verify_final_posttraining,
    predict_posttraining, verify_posttraining_predictions,
)

# 需要真实存在、经过审计且声明 synthetic=True 的合成面板目录。
run = run_posttraining(panel_path, output_dir, teaching=True)
verified = verify_posttraining(run)
```

`run_posttraining(panel_path, output_dir, *, teaching=False, resume=None, source_snapshot=None)` 的 `panel_path` 是面板包目录，不是任意 CSV。`source_snapshot` 仅为旧面板补充可核验的原始快照证据，不覆盖其既有哈希。低层 `run_curve(policy, weeks, config, seed, output_dir, *, resume=False, stop_after=None)` 用于一个已经合法构造的曲线；低层函数无法仅凭数组证明数据来自哪个历史时期，日期与来源约束由上游受控入口承担。

## 3. 输入检查与时间边界

正式入口首先调用已有面板核验，要求清单 `purpose=development_panel`、审计 `status=checks_passed`、精确 F1/F2/F3 特征注册、`panel.csv` 哈希与审计行数一致。源表经过时间契约校验；本入口不接受 holdout 面板，也不会临时联网下载替代数据。产物输出必须位于输入包之外。

新 `build_panel` 将已核验快照清单的原字节保存为 `source_snapshot_manifest.json`，登记其 SHA，并从来源传播 synthetic 类别。已有面板若缺此证据，不修改原清单：在 `validate-posttraining` 或 `predict-posttraining` 显式传 `--source-snapshot <原快照目录>`，程序核验快照并匹配原面板已登记的 `source_manifest_sha256` 与 `run_id`。最终及预测包复制同一证据；未知来源不默认是真实行情。新研究入口拒绝 synthetic 输入并提示使用 `--teaching`，新预测要求模型与输入来源类别一致。旧明确标记 synthetic 的独立教学包仍按其契约读取；旧完成包的只读核验按旧 schema 解释，不能通过改标签升级用途。

新快照默认下载标记 `acquisition_backend=yfinance`，自定义 fetcher 为 `custom`；custom 没有明确 synthetic 证据时是 unknown，混合 backend 同样未知，不进入新研究/教学。既有缺 backend 字段的原 Yahoo 快照按原来源记录核对。完整复用继承 provider/backend/合成生成器信息；部分合成快照拒绝通过网络重试混源，不能把 custom 一律当 synthetic。

扩展固定使用 F3 15 列。四个开发评价年是 2020—2023；每一折 B 是评价年前两个完整年度，A 从 2016 年开始直到 B 起点。最终拟合 A=2016—2021，B=2022—2023。分段按纽约时间入场年，标签必须在该段截止前严格成熟，恰好等于截止仍不可用。

`PosttrainingSplit` 保留 `a`、`b`、`validation`、`c_sup`、`membership` 和 `metadata`。各数据框保留完整信号横截面；不可用于当前角色的标签会被遮蔽并保留原因。不能先 `dropna(y)` 再判断该周是否达到 40 只信号合格股票。

| 条件 | 实际规则 | 常见误解 |
| --- | --- | --- |
| 信号周 | 信号时点合格股票至少 40 只 | 把后来有标签的股票数当作信号资格 |
| 奖励活动集合 | 信号合格、当前截止前合法有限标签至少 2 只，标签截面非常数 | 在后训练中额外要求至少 40 个成熟标签 |
| B 周抽样 | 每次无放回抽 8 周；下一次可再次抽到同一周 | 全过程只用一次数据，或不足 8 周改成有放回 |
| 预处理 | A 内部选择和全 A 重拟合各有自己的训练统计；B/V 只变换 | 在 B 上重新拟合标准差以稳定更新 |
| C-SUP | 复用全 A 变换及 d0，独立内部选 lambda，以完整成熟 A+B 重训系数和截距 | 直接拼接已在 A/B 边界删行的两段表 |

membership 一行对应一个源 `row_id`，包含原时点、资格与标签原因，各角色的成员资格、监督资格、排序资格、排除原因，以及 `c_sup_internal_boundary_extra`。`split.json` 另保存两次内部验证年度、各角色行数和有效周数、C-SUP 跨内部边界新增行号。排查“为什么某行不训练”应先查 membership，不改模型去容纳不合法行。

两次内部选参也保留逐行证据：`a_internal_train`、`a_internal_validation`、`c_sup_internal_train`、`c_sup_internal_validation` 四组前缀各有 `_member/_label_available/_supervised_eligible/_rank_eligible/_exclusion_reason`。成员归属按纽约入场时点；2019 年末的信号可在 2020 年入场，不能仅凭信号日期拒绝。内部周键必须唯一、时点合法，八个候选共用同一可评价周，不通过各自删周制造更高均值。

## 4. 初始化、单位与预测输入

A 参考与 C-SUP 各比较八个注册 lambda；以内部验证周度 Rank IC 选择，近似平局取较大 lambda。Ridge `alpha=n_train*lambda_normalized`。A 选择完成后重拟合全 A 的变换和 Ridge；C-SUP 选择保持该 A 变换。`Reference` 保存预处理、参考策略、八候选选择记录和元信息，加载只恢复，不 `fit`。

读取一份格式正确的 `Reference` 并不足以证明它属于当前折。`verify_reference(reference, split, *, role, a_reference=None)` 进一步绑定 fold、`A_reference`/`C_SUP` 角色、实际监督行和完整原始 A 输入、内部训练/验证输入哈希、共同周、A 预处理及 d0。C-SUP 必须传当前折的 A 参考；`selection.train_inputs_sha256/validation_inputs_sha256` 保存两次内部选择的输入依据。恢复沿用这项核验，不能把另一折或打乱标签前的参考接入当前曲线。

参考的 `d0` 是 A 有效周中参考预测截面方差的周均值再开方，每周方差使用 `ddof=0`。`d0<=1e-8` 为退化，不允许用 B/V 的数据修补。固定 `theta0=beta0/d0`、`b0`、`d0`、`sigma=0.30`；后训练仅改变 15 维 theta。

```text
原始工程特征 F3
  → 保存的 A 截尾阈值
  → 保存的 A 标准化
  → mu = b0/d0 + X @ theta              # score_norm
  → predicted_return = d0 * mu          # y_pred_return
```

`score_norm` 用于 Rank IC；`y_pred_return` 才与收益标签比较 MSE/MAE。它们不是两次训练，也不能把归一化分数直接代入收益误差。评估和预测不加 Gaussian 噪声，种子分别保存，不先做五种子集成。

单模型加载示例：

```python
from stockrank.features import FEATURE_GROUPS
from stockrank.posttraining.persistence import load_policy

predictor = load_policy(model_directory)
# panel 已经通过上游来源、时间、资格检查。
raw = panel.loc[panel.eligible, list(FEATURE_GROUPS["F3"])]
score = predictor.predict_scores(raw)
returns = predictor.predict_returns(raw)
assert len(score) == len(raw) == len(returns)
```

`LoadedPolicy` 提供 `.feature_names`、`.reference`、`.policy` 和复制返回的 `.metadata`。输入必须是**预处理前**的精确有序 F3 特征表；缺列、多列、重复列、乱序、非有限或非实数值拒绝。不能为了“方便”让加载器按交集自动挑列，也不能把已经标准化的表再次传入形成双重变换。

## 5. 完整合成 CLI 流程

以下路径是占位示例，必须替换成实际包目录。先在阶段 E Notebook 完成小规模机制实验，再按需要执行完整教学网格；不要把整个代码块未经替换粘贴运行。

```bash
# 只检查已有面板，不下载、不训练
python -m stockrank.cli verify-panel --panel data/panels/<合成面板目录>

# 144 条核心曲线 + 18 条消融；教学预算为正式值的 1/8
python -m stockrank.cli validate-posttraining --panel data/panels/<合成面板目录> --output-dir artifacts/posttraining --teaching

# 使用上一命令打印的完整目录；重算节点预测、周表和全局选择
python -m stockrank.cli verify-posttraining --run artifacts/posttraining/<开发运行目录>

# 实际拟合两个确定性对照 + 三方法各五个种子，共 17 个预测器
python -m stockrank.cli fit-final-posttraining --validation artifacts/posttraining/<开发运行目录> --output-dir artifacts/posttraining_final
python -m stockrank.cli verify-final-posttraining --models artifacts/posttraining_final/<最终运行目录>

# 仅产生开发面板预测；不计算研究统计或交易回测
python -m stockrank.cli predict-posttraining --models artifacts/posttraining_final/<最终运行目录> --panel data/panels/<合成面板目录> --output-dir artifacts/posttraining_predictions
python -m stockrank.cli verify-predictions-posttraining --predictions artifacts/posttraining_predictions/<预测运行目录>
```

`fit-final-posttraining` 从已经核验且完整成功的开发包读取选择，不接受手写胜者 JSON。它继承教学/研究用途，不提供一个把教学胜者改为研究胜者的开关。最终拟合失败种子必须保留，不能换种子补足五条好看的结果。最终包 `joint_protocol_frozen=false`；最终拟合完成时，联合冻结与测试访问条件仍未满足。

最终参数在同一开发面板上的预测属于样本内输出，供恢复和接口核验，不能当作开发验证成绩。开发比较必须使用各折只由该折 A/B 拟合、在其 V 年产生的保留预测；真正的留出期预测使用阶段7的联合冻结、模型绑定和独立测试入口，不能放宽本开发预测命令。

真实训练阶段使用正式来源面板并省略 `--teaching`，同时遵守本项目完整开发先于真实训练的约定。接口可调用不等于研究的上游条件已就绪。检查命令成功也不是预测来源真实性或研究有效性的充分证明。

## 6. 开发运行包目录与选择重算

运行标识由 UTC 时间和随机后缀组成。下列为正常完成包的主要结构，实际曲线 ID 和文件库存以清单为准：

```text
<开发运行目录>/
  run.json                          稳定运行头：模式、来源和不可变输入哈希
  plan.json                         完整注册计划
  inputs/
    panel.csv
    source_panel_manifest.json
    source_snapshot_manifest.json   来源快照证据；旧明确教学包按原契约
  folds/2020/                       2021、2022、2023 同结构
    split.json
    membership.csv
    reference.json                  A 内部选择、A 预处理和参考
    supervised.json                 C-SUP 内部选择与完整 A+B 重拟合
    C-FROZEN/{predictions.csv,weekly.json}
    C-SUP/{predictions.csv,weekly.json}
  curves/<trial_id>/
    latest.json
    checkpoints/step_000064.json     研究评价节点，SPSA 步数另有登记
    recovery/step_000052.json        恢复归档示意；不是新增候选
    validation/<step>/{predictions.csv,weekly.json}
  trials.json
  candidate_summary.json
  selection.json
  ablations.json
  ablations/<trial_id>/...
  cost_ledger.json                   验证/内部选择/诊断/尝试事件
  runtime/<attempt-id>.json          每次启动/恢复的分段测量
  failures.json
  manifest.json
```

初始化失败时保留错误；如果是八 lambda 选择失败，还可保留 `failed_internal_selection.json` 中的候选证据。失败包不一定拥有成功包的所有文件，不能通过复制空文件伪造完整结果。

每个方法有四组学习率/KL 配置，四个节点，四评价年、三个种子。一个候选是“方法 + 配置 + 节点”，需要所有评价年和种子的有效证据。选优按各共同评价周的种子平均 Rank IC 再按周平均，遵守全局最高分 `1e-6` 容差和平局次序；不能先每年选一个赢家再拼起来，也不能把单条曲线最佳节点当成最终选择。

`verify_posttraining` 以保留面板重新构造时间分区，核对 membership；恢复参考及节点策略重算确定性预测，重算周表，再重建候选与选择。完成包还需要登记的 18 条消融完整。消融只继承相应胜者的学习率和节点，分别关掉 KL 或 PG 的 LOO，不另开搜索。中断包可以保留可审计状态，但不能成为最终拟合的合格输入。

每个节点的 `evaluation` 明确保存 `status`、`common_weeks`、`invalid_common_weeks` 和 `reasons`。消融另存 `training_status`：训练完成但无共同可评价 IC、或共同周预测常数时，顶层条目是 `invalid_evaluation`，不是有效成绩。`manifest.ablations_invalid_evaluation` 汇总这类条目。完整执行且诚实保留无效消融，可以完成执行审计；无效 IC 不能改为零或删除，也不因诊断性消融无效而替核心方法更换胜者。失败、中断与尚未执行则仍是不同状态。

训练较晚节点失败时，较早合法节点的存在不等于该候选已自动胜出：它仍须满足全部所需评价年、种子和选择规则。不能仅过滤失败行后对余下结果计算平均，掩盖缺少证据。

## 7. 预算和性能账本

三种优化方法每步均无放回抽 8 个完整周。只有 E-PG 与 E-SPSA 采样 Gaussian 动作：PG 每周 8 个独立动作，SPSA 每个方向的正负两侧各 8 个共用噪声的动作；C-RANK 使用确定性成对损失，不采样 Gaussian 动作。PG 每步 `8×8=64` 次周 Rank IC；SPSA 每步四方向、正负各一次，`8×8×4×2=512` 次。相同预算坐标下，PG 的更新次数是 SPSA 的八倍。

| 方法 | 正式更新节点 | 每步训练 reward 调用 | 一条完整曲线训练 reward |
| --- | --- | --- | --- |
| E-PG | 64、128、256、512 | 64 | 32,768 |
| E-SPSA | 8、16、32、64 | 512 | 32,768 |
| C-RANK | 64、128、256、512 | 0 | 0；另计股票对与更新数 |

96 条随机方法核心曲线最多使用 `96×32768=3,145,728` 次训练 reward。C-RANK 的相应节点是更新预算对齐，不能为它编造 32,768 次并未发生的 Rank IC。18 条消融、验证评分、内部选 Ridge、最终拟合、机制诊断和失败重试分别计数；核心 reward 上限不是全部计算成本。

教学完整网格将各更新节点除以 8，核心随机方法 reward 上限为 393,216。Notebook 五组例子使用 PG/C-RANK 8 步、SPSA 1 步，两个随机方法各 512 次训练 reward；这只是一次小闭环，不能报告为正式预算。

单曲线账本分开保存 `training_steps`、`training_reward_calls`、`training_pair_evals`、`validation_rank_ic_calls`、`diagnostic_calls`、`retry_overhead` 与实际消耗字段。验证发生在编排层，不能因为单曲线账本的验证字段为零就断言整个搜索没有验证成本。A 和 C-SUP 各八候选加一次最终重拟合，成功四折上限 72 次 Ridge 拟合，最终段另 18 次；相关内部评分记录在参考的选择证据中。

编排层的 `cost_ledger.json` 将 `internal_validation`、`validation`、`diagnostic`、`retry` 分开，先写 running 事件，再记录已知调用数和完成状态；恢复后的重复评价追加事件，不覆盖旧次数。未完成事件保留 `calls=null`，不是零次。顶层 manifest 的 `resources` 汇总已知成本和未知事件；若计量不完整，不应把某个已知小计写成精确总量。此账本由单个编排器顺序写入，不是可供多个进程同时追加的数据库。

`resources.ledger_calls_known` 只反映编排事件；`training_actual_costs_complete` 还要核对各曲线的实际训练账本，`all_calls_known` 汇总两者。固定 B 探针的 Rank IC 单列为 `curve_diagnostic_rank_ic_calls_known`，曲线内部时间单列 `curve_phase_seconds_known.training_seconds/diagnostic_seconds`，不并入训练 reward 配额。即使核心逻辑恰好完成 512 步，中途重复或未知的物理调用也不能被这个逻辑计数抹掉。

每次启动/恢复在 `runtime/<attempt-id>.json` 记录一段测量。顶层 `runtime.phase_seconds_known` 按阶段累加；`elapsed_seconds_known` 是已持久化总用时，出现硬中止未结算尾部时 `unknown_tail_attempts>0` 且 `elapsed_seconds=null`。`process_peak_rss_bytes_observed` 是各次进程生命期已观察 RSS 峰值的最大值，包含原生数值库分配，也可能包含同一进程此前工作；它不是算法独占内存，也不是各次峰值之和。不支持测量的平台为 null。曲线内部计时与编排训练阶段有包含关系，不能相加伪造总墙钟。

公平预算不等于耗时完全相等。排序、矩阵乘法、pairwise 对数损失、检查点写入和包校验均有实际成本。报告应分别列训练 reward、更新次数、pair evaluations、验证/诊断、重试及总用时；不能以“全部 NumPy”推导固定倍数的加速。

### 7.1 固定 B 探针与 SPSA 扰动日志

新 checkpoint 在候选节点、更新完成后，对固定的 B 周子集测当前 theta。`diagnostic_spec` 按周键排序等距取最多 8 周，固定 `noise_seed=548709`、每周 8 个动作，范围写明 `training_B_after_update_not_validation`。每次重新生成同一独立噪声，不消耗 `weeks/noise/directions` 三条训练流，也不进入参数选择。

`diagnostics` 每条保存确定性 IC、每周 `ddof=0` 评分标准差的周平均、KL、theta 的 L2 漂移、带噪声奖励和逐周明细。正常 8 周需要 `8 + 8×8 = 72` 次额外 Rank IC；记入 `budget.diagnostic_calls`，不算训练 reward。任一固定周指标不可用时，该项聚合为 null 并保留 `partial`/原因，不只平均剩下的好周；探针失败不自动证明训练失败。

Notebook 为显示短轨迹，在 PG/C-RANK 的 2/4/8 步和 SPSA 的第 1 步采同一探针，仍只训练 8/1 步；起点与 C-SUP 控制参考另计 144 次探针 IC。C-SUP 的 policy 有自己的监督参考，针对其自身计算的 KL=0 不表示它相对 A 没有变化，因此图中的 C-SUP 只作 IC、reward、评分标准差参照，不拿其 KL 与 A 起点的后训练 KL 直接比较。

SPSA 轨迹的 `probe_reward_mean` 是正负参数扰动位置的奖励平均，`reward_semantics=plus_minus_parameter_probes`；`reward_mean` 和 `objective_before_update` 为 null。它不等于当前 theta 的目标值。当前策略的可比较指标从上述 `diagnostics` 读取；不要将两个名字都含“probe”的量混成同一条学习曲线。

## 8. 单曲线 checkpoint 与一致恢复

新训练状态 schema 为 `stockrank.posttraining_checkpoint`，`schema_version=2`。与预测包不同，它必须保存足够信息继续同一随机轨迹：

| 状态类别 | 保存内容 | 漏掉后的后果 |
| --- | --- | --- |
| 参数参考 | 当前 policy、initial_policy、theta0、b0、d0、sigma | 恢复后优化另一问题 |
| 优化器 | 更新步号、Adam m/v/时刻，SPSA 迭代号 | 下一步学习率或方向不同 |
| 随机性 | `weeks`、`noise`、`directions` 三个独立 PCG64 状态 | 批次、动作或扰动方向改变 |
| 输入和实现 | 周键、数组与配置指纹、源码哈希、精确运行时版本、float64/平台/BLAS/线程记录 | 旧状态接上新数据、算法或数值执行环境 |
| 审计 | 完成步预算、重试、轨迹、节点清单、恢复归档、错误、状态 | 隐藏失败或重复使用预算 |

每个更新先取 8 个不重复周，构造奖励梯度与解析 KL，组合完整梯度后裁剪到 L2 范数 5。PG/C-RANK 使用 Adam `beta1=0.9,beta2=0.999,eps=1e-8`，无 weight decay；SPSA 使用登记的迭代衰减。发生失败时，成功更新步数不前进，失败尝试的成本另记，并保存更新前随机数/Adam 状态，不能把半次更新当成完成。

JSON 使用有限数和显式字段，不使用 pickle；状态带内容校验值。写入通过同文件系统临时文件、刷新和原子替换发布；先发布被引用归档，再发布 `latest.json`。每步保存 latest；评价节点及每约 10% 预算或 5 分钟另留归档。恢复归档是恢复保障，不增添验证候选。

v2 的 `generation` 与 `publication.pending_paths` 区分数学更新和文件发布。若节点/归档发布失败，尽可能将已知状态和成本持久化到 `interruption.json`；`read_curve_state` 读取最高有效 generation，恢复先补齐发布，不重算已提交更新。所有写盘均失败或强制杀进程仍可能留下未知尾部，因此这不是任意故障下零丢失的承诺。当前每步仍写完整轨迹 JSON，正式规模还需报告写盘成本，不能宣称已经优化为增量日志。

历史 v1 只能用 `load_checkpoint(path, replay_only=True)` 做只读回放，并由包级核验绑定该运行保留的源码哈希；不能由新代码继续训练，也不能把旧 SPSA 日志解释为新固定探针。v2 的正常恢复继续严格核对源码、依赖、数组、配置与数值环境。只读兼容不是忽略来源或迁移算法的开关。

底层合成恢复实验可以这样安排：

```python
from stockrank.posttraining.trainer import run_curve

# initial、weeks、config 已由合成教学步骤合法构造。
partial = run_curve(initial, weeks, config, 11, interrupted_directory, stop_after=3)
resumed = run_curve(initial, weeks, config, 11, interrupted_directory, resume=True)
continuous = run_curve(initial, weeks, config, 11, continuous_directory)
```

比较同环境连续与恢复运行：参数及 Adam 浮点状态以 `atol=rtol=1e-12` 核对；步数、预算、RNG 状态和抽样序列应精确相同。耗时、更新时间、恢复次数本来就可能不同，不能以整个 JSON 字节相等作为唯一标准。只比较最终 Rank IC 也不够，两个不同参数可能产生相同排名。

完整开发包恢复使用原路径、原面板和原模式：

```bash
python -m stockrank.cli validate-posttraining --panel data/panels/<原合成面板目录> --output-dir artifacts/posttraining --teaching --resume artifacts/posttraining/<原开发运行目录>
```

研究恢复省略 `--teaching`，但必须与原运行一致。完整成功包会先核验后复用；失败候选不会自动换参数或换种子重试。源文件、`uv.lock`、依赖版本、面板字节或注册配置变化时，恢复应拒绝。先恢复原环境；确需改变方法则开新实验并保留旧记录，不能手改 checkpoint 哈希让它继续。

训练 checkpoint 还核验 `runtime_provenance`：float64、系统/架构/字节序、线程环境变量和实际 BLAS 的版本、架构、线程数等稳定字段。库安装路径和无关 OpenMP 池不参与比较。这个严格要求用于继续同一训练轨迹；独立预测包不绑定原 CPU 或线程设置，跨机器前向恢复仍按下述容差比较。

进程被强制杀死或机器失联时，最后一次持久化之后已经花掉的计算可能无法精确观测。不能把账本已记录值宣称为所有物理消耗的精确值；应报告已记录成本和可能未记录的尾部工作。顶层运行头绑定不可变输入，单曲线验证各自状态；强制中断留下的旧终态清单不应被当作最新成功结论。

训练账本另有 `retry_overhead.unknown_events`/`unknown_updates` 及 `actual_costs_complete` 等状态，用于明确标识这种未完全观察的工作。不要通过将未知字段改成零来让表格好看；恢复一致性针对已提交的逻辑轨迹，不承诺失联时也能准确测出每次物理调用。

## 9. 最终预测器包与版本策略

完整成功最终包有两个确定性对照 `C-FROZEN`、`C-SUP`，以及 C-RANK、E-PG、E-SPSA 各五个固定种子 `[11,29,47,71,101]`，合计 17 个预测器。目录主要包含：

```text
<最终运行目录>/
  inputs/{panel.csv,source_panel_manifest.json,selection.json,
          source_validation_manifest.json}
  split.json
  membership.csv
  reference.json
  supervised.json
  curves/<方法-种子>/...
  models.json
  models/<模型标识>/
    reference.json
    policy.json
    metadata.json
    manifest.json
  manifest.json
```

`models.json` 登记每个模型的方法、种子、状态、路径、成本和同环境恢复误差。最终模型使用选中配置与选中步数；重新执行最终 A 内部初始化以及 C-SUP 内部选择，从对应参考重新训练，不能直接把某个开发折的权重改名最终权重。

单模型 schema 为 `stockrank.posttraining_policy_package`，`purpose=posttraining_policy`、`input_space=raw_F3_feature_columns`、`dtype=float64`。清单只登记三个内容文件及其哈希；模型目录不得多出未登记文件或符号链接。`reference.json` 包含冻结预处理与初始选择证据，`policy.json` 保存最终系数与固定参考，`metadata.json` 绑定方法、用途、种子、配置和预算。

版本策略是 `exact_runtime_versions`：Python、NumPy、pandas、SciPy、scikit-learn 的版本必须精确匹配，当前没有自动迁移器。这个保守策略使相同环境下的恢复可解释，不代表 JSON 数值在所有其他版本都不能使用。迁移需要独立验证与新版本策略；不能编辑版本字段绕过拒绝。

`verify_policy` 同时核对 schema、文件库存、SHA、版本、固定参考、方法与预算语义；`load_policy` 只加载参数和预处理，不恢复优化器、不重新 `fit`。低层单包可用于清楚标记的教学机制例子；正式 17 模型包还要经过 `verify_final_posttraining` 的选择来源与完整库存核验。

预测包与 checkpoint 的关键区别：前者足以重现预测，后者足以继续训练。保存 theta 而缺少 A 变换、d0 和列模式不足以正确预测；保存预测包也不足以接续同一 Adam/RNG 轨迹。

## 10. SHA、文件权限与证据边界

SHA-256 证明内容相对所信任清单没有改变。若有人同时改文件和清单，它本身不提供作者身份或真实性认证；语义交叉核验可以发现部分不一致，也不是数字签名。固定源数据、可信 Git 提交、选择记录和人工审查各承担不同证据作用。

完成的预测器及最终/预测包普通文件设置 `0o444`，目录保持可遍历和管理；不能把目录也改成 `0o444`。POSIX 权限不是不可破解的防篡改系统，Windows、云盘和压缩包解压可能不保留相同权限。跨平台核验依赖保存内容、清单与语义，而不是把只读位当成成功的唯一标准。

失败/中断包保留供审计和适用的恢复，不能写入 `completed` 伪装成功。实验输出、认证、原始行情、RNG 大量中间产物和训练模型保持在忽略目录中，不提交 Git；教学需要的公式、源代码、元数据示例与检查说明可以提交。

## 11. 独立 E 预测 schema 与下游交接

E 预测包使用自身 schema，不改动主线 R1—L3/B0/B1 的已有格式：

```text
row_id, signal_session, ticker, specification, seed,
score_norm, y_pred_return, eligible, status
```

同一源行对每个预测器保留一行；两个确定性对照 seed 为空，其余保留真实种子。信号不合格行仍保留，预测为缺失且 `status=signal_ineligible`，不能通过删行改变不同模型的评价集合。合格行使用确定性均值，无 Gaussian 采样；`score_norm` 与 `y_pred_return` 一起保留。

包内保留源面板/清单、模型来源清单、17 个小型预测器副本、`models.json`、`policies.json` 和 `predictions.csv`。政策明确 Rank IC 使用 score、MSE/MAE 使用收益预测、`ensemble=false`、`metrics_computed=false`。核验从保留预测器重新生成分数和收益，以 `atol=rtol=1e-12` 核对，同时核对行键、顺序、方法、种子、资格与缺失状态。

E 预测步骤不计算完整研究统计。阶段 5 的 [evaluation 模块](../src/stockrank/evaluation/)接收已核验的 E 开发预测或开发验证包，处理共同周、配对差、年度/seed 报告和登记区间；操作及字段见[评价技术指南](evaluation_guide.md)。H1/H2 仍为 8 周、5,000 次、固定种子及 97.5% 区间，4/13 周敏感性全部报告，主线使用自己的固定协议。阶段6的固定评分与同源日频价格独立账户回测已合入 `main`，交接及合成验收边界见[回测指南](backtest_guide.md)；阶段7联合冻结/封存测试入口已合入main，开发描述不能成为确认性测试。

## 12. 常见故障与处理顺序

| 症状 | 先检查 | 正确处理 |
| --- | --- | --- |
| 来源面板被拒绝 | manifest 的用途、审计、SHA、特征组和行数 | 恢复原审计包；不要只传一份重排 CSV |
| `--teaching` 被拒绝 | 来源是否明确 synthetic 布尔真值 | 使用教学生成的合成包；不要改真实来源标签 |
| 有效 B 周不足 8 | 信号资格、成熟标签、常数收益、membership | 诊断输入；保持无放回 8 周，不静默改预算 |
| d0 退化 | A 参考预测是否几乎相同、输入是否被误重复变换 | 保留失败；修实现或记录数据条件，不借 V 调尺度 |
| 内部选参失败 | 八候选状态、逐周指标、未成熟标签 | 读取失败选择证据；不手挑一个能跑的 lambda |
| NaN/Inf 梯度或损失 | 输入有限性、目标符号、固定动作、KL 方向 | 在独立机制例子定位，不靠删坏结果完成曲线 |
| 模型乱序列拒绝 | 原始 F3 列名和顺序 | 在调用处显式选择合法列；不要让加载器猜 |
| 恢复版本/指纹不一致 | 原 Python、锁文件、源码、数组、配置 | 恢复原环境或开新实验；不改状态内容欺骗校验 |
| 恢复后结果不同 | 三 RNG、Adam 矩/步数、完整梯度裁剪顺序 | 比较参数和状态，不能只比较最终排名 |
| 候选缺一个年或种子 | trials、节点状态、完整共同周 | 判候选无效，不平均剩下的成功部分 |
| 哈希不匹配 | 写入是否中断、文件是否手改、云盘复制是否完整 | 先保留现场，回到可信快照重新复制和验证 |
| 最终拟合/预测被拒绝 | 上游选择是否完整成功、17 模型是否齐全 | 修复上游失败并保留记录，不用单模型冒充完整包 |

排查顺序建议是来源 → 时间成员资格 → 变换/单位 → 数值机制 → 预算/状态 → 选择 → 下游。直接调大学习率或添加更多候选会改变研究问题，不能用来绕过数据契约错误。

## 13. Colab、离线 Notebook 与导出

阶段 E 的实验与验证入口是 18 步 Notebook。首次克隆默认使用 `main`，使用 CPU 即可；项目计算环境与 Notebook 展示内核分开，避免在正在执行的项目内核里再次 `uv sync`。每个实验解释图、手算和中间表，导出明确标识为 synthetic，不从合成图推断市场收益。

E 原工程与教学已合入 main；阶段 5 将 08 的统计步骤接入共享评价 API。[阶段 6 Notebook](../notebooks/06_backtest_costs.ipynb)也已合入 `main`；当前九本Notebook（01—08及总工作台）的 `REPO_REF` 和 Colab 入口统一为 `main`。已有 checkout 不自动更新或切换，须核对版本；08 的新统计步骤使用阶段 5 对应版本的验收记录，不套用下文旧版本证据。

Notebook 依次覆盖问题、双时钟、分段、资格、初始化、归一化、Gaussian、KL、SPSA、PG/LOO、Adam/C-RANK、五组、尺度陷阱、完整注册搜索、消融、恢复、统计交接和资源。完整网格展示不能只画四组示意后省掉注册计划；统计步骤的合成配对差及缺周分块示意，也不冒充已经执行 5,000 次 bootstrap 的研究区间。

在 Colab 临时本地盘计算和写原子 checkpoint，再将一致的输出副本/ZIP备份到 Drive。不要假设挂载云盘与本地文件系统具有相同的原子替换语义。断连后先恢复同一个包及锁定环境，核验，再决定继续；只保存几张图无法恢复训练。凭据不写入 Notebook 输出、模型包或 Git。

同一教学会话会保留并核验完整训练和诊断包，后续单元中断后复用已完成项，适用的中断项接续原状态；已失败 seed 不自动换种子重跑。诊断缓存包含来源、membership、参考、checkpoint、预测/周表和成本，不只是一张汇总表。换源代码、输入或模式后不能复用旧缓存冒充同一运行。跨方法图使用固定 seed—颜色映射，便于对照同一个 seed；颜色一致不意味着不同算法共享同一随机消耗轨迹。

Notebook 的 `export(download=False)` 默认只导出，Colab 显式传 `download=True` 可调用浏览器下载；下载失败仍保留 ZIP。浏览器授权、Drive 挂载和文件下载依赖真实 Colab 页面，离线 CI 通过不等于这些交互已经实机验证。是否已实机运行应在交付记录独立注明。

## 14. 验证证据与复现清单

离线检查分层：

1. 数学：Gaussian 固定动作 score、KL 和 pairwise 解析梯度的有限差分；Adam 手算；SPSA CRN 与方向；Rank IC 常数/平局处理。
2. Monte Carlo：负 MSE 可解析目标对照；独立 K 动作批次产生梯度样本，用批间 SE 与预定 `5SE + 数值容差` 判据，不能把同批相关 LOO 项当独立样本。
3. 时间与初始化：A/B/V 边界、C-SUP 跨内部边界、内部八 lambda、完整 A 重拟合、d0 与归一化回代。
4. 训练与恢复：无放回八周、两随机方法等 reward、裁剪时点、成本、失败、连续/恢复状态和严格版本拒绝。
5. 包与编排：完整注册任务、保存预测重算选择、17 预测器、精确输入 schema、损坏/不一致拒绝、跨进程恢复预测。
6. 教学：18 步实验、图表水印与说明、原理—代码对应、练习答案、输入输出和错误示范。

可先执行对应离线测试组，测试结果以本次实际命令输出和开发记录为准：

```bash
python -m pytest tests/posttraining
```

“保存后恢复预测一致”和“从原始输入独立重新训练复现”是两种检查。前者检验序列化、预处理和输入模式；后者还需要同一数据快照、注册计划、源码、锁定依赖、种子与执行顺序。同一数值环境的新进程预测容差为 `atol=rtol=1e-12`；跨平台恢复同一包，按收益单位检查 `atol=1e-6, rtol=1e-4`，并记录近似平局的排名变化。不能把这个前向容差套在跨机器独立重训上，也不承诺任意 CPU/BLAS 组合逐位相同；独立重训应保留环境差异并分析偏差。

交付时分别登记工程实现、离线测试、18 步 Notebook、知识讲义、工程指南、展开计划、真实训练、Colab 实机、独立复核和发布版本。各项证据分别支持相应结论；代码与文档变更应同步检查 README、计划和运行入口，确保版本与说明一致。

阶段 E 合并前的主线/扩展定向检查和当时六本最终版 Notebook 已通过：01—04 共 56 个代码格，08 为 21 个代码格/18 步，总工作台 16 个代码格，共 93 格。图表、导出哈希/CRC、完整模拟诊断及旧包只读核验分别见[审核清单第 5 节](stage_e_review_checklist.md#5-本轮已确证的专项证据)。最终全量 pytest 和对应提交远程 CI 的结果以[开发记录](experiment_log.md)及 GitHub Actions 为准，不预填总数。未运行真实股票训练，也未实测 Colab 浏览器认证/下载。

## 15. 已知关系与完整打乱训练标签的独立诊断

这组诊断单独创建 `purpose=posttraining_simulated_diagnostics` 的包；所有模式都是 synthetic/simulated。`diagnose-posttraining` 即使没有 `--teaching`，也只使用正式首个节点的预算运行模拟数据，不读取 Yahoo、不产生研究胜者、不解封测试。

```bash
python -m stockrank.cli diagnose-posttraining --output-dir artifacts/posttraining_diagnostics --teaching
python -m stockrank.cli verify-posttraining-diagnostics --run artifacts/posttraining_diagnostics/<诊断运行目录>
# 同输入生成规则、方法、预算、源码与环境恢复；保留所有旧失败与成本。
python -m stockrank.cli diagnose-posttraining --output-dir artifacts/posttraining_diagnostics --teaching --resume artifacts/posttraining_diagnostics/<诊断运行目录>
```

Python 接口是 `run_diagnostics(output_dir, *, teaching=False, scenarios=SCENARIOS, methods=METHODS, resume=None)`，以及只读 `verify_diagnostics(path)`。默认三场景为 `linear`、`nonlinear`、`regime_shift`，都含噪声，后者从 2020 年起翻转 `ret_1` 的已知关系；V 固定 2022。每场景使用 seeds 11/29/47，在 `original` 和 `shuffled_A_B` 两种条件下运行五组。后者只置乱每个训练周合格、有限、已成熟 A+B 标签的股票对应，保持原特征、掩码和未置乱 V；**重新拟合 A 参考与 C-SUP，再训练 B**。只打乱 B、继续用未打乱 A 模型，或者固定预测后打乱评价标签，都不能替代此诊断。

| 范围 | 训练与控制 | 随机方法训练 reward 上限 | Ridge 拟合上限 |
| --- | --- | ---: | ---: |
| 完整 CLI，正式首节点 | 54 条训练曲线＋36 个确定性控制记录；PG/C-RANK 64 步，SPSA 8 步 | 147,456 | 324 |
| 完整 CLI，`--teaching` | 同样 90 条记录；PG/C-RANK 8 步，SPSA 1 步 | 18,432 | 324 |
| Notebook 第 15 步 | 仅 linear＋PG，六条 8 步曲线＋12 个控制记录，三 seeds 和两条件均保留 | 3,072 | 108 |

这些是注册上限，不是已经运行的结果。初始化评分、固定 B 探针、V 评价、失败重试额外计数；诊断预算与核心 144 曲线、18 消融及最终 15 随机拟合分开。超参数预设为较小学习率与 KL=0.10，无网格、无模型选择；不能根据哪一个种子或场景好看而挑选展示。

包保存 `plan.json/run.json/trials.json/summary.json/cost_ledger.json/manifest.json`，原场景在 `scenarios/<场景>/panel.csv`，各条件/seed 的面板、membership、参考在 `runs/<组>/`，训练 checkpoint 在 `curves/<trial>/`，预测器在 `policies/<trial>/`，原 V 的预测/周表在 `results/<trial>/`。每项结果立即留档；中断异常提供 `artifact_path`，恢复接续同一包，已失败项不静默换 seed 重试。核验重建模拟关系、标签置乱、时间资格及冻结预测，不重新训练。

诊断条目 `completed/invalid/failed` 与 `evaluation_valid` 分别表达运行和评价证据；汇总只有三 seeds 全部有效才给组均值，否则保留缺失和单 seed 明细。整包的完成只意味着要求的有效或无效结果均已留档，不代表置乱后的均值恰好为零、每个 seed 都下降，或任一复杂方法必胜。对照应帮助定位泄漏、索引错误、初始化信号残留与关系变化；真实样本外结论仍须后续正式流程。
