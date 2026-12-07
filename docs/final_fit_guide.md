# 阶段 4 技术指南：最终拟合、模型包与开发面板预测

本指南说明输入输出契约、运行流程、持久化格式、兼容策略与故障诊断。原理、数学、手算和迁移练习见[深入知识讲义](learning/13_final_fit_persistence.md)，逐步合成实验见[阶段 4 Notebook](../notebooks/04_final_fit_persistence.ipynb)。项目范围与验收仍以[阶段计划](stage_delivery_plan.md)、[主协议](research_development_plan.md)和开发记录为准。

**当前边界：** 阶段 4 补齐从开发选择到六规格最终拟合、模型恢复及预测的工程链。工程检查使用合成输入；阶段 1—7 与 E 已合入 main，真实云端开发搜索与最终拟合已完成，见[结果索引](../results/stock-ranking-02/README.md)，本地独立重训证据尚未提供。`predict` 只接受经审计的 development 面板，输出预测，不计算 IC、MSE、区间或组合收益。联合 `freeze`、`evaluate-test` 及回测接口均已实现；正式研究须先完成两条开发选择并联合冻结，再最终拟合、绑定模型与访问测试，见[完整工程指南](reproduction_report_guide.md)。本指南的直接拟合示例用于独立合成教学，不代替该顺序。

## 1. 交付与组件职责

| 组件 | 负责什么 | 不负责什么 |
| --- | --- | --- |
| [splits.py](../src/stockrank/splits.py) `split_final_fit` | 从源面板选择最终合法训练行、保留 membership 与原因 | 不拼接重复 fold 行，不拟合模型 |
| [validation.py](../src/stockrank/validation.py) `verify_selection` | 从保留预测与原面板重新核对周指标、48 候选及六胜者 | 不运行新的搜索，不证明预测一定由登记代码真实生成 |
| [final_fit.py](../src/stockrank/final_fit.py) | 三组最终预处理、六模型拟合、保存/恢复比较、运行包验证 | 不追加候选、不选择测试成绩、不实现总协议冻结 |
| [persistence.py](../src/stockrank/persistence.py) | 单模型格式、元数据校验、冻结状态加载与严格特征预测 | 不自动修正错列、升级版本或重新 `fit` |
| [baselines.py](../src/stockrank/baselines.py) | B0/B1 信号分数与指标政策，保留不合格状态 | 不读取标签拟合、不实现 B2 组合、不计算评价 |
| [prediction.py](../src/stockrank/prediction.py) | 经审计开发面板的多规格预测包与核验 | 不接收 holdout 面板、不进行评价 |
| [cli.py](../src/stockrank/cli.py) | 参数解析、调用正式接口、呈现输出位置和失败状态 | 不建立第二套 Notebook 专属算法 |

## 2. 输入来源与前置条件

最终拟合入口接收**完整开发验证包目录**，不是一份手写 `best_params.json`，也不是某一个 fold 的模型对象。应包含已核验的面板/folds 来源、192 项任务记录、预测和周指标、48 候选汇总及六规格选择。

拟合前的 `verify_selection(validation_dir)` 执行以下关联检查：

1. 原验证运行状态为 `completed`，来源是开发期，未声称访问 holdout 或已有最终模型。
2. 验证包的任务与固定计划一致；失败候选可以留在记录中，但选中候选必须有四折完整有效证据。
3. 成功任务的预测行键、标签、资格和时间元数据与源面板一致；由保存预测重新计算周指标，比较已保存周表。
4. 从完整任务和周表重新生成 48 个候选汇总及六规格胜者，核对注册参数、全局最高分容差和平局规则。

这个核验不是重新训练。它约束“面板 → 保存预测 → 指标 → 汇总 → 选择”的内部一致性；若输入来源本身不可信，哈希与一致性不能替代真实性调查。

训练数据来自验证包中的源 `panel.csv`，重新应用最终分区。入场在纽约时间 `[2016-01-01,2024-01-01)`，信号合格、标签有限可用且退出/成熟/可用时点严格早于截止；内部跨年持有期保留。标签不可用、特征不合格或跨最终边界的行保留在 membership，不能进入监督拟合。

## 3. 从终端运行

以下命令假定工作目录为仓库根目录、项目 Python 3.12 环境已安装。尖括号路径需要替换为实际存在的合成运行目录，不能直接复制占位符执行。没有同一快照时先恢复输入；不要默默下载替代后继续称为同一实验。

```bash
uv sync --frozen --system-certs
source .venv/bin/activate

# 检查已有开发验证包；此命令不拟合模型
python -m stockrank.cli verify-validation --validation artifacts/validation/<合成运行目录>

# 会实际执行六次最终合成拟合，并在新目录保存模型
python -m stockrank.cli fit-final --validation artifacts/validation/<合成运行目录> --output-dir artifacts/final_models

# 使用上一条命令打印的完整输出路径
python -m stockrank.cli verify-final-models --models artifacts/final_models/<最终运行目录>

# 仅输出开发面板预测，不计算研究评价或回测
python -m stockrank.cli predict --models artifacts/final_models/<最终运行目录> --panel data/panels/<合成面板目录> --specifications R1 R2 R3 L1 L2 L3 B0 B1 --output-dir artifacts/predictions
```

`verify-validation` 是已有包校验入口；`fit-final` 还会调用更严格的 `verify_selection`，不能用前者的一行成功输出替代后者的完整选择核对。最终输出必须位于不可变上游输入目录之外；每次运行新建带运行标识的目录，不覆盖旧包。

核验最终拟合与保存加载流程时，可先运行 [阶段 4 Notebook](../notebooks/04_final_fit_persistence.ipynb)。它从小型合成面板实际生成一次开发选择，然后执行六次最终拟合；后续步骤复用并校验会话工作目录中的包，避免为画图反复搜索。没有真实行情参数胜者，也没有解封 2024—2025 测试。

## 4. Python API 与输入契约

| API | 返回与用途 |
| --- | --- |
| `split_final_fit(panel)` | `FinalFitSplit`：`train`、`assignments`、`metadata` |
| `verify_selection(validation_dir)` | 核验后的 `selection` 字典，不拟合 |
| `fit_final_models(validation_dir, output_dir, progress=None)` | 新建最终运行包的 `Path`；逐规格回调可显示状态 |
| `verify_final_models(path)` | 顶层 manifest；支持对结构完整的失败/取消包作审计 |
| `load_final_model(path, spec)` | 仅从完整成功六模型包恢复一个预测器 |
| `save_model(directory, fitted, preprocessor, specification=..., candidate=...)` | 将一个已拟合规格保存到不存在的新目录，不代替六规格运行编排 |
| `verify_model(directory)` / `load_model(directory)` | 单模型核验元数据 / 恢复 `LoadedModel`，不重新拟合 |
| `predict_baseline(rows, specification)` | 所有原始位置的 B0/B1 分数、资格与状态 |
| `baseline_policy(specification)` | 基准公式、用途和指标许可 |
| `predict_panel(models_dir, panel_dir, output_dir, specifications=None)` | 保存开发预测包，默认六模型加 B0/B1 共八规格 |
| `verify_predictions(path)` | 核验来源、精确政策、行键和状态；重算 B0/B1 固定公式逐值比较，不训练或评分 |

`LoadedModel` 提供 `.metadata`、`.feature_names`、`.n_train`、`.preprocessor` 和 `.predict(raw_feature_df)`。这里 `raw_feature_df` 必须仅含该规格的工程特征列，且名称、顺序与保存状态完全一致；这些值尚未截尾/标准化，标签不属于输入。返回一个与输入位置对齐的一维 NumPy 预测数组。

```python
from stockrank.features import FEATURE_GROUPS
from stockrank.final_fit import load_final_model
from stockrank.panel import verify_panel
from stockrank.splits import load_panel

predictor = load_final_model("artifacts/final_models/<运行目录>", "R3")
panel_path = "data/panels/<合成面板目录>"
verify_panel(panel_path)
panel = load_panel(panel_path)
eligible = panel.loc[panel["eligible"]]
# 显式按规格选择列；模型接口不会自行猜测调用方的列顺序
raw_features = eligible.loc[:, list(FEATURE_GROUPS["F3"])]
prediction = predictor.predict(raw_features)
assert len(prediction) == len(eligible)
```

上例是已核验输入后的低层调用演示；正式面板级预测使用 CLI 的完整审计路径。只有模型级 API 不可能仅凭一张没有日期/来源字段的特征表判断它是否来自 holdout，所以测试访问约束由受控面板入口和研究流程共同承担，不能称为任意手写 Python 都无法越过的权限系统。

输入缺列、多列、重排、重复、非实数或非有限值会在 `transform` 前拒绝。预处理不能通过自动挑列把错误掩盖。预测批次本身不触发 `fit`；相同特征行放入不同批次，其结果应保持一致。正确列模式的空输入可以返回空数组，不能借此隐藏原始面板缺行。

## 5. 最终训练运行包结构

完整成功包包含如下层次，运行标识和真实规格参数以实际产物为准：

```text
<final-run>/
  manifest.json                  # 顶层目的、状态、来源/输出哈希、环境
  membership.csv                 # 源面板所有行及最终纳入/排除原因
  split.json                     # 纽约边界、数量、特征组和分区语义
  trials.json                    # 六个规格的逐项状态、参数、警告及错误
  roundtrip.json                 # 保存前/加载后预测比较的结果与容差
  inputs/
    panel.csv
    selection.json
    validation_plan.json
    validation_trials.json
    candidate_summary.json
    source_validation_manifest.json
    source_fold_manifest.json
    source_panel_manifest.json
    final_fit_config.json         # 六规格、特征组、固定恢复容差
    pyproject.toml                # 源仓库可取得时保留
    uv.lock                      # 源仓库可取得时保留
  preprocessing/
    F1.json
    F2.json
    F3.json
  checks/
    R1_roundtrip.csv              # 每规格 row_id、before、after
    ...                          # R2/R3/L1/L2/L3
  models/
    R1/
      manifest.json
      model_meta.json
      preprocessor.json
      ridge.json
    ...                          # R2/R3 同结构
    L1/
      manifest.json
      model_meta.json
      preprocessor.json
      lightgbm.txt
    ...                          # L2/L3 同结构
```

最终包保留可移植的训练面板和选择交接证据；不把上游每个候选的全部预测/周表重复嵌入。完整逐周选择核验在拟合前对原验证包执行，最终包检查其保留的清单、摘要、任务与胜者关系。若要让另一个人独立追溯所有开发成绩，应同时保留原完整验证包，不能只发最终模型后声称交付了全部搜索证据。

顶层 `manifest.json` 的关键字段包括 `purpose="final_models"`、`schema_version=1`、运行 `status`、`planned_fits=6`、`fit_status_counts`、`models_fitted`、`final_models_fitted`、`holdout_accessed`、`training_rows`、来源哈希、依赖版本、Python 版本、源码摘要和文件清单。

`models_fitted` 计数已经返回拟合器的规格，可能包含后续保存/恢复失败的规格；它不等于成功模型包数。只有六项全部成功才把 `final_models_fitted` 置为真。判断是否可用于预测应检查整包状态，不能只看计数大于零。

## 6. 单模型格式与版本策略

| 内容 | Ridge | LightGBM |
| --- | --- | --- |
| 预测状态 | `ridge.json` 的有序 `coef`、`intercept`、特征与 schema | `lightgbm.txt` 原生 Booster 文本 |
| 预处理 | 冻结裁剪与 StandardScaler 状态 | 相同特征组的冻结裁剪状态；预测不标准化 |
| 元数据 | 规格、特征组、训练行数、注册候选、生效 alpha、库版本 | 同类元数据及原生树/迭代、参数信息 |
| 恢复对象 | 根据保存系数进行数值推理 | 恢复原生 Booster 推理 |

`model_meta.json` 的 `input_space` 为 `raw_feature_columns`；`feature_names` 是有序契约；`n_train` 必须与预处理记录一致。候选编号与参数、模型类型与规格、文件表示与元数据、数组维度都需互相匹配。LightGBM 实际树数可能因为不能继续有效分裂而少于设置的上限，不能仅靠 `n_estimators` 数字猜测原生文件内容。

模型 metadata 使用 `schema="stockrank.fitted_model"` 和 schema 版本 1；单模型 manifest 使用 `purpose="fitted_model"` 与成功状态。JSON 拒绝未知/缺少字段、重复键、NaN/Infinity 等非法或含糊状态，原生模型也需核对特征与参数。

当前 `version_policy="exact_runtime_versions"`，精确匹配 NumPy、pandas、scikit-learn、LightGBM 的保存时版本。运行在“差不多新”的环境不满足契约；首先用同 commit 与锁文件恢复环境。将来需要兼容新版本，应设计明确转换和验证，不编辑版本字符串骗过检查，也不让 `load` 自动训练一个新模型。

最终运行编排在整包写完后将普通文件设为只读，目录保留可进入权限；低层 `save_model` 单独调用不负责这个整包步骤。只读用于防误覆盖，哈希用于核对清单内字节，不是加密签名、数据真实性或研究有效性的证明。完整包应按规定范围复制，不能遗漏上层清单，或复制一部分后把它重新命名成成功包。

## 7. 恢复检查与独立重训分别做什么

`fit_final_models` 在每个规格拟合后，用训练段固定原始特征比较保存前预测和加载后预测，写入 `checks/` 与 `roundtrip.json`。这条包内检查在同进程中恢复新对象；阶段 4 Notebook 和测试另外在新 Python 进程中恢复，证明结果不依赖旧对象或隐藏内存状态。

| 模型 | atol | rtol | 前置条件 |
| --- | ---: | ---: | --- |
| Ridge | 1e-12 | 1e-12 | 同环境、同一保存状态、相同原始特征 |
| LightGBM | 1e-10 | 1e-10 | 同左 |

先检查一维形状、行数和有限性，再按 `np.allclose(before, after)` 比较 $|before-after|\le atol+rtol|after|$。不能用 `equal_nan=True` 让两次失败预测“相等”。`roundtrip.json` 记录各规格 `status`、`rows`、容差、最大绝对差和比较 CSV 路径；一项恢复失败会影响整个最终运行状态。

这不承诺其他设备上的独立重训逐字节一致。完整本地研究复现先核验包与加载预测，再从同一原始开发快照独立重做两条开发验证与最终拟合，比较所选配置、预测数值、排序和研究结果，并记录设备/线程差异。只用已有赢家重拟合是更窄的参数复验，不能替代阶段 7 `retrain` 的完整流程。第二台机器重复已接触的测试期也不是获得第二份独立未见证据。

## 8. 基准与开发预测的契约

`predict_baseline` 仅提取信号时已知字段，验证所有 15 个特征对应的共同资格。标签与退出后的结果不是输入依赖；删除或改变标签，不应改变 B0/B1 分数。

输出保留原始位置/index 和 `row_id`。合格行输出预测；不合格行保留 NaN 与 `signal_ineligible`。少于 40 个合格股票不阻止基准生成分数：40 股门槛在后续排序/组合评价处理，不能让它消灭原始信号记录。

| 规格 | 计算 | 政策 |
| --- | --- | --- |
| B0 | 合格行固定 0 | `allowed_metrics=["mse"]`；常数不是此基准的训练失败 |
| B1 | 合格行原始 `ret_20` | `allowed_metrics=["rank_ic"]`；有定义仍需满足后续共同样本与非常数条件 |

B1 不使用模型裁剪或缩放，不是下一周收益估计；不对它计算收益 MSE。B2 等权组合已由[回测模块](../src/stockrank/backtest/)实现；它不产生这里的收益预测，不能传入当前预测基准 API。

面板级 `predict` 需完整成功模型包和经审计 development 面板。它按规格提取固定有序特征，对所有信号合格行预测，缺标签仍保留。输出保存行键、资格/预测状态及来源信息；不以 label 是否可得缩小预测集合，不生成测试评价、收益曲线或交易。

不提供 `--specifications` 时默认输出 R1/R2/R3/L1/L2/L3/B0/B1；指定子集时必须使用互不重复的合法规格。新预测目录包含 `predictions.csv`、`policies.json`、`manifest.json` 及 `inputs/panel.csv`、`inputs/source_panel_manifest.json`、`inputs/source_model_manifest.json`。CSV 列为 `row_id, specification, prediction, eligible, status`，每规格保留全部源行；不合格行的分数为空，状态明确。Manifest 的 `purpose` 为 `development_predictions`，记录实际规格、面板行数、展开后的预测行数及来源哈希。

预测包不复制整个模型包，只保留模型来源清单；重放 Ridge/LightGBM 预测时仍需另行保留原完整模型包。`verify_predictions` 会核对来源模型 manifest 的目的与完成状态、各规格的精确指标政策、行键/资格/状态，并根据保留面板重算 B0/B1 的固定公式、逐值核对。它不拟合或计算评价指标，也没有模型本体可用于独立重算 R1—R3/L1—L3 的预测，不能把这部分结构/来源核验当成完整模型推理重放。

开发面板允许保留计划退出进入 2024 但标签缺失的末端记录，因为只记录日历时点没有读取测试价格；这类行可生成信号预测，但不能参与最终监督训练。真正包含 holdout 入场行或使用 holdout 退出价格的标签会被当前开发入口拒绝。

## 9. 失败、取消与返回语义

| 情况 | 处理与应读记录 |
| --- | --- |
| 前置验证/分区无效，或最终训练为空 | 拒绝拟合；不生成一个声称成功的运行包 |
| 某规格拟合、保存或恢复失败 | 保留该规格错误，继续记录其他规格；最终包状态为 `failed` |
| 用户中断运行 | 保存当前取消及尚未运行状态，保留包路径，再传播中断 |
| 已建包后的运行级异常 | 保留失败记录及可取得的产物，输出路径，再报告异常 |
| 已存在但完整的失败/取消包 | `verify_final_models` 可审计；`load_final_model` 拒绝作为完成产物使用 |

普通逐规格失败时，`fit_final_models` 可以返回一个失败包的路径；调用者必须读取 manifest 状态，而非把“函数返回了路径”当成功。CLI 同样需要根据运行状态决定退出结果。单模型保存成功不能绕过六规格完成条件。

CLI 成功返回 0，已保留但状态失败的最终包返回 2，输入或 I/O 错误返回 1，用户中断返回 130。中断及运行级异常时注意 stderr 中保留的包路径；路径存在本身不表示运行成功。

不要删掉失败项后手改顶层状态；不要在原只读目录中覆盖修复。先定位输入、规则或实现问题，保留原记录，再启动新运行。真实测试解封后若发生修复，还要遵守接触披露与受影响规格重跑规则，不能抹去第一次观察。

## 10. 技术决策与可核对的理由

| 决策 | 原因 | 验收证据 |
| --- | --- | --- |
| 从源面板重新做最终分区 | 避免重复 fold 行或丢失内部跨年样本 | membership、严格年界反例 |
| 三组预处理供六模型复用 | 比较模型时不改变共同输入资格/截尾 | 组状态与各模型子包状态一致 |
| 最终重训使用选定参数 | 区分设置选择与参数估计 | 选择包、注册网格、生效参数核对 |
| 保存完整联合预测函数 | 仅权重不足以恢复原始特征预测 | 极值裁剪/缩放手算、同/新进程恢复 |
| 严格输入顺序先于变换 | 避免变换层悄悄掩盖调用错误 | 缺列、重排、重复、非法数值反例 |
| JSON 与原生文本分工 | 保存明确数值语义，同时保留库的树表示 | schema、维度、原生参数和版本验证 |
| 失败包也保留 | 不隐去未完成规格和诊断证据 | 注入失败/中断测试、状态一致性 |
| 当前预测不做评价 | 阶段 4 只验证函数恢复与接口，不提前扩大研究范围 | 输出契约、holdout 拒绝、无评价调用 |

这些理由与坑位说明不能替代[知识讲义](learning/13_final_fit_persistence.md)的推导、手算和练习，也不能用几条通过日志替代 Notebook 的中间观察。

## 11. 常见故障的定位顺序

| 现象 | 首先检查 | 正确处理 |
| --- | --- | --- |
| 找不到源码或导入包 | 工作目录、解释器、uv 环境与 commit | 恢复同版本环境；不要在另一内核随手安装未锁定版本 |
| `verify_selection` 拒绝 | 原预测元数据/周表、候选汇总、六胜者与源面板是否一致 | 保留原包并追溯生成步骤，不手工改 best 参数 |
| 最终训练行数异常 | 纽约入场/退出边界、缺标签、共同资格和内部跨年行 | 检查 membership；不盲目放宽截止点 |
| 依赖版本拒载 | 包记录与当前四个数值库版本 | 使用保存时锁定环境；迁移另立验证 |
| 列顺序/维度错误 | 当前 DataFrame 实际列序及对应规格 | 在调用方明确构造正确列，不关闭模型检查 |
| 预测差异远大于容差 | 是否重复预处理、使用错组 scaler、丢裁剪或传错单位 | 先核对联合函数；不要先调大容差 |
| 哈希不符 | 文件是否遗漏、修改、换行转换或复制失败 | 从可信保留版本重新复制并核验，不重写清单掩盖差异 |
| 部分规格成功但整包不能加载 | trials、roundtrip 和顶层状态 | 先解决失败；不抽取成功子包冒充六规格交付 |
| 新下载后结果不同 | 快照身份与供应商修订 | 作为新数据版本登记，不声称相同输入复现失败或成功 |
| B1 的 MSE 被拒绝/未提供 | 是否把历史动量当未来周收益预测 | 按固定政策作排序比较，别临时校准后沿用原基准名 |

## 12. Colab、导出与跨机器流程

阶段 Notebook 复用公共启动器。浏览器 notebook 内核负责讲解和绘图，工程计算由锁定的 Python 3.12 项目环境执行；内核能导入某个包不代表工程子进程也有相同依赖。无需 GPU；模型与数据规模是否适合某平台仍以实际计时为准。

Notebook 的合成运行状态保存在本次 `stage4_work`，后续单元复用已核验路径。重启内核、重新选择工作目录或 Colab 回收虚拟机可能失去内存或临时磁盘；应导出包含本次产物和来源记录的完整 ZIP，并核验复制后的清单。环境不同先按锁文件安装，不通过忽略版本错误强行加载。

数据/模型 ZIP、原始行情和认证信息不会因 Git push 自动成为仓库附件；保存至指定下载位置或具备访问权限的存储时，仍需按数据使用条件分发。当前公开仓库匿名克隆，无需 GitHub token；只有识别到认证失败才使用隐藏凭据后备路径。Drive 挂载使用单独的 Google 账号授权；Colab 启动、挂载和浏览器下载是否成功，不能由云端合成脚本通过推定。

交接流程是：固定源码版本与锁文件 → 取得同一上游验证/模型包及必要开发输入 → 核验文件和环境 → 加载预测并核对 → 独立重训并登记差异。阶段5评价和阶段6回测均已合入 main：完整预测包还须配合同源日频快照才能重建组合账本，见[回测指南](backtest_guide.md)。完整研究复现仍需阶段 7 的联合冻结、受控测试及报告链；阶段 4 的 ZIP 不替代这些交付或真实研究结果。

## 13. 交付前的复核证据

本阶段应分别保留：时间边界与最终行选择测试、选择摘要重建检查、三组预处理/六规格一致性、Ridge alpha 缩放、单模型格式与非法输入测试、同/新进程恢复、B0/B1 标签独立性、失败/中断记录，以及 Notebook 从头顺序执行记录。实际命令、通过数、commit 和未解决问题写入开发记录；此处列的是证据类型，不预填成功结果。

工程实现、合成正确性、知识讲义、技术指南、Notebook、独立复核和发布版本分别记录。测试通过只证明所覆盖的代码路径；真实训练前仍须核验当前数据与版本、按联合冻结流程运行，不能将自检结果等同于独立复核或市场证据。


## 14. 阶段 5 的评价交接

当前开发预测包可交给 `evaluate-mainline --predictions <预测包> --output <评价父目录>`；只读重算用 `verify-evaluation-mainline --evaluation <评价运行目录>`。它们先核验完整八规格来源，按 2016—2023 入场年建立独立日历，合法旧预热行统一剔除并披露；模型和预处理不再次拟合。完整上游包被保留在评价目录，移动后仍可核验。详细字段、失败原因与统计设置见[评价技术指南](evaluation_guide.md)。

冻结预测只表示模型参数不再变动，不等于输入未参与训练。这个来源报告标为 `in_sample`；若改用 `--validation`，报告标为 `development_validation` 且明确选优已利用验证年度。主线六学习规格只报告 IC/MSE，B0 仅 MSE，B1 仅 IC。阶段 5 不改变这些政策，也不开放 2024—2025；独立测试通过阶段7的联合冻结、模型绑定与日志化访问入口执行，见[完整工程指南](reproduction_report_guide.md)。
