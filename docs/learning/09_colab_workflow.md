# 9. 在 Colab / Jupyter 中走通数据与预处理

入口是 [colab_workflow.ipynb](../../notebooks/colab_workflow.ipynb)。本章解释怎样运行、每一步在检查什么，以及怎样区分一次操作演示与真实研究复现。时间边界和预处理原理见[第 3 章](03_features_labels_splits.md)，产物与复现约定见[第 6 章](06_reproducibility.md)。

**默认 notebook 执行“开发数据 → 面板 → 四折分区 → 预处理保存加载”，并展示固定192次验证搜索计划。**默认不训练预测模型。第 9 节保留仅针对合成输入的验证开关；`WORKFLOW="standard"` 保留第 12–13 节独立的 `off/run/reuse` 动作，运行或核验复用真实开发期主线/E验证，默认均关闭。本轮 `feat/colab-one-run` 另加 `restore_and_evaluate` 与 `train_and_evaluate`：前者恢复已有开发包而不重复拟合，后者从真实开发输入执行完整训练，均接第14节统计。正式冻结至报告另有默认关闭的开关；详见[§9.14](#914-从三个-zip-自动恢复并评价开发结果)及[§9.15](#915-从头训练固定目录与可选正式流程)。已有真实 Colab 开发运行的[输出记录](https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/colab-run-cells/notebooks/colab_workflow.ipynb)；本轮没有独立重算其中的模型指标，不能由保存输出推导最终拟合或留出期研究已完成。阶段 E 的[08 Notebook](../../notebooks/08_powell_extension.ipynb)、[深入讲义](14_powell_posttraining.md)和[技术指南](../posttraining_guide.md)继续保留独立的合成机制实验及完整研究协议。

阶段 5 另有[05 评价 Notebook](../../notebooks/05_evaluation_uncertainty.ipynb)、[第 15 章](15_evaluation_uncertainty.md)与[技术指南](../evaluation_guide.md)，默认人工固定合成预测、零模型拟合；其机制实验与工作台第 14 节的完整开发包评价分开：后者自动调用相同生产统计接口，不运行 05 的合成实验，也不把开发报告当作最终测试。

本章是项目运行说明，沿用已登记的协议和[教材来源索引](reference_index.md)；阶段 Notebook 当前的合成机制与流程检查不等于 MLFT 官方原工程复现，教材引用范围以索引为准。

## 9.1 Notebook、项目环境与运行机器

Notebook 把说明、参数和执行步骤放在同一页面。它调用已有项目函数和 CLI；核心的股票池、面板、分区和预处理规则仍由 `src/stockrank/` 实现，不在单元格中另写一套算法。

| 层次 | 作用 |
| --- | --- |
| Colab / Jupyter 内核 | 展示页面、接受参数、调度步骤和显示输出 |
| Python 3.12 项目虚拟环境 | 按 `uv.lock` 安装依赖，执行数据、预处理及显式开启的开发验证代码 |
| 当前运行机器的文件系统 | 保存源码、输入快照、面板、分区包和运行摘要 |
| Google Drive（可选） | 保存明确选择的运行产物，便于临时运行时结束后继续使用 |

Notebook 通过子进程调用项目虚拟环境中的 Python，避免依赖 Colab 默认内核恰好提供某个 Python 或库版本。内核显示的版本和项目实际解释器版本应分别看待；项目依赖不需要全部安装进 notebook 内核。当前工作不需要 GPU。

本地 Jupyter 内核也应位于项目 `.venv` 之外；否则 `uv sync` 的精确同步可能卸载未锁定的 Jupyter 依赖，notebook 会在同步前停止。已有 uv 时，可从仓库根目录执行 `uvx --from jupyterlab --with ipykernel jupyter lab notebooks/colab_workflow.ipynb`，用独立工具环境打开。项目工程依赖仍由 notebook 装入 `.venv`。

默认模式的“离线”是指**不访问 Yahoo 获取行情**。首次克隆仓库、安装 uv、Python 和锁定依赖仍可能使用网络，不能把它理解成一台空机器可以完全断网启动。

## 9.2 第一次建议怎样运行

在 Colab 中，第 1 节参数单元格使用原生表单：`MODE` 下拉选择 `synthetic`、`existing` 或 `download`，`ALLOW_DOWNLOAD` 与 `MOUNT_DRIVE` 用复选框设置，`EXISTING_SNAPSHOT` 用文本框填写。选好后运行参数单元格，再按顺序执行后续步骤；修改表单本身不会下载或计算。本地 Jupyter 仍直接编辑同一单元格里的 Python 变量值，没有 Colab 表单也可以运行。

1. 从 `main` 打开或下载 [notebook](../../notebooks/colab_workflow.ipynb)，在 Colab 或已有的本地 Jupyter 中打开。
2. 先读参数单元格，保留 `MODE = "synthetic"`，不勾选 `ALLOW_DOWNLOAD` 和 `MOUNT_DRIVE`。
3. 执行仓库与 Python 环境准备。核对实际 checkout、Git commit、Python 版本及依赖检查输出。
4. 按顺序执行数据、审计、面板、四折预处理和加载展示单元格。遇到异常先停在失败步骤，不跳过后继续生成成功摘要。
5. 第8节同时观察训练前6行和验证 ret_5 两端极值，核对它们使用相同训练阈值；第9节默认只查看搜索计划。保存 `run_summary.json` 和本次输出 ZIP。通过后，再考虑已有真实快照或显式下载模式。

**标准流程首次处理真实行情、手中没有旧的 50 股开发快照时：**选择 `MODE = "download"`，勾选 `ALLOW_DOWNLOAD`，将 `EXISTING_SNAPSHOT` 留空；`MOUNT_DRIVE` 只在需要读取 Drive 或备份产物时勾选。保持仓库的股票池路径及 `RUN_SYNTHETIC_VALIDATION = False`，按顶部顺序运行至第 10 节。程序按冻结的 50 股名单下载 2015—2023 开发行情，不需要自行下载再上传，也不需要先准备旧快照；这会建立一个新数据版本。

审计及处理通过后，第 10 节会打印 ZIP 路径和 `run_summary.json` 路径；检查摘要中的 `synthetic = false`、`models_trained = false`、`holdout_accessed = false`，再保存 ZIP（其中包含 `run/run_summary.json`）。默认不自动触发浏览器下载，可从 Colab 文件列表保存，或设置 `DOWNLOAD_ZIP = True`。下载失败或审计未通过时，先检查该步骤的记录，不跳过错误生成成功摘要。

总工作台稳定版及新模板的源码表单默认 `REPO_REF = "main"`，与[Colab 直达入口](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb)一致；E 来源守卫已随工程合入主干。九本 Notebook 的稳定入口使用 `main`，含第 12–13 节。本轮连续实验流程尚未合并，须从[开发分支模板](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/colab-one-run/notebooks/colab_workflow.ipynb)打开，并把表单 `REPO_REF` 同样填为 `feat/colab-one-run`；只换 Notebook 链接不等于换源码。入口见 [Notebook 导航](../../notebooks/README.md)。已有 checkout 不自动更新或切换；新工作台遇到缺少所需接口的旧源码时，按 `REPO_REF` 获取独立源码目录，保留旧目录，若仍缺接口则停止。核对打印的实际 commit，可用 `EXPECTED_COMMIT` 锁定；运行前核对所用版本是否包含对应接口与阶段步骤。

本地已有 checkout 时可以复用，不需要先上传整个仓库。公开仓库首先匿名克隆；私有仓库需要对应的读取权限。只有克隆失败且识别为认证问题时，才显示隐藏输入提示，使用对应仓库 `Contents: Read` 的只读凭据重试；网络、TLS 或分支错误不会触发 token 提示。若使用私有仓库，页面访问与运行时克隆仍各自需要权限，其他环境的认证不会自动传入 Colab。凭据不写入代码单元格、仓库 URL 或文件。

`MOUNT_DRIVE` 需要的是 Google Drive 授权，与 GitHub 仓库的公开/私有状态分别管理。改变仓库可见性不会删除或更改已保存的 Drive 备份及其权限。只获取源码或把 ZIP 下载到本机时，可以不挂载 Drive。旧 Notebook 仍要求 token 的处理见[手动匿名克隆办法](#旧-notebook-仍要求-token-时)。

## 9.3 三种数据模式的区别

| `MODE` | 输入与执行路径 | 结果应怎样解释 |
| --- | --- | --- |
| `"synthetic"`（默认） | 生成 55 个虚构候选的合成数据，用真实筛选代码选出 50 股，贯通审计、面板和四折预处理 | 检查代码流程和理解中间产物；不是市场数据、不是投资信号或模型成绩 |
| `"existing"` | 读取 `EXISTING_SNAPSHOT` 指定的完整、通过审计的正式 development 快照，验证后重算面板和分区 | 若输入哈希及代码相同，才能对照同一数据版本的结果 |
| `"download"` | 只有 `ALLOW_DOWNLOAD = True` 时才使用 `configs/development.yaml` 获取新快照，再审计与处理 | 属于新数据版本；供应商历史价格可能修订，不等于复现原快照 |

`EXISTING_SNAPSHOT` 默认是空字符串。使用 `existing` 时应填**包含 `manifest.json` 的快照目录**，目录内还需要清单列出的全部文件。随意准备一份 OHLCV CSV 不能替代已记录来源与哈希的完整快照；复制时也不能只拿走派生 CSV，遗漏审计和原始记录。

Colab 复选框对应 Python 布尔值；在 Jupyter 直接编辑时，例如写 `ALLOW_DOWNLOAD = True`，不能写成带引号的 `"True"` 或 `"False"`。Notebook 会拒绝字符串开关，防止把非空字符串误当成下载许可。需要运行完整离线测试时设置 `RUN_OFFLINE_TESTS = True`；测试会拟合小型合成模型以核对代码，不进行真实行情实验。

真实数据模式复用仓库已经冻结的 `configs/universe.csv`，不会在 Colab 中悄悄重选股票。若确需重新准备股票池，按[第 2 章](02_data_and_cleaning.md)的候选来源、2015 年筛选和名单冻结流程另行执行，并产生新来源记录。

新下载的正式范围为 2015—2023 年，2024—2025 继续封存，不作为此 notebook 的面板或评价输入。原始与派生字段、Yahoo 辅助请求及调整价格口径的限制仍按[数据审计](../data_audit.md)和[测试集接触记录](../holdout_access_log.md)解释。

## 9.4 运行中应看懂哪些输出

| 输出 | 应核对的问题 |
| --- | --- |
| 候选与股票池记录 | 这一轮用的是虚构筛选演示，还是已冻结的正式名单？入选数量与理由是否完整？ |
| 快照审计 | 是否有下载失败、缺失、异常报价或哈希不一致？“文件存在”是否被误当成“检查通过”？ |
| 面板样例 | 每行是哪只股票、哪周信号？入场、退出和标签成熟是否与交易日历一致？ |
| 四折统计 | 训练、验证、排除及缺失标签各有多少行？为什么部分跨年持有期不能训练？ |
| 预处理前后数值 | 验证输入是否只套用训练阈值？Ridge 与 LightGBM 的输入差别是否仅来自规定的尺度变换？ |
| 保存后再次加载 | 列顺序、`row_id` 和冻结参数是否保持一致？加载是否没有重新拟合统计？ |

例如训练特征 `[0, 10, 20, 30, 40]` 的 1%/99% 线性插值阈值为 `0.4` 和 `39.6`。验证值 `100` 应被截为 `39.6`，而不是重新抬高阈值。完整手算见[第 3 章](03_features_labels_splits.md)。第8节的标准化展示只进行输入变换；第9节只有明确开启合成验证才会拟合合成模型；新增第12–13节则由独立动作控制真实开发验证。

真实行情和合成行情即使都形成 50 股面板，也不能互换结论。应以当前运行的实际输出为准，不把旧审计中的 20,850 行或其他历史统计复制过来，冒充这一次运行的测量。

总工作台沿快照清单判断 synthetic/market 来源，未知或未确认自定义来源会停止，不默认显示为市场数据。新面板嵌入原快照清单与哈希并传播合成标记；完整合成快照复用仍为合成，部分合成失败不得借网络重试混入行情。恢复旧输出须保留其原快照证据，不能手工改一个布尔标签绕过教学/研究边界。

已记录的工作台版本实际顺序运行了 16 个代码格，得到明确合成的 50 股、20,850 行、417 周，并完成工程/EDA 两份 ZIP 的哈希和 CRC 核验。首次克隆使用实际参数格与 clone 函数的模拟 token/git 契约检查，确认选择开发分支且凭据不进命令；已有 checkout 的整本成功不能替代真实 Colab 登录、Drive 或浏览器下载实测。六本教学的分项证据见[审核清单](../stage_e_review_checklist.md)。

## 9.5 数据为什么不会因为“保存 notebook”而自动保存

`.ipynb` 保存说明、代码和可选单元格输出；源码 checkout、虚拟环境和数据目录属于运行机器的文件。Colab 临时运行时结束后，这些文件可能不再保留。仅保存 notebook 到 Drive，不等于保存了完整行情快照和分区包。

标准流程的 `MOUNT_DRIVE = True` 会请求Colab交互授权，默认关闭；两种连续路线则自动请求挂载，见§9.15。本地 Jupyter 不应把 Colab 的 Drive 挂载步骤当作普通本地磁盘操作。是否能完成账号授权与挂载，需要在实际 Colab 会话中验证。

Notebook 保存 `run_summary.json`，并提供本次输出 ZIP。打包范围是本次输入副本、面板、folds 与摘要，不包含 `.git`、虚拟环境、缓存或认证信息。ZIP 可以下载，也可以按 notebook 的可选步骤备份到 Drive。分区包内部仍保留源面板副本、完整 membership、预处理 JSON 和哈希；其保存加载原理见[第 6 章](06_reproducibility.md)。

以后恢复运行时，应先取回完整包并验证哈希，再使用记录的代码和依赖环境加载。重新下载行情会得到新的运行 ID 与可能不同的数据；这不能用来替代原包的完整性检查。

解压 notebook 的 ZIP 后，可把参数指向包内保存的输入，再按 `existing` 模式运行。例如将 `/path/to/unpacked` 替换成实际解压目录：

```python
MODE = "existing"
EXISTING_SNAPSHOT = "/path/to/unpacked/snapshot"
UNIVERSE_PATH = "/path/to/unpacked/inputs/universe/universe.csv"
UNIVERSE_METADATA_PATH = "/path/to/unpacked/inputs/metadata/universe_metadata.json"
```

合成包必须使用包内的虚构股票池，不能配上仓库的正式股票池；恢复后仍会显示合成来源。重新构建会产生新的面板与分区目录，原包保持不变。包内 `folds/` 也可以直接通过 `load_fold` 加载，不必重新下载行情。

## 9.6 如何区分代码检查与 Colab 实机验证

验证应分层记录，不能把一个成功步骤扩大解释：

- notebook 的 JSON、单元格语法和本地顺序执行通过，说明相应代码路径在所记录环境中可用。
- 云端合成路径成功，说明合成输入能够经过当前数据与预处理流程；不代表真实 Yahoo 请求、Colab 首次源码获取或 Google Drive 授权已成功。
- Colab 中的首次启动、Drive 挂载和浏览器下载需要在实际运行时验证；云端合成检查不覆盖这些交互。私有仓库的凭据后备路径如需使用，也应另行验证。
- 即使真实数据预处理成功，也没有得到模型训练、验证、回测或跨机器独立重训结果。

实际执行结果以[开发记录](../experiment_log.md)登记的环境、命令与证据为准。复核时可从干净运行时按顺序运行，避免依赖上一次留下的变量、路径或文件。

## 9.7 遇到问题时先检查什么

| 现象 | 首先核对 |
| --- | --- |
| 仓库无法读取 | 先检查公开 URL、ref、网络和 TLS；只有识别为认证失败才使用隐藏凭据重试。旧版仍先索要 token 时，使用下方匿名克隆办法 |
| 项目依赖找不到 | 实际调用的是项目 Python 3.12 虚拟环境，还是 notebook 的默认内核 |
| `existing` 找不到文件 | `EXISTING_SNAPSHOT` 是否为完整快照目录；当前机器或 Drive 是否确实拥有该目录 |
| 哈希不一致 | 是否复制漏文件、换行被改写或内容被覆盖；保留原证据，不通过改清单消除报错 |
| 下载部分失败或审计不通过 | 查看原始快照的失败与审计记录，解决问题后重试；不为了凑齐 50 股换掉失败证券 |
| 想运行 `validate` 或回测 | `validate`、回测和阶段 7 已实现；真实运行前须恢复/登记开发快照并核验版本。回测入口见[阶段6指南](../backtest_guide.md)，完整研究按[联合冻结 SOP](../reproduction_report_guide.md)执行，不能用普通开发命令读取留出期 |

### 旧 Notebook 仍要求 token 时

保存的旧版 Notebook 可能在尝试公开访问前就询问 token。可停止该单元，在 Colab 新增一个代码格，匿名取得源码并指定路径：

```python
!git clone --branch main --single-branch https://github.com/NobunagaK/ridge-lightgbm-stock-prediction.git /content/ridge-lightgbm-stock-prediction
REPO_PATH = "/content/ridge-lightgbm-stock-prediction"
```

然后重跑第 2 节“取得项目代码”的代码格，已有 checkout 会被复用，无需输入 token，再按顺序继续安装和运行。若该目录已经是完整仓库，只设置 `REPO_PATH`，不要删除后重克隆。以后重跑参数格时，也保留这一 `REPO_PATH` 值。上述命令取当前 `main`；若 `EXPECTED_COMMIT` 固定了另一提交，应取得相应版本并核对，不能把当前 `main` 当作旧版复现。此办法只获取源码，不下载行情，也不挂载 Drive。

## 自检与下一步

1. 为什么默认合成路径可以用于学习操作，但不能回答“LightGBM 是否优于 Ridge”？
2. 为什么同样的股票代码和日期范围，不足以证明两次下载是同一份数据？
3. 为什么 notebook 内核与项目虚拟环境可以使用不同的 Python，而项目代码仍应固定在 3.12？
4. 如果只保存 `.ipynb`，哪些文件可能在运行时结束后丢失？

最终拟合与模型导出见[第 13 章](13_final_fit_persistence.md)及[工程指南](../final_fit_guide.md)；本总工作台默认仍停在数据/分区展示，显式开启第 12–13 节可继续真实开发验证。两类完整验证包核验后，按[联合冻结 SOP](../reproduction_report_guide.md)进入最终拟合、绑定与受控测试，再在本机独立重训。新增开发单元不授予测试访问权限。

## 9.8 可选的合成模型验证

把 `RUN_SYNTHETIC_VALIDATION = True` 后，从参数单元格重新顺序运行。默认 `MODE="synthetic"` 生成的输入会带合成标记；恢复该合成快照的 `existing` 模式也能运行。普通真实快照以及 `download` 模式的真实数据不能通过这个合成开关开始验证；真实开发验证使用第 12–13 节的独立动作和来源核验。

该步骤调用 [validation.py](../../src/stockrank/validation.py)，不在 notebook 内另写训练算法。它执行固定192次拟合、逐周Rank IC/MSE和六规格选择；默认False只生成计划。输出 `plan.json`、`trials.json`、`candidate_summary.json`、`selection.json` 和每次预测/周指标，均可纳入ZIP；运行摘要如实记录是否拟合及验证状态。

某个候选训练完成不一定有效：任一共同评价周全常数预测，或某一fold失败，会使该候选不可选。如果某规格没有有效候选，状态为failed；不能只看跑到了192/192就声称研究成功。时间、缺失、等周平均和平局规则见[第4章](04_models.md)与[第5章](05_evaluation_backtest.md)。合成指标仅验证执行与计算，不用于判断哪个模型在市场上更好。

阶段1—7及E已合入 `main`，历史发布记录保留；九本 Notebook 及第 12–13 节的稳定入口使用 `main`，参数见第9.13节。本轮恢复、训练及可选正式流程的未合并版本见第9.14—9.15节。05/08 需包含阶段5统计接口，06需包含阶段6回测接口。已有 checkout 不会自动 pull 或切换；使用新版本先核对代码，必要时重启内核，并核对实际 commit。

## 9.9 用四组 EDA 图检查数据与预处理

Notebook 第11节提供探索性数据分析（EDA）。它用图帮助理解已经冻结的分区、特征和预处理，不据此筛选特征、改变截尾阈值或选择模型。前面未开启模型验证时，运行这些图也不会开始训练。各图前的 Markdown 用中文说明读法，图内标题、坐标和图例使用英文，便于在 Colab 和本地缺少中文字体时查看。

| 图 | 使用的数据 | 怎样阅读 |
| --- | --- | --- |
| 四折时间轴 | V1—V4 已登记的训练／验证边界 | 看训练窗口怎样向前扩展，以及验证年为何在训练历史之后。条形表示年份范围，实际训练仍需剔除跨界、未成熟标签；2024—2025 只画封存阴影，不读取或计算测试期数据。 |
| 15 特征 Spearman 热图 | 仅 V1 中通过成熟时间和资格检查的训练行，使用预处理前特征 | 看哪些特征在这批样本中常常同升同降，理解信息重复和相关性。矩阵是特征之间的关系，不是特征与未来收益的预测成绩。 |
| 原始／截尾／标准化分布 | 同一批 V1 训练行的 `ret_5`、`vol_20`、`rel_volume_20` | 先看截尾如何把尾部压到训练阈值，再看标准化如何调整单位与尺度。三种分布必须对应相同行，不能把样本变化误读成变换效果。 |
| 年度标签分布与统计表 | 完整开发面板，按纽约交易会话 `entry_session` 的年份归入 2016—2023 年 | 八个年度直方图用于观察股票—周收益的集中位置、离散程度和尾部；同时查看样本数与缺失数。它们不是组合收益，也不是模型预测结果。 |

**热图的相关系数怎样得到。** 对每列特征在这批 V1 训练行中计算秩，并列值取平均秩，再求 Pearson 相关：

$$
\rho_{j\ell}=\operatorname{corr}\bigl(\operatorname{rank}(X_j),\operatorname{rank}(X_\ell)\bigr).
$$

常数特征的秩没有方差，相关系数无定义：计算中保留为 `NaN`，JSON 用 `null` 表示，图中显示为灰色，不能填成 0。这是跨股票—周训练行的特征相关矩阵，和逐周计算“预测—收益”相关性的 Rank IC 不同。强相关提示线性模型的系数可能难以单独解释；Ridge 正则化与这种问题相关，但热图本身不能证明 Ridge 有预测能力，也不作为删除既定 15 个特征的依据。

**分布图复用已经保存的变换。** 通过 `load_fold` 读取 V1 的冻结参数，直接使用其训练行和变换结果，不在绘图时重新拟合分位数或标准化器。对特征 j：

$$
x_j^{clip}=\min\bigl(\max(x_j,q_{j,0.01}^{train}),q_{j,0.99}^{train}\bigr),
\qquad z_j=\frac{x_j^{clip}-\mu_j^{train}}{s_j^{train}}.
$$

均值与尺度来自截尾后的训练数据；零方差与近常数列遵循保存的预处理规则。Ridge 对系数大小施加惩罚，而输入单位会影响系数尺度；这组图帮助理解为什么先标准化，但不保证收益预测更准确。此处固定展示 V1 的训练范围，其余年份的标签仅作下面的只读描述，不用于重新估计这些参数。

**年度标签怎样计数。** 从完整开发面板直接按入场年份分组，不把四个 fold 的训练／验证表拼起来，否则较早样本会被重复计算。`stock_weeks` 是该年全部股票—周行，`available` 是其中标签可用的行，`missing = stock_weeks - available`；直方图、均值、标准差和分位数只使用可用标签。缺失标签不填零，也不因缺失而从总数中消失。面板收益用小数表示，绘图及表格的 `_pct` 列乘以 100 转为百分数，例如面板 `0.01` 在图中为 `1`（1%）；标准差采用 `ddof=1`，单位为百分点。各年共享分箱，柱高为该年可用标签的占比。跨入封存期而未取得退出价格的标签仍保持缺失；已知的跨年持有期则保留，所以这里的完整面板口径不等同于验证绩效样本。

**计算与画图分别在哪个环境执行。** `run_project` 调用锁定的项目虚拟环境计算上述结果并导出 JSON；notebook 内核读取 JSON，用 Matplotlib 画图，不在内核中另算特征、分区或拟合预处理。Colab 通常已提供 Matplotlib；本地独立 Jupyter 内核若缺少它，可在该内核的单元格执行：

```python
%pip install matplotlib
```

这条安装命令用于第 9.1 节所述的独立 notebook 内核，不安装到项目 `.venv`。EDA 不需要修改 `src/stockrank/`、`pyproject.toml` 或 `uv.lock`。

图像以 PNG 和 PDF 保存到 `RUN_DIR/eda/`，计算结果 JSON 与记录文件哈希的 manifest 一并保留，并提供单独的 EDA ZIP。前面生成的流程 ZIP 不包含这些后来生成的 EDA 文件；需要下载、备份 EDA ZIP，才能保留本次图表及其计算依据。

合成模式的所有图标题始终标明 **SYNTHETIC**。合成年份只是模拟流程的日期范围，不能把某年曲线形状解释为疫情、政策或真实市场变化。课程报告中的市场数据分析必须使用真实快照，注明数据模式、来源、快照／面板标识和代码版本；合成图可以作为工程演示，但必须保留合成标注。无论哪种模式，这四组图都属于诊断与描述，不构成模型有效或策略盈利的证据。

## 9.10 阶段 Notebook 的目标、输入与输出

总工作台侧重连贯的数据输入与产物流程。各阶段 Notebook 围绕阶段目标，依次说明输入来源、执行与检查步骤、输出文件和下一步所需条件；默认合成运行的边界保持不变。可以按阶段顺序运行[阶段 1 数据与特征](../../notebooks/01_data_and_features.ipynb)、[阶段 2 时间分区与预处理](../../notebooks/02_splits_preprocessing.ipynb)、[阶段 3 模型与验证](../../notebooks/03_models_validation.ipynb)。它们分别配套[第 10](10_data_features_lab.md)、[第 11](11_temporal_preprocessing_lab.md)、[第 12](12_models_validation_lab.md)章深入讲义；各阶段先明确问题与输入，再执行、核对中间结果、解释输出并完成相关练习，不要求先准备完整面板。

共享启动复用同一份环境与控制实现；`lab.run(阶段, 步骤)` 在项目 Python 中执行固定合成实验，内核读取 JSON、画图和导出。阶段 3 的小型 Ridge、树和 LightGBM 拟合是明确的机制/接口演示，不是提前进行真实行情训练；任务计划图只列出 192 项，没有偷偷跑完整网格。数据与市场结论的边界和总工作台保持一致。

[阶段 4 最终拟合与持久化](../../notebooks/04_final_fit_persistence.ipynb)在独立合成会话中进一步贯通实际的 192 次开发验证与六模型最终拟合，展示三组预处理、B0/B1、同进程与新进程恢复、错列/损坏/版本反例，以及八规格统一预测包和导出。阶段 4 Notebook 为核对正式交接入口而执行完整的小型合成搜索；阶段 3 Notebook 的完整搜索部分只列计划。运行阶段 4 Notebook 不要求先运行前三阶段，也不读取真实股票或测试期行情。缓存只在同一会话内复用，重复运行拟合单元会先核验产物再读取，不悄悄再次搜索。深入学习见[第 13 章](13_final_fit_persistence.md)。

阶段 4 在 `feat/final-fit-persistence` 开发，以 `2991bf1` 合入 main；E 随后在 `feat/powell-extension` 完成开发并合并。[05 评价 Notebook](../../notebooks/05_evaluation_uncertainty.ipynb)、接入统计接口后的08和[阶段 6 Notebook（06）](../../notebooks/06_backtest_costs.ipynb)均使用 `main`；阶段7的07也已合入main；当前九本的默认值和Colab链接见[Notebook 导航](../../notebooks/README.md)。旧分支名与当时证据保留；新增阶段步骤不能借用旧版本运行结果。

每次会话在 `data/teaching_runs/` 建立新目录，每步保存独立结果，`lab.figure` 保存带合成标记的 PNG/PDF，`lab.export()` 打包当次 JSON、图表、来源及文件哈希。ZIP 和 notebook 文件需要分别保存。已有 checkout 不自动更新；更换代码目录或计算源码后重新启动内核，避免混合版本。具体操作、Colab 链接与依赖说明见[Notebook 导航](../../notebooks/README.md)。

阶段 Notebook 末格默认 `DOWNLOAD_ZIP = False`；改为 `True` 后由 `lab.export(download=True)` 在 Colab 请求浏览器下载。非 Colab 或请求失败时 ZIP 仍保存并返回路径，可手动另存；调用成功不代表浏览器一定已经落盘。字符串 `"False"` 不属于合法布尔选项。图表合成水印按已绘制的标题/轴标签/图例边界向下留 10 pt，避免固定坐标挤压外置图例。下载和绘图发生在控制内核，阶段计算子进程的 socket 检查不用于限制这些浏览器操作，也不是操作系统级隔离。

## 9.11 阶段6：从同源价格到交易账本

[06_backtest_costs.ipynb](../../notebooks/06_backtest_costs.ipynb)配套[第16章](16_backtest_costs.md)、[工程指南](../backtest_guide.md)与[详细计划](../stage_6_development_plan.md)，九本入口和ref使用`main`，工作台开发验证参数见第9.13节，见[Notebook导航](../../notebooks/README.md)。十三步从两股账本、成本根和缺报价反例，逐步连接主线/E完整回测、日频指标、搬迁重放及导出。

它不要求先运行总工作台，但首次`synthetic_inputs`会生成同源人工OHLCV，实际运行主线192+6和E完整缩预算教学网格及最终预测器。来源与标签不是手工填写的假包；前置合成训练耗时独立记录，后续单元核验缓存复用。回测引擎只使用固定评分和绑定日频快照，不重新fit。

预声明的教学回测窗口是2023年头八个完整持有期；不能看完缺失预测后临时缩短。低层两股实验不改变正式40股门槛。图表和ZIP保留SYNTHETIC标记、原输入、五本账和哈希，主表固定四组×三成本、图3固定10 bp，E各seed独立账户再汇总。课程中的真实收益判断仍需完整研究流程与封存测试。


## 9.12 阶段7的独立入口与资源安排

[07_freeze_reproduction.ipynb](../../notebooks/07_freeze_reproduction.ipynb)已合入 main；01—08及工作台第12–13节的稳定入口使用 main。本轮工作台恢复/评价扩展使用第9.14节的开发分支入口。核对07参数与实际commit后运行，不能在旧main checkout直接假定新命令存在。

十四步从选择偏差和时间契约开始，经实际合成开发拟合、联合freeze、最终拟合/binding、完整104周holdout、固定预测/指标/账户和T4追溯，最后在另一新目录实际重新训练并区分两类比较。使用同源虚构2015—2025行情，不访问真实Yahoo。真实拟合发生在前置合成工厂，测试/绘图/比较不拟合；缓存复用必须先核验，另一套独立工厂不能复制旧权重冒充重训。

因此首次完整运行可能明显长于05的零fit演示，CPU即可，不能把Colab GPU时数当作所需CPU时数的直接预算。资源记录分别说明拟合、评价、绘图和未知部分；依赖安装、网页交互与下载另计。Colab断开前保存完整需要的产物，轻量ZIP不应被误解为一定包含全部原始行情和父包。

阶段7CLI的Matplotlib纳入锁定运行依赖以生成报告PNG/PDF；Notebook显示内核仍独立。真研究流程、云端/本地SOP、失败恢复及报告/PPT要求见[工程指南](../reproduction_report_guide.md)，选择偏差、容差和T4手算见[第17章](17_freeze_holdout_reproduction.md)。Notebook成功不表示真实模型有效、独立跨机器研究完成或课程材料已经提交。

## 9.13 可选真实开发验证：第 12–13 节

默认 `WORKFLOW="standard"` 下，第 12–13 节把已有的主线/E开发接口接入总工作台，范围到**开发期验证与选择包保存**为止。它们不执行联合冻结、最终拟合、2024—2025 留出期获取或评价。两节只接受经来源核验的 `market` 开发输入；合成默认路径仍按前述步骤运行，不能因为修改动作下拉框就改成真实研究。第 9 节的 `RUN_SYNTHETIC_VALIDATION` 仍是独立的合成检查开关。

### 模板、源码与已有执行记录

| 入口 | 用途 | 应怎样使用 |
| --- | --- | --- |
| [本轮恢复与评价模板](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/colab-one-run/notebooks/colab_workflow.ipynb) | 从头训练或恢复三个 ZIP，第14节统计，正式流程另显式开启；尚未合并 | 本轮表单填 `REPO_REF="feat/colab-one-run"`；`WORKFLOW` 默认 `standard`，新路线须明确选择，`FINAL_ACTION` 默认关闭 |
| [main 的工作台模板](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb) | 默认数据/分区流程及可选第 12–13 节 | `REPO_REF="main"`；默认动作关闭，已有 checkout 用 `REPO_PATH` / `EXPECTED_COMMIT` 核对，不自动更新 |
| [feat/colab-run-cells 的保存输出](https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/colab-run-cells/notebooks/colab_workflow.ipynb) | 查看此前真实 Colab 运行的输入、调用与备份记录 | 保留当时的代码和输出；它不是新模板的测试结果，也不能替代完整包的独立数值核验 |

保存输出记录显示真实来源 `market`、`synthetic=False`，并有主线验证和 E 验证的运行/备份记录。本轮未据完整原包独立重算这些模型指标，因此只说明记录中实际保存了什么，不将其升级为确认性的模型优劣或最终研究结论。新模板的检查、Colab浏览器交互和历史真实运行的复核分别登记。

### 参数及准确路径

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `MAINLINE_ACTION` | `"off"` | 第 12 节：`off` 跳过主线拟合/复用，`run` 执行固定 192 项开发验证，`reuse` 核验并读取已有完成包 |
| `POSTTRAINING_ACTION` | `"off"` | 第 13 节：`off` 跳过，`run` 执行完整登记的 E 开发验证，`reuse` 核验并读取已有完成包 |
| `VALIDATION_INPUT_ROOT` | `""` | 空值使用当前工作台的输入；非空明确指定原工程 ZIP 解压后含 `snapshot/`、`panel/`、`folds/` 的目录，仅覆盖第 12–13 节输入 |
| `MAINLINE_RESULT_PATH` | `""` | `reuse` 的主线结果目录，直接含 `manifest.json`；通常是解压包内 `mainline_validation/<run-id>/` |
| `POSTTRAINING_RESULT_PATH` | `""` | `reuse` 的 E 结果目录，直接含 `manifest.json`；通常是解压包内 `posttraining_validation/<run-id>/` |
| `MOUNT_DRIVE` | `False` | 第 4 节完成 Drive 挂载后，新增各步将核验后的独立 ZIP 复制到 `DRIVE_BACKUP_DIR`；不挂载则保留本地 ZIP |

`VALIDATION_INPUT_ROOT` 与 `EXISTING_SNAPSHOT` 不是同一参数。后者供第 5 节读取一个快照，再重建面板和 folds；前者读取原来已经生成的三类完整包，保留原 manifest 身份。程序先核对快照→面板→folds的完整来源链；主线结果还须匹配原fold清单，E结果匹配原面板与快照。重新构建同样数值也可能生成不同清单，不能默认拿来复用旧结果。

结果路径不是 ZIP 文件、外层 `mainline_validation/` 或任意摘要 JSON。应找到真正的 `manifest.json`，把其所在目录填入；即使父目录只有一个子包，也应使用明确路径。`reuse` 不会在目录不存在、输入不匹配或包未完成时悄悄改成 `run`。

### 当前会话从准备数据继续

以下分格操作适用于 `standard`。从第 1 节选择完整工作流时，两路验证按实验名自动衔接，直接使用「全部运行」。

1. 使用真实 `existing` 或显式 `download` 模式完成第 1–10 节，核对输入来源和工程 ZIP，保存原快照、面板及 folds。第 11 节 EDA 可按需运行，不负责训练。
2. `VALIDATION_INPUT_ROOT` 保持空，令 `MAINLINE_ACTION="run"`，运行第 12 节。检查每个规格的选择、超参数、平均周度 Rank IC、完整性状态及独立归档路径；查看失败候选原因，而不只看进度到达 192。
3. 主线完成并备份后，令 `POSTTRAINING_ACTION="run"`，运行第 13 节。该入口沿用完整 E 研究网格、种子、节点与消融，不能使用缩减的 `--teaching` 预算；最终展示选择配置、预算/执行状态和归档路径。
4. 保留两类验证包和原工程 ZIP。后续需独立核验完整证据，再按[联合冻结指南](../reproduction_report_guide.md#3-从开发选择到联合冻结)执行，不从开发验证分数直接得出留出期改善。

### 新 Colab 会话恢复原输入与结果

已有三个完整 ZIP 时，可优先使用[§9.14 自动恢复](#914-从三个-zip-自动恢复并评价开发结果)。以下保留 `WORKFLOW="standard"` 的手动路径，适用于显式选择解压目录或尚无某一路验证结果。运行时重启后，先从持久存储取回并解压归档。准备环境只需第 1–4 节；若输入在 Drive，则先设置 `MOUNT_DRIVE=True` 并在第 4 节完成授权。然后在新增两节的参数中填写路径，**直接运行第 12–13 节，跳过第 5–11 节**，避免重新下载或重建输入。

例如，以下路径均须替换为实际解压位置：

```python
VALIDATION_INPUT_ROOT = "/content/drive/MyDrive/stockrank-runs/unpacked-engineering"
MAINLINE_ACTION = "reuse"
MAINLINE_RESULT_PATH = "/content/drive/MyDrive/stockrank-runs/unpacked-mainline/mainline_validation/RUN_ID"
POSTTRAINING_ACTION = "reuse"
POSTTRAINING_RESULT_PATH = "/content/drive/MyDrive/stockrank-runs/unpacked-e/posttraining_validation/RUN_ID"
```

`unpacked-engineering` 下必须同时有 `snapshot/manifest.json`、`panel/manifest.json` 和 `folds/manifest.json` 及各自登记的全部文件。这个显式恢复路径独立于 `MODE`；不会因第 1 节仍保持默认 `synthetic` 而替换已经指定的真实归档。检查的是完整内容与来源身份，不是只看文件夹名称或 `market` 字符串。

只有原工程 ZIP、尚无验证结果时，恢复输入后把需要执行的一项设为 `run`。另一项可保持 `off`。有完成包时选 `reuse` 核验并展示，不必重新训练；部分运行目录不是完成包，不能通过 `reuse` 冒充完成。

### 训练中的检查点与完成后的 ZIP

E 优化过程中会在当前运行时本地原子保存检查点、优化器/RNG状态及成本记录。同一会话中断后，保留原 `RUN_DIR`、输入与源码，在第 13 节再次选择 `run` 可按生产接口的身份检查接续原 E 目录；不要重跑会创建新会话目录的第 4 节，也不要改原清单来消除检查错误。

同一会话已完成的结果再次选择 `run` 时也会先核验并复用，不重复训练。未完成的主线包不会自动重新启动 192 次拟合；失败的 E 包也不通过换种子或静默重试变成成功，须先检查保留状态。

在标准模式中，Drive 备份发生在完成并生成 ZIP 之后。运行时重置后，只有此前另行保存了完整、一致的部分运行目录，且能恢复原输入、源码和环境，才具备继续恢复的条件；仅有旧的成功摘要、单个 checkpoint 或 `.ipynb` 输出不足以重建整个运行。

验证完成并核验后，第 12 节和第 13 节各自生成独立 ZIP，并显示选择摘要、原包路径及归档位置。开启 Drive 时复制归档并检查复制结果；关闭时使用本地路径或浏览器下载。主线 ZIP 已保存而后续 E 中断，不应丢弃或重新训练主线。核对选择有效性、实际成本和原输入绑定后，才把结果作为成功的开发交接证据。

第 10 节工程 ZIP、EDA ZIP 和这两个验证 ZIP各有范围。较早的 `run_summary.json` 可能仍是 `models_trained=false`，表示它生成时的状态；后续验证不会回写这个旧摘要。查看新步骤的核验结果和包内记录，分别保存，不把一个文件的状态解释成整场会话的最终状态。


## 9.14 从三个 ZIP 自动恢复并评价开发结果

### 输入、源码与运行顺序

这一模式接收**同一次工程输入对应的三个完整归档**：原工程 ZIP、主线开发验证 ZIP、E 开发验证 ZIP。它的目标是恢复已有结果、重算开发统计并解释输出，不生成另一轮模型。已有真实运行的保存输出只是线索；只有恢复完整包后通过来源、内容与选择核验，才能把它作为这次统计的输入。

本轮入口是[feat/colab-one-run 的 Colab 模板](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/colab-one-run/notebooks/colab_workflow.ipynb)，尚未合并。在第1节表单设置 `REPO_REF="feat/colab-one-run"`、`WORKFLOW="restore_and_evaluate"` 和 `DRIVE_BACKUP_DIR`，再填写 `EXPERIMENT_NAME`；`ARCHIVE_RUN_ID` 只有一组完整同源归档时可留空。选择表单并顺序运行，无需另外粘贴解压或评价代码。

`REPO_REF` 是源码选择，`WORKFLOW` 是执行路线。模板长期默认 ref 仍为 `main`，当前复核新功能要显式填上述分支；合并后才能使用包含新接口的 `main`。如果现有 checkout 太旧，启动步骤按所选 ref 取得独立源码目录，不覆盖原工作目录；核对打印的路径、提交和接口检查结果，不能把报错当成已恢复。私有仓库仍需要仓库读取权限，Drive 挂载另外授权；两者权限独立。

从第 1 节顺序运行即可：

1. 第1–4节准备源码和锁定项目环境，显示固定的 `DRIVE_BACKUP_DIR/experiments/<EXPERIMENT_NAME>/`，请求挂载Drive。扫描 `DRIVE_BACKUP_DIR`，选择归档组并恢复；原ZIP不改写。
2. 第 5–11 节跳过原数据下载、面板/分区重建、合成验证、工程导出与 EDA。`MODE` 不会把已经指定的真实恢复包替换成合成输入。
3. 第 12 节核验并复用主线结果，第 13 节核验并复用 E 结果。恢复模式固定使用已有完成包，不以 `run` 重启拟合；缺包或失败不会降级成自动训练。
4. 第 14 节调用阶段 5 的主线/E评价和核验接口，显示配对结果、来源与覆盖诊断，并保存统计包和 `summary.json`、`summary.md` 小摘要。新产物独立于历史工程摘要和训练归档。

正常 `standard` 路线保留：可以仅准备数据、显式运行开发训练，或者按 §9.13 手动解压复用。自动恢复需要三包齐全；只有工程包时，使用标准路线明确选择需要训练的方法，不能把不完整归档称作已完成研究。首次克隆/安装仍可能联网，恢复与统计过程不下载新行情。

### 如何选择归档组

`ARCHIVE_RUN_ID` 指**原工程运行编号**，不是主线或 E 验证包自己生成的编号。例如工程摘要登记某个工作台 run ID，其主线、E 结果目录仍可能有另外两个 ID；自动配对要核验引用的输入身份，而不要求三个目录同名。

扫描只读取 `DRIVE_BACKUP_DIR` 顶层与其 `experiments/<name>/` 顶层的ZIP，同时兼容旧版运行归档和新版分步ZIP。任意更深层目录不会递归扫描，避免触及正式留出文件和庞大检查点；把开发归档放在上述约定位置。只有一组完整同源候选时，空值可自动选择；存在多组时，按显示的候选填入原工程编号后重跑。不要按文件修改时间选“最新”，也不要把旧工程 ZIP 配到新下载行情产生的模型结果上。重下载或重建同数值输入也可能得到不同 manifest，不能通过改名替代来源核验。

解压后的工程根仍包含 `snapshot/`、`panel/`、`folds/`；两类结果须保留各自完整清单与原始引用文件。核验读取文件清单、SHA 和快照→面板→分区→验证来源链。文件名、某个单元格中的 `market` 或一个成功标志都不足以通过；冲突、缺失或损坏需要从原归档排查。新旧命名的兼容不会放宽模型、样本和来源规则。

### 第 14 节究竟重新计算什么

主线使用已选六规格及固定基准的开发验证预测；E 使用已选配置在三个开发种子上的固定预测。这里重新计算每周指标、配对差值、年度/种子分解及分段区块区间；不重新选择参数，不重新拟合 Ridge、LightGBM 或 E，也不把三种子开发结果当成五种子最终运行。

| 摘要项目 | 应读出的含义 |
| --- | --- |
| `L3−R3` | 同一组可比较周上，LightGBM 与 Ridge 的 F3 排序差值 |
| H1 / H2 | PG / SPSA 分别相对 C-SUP 的排序差值；每周先在固定开发种子中平均，再跨周平均 |
| 来源 | `market`、原包清单与输入绑定、实际代码版本；不能只看显示标题 |
| 覆盖 | 完整预定日历、配对周数、排除比例、按年及数据/方法失效原因 |
| 区间与状态 | 采用登记的主区块长度；短段、退化或无配对时保留无法估计的原因 |

各方法的平均IC按其各自有效周计算，配对差值只按共同周计算，因此不能直接用摘要中的两个方法均值相减代替配对效应。

主线登记 L=4、2,000 次、95% 区间；E 主设置 L=8、5,000 次、每比较97.5%区间，L=4/13 的敏感性结果全部保留。不能因为某个区间无法估计就缩短主设置，或挑选最有利长度。完整统计文件及字段见[评价技术指南](../evaluation_guide.md)。

所有报告标记为 `development_validation`。其验证年份已经用于选参；`selected_on_reported_validation_folds` 和 `evaluation_calendar_overlaps_selection_years` 提醒读者这一重用，正式改善结论仍禁用。摘要用于检查和交流，完整统计包、原工程 ZIP、两验证 ZIP 及核验记录都应保留。Drive上的备份与摘要不等于阶段7冻结。继续2024—2025留出流程必须另外开启 `FINAL_ACTION`、给出接触声明并通过§9.15的正式门槛。

### IC 偏低时先检查什么

IC 是股票横截面的秩相关，不是收益率；例如 IC=0.02 不代表赚取2%，也不能单凭一个平均值认定“训练失败”。按以下顺序读诊断：

1. **来源是否一致？** 确认三个包绑定同一原始快照与面板，股票池、标签时点、特征和四折一致。不同下载版本之间的分数差不能直接归因于模型。
2. **有多少周真正可比较？** 看每年预定周数、信号合格数量、有限标签、常数目标/预测、缺失原因和共同支持。信号门槛按40只判断，Rank IC还需至少两个有限标签及非恒定排名。排除比例用完整日历作分母，恰好5%与严格超过5%的状态不同；不能删掉坏周后重新定义分母。
3. **绝对水平与相对改进分开。** 先看各模型按年IC，再看同周 `L3−R3`、H1/H2。总体很低而差值略正，只说明相对差异；区间跨0时，不能宣称改进已有充分证据。主线MSE与E的MSE/MAE用于另看收益误差，B1只提供排序基准，不能把它当未来周收益预测。
4. **种子和时间是否稳定？** 保留三个开发种子的结果、年度方向和登记敏感性分析；不能套用最终五种子“至少4/5为正”的条件。少数异常周或单一种子贡献明显时，应如实解释。
5. **是否有具体实现错误？** 有来源、时间或算术证据再定位代码；核验正常但信号弱、无提升也是研究结果。不要为了提高本轮分数反复试设定，再把同一验证集称为独立测试。

小摘要帮助定位应查看的完整表，而不代替统计包或自动给出投资结论。这里没有读取用户私人 Drive 归档、重算真实指标或验证浏览器授权；这些实机事实须在对应运行后单独登记。


## 9.15 从头训练、固定目录与可选正式流程

### 三种路线与默认行为

| `WORKFLOW` | 输入 | 执行到哪里 |
| --- | --- | --- |
| `standard`（默认） | 原有 `MODE`、快照路径及手动动作 | 保留原数据/合成展示与第12/13节手动验证；不开启新的连续实验 |
| `train_and_evaluate` | 默认获取2015—2023真实开发数据；`MODE="existing"` 时复用指定完整原快照 | 构建面板/分区，完整主线与E开发训练，再运行第14节统计 |
| `restore_and_evaluate` | 同源工程、主线验证和E验证三个ZIP | 恢复和核验原结果，第14节重算统计，不重复开发拟合 |

从头开始时，在表单选 `train_and_evaluate`，取一个新的 `EXPERIMENT_NAME` 后顺序运行。**选择这一预设就明确启动真实开发采集，不需要再勾选 `ALLOW_DOWNLOAD`**；`MODE` 的默认 `synthetic` 仅用于标准流程，不会把这次训练改成合成。要复用已有行情，则选 `MODE="existing"` 并填写 `EXISTING_SNAPSHOT`；必须是含manifest及全部登记文件的原development快照，不是面板CSV或验证包。沿用原股票池和完整预算，不因使用表单缩减研究。

主线完整运行192项固定验证；E执行登记的网格、种子、节点和消融。二者都先验证共同输入。第14节读其已选预测计算统计，不再新增拟合。`standard` 默认行为、合成机制Notebook及CLI接口仍可独立使用。

### 文件固定存在哪里

两种新路线在Colab自动请求挂载Drive，不依赖用户另勾标准模式的 `MOUNT_DRIVE`；浏览器中的Google网页登录授权仍须本人完成。启动后先打印本次准确的持久目录：

```text
<DRIVE_BACKUP_DIR>/experiments/<EXPERIMENT_NAME>/
  运行索引.md
  experiment.json
  …各步骤的输入、完成包、状态及归档（以索引列出的实际路径为准）
```

`EXPERIMENT_NAME` 默认 `stock-ranking-01`。例如父目录为 `MyDrive/stockrank-runs`，这次实验就固定在 `MyDrive/stockrank-runs/experiments/stock-ranking-01/`。**想检查当前进度，打开中文 `运行索引.md`；想程序化读取，打开 `experiment.json`。**两者登记数据、验证、统计，以及开启正式路线后的冻结、模型、测试和报告位置。每一步打印进度，不需等所有训练完成才知道保存在哪里。第14节的小摘要在 `development_evaluation/summary.md` 和 `summary.json`；第15节的正式包归入 `formal/`，具体子包路径由索引列出。恢复路线的ZIP保持在持久存储，解压副本可位于本机缓存，索引会区分两种位置；运行时重置后重新核验恢复原ZIP。

原来的工程、EDA、主线和E四份ZIP仍保留；新流程不会为了整理目录覆盖旧归档。`.ipynb` 保存到Drive与研究产物保存是两件事，应以固定目录、索引中的状态和完整包核验为准。

`RESTART_INCOMPLETE_FIT` 默认 `False`。对经过来源和状态核验的中断主线开发或最终拟合，可明确设为 `True` 保留旧尝试后重启；不是对未完成模型逐步续算，也不删除原成本/失败。E开发仍自动按原checkpoint恢复，不用这个开关改变其轨迹。

同名实验用于读取已有进度、核验完成包并继续可恢复的步骤；新名字用于独立重训和另留证据。不要手动修改完成标志或manifest来绕过核验，也不要删除中断记录后假装从未执行。身份不符、输入损坏或缺少一致检查点时，步骤会停止并保留原因；“使用同名”不保证任意半包都能续算。E检查点仍按原输入、源码与环境恢复，核验完成包复用不增加训练预算。

### 正式流程要另行明确开启

表单 `FINAL_ACTION` 默认 `off`，两种连续路线都只完成开发训练/恢复和统计。要继续，必须选择 `freeze_fit_test_report`，并将 `HOLDOUT_ACCESS_STATUS` 从默认 `choose` 改为实际声明：

- `untouched`：声明此前未将留出信息用于设计；程序不能独立证明该历史。
- `unknown`：无法确认既往接触，保留探索性解释。
- `accessed_exploratory`：已经接触留出信息，明确按探索性解释。

这一正式动作只适用于两种连续路线，`standard` 不接受该动作。未作声明不会自动按 `untouched` 执行。**已接触过或无法确认既往接触时，不能填写 `untouched`。**声明不是为了得到正式结论而任选的标签；历史接触记录不能通过换实验名、换绑定或重跑会话重置。

完整正式路线先自动调用阶段6，对固定开发验证预测计算0/10/25bp成本回测并核验，保存到 `RUN_DIR/development_backtests/`；无需另加开关，默认 `FINAL_ACTION="off"` 不自动执行这项较重计算。它仍是开发证据，不替代留出回测。

随后按**原开发执行版本的独立环境**执行，核对代码与锁定依赖，并按以下顺序推进：

1. 核验主线/E开发包及同源输入，联合冻结规则与所选配置。
2. 在冻结后重新拟合主线六规格及E最终预测器，再核验保存结果。恢复开发结果不会省略这一步。
3. 绑定两类最终模型与冻结身份，建立留出获取的父链。
4. 经受控入口取得固定留出快照、核对开发重叠并建立测试面板。已有同源快照的重放与新的获取按持久访问历史区分。
5. 固定推理、统计和成本回测，核验测试包。
6. 生成并核验报告素材和追溯文件，把实际路径写入固定目录的索引。

`HOLDOUT_SNAPSHOT` 可以填写已有完整原测试快照目录；留空时，选择正式动作才会在冻结与绑定后受控获取。共用访问历史保存到 `DRIVE_BACKUP_DIR/holdout-access/`，位于单个实验目录之外，不能因改实验名丢弃。

版本或来源不匹配会阻断，不用当前新代码静默冒充旧开发环境。包核验、最终拟合、留出访问、报告各自有状态；失败和中断依据索引及生产接口恢复规则处理，不能重复点击后把新一次测试称为“首次”。完整操作原理、CLI对应接口与持久访问记录见[冻结与报告指南](../reproduction_report_guide.md)。

开发期IC和第14节区间仍按§9.14解释；正式流程也不会因为指标不理想就自动换超参数或重新开一次测试。该入口把已约定流程接起来，默认不训练真实行情或访问留出期。当前工程开发只做离线核验；Colab授权、私人Drive归档和真实研究运行的证据必须分别实际取得。
