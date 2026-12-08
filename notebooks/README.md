# 项目阶段 Notebook 与工程工作台

这些 Notebook 按项目阶段展示目标、输入、计算过程、产出和可复核的实验证据，并保留必要的原理推导、手算、反例与练习。阶段 Notebook 默认使用明确的合成输入，实际调用项目函数或标明适用条件的独立参考实现；合成结果用于核对机制与工程流程，不能替代真实股票实验。合成图表保留 `SYNTHETIC` 标记，可复用模板不保存执行输出；既有真实运行的输出记录另存于明确标识的分支。

| 阶段与入口 | 阶段目标及输入 | 产出与实验证据 | 深入讲义与工程说明 |
| --- | --- | --- | --- |
| [0 · 工程基础](00_engineering.ipynb) | 从一个配置和一份合成文件追踪解释器、工作目录、命令入口和文件身份 | 路径排错、重复运行、哈希不匹配、单元与集成检查及本次会话归档 | [工程基础讲义](../docs/learning/01_engineering.md) |
| [1 · 数据与特征](01_data_and_features.ipynb) | 从虚构行情、小型候选池与交易日历追踪一行样本 | 行情审计、复权及特征/标签对照、缺失与未来信息反例、筛选记录 | [数据、特征与标签](../docs/learning/10_data_features_lab.md) |
| [2 · 分区与预处理](02_splits_preprocessing.ipynb) | 用人工面板核对训练截止点和参数估计范围 | 分区判断、截尾/标准化对照、泄漏反例与恢复核对；临时 fold 包不留存 | [时间边界与预处理](../docs/learning/11_temporal_preprocessing_lab.md) |
| [3 · 模型与验证](03_models_validation.ipynb) | 从合成样本、矩阵/树算例和候选表核对模型及选择规则 | 两个官方库模型的合成预测、手算对照、192 次任务计划及失败/平局示例；不自动执行完整搜索 | [模型与选择](../docs/learning/12_models_validation_lab.md) |
| [4 · 最终拟合与保存](04_final_fit_persistence.ipynb) | 实际运行合成开发选择，再按固定方案最终拟合 | 完整 192+6 次拟合、六模型及预处理、八规格预测、同/新进程恢复与拒绝错误输入的证据 | [最终拟合与持久化](../docs/learning/13_final_fit_persistence.md) · [技术指南](../docs/final_fit_guide.md) |
| [E · 排序后训练](08_powell_extension.ipynb) | 从合成 A/B/V 与 Ridge 起点比较监督和排序目标 | 缩预算五组闭环、梯度核对、消融/置乱诊断、恢复及成本记录；不生成正式胜者 | [后训练原理](../docs/learning/14_powell_posttraining.md) · [技术指南](../docs/posttraining_guide.md) · [阶段计划](../docs/stage_e_development_plan.md) |
| [5 · 评价与不确定性](05_evaluation_uncertainty.ipynb) | 默认对人工固定预测计算统计；可选核验完整合成预测包 | 周度/年度/种子指标、共同周差值、分段区间与拒估原因、统计重放；默认零拟合 | [评价原理](../docs/learning/15_evaluation_uncertainty.md) · [技术指南](../docs/evaluation_guide.md) · [阶段计划](../docs/stage_5_development_plan.md) |
| [6 · 回测与成本](06_backtest_costs.ipynb) | 从两股算例走到同源合成 OHLC、完整模型预测与账户 | 五类账户账本、含成本净值、缺价/缺评分边界、自融资及重放；前置训练成本另记 | [回测原理](../docs/learning/16_backtest_costs.md) · [工程指南](../docs/backtest_guide.md) · [阶段计划](../docs/stage_6_development_plan.md) |
| [7 · 冻结、测试与复现](07_freeze_reproduction.ipynb) | 对同源合成行情实际执行冻结、最终拟合、绑定、测试和两轮重训 | 冻结/绑定/测试/报告包、T4 追溯、加载及独立重训比较；合成测试不提供市场确认结论 | [冻结与复现](../docs/learning/17_freeze_holdout_reproduction.md) · [工程指南](../docs/reproduction_report_guide.md) · [阶段计划](../docs/stage_7_development_plan.md) |
| [总工作台](colab_workflow.ipynb) | 默认贯通合成数据至四折预处理；可选已有开发快照或显式下载，第 12–13 节显式运行/复用真实开发验证；可从头训练或恢复三 ZIP，在第 14 节评价，另显式开启开发回测及冻结至报告 | 快照、面板、分区、工程/EDA ZIP；主线/E 验证 ZIP、开发统计与来源/覆盖摘要；显式开启后增加成本回测、正式包与报告 | [工作台操作](../docs/learning/09_colab_workflow.md) |

按 **0 → 1 → 2 → 3 → 4 → E → 5 → 6 → 7** 查看项目各阶段，再用总工作台对照共同的数据链。`08_powell_extension.ipynb` 是保留文件名，对应阶段 E，数字 08 不表示执行顺序。九本阶段 Notebook 均可独立启动，不必先运行其他本或准备真实股票快照；其中 4、6、7 会实际执行完整合成前置训练，开销明显不同于小型机制实验，详见下文。各次运行须保留代码版本、合成来源、实际执行范围与失败记录。

直接从终端运行同一模型示例可在仓库根目录执行 `uv run --frozen python main.py`；正式实验也可用该脚本的子命令逐阶段运行。[安装与运行说明](../README.md#下载源码并运行第一个实验)

## 在 Colab 或本地打开

- [Colab：阶段 0](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/docs/self-study-completion/notebooks/00_engineering.ipynb)
- [Colab：阶段 1](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/01_data_and_features.ipynb)
- [Colab：阶段 2](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/02_splits_preprocessing.ipynb)
- [Colab：阶段 3](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/03_models_validation.ipynb)
- [Colab：阶段 4](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/04_final_fit_persistence.ipynb)
- [Colab：阶段 E（含跨教材三股算例）](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/docs/self-study-completion/notebooks/08_powell_extension.ipynb)
- [Colab：阶段 5](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/05_evaluation_uncertainty.ipynb)
- [Colab：阶段 6](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/06_backtest_costs.ipynb)
- [Colab：阶段 7](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/07_freeze_reproduction.ipynb)
- [Colab：总工作台](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb)

总工作台第 1 节在 Colab 显示原生参数表单：`MODE` 下拉框提供 `synthetic` / `existing` / `download`，`ALLOW_DOWNLOAD` 和 `MOUNT_DRIVE` 是复选框，`EXISTING_SNAPSHOT` 是快照目录文本框。选好后先运行参数单元格；本地 Jupyter 则直接编辑相同的 Python 变量，布尔值写 `True` / `False`，不加引号。`REPO_REF` 默认保持 `main`。同一模板提供 `WORKFLOW`、`EXPERIMENT_NAME`、`FINAL_ACTION`、`HOLDOUT_ACCESS_STATUS`、`ARCHIVE_RUN_ID` 及可编辑的 `REPO_REF` 表单；复核其他分支时再填写对应 ref，并核对第 2 节显示的实际提交。

在标准流程中，首次处理真实行情且没有旧的 50 股开发快照时，选 `download`、勾选 `ALLOW_DOWNLOAD`、将 `EXISTING_SNAPSHOT` 留空；程序使用已冻结股票池获取 2015—2023 行情，不需要先自行下载上传。保留 `RUN_SYNTHETIC_VALIDATION = False`，按顺序运行到第 10 节，审计通过后核对并保存工程 ZIP 和运行摘要（包内为 `run/run_summary.json`）。`MOUNT_DRIVE` 只在需要读取或备份 Drive 时开启，未挂载也能从 Colab 文件列表保存 ZIP；真实训练和留出期测试不在这一步执行。[工作台完整操作](../docs/learning/09_colab_workflow.md)

公开仓库首先匿名克隆；私有仓库需要读取权限。只有克隆失败且识别为认证问题时，才通过隐藏输入取得具有对应仓库 `Contents: Read` 权限的 token，并用临时 `GIT_ASKPASS` 重试；网络、TLS 或分支错误直接报告。若使用私有仓库，网页访问与运行时克隆的权限仍是两个环节；Google Drive 挂载则另需 Google 账号授权；仓库可见性变化不改变已有 Drive 备份及其权限。凭据不写入 URL、配置或输出。

若 Colab 无法直接打开，可从 GitHub 下载 `.ipynb` 后上传 Colab。旧版本仍先要求 token 时，可按[手动匿名克隆办法](../docs/learning/09_colab_workflow.md#旧-notebook-仍要求-token-时)先取得源码。已有 checkout 可以通过 `REPO_PATH` 指定，也会自动从当前目录向上寻找；不会自动 pull、切换分支或覆盖本地修改。`EXPECTED_COMMIT` 可固定需要复核的完整 SHA。

本版的阶段 0 和阶段 E 链接打开含新练习的版本。阶段 0 首次克隆使用 `docs/self-study-completion`，其余稳定入口使用 `main`。总工作台的连续训练、恢复评价、开发成本回测与可选正式流程均从同一入口使用；默认 `standard` 和 `FINAL_ACTION="off"` 保持合成试跑及关闭正式测试。05 和 08 第 17 步调用同一套阶段 5 统计接口。复现实验时，可用 `REPO_PATH` 指定已有 checkout，并用 `EXPECTED_COMMIT` 核对版本。已有 checkout 不会自动更新或切换。复核未合并的修复时，先从待审分支取得 Notebook；新克隆填写对应 `REPO_REF` 与提交 SHA，已有 checkout 则用 `REPO_PATH` 和 `EXPECTED_COMMIT` 核对实际版本。工作台若发现已有 checkout 缺少所需接口，会按表单中的 `REPO_REF` 另取独立源码目录，保留旧 checkout；仍不满足接口要求则明确停止。源码取得、Notebook 执行与真实实验结果分别留证。

本地 Jupyter 使用项目 `.venv` **之外**的独立内核。共享启动代码检查解释器边界后，用 uv 0.13.6 和 `uv.lock` 建立项目 Python 3.12 环境；每个 `lab.run(...)` 在这个环境的独立子进程中计算。内核只负责控制、表格和 Matplotlib 绘图；首次克隆/安装可能联网，合成计算不请求行情。Colab 通常自带 Matplotlib，本地内核缺少时可在独立内核运行 `%pip install matplotlib`。阶段 7 的正式报告入口也需要绘图，因此项目锁文件另行固定了 Matplotlib；内核的显示依赖与项目的报告渲染依赖仍分别记录，不能依赖另一环境偶然装有软件包。

初次运行从顶部逐段执行。每一小节先读“问题/预测”，再观察表图，最后解释和核对练习。阶段 1—3 的“全部运行”只执行固定的小型合成机制步骤；阶段 3 会拟合合成 Ridge/树/LightGBM 例子，不自动执行完整 192 次搜索。总工作台的完整合成验证仍由显式开关控制。

**阶段 4 的默认行为不同：13 个实验步骤会实际执行一次完整合成 192 次开发拟合，再做 6 次最终拟合。**它先得到真实可核验的合成验证包，不能把手写六个“胜者”伪装成完整验证结果。三组最终预处理由两模型共享；随后检查边界、冻结变换、B0/B1、新进程恢复、篡改、版本不匹配、八规格统一预测包与来源记录。新增 `frozen_predictions` 步骤复用既有面板和最终模型，展示预测状态与指标用途政策，不增加拟合次数。全部使用虚构输入；真实股票训练与测试仍须经过对应的来源核验及受控流程。

阶段 4 在 `lab.run_dir / "stage4_work"` 保存本会话的输入、验证与模型包，步骤之间有明确依赖。重复相应步骤先核验并复用已完成产物，不重复搜索；重跑启动单元会新建会话，意味着重新执行 192+6，不能当作恢复旧会话。中断或失败需先读记录，不把未完成包当作成功；源码改变后也应新建会话，避免混用版本。CPU 时间依环境而异，不承诺固定分钟数。

阶段 4 的预测入口只处理开发面板，不拟合或评分；B0 的常数预测仅供 MSE，B1 的原始 `ret_20` 仅供排序，不由裁剪或标准化改变分数。加载接受原始特征列并在内部复用冻结参数；当记录的软件版本不一致时拒绝恢复，应回到锁定环境核对。只读文件、哈希检查和新进程一致各自提供有限证据，不能代替可信来源、独立重训或最终研究评价。

**阶段 E 的默认行为：18 步合成后训练实验。**使用现有 NumPy CPU float64 环境，核对分区/初始化、双重资格门槛、Gaussian/Rank IC/KL、SPSA、PG/LOO、C-RANK、完整预算表、失败与恢复、严格加载及证据导出；实际运行缩短步数的五组合成训练。教学模式及缩短预算明确留档，不能冒充 144 条核心研究曲线或正式模型选择。每步无放回抽 8 个完整周，信号合格至少 40 股后才考虑排序，其中成熟有限标签至少 2 股且目标非常数；监督 Ridge 拟合不套用排序周门槛。阶段 E 合并前最终版独立 Jupyter 内核的 21 个代码格、18 步全部通过，固定 B 探针与完整 A+B 置乱重训已实际执行，19 对 PNG/PDF 和 342 成员 ZIP 校验通过，见[审核清单](../docs/stage_e_review_checklist.md)。当时六本最终版共 93 个代码格均已顺序执行；该历史记录仅覆盖当时版本，随后更新的 08 和新增 05 的执行证据另行登记。全量 pytest 和对应提交远程 CI 分别以开发记录与 GitHub Actions 为准。Colab UI 与真实实验仍须对应各自的验证记录。

**阶段 5 的默认行为：14 步固定合成预测评价，零模型拟合。**约 103 个开发周、每周 50 股、完整主线 8 规格与 E 17 预测器，调用共享统计函数执行登记的 2,000/5,000 次区块重抽样。可选 `MAINLINE_SOURCE`、`POSTTRAINING_SOURCE` 接收已有且通过核验的 synthetic 预测包，演示正式来源适配、归档重算与篡改拒绝；不填路径时，默认人工预测模式不伪称来自已训练模型。08 第 17 步保留六个周、两个三周片段：登记 L=8/4/13 都因短段拒估，L=2 仅作机制示意，不能用来替代正式区间。新 Notebook、修改后的 08、全量测试及 Colab UI 分别验收，证据见开发记录。

**阶段 6 的默认行为：13 步合成含成本回测实验。**前七步用两股手算核对权重漂移、自融资方程、初始/末尾费用、平局、缺价和缺评分边界，显式将机制门槛设为 2，正式包仍为 40。第八步实际生成同源合成 OHLC、快照与每年头八周的 3,200 行面板，执行主线 192+6 和 E 完整缩预算教学网格 144+18 及最终 17 预测器；这部分是可核验来源准备，不能伪造完成包。随后调用两 family 的正式 `run_backtest` 和 `verify_backtest`，回测本身零拟合。教学短域在面板绑定前预声明为 2023 前八个完整持有期，标签与同一快照调整开盘核对；所有结果均为合成训练内描述。

06 会话的 `stage6_work/upstream/` 缓存前置包，重复成功步骤核验复用；新建会话则重新准备，不等于断点恢复。失败保留记录，不换 seed 静默重试。Notebook 展示完整净值路径及有限订单/成交切片，全部账本和来源随 ZIP 导出；已有摘要读取时核对清单与输入绑定，防篡改步骤另外执行真实搬移重放。完整来源和模型证据会增大归档，以实际文件字节为准；首次合成准备的 CPU 开销与安装/绘图/浏览器操作分别记录。真实市场训练、跨机器复现与 Colab 网页交互仍需独立验收。

**阶段 7 的默认行为：14 步合成冻结与复现实验。**实际从同源合成行情建立开发包，冻结后重新最终拟合并绑定，再生成完整 2015—2025 合成快照，调用正式测试和报告入口。随后从第一份同字节开发面板独立重建 folds、两路开发选择和最终模型；第二轮已观察同一测试，记录 `accessed_exploratory`，用于复现而非新确认。两轮均真实拟合，不以复制模型代替训练；每轮主线 192+6、E 完整缩预算教学搜索与最终 17 预测器，耗时单独记录。只在当前环境执行不能称为云端/M1 跨机器复现。

项目子进程固定使用 Agg 渲染，Notebook 内核保留自己的内联显示。报告不拟合模型，因此环境修正后可以显式重跑确定性报告步骤并保留原失败回执；模型训练失败仍不自动重新抽样。

07 导出一份主报告完整证据树与比较摘要，不重复打包两个完整工厂；独立候选四包仍保留在会话目录，迁移后完整重放须另行保存。元数据明确区分真实市场测试未接触与合成 2024—2025 已读取。Notebook 从头执行、图表与归档的合成验收见[阶段 7 计划](../docs/stage_7_development_plan.md)；Colab UI 与真实实验仍需分别验证。

## 总工作台第 12–13 节：开发验证与分步备份

运行使用 [main 模板](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb)，第 1 节 `REPO_REF` 保持 `main`；复现指定提交时用 `REPO_PATH` 和 `EXPECTED_COMMIT` 核对实际 checkout，已有源码不会自动更新。另有[保留真实执行输出的记录](https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/colab-run-cells/notebooks/colab_workflow.ipynb)，记录分支 `feat/colab-run-cells` 用于查看此前的输入、调用与保存输出，不替代可复用模板及其版本核验。

- 第 12 节：核验真实开发快照、面板与四折输入，再按 `MAINLINE_ACTION = "off" / "run" / "reuse"` 跳过、执行或核验复用主线验证。
- 第 13 节：按 `POSTTRAINING_ACTION = "off" / "run" / "reuse"` 跳过、执行完整 E 开发验证或核验复用，展示选择配置/预算，并保存独立 ZIP。
- `WORKFLOW="standard"` 保留以上手动流程，两项均默认 `off`，不改变第 1–11 节的默认合成路径；第 9 节 `RUN_SYNTHETIC_VALIDATION` 仍仅用于合成检查。第 12–13 节不使用教学预算、不接受合成/未知来源，不访问留出期。

已有工程归档时，解压原 ZIP，完成第 1–4 节，令 `VALIDATION_INPUT_ROOT` 指向含 `snapshot/`、`panel/`、`folds/` 的目录，再直接运行第 12–13 节。这一显式输入只覆盖新增两节，不受 `MODE` 的合成/下载选择替代，也不重跑数据获取。结果复用路径必须直接含 `manifest.json`：主线通常为 `mainline_validation/<run-id>/`，E 为 `posttraining_validation/<run-id>/`。原工程 ZIP 与结果 ZIP 分别保管；核验会比较原输入身份，重新构建同数值的新包也不能自动冒充旧清单。

每一步验证完成并核验通过后都生成该步骤的 ZIP；`MOUNT_DRIVE=True` 时复制到已挂载 Drive，否则保留本地归档并打印位置。E 训练期间的原子检查点在本地，不是实时 Drive 备份。同一会话中断后保留 `RUN_DIR`，重跑第 13 节的 `run` 可按原源码、输入和环境检查后恢复；重启运行时后只有已另存完整一致的部分运行目录才有恢复基础。`reuse` 面向已完成包，不代替中断恢复。完整步骤见[第 9 章 §9.13](../docs/learning/09_colab_workflow.md#913-可选真实开发验证第-1213-节)。

## 总工作台自动恢复与第 14 节：开发统计

已保存原工程、主线验证和 E 验证三个 ZIP 时，打开[main 模板](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb)，保持 `REPO_REF="main"`，选择 `WORKFLOW="restore_and_evaluate"`，并填写 `DRIVE_BACKUP_DIR`。完成 Drive 授权后可顺序运行：自动识别和恢复三包，第 5–11 节跳过，第 12/13 节只做已有结果核验复用，第 14 节自动调用阶段 5。这条恢复路线不下载行情、不重建输入、不重复开发训练；只有另行设置 `FINAL_ACTION` 和接触声明才进入后续正式流程。`standard` 仍可按原步骤创建数据或显式训练。

扫描只检查 `DRIVE_BACKUP_DIR` 顶层及 `experiments/<name>/` 顶层的ZIP，兼容旧运行归档与新分步归档；不会递归进入正式留出产物或检查点目录。`ARCHIVE_RUN_ID` 指原工程的运行编号；只有一组完整同源候选时可留空，多组时必须明确指定，不能用“最新文件”替代选择。匹配仍需原快照、面板及分区来源核验；缺失、损坏或冲突会停止，不转为自动训练。

输出包括主线 `L3−R3`、E 的 H1/H2、完整日历覆盖、无效原因与来源诊断，以及 `summary.json` / `summary.md`。核验和统计产物另行归档，较早的第 10 节摘要不回写。绝对 IC 偏低时先检查来源与覆盖，再比较同周差值、年度和种子；这些选参后开发统计仍为 `development_validation`，不产生正式测试结论。细节见[第 9 章 §9.14](../docs/learning/09_colab_workflow.md#914-从三个-zip-自动恢复并评价开发结果)。模板/合成核验与用户私人 Drive 包的实际运行分别留证，本轮不宣称已核验私人数据。

## 连续实验：从头训练、持久化与正式入口

同一[main 模板](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb)的 `WORKFLOW="train_and_evaluate"` 从真实开发数据走到主线/E开发训练及第14节评价。选中该预设即按2015—2023下载开发数据，不再要求单独勾选 `ALLOW_DOWNLOAD`；`MODE="existing"` 是复用已保存完整原始快照的选项，必须填写 `EXISTING_SNAPSHOT`。默认 `standard` 仍为合成流程；不能把真实训练预设误解成合成演示。

两种连续路线均在 Colab 请求挂载 Drive，并先显示 **`DRIVE_BACKUP_DIR/experiments/<EXPERIMENT_NAME>/`**。`EXPERIMENT_NAME` 默认 `stock-ranking-01`；新名字用于独立实验，同名用于读取原进度、核验完成包和继续可恢复步骤。固定目录中的 **`运行索引.md`** 和 `experiment.json` 持续登记数据、验证、统计与正式包/报告路径；旧工程、EDA和两份验证ZIP不改写。Drive网页登录授权由本人完成，程序不能预先替用户同意。

`FINAL_ACTION="off"` 默认停在开发阶段。明确选 `freeze_fit_test_report` 时，还须把 `HOLDOUT_ACCESS_STATUS` 从 `choose` 改为 `untouched`、`unknown` 或 `accessed_exploratory`。正式流程在与原开发执行版本一致的独立环境中，先在 `RUN_DIR/development_backtests/` 自动保存开发折0/10/25bp成本回测，再按联合冻结→主线/E最终拟合→绑定→留出获取→测试与核验→报告与核验执行。恢复已有开发验证包不等于省略冻结后的最终拟合；同名接续也不能重置测试接触；未知或已经接触不能填写 `untouched`。已有完整留出快照可填 `HOLDOUT_SNAPSHOT`；为空只在明确开启正式流程、冻结并绑定后受控获取。主线开发或最终拟合的中断包，经来源/状态核验后可用 `RESTART_INCOMPLETE_FIT=True` 显式重启并保留旧尝试；这是重新计算，E开发仍用原checkpoint恢复。部分步骤若缺一致检查点或身份不符会停止，不能把重跑所有单元格当成无条件从头重试。

完整参数、版本和失败处理见[工作台 §9.15](../docs/learning/09_colab_workflow.md#915-从头训练固定目录与可选正式流程)，研究边界见[阶段7指南](../docs/reproduction_report_guide.md)。当前开发验收使用离线输入；不宣称本轮已执行真实训练、浏览器授权、私人归档核验或真实留出流程。

## 中间结果与下载

九本阶段 Notebook 的每次启动创建独立目录 `data/teaching_runs/<time>-<stage>-<id>/`，步骤重复执行会保留新的 JSON，而不是覆盖旧结果。图表同时保存 PNG/PDF；合成水印按实际轴标题、图例等内容的边界放在下方，留出 10 pt 间距。末尾 `lab.export(download=False)` 打包本次步骤结果、图表、会话信息及文件哈希清单；阶段 4 还留存本会话产生的合成验证和模型工程产物，不打包整个仓库、凭据、环境或外部缓存。具体归档内容以 ZIP 清单为准。

末格 `DOWNLOAD_ZIP = False` 默认只保存归档；在 Colab 改为 `True` 会通过 `google.colab.files.download` 请求浏览器下载，也可以直接调用 `lab.export(download=True)`。该选项只接受真正的布尔值，字符串 `"False"` 会在写归档前报错。非 Colab 或下载请求异常时，已生成的 ZIP 不丢失，仍返回路径并提示手动保存；请求成功也需确认浏览器实际落盘。Colab 不再显示无法可靠下载的绝对路径 `FileLink`，仍可从左侧文件列表保存。

本地使用显示的归档路径；Notebook 自身保存到 Drive 不等于保存运行产物，临时运行时结束前应另存 ZIP。产物含代码 commit、未提交修改标记、源码/依赖锁哈希、工程与绘图环境版本，方便定位差异；它们保存在 Git 忽略的数据目录。

## 共享代码与检查边界

- [_teaching_bootstrap.py](_teaching_bootstrap.py)：阶段 Notebook 共用的启动单元源文件，只包含仓库定位/安全克隆和共享环境调用；更改时同步所有引用它的 notebook，测试会核对一致性。复核特定版本时设置 `REPO_REF`，用 `EXPECTED_COMMIT` 核对实际加载的提交。
- [teaching.py](teaching.py)：共享的环境、调用、展示、保存与归档，不实现模型或特征算法。
- [lesson_runner.py](lesson_runner.py)：只接受已登记的阶段 0—7 与 E 的合成实验模块，在项目环境执行、拦截合成实验步骤中指定的 Python socket 请求，并写入严格 JSON。阶段 4 显式接收本会话工作目录，读回产物前再次检查。
- [lessons/](lessons/)：各阶段独立合成实验。正式计算复用 `src/stockrank/`；手算参考明确注明适用条件，不冒充完整正式模型。

运行步骤中的检查只支持其所验证的机制、边界或接口；不证明股票预测有效。Notebook 顺序执行、离线测试、Colab 源码获取、Drive 授权和浏览器下载分别记录证据，不能用其中一项通过代替其他项。阅读已完成的真实实验，请打开 [stock-ranking-02 结果索引](../results/stock-ranking-02/README.md)，其中有开发验证、联合冻结、104 周留出测试、含成本回测和典型案例。各阶段顺序执行与工程验收记录见[开发记录](../docs/experiment_log.md)。

这里的 audit hook 拦截指定的 Python `socket.connect` / `socket.getaddrinfo` 事件，不是能限制任意原生库或外部子进程的网络沙箱。独立手算、NumPy 矩阵/SVD 和树/提升参考例子与正式项目接口分别注明，不能把全部实验计算都说成直接调用 `src/`。
