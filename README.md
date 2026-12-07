# CS5487 作业项目 · 美股周度收益预测与排序

**从根目录的 [main.py](main.py) 运行项目。** 它提供独立的 Python 入口：不带参数可运行 Ridge / LightGBM 合成示例，也可以直接调用数据、训练、评价、回测和复现子命令。模型与实验实现位于 [src/stockrank/](src/stockrank/)；[阶段 Notebook](notebooks/README.md) 是可选的逐步运行与可视化入口。

在相同的股票、价量特征和预测时点下，LightGBM 能否比岭回归（Ridge）更准确地预测下一周股票收益的高低次序？两种模型都预测从下一交易日开盘到下一次周度调仓开盘的收益。主要比较指标为周度横截面秩相关（Rank IC），同时用均方误差（MSE）检查收益预测的数值误差。

**真实实验结果。** 在 50 只股票、104 个留出测试周中，LightGBM 相对 Ridge 的平均 Rank IC 差为 +0.00382，95% 区间为 [−0.03965, +0.03930]。差值区间跨零，本次数据未能确认 LightGBM 的排序优势。[提交版报告](docs/submission/report.pdf) · [实验结果与典型案例](results/stock-ranking-02/README.md) · [最终展示 PPT](docs/submission/spotlight.pptx)

## 下载源码并运行第一个实验

这个 CPU 示例用 240 条合成样本分别拟合 Ridge 和 LightGBM，再对另外 80 条样本预测。[demo.py](src/stockrank/demo.py) 直接调用项目的模型和评价函数，无需 Notebook 或股票行情。

**1. 取得源码。** 作业源码 ZIP 解压后，在含 `main.py`、`pyproject.toml` 和 `uv.lock` 的文件夹中打开终端，直接进入第 2 步。有仓库读取权限时，也可在 GitHub 点击 **Code → Download ZIP**，或用 Git 克隆：

```bash
git clone https://github.com/NobunagaK/ridge-lightgbm-stock-prediction.git
cd ridge-lightgbm-stock-prediction
```

**2. 安装依赖。** 本地运行使用 Python 3.12、uv（已验证版本 0.13.6）和 CPU。先按系统选择 [uv 安装方法](https://docs.astral.sh/uv/getting-started/installation/)，再在源码根目录执行：

```bash
uv --version
uv sync --frozen
```

uv 按 [.python-version](.python-version) 选择 Python 3.12、创建 `.venv`，按照 [uv.lock](uv.lock) 安装依赖；之后 `uv run --frozen` 会使用这个环境。模型使用 scikit-learn 与 LightGBM，数据和数值计算使用 pandas、NumPy 和 SciPy，行情采集使用 yfinance，图表使用 Matplotlib。完整依赖及版本约束见 [pyproject.toml](pyproject.toml)。

**3. 运行两个模型。** 在同一终端执行：

```bash
uv run --frozen python main.py
```

终端会显示两种模型在合成数据上的预测与评价摘要；默认不保存实验结果文件。需要保留逐行预测和指标时，显式指定输出：

```bash
uv run --frozen python main.py demo --output artifacts/quickstart.json
```

打开 `artifacts/quickstart.json`：`data.rows` 的 `target` 是合成目标收益，`ridge`、`lightgbm` 是同一样本的两个预测；`data.reports` 保存模型误差，`data.weekly_metrics` 保存逐周 Rank IC 等指标。输出路径已存在时会拒绝覆盖，再次保存请换一个文件名。这个小例子用于运行和核对模型接口，不生成正式股票池、开发选择或冻结模型包。

**4. 查看正式命令与实验计划。** 下列命令不获取行情、不拟合模型：

```bash
uv run --frozen python main.py --help
uv run --frozen python main.py validate --help
uv run --frozen python main.py plan-validation
uv run --frozen python main.py plan-posttraining
```

`main.py <子命令>` 转发到同一套 [stockrank CLI](src/stockrank/cli.py)，也可使用安装后的 `uv run --frozen stockrank <子命令>` 或 `uv run --frozen python -m stockrank.cli <子命令>`；参数和正式研究规则一致。

### 从哪里读主代码

| 文件或目录 | 职责与阅读入口 |
| --- | --- |
| [main.py](main.py) | 根目录执行入口：默认双模型示例，或转交正式子命令。 |
| [configs/](configs/) | 冻结的 50 股名单、来源记录、开发期数据获取配置。使用 [development.yaml](configs/development.yaml) 时不重新筛选股票。 |
| [src/stockrank/](src/stockrank/) | 核心研究实现。[models.py](src/stockrank/models.py) 封装官方模型，[metrics.py](src/stockrank/metrics.py) 计算指标，[validation.py](src/stockrank/validation.py) 执行固定搜索，[final_fit.py](src/stockrank/final_fit.py) 最终重训。 |
| [features.py](src/stockrank/features.py)、[splits.py](src/stockrank/splits.py)、[preprocessing.py](src/stockrank/preprocessing.py) | 特征、时间边界与训练段预处理；解释每条训练输入从哪里来。 |
| [posttraining/](src/stockrank/posttraining)、[backtest/](src/stockrank/backtest)、[reproduction/](src/stockrank/reproduction) | Powell 扩展、交易成本账本、联合冻结、受控测试和报告复现。 |
| [notebooks/](notebooks/README.md) | 8 个阶段 Notebook 和 1 个总工作台，组织输入、实验/核验、图表与输出；核心算法仍调用 `src`。 |
| [docs/](docs/) | 研究协议、工程指南、知识讲义、课程交付与实际验收记录。行情、模型和完整运行产物另存于 Git 忽略目录。 |

源码 ZIP 可以运行上述双模型示例，但通常不包含 `.git`、原行情或模型产物。正式联合冻结、受控测试和复现需要可核验的 Git commit、干净工作树、`uv.lock` 和完整来源包，应使用保留 Git 历史的 checkout；不能用缺失的版本信息代替冻结依据。Notebook 启动同样会读取 Git 状态。Windows 用户可用 WSL；完整测试获取使用 Linux/macOS 文件锁。

### 从固定开发数据到训练：纯代码流程

以下各步均在源码根目录运行，不依赖先执行 Notebook。将 `SNAPSHOT_DIR`、`PANEL_DIR`、`FOLDS_DIR` 等占位文字替换为对应命令打印的**实际完整目录**；这些不是固定文件名，也不是父目录。每次生成的包保留独立运行编号。

**1. 准备并核验开发快照。** 有原归档时，恢复包含 `manifest.json` 及其登记文件的完整快照，先核对 manifest SHA-256 与历史登记，再离线核验：

```bash
uv run --frozen python main.py verify-data --snapshot "SNAPSHOT_DIR"
```

若原归档不可得并已决定建立新数据版本，才显式执行下面的联网命令；随后对它打印的新目录运行上述 `verify-data`：

```bash
uv run --frozen python main.py prepare-data --config configs/development.yaml
```

此配置复用 `configs/universe.csv` 的 50 股，获取 2015-01-01 至 2024-01-01（右端不含）的开发行情。新下载不等于恢复原快照，也不需要先运行三股可行性配置或重新筛选股票。审计失败应检查 `audit.md` 和失败记录，不替换失败股票凑齐名单。[原归档与新版本的区别](docs/learning/02_data_and_cleaning.md#29-恢复旧快照与建立新数据版本)

**2. 构建周度面板与四折输入。** 数据核验通过后依次运行；`build-panel` 默认使用仓库内匹配的股票池与 metadata：

```bash
uv run --frozen python main.py build-panel --snapshot "SNAPSHOT_DIR"
uv run --frozen python main.py verify-panel --panel "PANEL_DIR"
uv run --frozen python main.py prepare-folds --panel "PANEL_DIR"
uv run --frozen python main.py verify-folds --folds "FOLDS_DIR"
```

默认输出分别位于 `data/panels/<run-id>` 与 `data/folds/<run-id>`。这些步骤计算特征、标签、分区与训练段预处理，不拟合预测模型。若恢复的是原面板，可核验其来源后直接准备 folds。

**3. 执行主线与 E 开发验证。** 正式实验从相同开发数据开始：第一条拟合主线 192 项固定任务，第三条运行完整登记的 E 网格、种子与预算。用各次输出目录执行对应核验：

```bash
uv run --frozen python main.py validate --folds "FOLDS_DIR"
uv run --frozen python main.py verify-validation --validation "MAIN_VALIDATION_DIR"
uv run --frozen python main.py validate-posttraining --panel "PANEL_DIR" --source-snapshot "SNAPSHOT_DIR"
uv run --frozen python main.py verify-posttraining --run "E_VALIDATION_DIR"
```

真实来源不使用 `--teaching`；该缩减预算开关仅接受明确的合成输入。主线/E 开发包必须关联同一面板与快照，完整保留候选、失败和选择依据。`demo` 的 JSON 不能作为这里的输入。

**4. 联合冻结、最终拟合、测试与报告。** 保留两个验证包路径，按[正式运行指南第 3–7 节](docs/reproduction_report_guide.md#3-从开发选择到联合冻结)继续调用 `main.py` 的同名子命令：`freeze` → `fit-final` / `fit-final-posttraining` → `bind-final-models` → `build-holdout-panel` → `evaluate-test` → `build-report-assets`，再按需要执行 `compare-reproduction`。指南中的 `python -m stockrank.cli` 与根入口接收相同参数。测试快照的读取或获取必须经过冻结、绑定及访问登记，不能把开发配置日期改到 2024—2025 代替此流程。

报告包中的 `tables/T4.csv` 保留两模型的配对 Rank IC，`tables/T5.csv` 保留含成本回测结果；保存加载与独立重训分别比较。真实实验的冻结、最终拟合和测试均已完成。[阶段完成记录](results/stock-ranking-02/evidence/state_public.json) · [正式结果](results/stock-ranking-02/README.md)

### 可选：用 Colab / Jupyter 逐步查看

需要逐格执行和图表时，可打开 [03 模型与验证](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/03_models_validation.ipynb) 核对同一模型接口，或打开 [07 冻结与复现](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/07_freeze_reproduction.ipynb) 运行两轮完整合成流程。后者包含实际合成拟合，耗时更长。各本输入范围和输出见下方 [Colab / Jupyter 分步入口](#colab--jupyter-分步入口)。

总工作台可代为准备数据、面板和 folds。Colab 参数表单中，已有完整快照选 `MODE = "existing"` 并填写 `EXISTING_SNAPSHOT`；首次处理真实行情而没有旧快照时，选 `download` 并勾选 `ALLOW_DOWNLOAD`，无需自行下载再上传。打印的目录可交给上述相同 CLI。Colab 启动单元安装依赖；公开仓库匿名克隆；私有仓库需要对应的读取权限。本地 Jupyter 使用保留 `.git` 的 checkout 和独立于项目 `.venv` 的内核，直接编辑 Python 参数值。[Notebook 启动说明](notebooks/README.md#在-colab-或本地打开)

## 作业交付与进度

原任务书按六项分别评分，提案、技术正确性、实验、结果分析、报告和展示各占 5/30；原文将展示写为海报，后续展示形式见下述 Canvas 通知。原任务书描述了 2–3 人组队的提交流程。本项目在 Canvas 登记为个人组 `CS5487_Individual`。报告须说明各成员的实际贡献，使用第三方代码须标明出处。详细要求及周次见[作业任务书 §1.2](docs/PA-3-courseproject.pdf)。Canvas 已将展示更新为 5 分钟录屏，具体提交要求和文件见下表与[报告指南](docs/reproduction_report_guide.md)。

| 交付物 | 作业要求 | 本项目的材料与待办 |
| --- | --- | --- |
| 研究提案 | 第 10 周周五，至多一页，说明问题、方法、数据、评价和成功标准 | 已有[一页英文提案](docs/CS5487_Proposal.pdf)及[中文说明](docs/proposal_bilingual.md)。 |
| 项目报告 | 第 14 周周日，至少 4 页，建议控制在 8 页以内。涵盖引言、方法、实验设置、结果与分析 | [Canvas 提交版英文报告（9 页）](docs/submission/report.pdf) · [精简版 LaTeX](docs/submission/report.tex) · [详细英文报告（17 页）](docs/submission/report_full.pdf) · [详版 LaTeX](docs/submission/report_full.tex)。两版均包含模型与参数比较、Powell 后训练对照、成本和成败案例。 |
| 展示 | Canvas 要求第 14 周周五提交 5 分钟内的录屏，开摄像头，标题用 `Group X: Y` | [最终 PPT](docs/submission/spotlight.pptx) · [Mac 原生 Keynote 包](docs/submission/spotlight_keynote_mac.zip) · [六张幻灯片同页 PDF](docs/submission/spotlight_handout.pdf) · [单页英文讲稿 PDF](docs/submission/spotlight_script_one_page.pdf)。另有[逐页 PDF](docs/submission/spotlight.pdf)和[录制说明](docs/submission/spotlight_script.md)。 |
| 源码 | 第 14 周周日，与报告一并提交 | [研究代码](src/stockrank)、[阶段 Notebook](notebooks/README.md) 和[离线测试](tests)可供复核。 |

**当前进度。** `stock-ranking-02` 已在 Colab 完成主线与阶段 E 的开发验证、联合冻结、最终拟合、2024–2025 年留出测试和报告素材导出。云端运行记录对应提交 `03a53d9`。本次交付覆盖一个留出期，跨机器独立重训尚无结果。书面报告、幻灯片及讲稿已定稿。录制视频与 Canvas 提交情况以作者的实际记录为准。[实验结果与文件索引](results/stock-ranking-02/README.md) · [本次使用的代码](https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/tree/03a53d9d08b0c165b73c91221f2d46119654e3a0)

2026-11-13 的面板审计和早先保留输出的 Colab 开发验证属于其他运行。本次结果页绑定本次冻结的快照和模型选择。阶段规格、运行方法与原理另见[实施路线](docs/implementation_roadmap.md)、[正式运行指南](docs/reproduction_report_guide.md)和[阶段交付计划](docs/stage_delivery_plan.md)。

## 开发环境

使用 Python **3.12** 和 [uv](https://docs.astral.sh/uv/)（本次验证版本为 0.13.6）。在仓库根目录执行：

```bash
uv sync --frozen --system-certs
source .venv/bin/activate
python -m pytest -q
```

`pyproject.toml` 声明运行和开发依赖，`uv.lock` 锁定实际版本及包哈希。云环境如无法写入默认缓存目录，可设置 `UV_CACHE_DIR=/workspace/.cache/uv`。不要手动修改锁文件；依赖变化时使用 `uv lock`，随后重新验证。

## Colab / Jupyter 分步入口

[阶段 1：数据与特征](notebooks/01_data_and_features.ipynb)、[阶段 2：时间分区与预处理](notebooks/02_splits_preprocessing.ipynb)和[阶段 3：模型与验证](notebooks/03_models_validation.ipynb)可分别独立运行。阶段 1 从合成行情核对特征和标签，阶段 2 核对时间分区和训练段预处理，阶段 3 在合成特征矩阵上拟合 Ridge 与 LightGBM、比较预测并核对选参规则。三个阶段共 29 个步骤，保留手算、图表、反例和练习。正式 192 次开发验证可由 CLI 或总工作台第 12 节显式启动。[阶段 Notebook 导航](notebooks/README.md)

[阶段 4：最终拟合与持久化](notebooks/04_final_fit_persistence.ipynb)，共 13 步，连接[深入知识讲义](docs/learning/13_final_fit_persistence.md)与[工程操作/排错文档](docs/final_fit_guide.md)。**该本默认在合成数据上实际执行一次完整 192 次开发拟合，再进行 6 次最终拟合**；之后核对边界、预处理、B0/B1、新进程加载、篡改、版本不匹配和八规格冻结预测归档。相应单元重复运行会核验并复用本会话产物，重启建立新会话则重新运行。它不读取真实行情或封存测试，不改变正式研究预算。

[阶段 E Notebook（文件编号 08）](notebooks/08_powell_extension.ipynb)在阶段 4 之后、阶段 5 之前运行合成后训练实验。它配套[深入讲义](docs/learning/14_powell_posttraining.md)、[工程技术指南](docs/posttraining_guide.md)和[详细展开计划](docs/stage_e_development_plan.md)，通过 18 个步骤核验后训练更新、对照组、检查点和预测输出。第 17 步调用阶段 5 的统计接口，用六周短序列说明为什么能算平均差值，却无法估计八周区块区间。

[阶段 5 Notebook：评价与不确定性](notebooks/05_evaluation_uncertainty.ipynb)使用固定合成预测，逐步解释秩、单位、周权重、完整日历、种子层级和区块区间，默认不训练。它配套[第 15 章深入讲义](docs/learning/15_evaluation_uncertainty.md)、[评价技术指南](docs/evaluation_guide.md)和[阶段 5 详细计划](docs/stage_5_development_plan.md)。开发验证报告标为 `development_validation`，最终模型在开发历史上的报告标为 `in_sample`；都不能当作独立测试结论。

[阶段 6 Notebook：组合与成本回测](notebooks/06_backtest_costs.ipynb)从两股手算、资金守恒和执行反例进入完整合成账本，配套[第 16 章](docs/learning/16_backtest_costs.md)、[技术指南](docs/backtest_guide.md)和[详细计划](docs/stage_6_development_plan.md)。默认会实际生成合法合成快照、面板及模型/预测包，因此包含合成拟合；随后回测和只读核验不再训练。合成资源与验收另行记录，不把人工标签拼接价格表作为正式来源。

[阶段 7 Notebook：冻结与复现](notebooks/07_freeze_reproduction.ipynb)连接[第17章](docs/learning/17_freeze_holdout_reproduction.md)、[工程与报告指南](docs/reproduction_report_guide.md)和[详细计划](docs/stage_7_development_plan.md)。其 14 个实验步骤使用同源合成行情，实际执行两套开发/最终拟合以区分恢复与独立重训，测试域均为104周；前置训练资源单列，不能把合成结果写成股票研究成绩。九本 Notebook 均从 `main` 打开，下方提供 Colab 工作台的运行入口。

各阶段 Notebook 的最后一个单元格默认保存该次合成实验的 ZIP；在 Colab 设置 `DOWNLOAD_ZIP = True` 可请求浏览器下载。下载失败时归档仍保留，可按输出路径从文件列表保存；请核对浏览器实际下载结果。

打开 [notebooks/colab_workflow.ipynb](notebooks/colab_workflow.ipynb)，按顺序运行；原理和操作说明见[讲义第 9 章](docs/learning/09_colab_workflow.md)。九本 Notebook 的稳定入口使用 `main`，直接链接见 [Notebook 导航](notebooks/README.md)；总工作台包含第 12–13 节的显式开发验证入口。运行时记录实际 Git commit，已有 checkout 不自动切分支，复核开发功能时须使用包含对应接口的版本。公开仓库先匿名克隆；私有仓库需要读取权限，识别到认证失败时通过隐藏输入提供只读凭据。网络、TLS 或分支错误直接报告，不要求 token。已有 checkout 可直接复用。

[在 Google Colab 打开总工作台](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb)。第 1 节使用默认的 `REPO_REF="main"`。也可从 GitHub 下载 `.ipynb`，再到 Colab 上传打开。旧版本仍先询问 token 时，可按[手动匿名克隆办法](docs/learning/09_colab_workflow.md#旧-notebook-仍要求-token-时)取得源码后重跑代码准备单元。

| 参数 | 默认值与用途 |
| --- | --- |
| `WORKFLOW` | 默认 `standard` 保留原流程；`train_and_evaluate` 从头执行真实开发训练和阶段 5；`restore_and_evaluate` 恢复核验已有结果并执行阶段 5，不重复开发训练 |
| `EXPERIMENT_NAME` | 连续实验名称，默认 `stock-ranking-01`；固定保存到 `DRIVE_BACKUP_DIR/experiments/<EXPERIMENT_NAME>/`，新名字表示独立实验 |
| `FINAL_ACTION` | 默认 `off`；明确选 `freeze_fit_test_report` 才继续联合冻结、最终拟合、绑定、留出获取、测试与报告 |
| `HOLDOUT_ACCESS_STATUS` | 默认 `choose` 尚未声明；开启正式流程须如实选择 `untouched`、`unknown` 或 `accessed_exploratory` |
| `RESTART_INCOMPLETE_FIT` | 默认 `False`；来源和中断状态核验后，显式重启未完成的主线开发或最终拟合；保留旧尝试，E开发仍按checkpoint恢复 |
| `HOLDOUT_SNAPSHOT` | 可选完整原测试快照目录；为空时，仅在明确开启正式流程、冻结并绑定后受控获取 |
| `ARCHIVE_RUN_ID` | 恢复时指定原工程运行编号；扫描只有一组完整同源归档时可留空，多组必须明确选择 |
| `DRIVE_BACKUP_DIR` | 原ZIP目录及实验父目录；扫描此目录顶层和`experiments/<name>/`顶层ZIP，不递归正式产物或检查点 |
| `REPO_REF` | 默认 `main`；复核特定历史实验时可指定对应提交 |
| `MODE` | 标准流程的 Colab 下拉框：`synthetic` / `existing` / `download`；默认 `synthetic` 生成虚构候选并贯通审计、面板和四折预处理 |
| `EXISTING_SNAPSHOT` | 文本框，默认空：选择 `existing` 时填写包含 manifest 和完整文件的 development 快照目录 |
| `ALLOW_DOWNLOAD` | 标准流程的复选框，默认不勾选：选择 `download` 且勾选后，才按 `configs/development.yaml` 获取新数据版本 |
| `RUN_SYNTHETIC_VALIDATION` | `False`：默认只查看192次搜索计划；开启后仅允许明确的合成输入 |
| `MOUNT_DRIVE` | 标准流程的手动挂载开关；两种连续实验流程在 Colab 自动请求挂载，仍须本人完成 Google 授权 |
| `MAINLINE_ACTION` / `POSTTRAINING_ACTION` | 第 12 / 13 节的 `off`、`run`、`reuse`，默认均 `off`；显式执行或核验复用真实开发验证包 |
| `VALIDATION_INPUT_ROOT` | 可选：原工程 ZIP 解压后包含 `snapshot/`、`panel/`、`folds/` 的共同父目录；仅覆盖第 12–13 节输入 |
| `MAINLINE_RESULT_PATH` / `POSTTRAINING_RESULT_PATH` | 选 `reuse` 时填写对应验证包中直接含 `manifest.json` 的目录，不填 ZIP 文件或外层父目录 |

选择后先运行参数单元格，再执行对应步骤；表单选择不会自动启动计算。保持 `REPO_REF="main"`，并核对打印的源码版本。新模板检测到旧 checkout 缺少所需接口时，会按所选 ref 获取独立源码目录，保留旧 checkout；获取或接口检查失败会停止，不能把旧版本当作新功能执行。本地 Jupyter 直接编辑原变量，例如 `MODE = "download"`、`ALLOW_DOWNLOAD = True`，布尔值不加引号。

**使用标准流程、没有旧的 50 股开发快照时，首次真实数据准备使用 `download`，勾选 `ALLOW_DOWNLOAD`，`EXISTING_SNAPSHOT` 留空；无需先上传行情。**保持股票池配置及 `RUN_SYNTHETIC_VALIDATION = False`，运行到第 10 节，核对并保存打印出的工程 ZIP 和运行摘要；ZIP 内含 `run/run_summary.json`。`MOUNT_DRIVE` 可选，未挂载也可以从 Colab 文件列表下载 ZIP。此步骤只处理 2015—2023 开发行情，不训练真实预测模型或打开留出期。

Notebook 使用 uv 准备 Python 3.12 项目虚拟环境，通过子进程执行核心代码；无需把工程依赖装进 notebook 内核，也不需要 GPU。默认合成数据路径不访问 Yahoo，首次安装依赖和克隆仓库仍可能联网。真实模式使用冻结的 `configs/universe.csv`，不自动重选正式股票池；重新下载不等于复现已有快照。

总工作台显示数据审计、面板样例、四折统计及训练/验证极值的预处理前后数值，保存 `run_summary.json` 和本次输出 ZIP，可选 Drive 备份。**总工作台默认不拟合预测模型；第 9 节开关仅用于合成验证，第 12–13 节通过独立动作显式运行或复用真实开发验证。**阶段 4 合成拟合与已保留的真实 Colab 开发运行记录分别留证，开发验证不等于最终拟合或留出期评价。Drive 挂载需要 Google 账号授权；仓库改为私有不会改变已保存的 Drive 备份或其访问权限；Colab 启动、挂载和浏览器下载的实机验证仍分别记录。

第 11 节还提供四折时间轴、V1 训练特征相关矩阵、截尾/标准化对照和开发期年度标签分布，保留缺失标签统计。图表分别保存为 PNG/PDF，并生成独立 EDA ZIP；第 10 节的工程 ZIP 不包含这些后续文件。绘图使用独立 notebook 内核的 Matplotlib，Colab 通常已提供，本地缺少时按[第 9 章 §9.9](docs/learning/09_colab_workflow.md#99-用四组-eda-图检查数据与预处理)安装；阶段7报告CLI已将Matplotlib纳入锁定运行依赖；显示内核仍按实际环境配置。合成图明确标注来源，不能作为真实市场研究结果。

### 可选的真实开发验证：第 12–13 节

从 [Colab：开发验证工作台](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb) 打开 `main` 模板，第 1 节 `REPO_REF` 保持 `"main"`。已有 checkout 不会自动更新，需核对实际提交是否包含第 12–13 节及配套代码。[带既有执行输出的记录](https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/colab-run-cells/notebooks/colab_workflow.ipynb)用于查看此前真实运行，模板源码与历史输出分别保管。

在默认 `WORKFLOW="standard"` 下，第 12 节核验共同开发输入，再按 `MAINLINE_ACTION` 执行主线 192 项验证或核验复用；第 13 节按 `POSTTRAINING_ACTION` 执行完整 E 开发协议或核验复用。两项默认 `off`；新节只接受来源可核验的 `market` 开发数据，不把合成输入自动改为正式研究。它们到开发验证为止，不执行联合冻结、最终拟合或留出期访问。

新 Colab 会话已有工程 ZIP 时，先解压，完成第 1–4 节，把 `VALIDATION_INPUT_ROOT` 指向含 `snapshot/`、`panel/`、`folds/` 的目录，然后直接执行第 12–13 节；不用重新下载、构建面板或重跑第 5–11 节。已有验证结果选 `reuse` 并填写精确包目录；程序要求结果与原快照、面板、fold 清单哈希匹配。需要实际重新验证才选 `run`，不能把 `reuse` 当成缺包时自动开训。

每类验证在完成核验后独立保存 ZIP，并展示选择摘要和实际路径；挂载 Drive 时再复制核验后的归档，未挂载则保留本地 ZIP 供手动下载。第 10 节原工程 ZIP 和 `run_summary.json` 不会被后面的训练自动重写。E 运行中的原子检查点保存在当前运行时本地；同会话中断后保留 `RUN_DIR`、重新执行第 13 节的 `run` 可接续，**不要重跑会新建目录的第 4 节**。这不是持续 Drive 同步，断开运行时前应保存所需完整目录。详细参数、归档层次与恢复限制见[第 9 章 §9.13](docs/learning/09_colab_workflow.md#913-可选真实开发验证第-1213-节)。

### 从头训练或恢复：固定 Drive 目录运行

在[Colab 总工作台](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb)中，使用默认的 `REPO_REF="main"`，选择路线和 `EXPERIMENT_NAME` 后顺序运行。两种新路线都先显示固定目录 **`DRIVE_BACKUP_DIR/experiments/<EXPERIMENT_NAME>/`**，在 Colab 请求挂载 Drive；Google 授权仍需本人完成。随时打开该目录的 **`运行索引.md`** 或 `experiment.json`，查看数据、验证、统计及后续正式包/报告的路径与状态，不必在各个单元格中寻找最终文件。原有工程、EDA和两份验证 ZIP 保持原样。

- **从头开始：**选 `WORKFLOW="train_and_evaluate"` 并使用新实验名。选择这一明确开关即按2015—2023范围获取真实开发数据，无需再打开 `ALLOW_DOWNLOAD`；`MODE` 的默认合成选择不用于此路线。要复用原始行情，选择 `MODE="existing"` 并填写完整 `EXISTING_SNAPSHOT`。随后构建面板与分区，执行主线完整192项及E开发验证，再自动完成第14节统计。
- **已有结果：**选 `WORKFLOW="restore_and_evaluate"`。程序在 `DRIVE_BACKUP_DIR` 识别同源工程、主线、E三个ZIP，第12/13节核验复用，第14节评价，不重复开发拟合或下载行情。`ARCHIVE_RUN_ID` 是工程运行编号：只有一组完整同源归档时可留空，多组须按候选明确指定；新旧命名均核验内容与来源，不能混用不同下载版本。
- **需要最终测试和报告：**在上述两种连续路线中另选 `FINAL_ACTION="freeze_fit_test_report"`，并将 `HOLDOUT_ACCESS_STATUS` 从 `choose` 改为真实声明。程序按原开发执行版本准备独立环境，先自动完成开发折0/10/25bp成本回测，再依次联合冻结→两类最终拟合→模型绑定→受控留出获取→测试/核验→报告/核验。默认 `off` 不开启这条路线。

相同实验名用于读取进度并接续可恢复步骤，完成包先核验再复用；要独立重训用新实验名。失败记录和已发生的留出接触不能通过换名字或删文件抹除。来源/中断状态核验后，可明确设置 `RESTART_INCOMPLETE_FIT=True` 重启未完成的主线开发或最终拟合，旧尝试继续留存；E开发仍按原checkpoint接续。已接触或无法确认历史时，不得填写 `untouched`。完整正式路线的开发回测保存在 `RUN_DIR/development_backtests/`，不需额外开关。Drive 索引和检查点是持久化手段，不意味着任意中断都可无条件续跑；按索引及错误提示处理。

第14节输出 `L3−R3`、H1=`PG−C-SUP`、H2=`SPSA−C-SUP`、登记区间、来源/覆盖诊断及 `summary.json` / `summary.md`。它们是 `development_validation`，不能代替独立留出结论。低IC先核对来源、年度共同周及缺失/常数原因，再看配对差值、区间和种子；IC不是收益率。操作与排查见[§9.14](docs/learning/09_colab_workflow.md#914-从三个-zip-自动恢复并评价开发结果)、[从头训练和正式流程 §9.15](docs/learning/09_colab_workflow.md#915-从头训练固定目录与可选正式流程)。本轮只做离线工程核验，没有代运行真实训练、读取私人Drive包或开封真实留出期。

## 固定预测的评价

阶段 5 提供 `evaluate-mainline`、`evaluate-posttraining` 与对应 `verify-evaluation-mainline`、`verify-evaluation-posttraining`。评价输入二选一：完整 `--predictions` 或 `--validation` 包；`--output` 保存新运行目录，核验用 `--evaluation` 指向该目录。它们复用完整来源、保留独立日历和无效原因、按登记协议生成区间，不重新拟合或打开测试期。精确例子和字段见[评价技术指南](docs/evaluation_guide.md)。

## 小样本下载与审计

```bash
uv run --frozen python main.py prepare-data --config configs/base.yaml
```

默认下载 AAPL、MSFT、TSLA 的 **2020-01-01 至 2021-01-01（不含）** 日频行情，覆盖拆股、分红场景。这三只股票仅用于数据接口检查，不是正式研究股票池；配置层拒绝把 2024–2025 封存测试期设为下载区间。yfinance 获取时区时可能另取最新日的辅助 chart 响应；该响应保留在原始记录中，不进入指定期间的数据表，详见测试集接触记录。

所有下载参数显式记录：`auto_adjust=False`、`back_adjust=False`、`actions=True`、`repair=False`、`keepna=True`。不会自动修复或填补价格，不根据未来数据完整度选股。

每次调用创建独立目录，并打印具体路径：

```text
data/snapshots/<run-id>/
  config.yaml                 本次配置
  manifest.json               参数、版本、源码哈希、文件哈希及失败原因
  audit.md                    本次自动审计报告
  raw/<ticker>/chart-*.json    原始 chart 响应正文（若请求成功返回）
  raw/<ticker>/requests.json   请求状态；不保存 Cookie、crumb 或认证头
  raw/<ticker>/yfinance.csv    yfinance 返回的未改动数据表（若返回）
  derived/<ticker>.csv         保留供应商字段并添加调整因子和调整价格
```

这些文件设为只读；再次下载不会覆盖旧快照。行情和含 Cookie 的本地缓存位于已忽略的 `data/` 下，不提交 Git。可离线检查已有快照，而不重新下载：

```bash
uv run --frozen python main.py verify-data --snapshot data/snapshots/<run-id>
```

退出码：`0` 表示自动检查通过；`1` 表示配置、文件或哈希错误；`2` 表示下载失败或数据需要核查。部分股票失败也会保留其他股票的成功结果，但整次获取不会被标成成功。自动检查通过不等于已独立确认全部公司行动口径。

路径以 YAML 所在目录为基准，和执行命令的当前目录无关。后续实验应引用固定快照，不在训练前悄悄重新下载。

## 网络与当前验证结果

2026-11-12 网络更新后，**两次真实下载均已成功**：AAPL、MSFT、TSLA 各获得 2020 年 253 个交易日的数据，自动审计和快照完整性检查通过。运行环境已允许以下域名：

```text
query1.finance.yahoo.com
query2.finance.yahoo.com
fc.yahoo.com
guce.yahoo.com
consent.yahoo.com
finance.yahoo.com
```

前两个用于行情及 crumb，其他用于 Yahoo Cookie/同意流程及可能的跳转。普通公开行情下载不需要你先上传 CSV 或提供 API 密钥。保留环境提供的代理和 CA 配置；程序不关闭 TLS 证书校验。

该次 2026-11-12 可行性审计的主快照为 `data/snapshots/20261112T052523414952Z-d2f3b9c4`。它是三股 2020 年试验，不能代替后来的 50 股开发快照。两次下载的 OHLC、成交量和公司行动字段完全一致，但 AAPL/MSFT 的 `Adj Close` 在原始 Yahoo 响应中已有微小差异（最大绝对差约 `9.16e-5` 美元）。**重新下载不等于复现**：后续工作复用固定快照，不覆盖、混合或四舍五入旧数据来消除差异。实际下载记录和公司行动核对见数据审计报告。

离线测试使用合成数据、不访问 Yahoo，也不读取真实测试期行情；阶段 7 的合成实验会构造覆盖 2024–2025 日历的合成行情。当前 `exchange-calendars` 调用 pandas 时会发出未来 API 弃用提示；时区、节假日和提前收市测试已通过，提示未被隐藏。

详细进度见 [数据审计](docs/data_audit.md) 与 [开发记录](docs/experiment_log.md)。

## 研究文档与后续工作

- [各阶段展开计划与交付](docs/stage_delivery_plan.md)：每阶段的输入输出、步骤、阶段 Notebook 的实验与图表、知识讲义主题和验收要求，分别登记代码和阶段材料的完成情况。
- [阶段 Notebook 与知识讲义标准](docs/learning/teaching_standard.md)：先修知识、直觉、推导、手算、反例、迁移练习与验证，包含标准化影响 Ridge 正则化的教学示例。
- [实施路线与云端／本地训练顺序](docs/implementation_roadmap.md)：区分已交付内容、后续开发、已确定方案和备选研究思路。
- [从工程基础到完整复现：知识讲义](docs/learning/README.md)：十七篇讲解原理、手算例子、代码入口、验证方法与 Colab/Jupyter 操作，包含阶段 1–7 和阶段 E 的深入实验讲义，可与阶段 Notebook 的代码和结果相互核对。
- [冻结、测试与完整复现](docs/learning/17_freeze_holdout_reproduction.md) / [07 Notebook](notebooks/07_freeze_reproduction.ipynb) / [技术与报告指南](docs/reproduction_report_guide.md) / [详细计划](docs/stage_7_development_plan.md)：两步冻结、104周日历、获取SOP、T4追溯、固定选例及两类复现比较。
- [组合与成本回测](docs/learning/16_backtest_costs.md) / [06 Notebook](notebooks/06_backtest_costs.ipynb) / [技术指南](docs/backtest_guide.md) / [详细计划](docs/stage_6_development_plan.md)：资金守恒、成交与缺价、净值/回撤、三档成本和可核验账本。
- [评价与不确定性](docs/learning/15_evaluation_uncertainty.md) / [05 Notebook](notebooks/05_evaluation_uncertainty.ipynb) / [技术指南](docs/evaluation_guide.md) / [详细计划](docs/stage_5_development_plan.md)：共同日历、单位政策、配对分段重抽样和可移动只读证据包。
- [最终拟合深入讲义](docs/learning/13_final_fit_persistence.md) / [阶段 4 Notebook](notebooks/04_final_fit_persistence.ipynb) / [工程技术指南](docs/final_fit_guide.md)：分别解释目标与恢复原理、逐步观察合成证据、查阅命令和故障处理。
- [Colab / Jupyter notebook](notebooks/colab_workflow.ipynb) / [操作讲解](docs/learning/09_colab_workflow.md)：默认合成数据与预处理流程，可选合成验证；真实快照与新下载显式选择。
- [两本书与项目的对应关系](docs/learning/book_alignment.md) / [原书与源码索引](docs/learning/reference_index.md)：已核对 MLFT 第三版和 Powell 2022 的关键页，记录官方代码版本及迁移差异。
- [Powell 教材机制实验](docs/learning/08_book_labs.md)：可离线运行 SPSA、Gaussian 策略梯度与 KL 的独立 NumPy 核对。
- [模型实现方式与 Ridge 教学例子](docs/learning/04_models.md)：正式基线使用本地模型库，项目负责数据和实验流程。
- [新版 proposal 源稿与中文说明](docs/proposal_bilingual.md) / [英文一页 PDF](docs/CS5487_Proposal.pdf)：记录提案中的主线和有条件扩展设计。后续实施范围见扩展研究协议。
- [主研究开发计划](docs/research_development_plan.md)
- [Powell 后训练研究协议](docs/powell_prediction_posttraining_research_plan.md) / [阶段 E 详细展开计划](docs/stage_e_development_plan.md) / [工程技术指南](docs/posttraining_guide.md) / [深入讲义](docs/learning/14_powell_posttraining.md)
- [测试集接触记录](docs/holdout_access_log.md)

阶段 5 的配对统计评价、阶段 6 的成本回测与对应的阶段 Notebook均已合入 `main`。阶段 7 的联合冻结、受控测试和复现流程已通过合成验收并合入 `main`。E 沿用五组对照、144 条核心开发曲线、576 个登记节点、18 条消融和五个最终种子，NumPy CPU float64 不增加依赖或削减预算。`plan-validation`、`validate`、`verify-validation`、`fit-final`、`verify-final-models` 和开发期 `predict` 已实现；阶段7新增`freeze`、`bind-final-models`、`build-holdout-panel`、`evaluate-test`、`build-report-assets`、`compare-reproduction`及对应核验入口，详见报告指南。正式实验从开发期真实行情的 192 次主线验证拟合与阶段 E 验证开始。

阶段 E 的核心入口为 `plan-posttraining`、`validate-posttraining`、`verify-posttraining`、`fit-final-posttraining`、`verify-final-posttraining`、`predict-posttraining` 与 `verify-predictions-posttraining`；另有独立模拟诊断 `diagnose-posttraining` 和 `verify-posttraining-diagnostics`，共九个。开发与诊断各自使用 `--resume` 恢复原包。计划命令不拟合；完整合成编排使用 `validate-posttraining --panel <合成面板包> --teaching`，保留全网格身份但预算为正式值的 1/8，不能冒充正式选择。完整命令、产物和恢复方式见[后训练技术指南](docs/posttraining_guide.md)；当前权威注册来源是 [protocol.py](src/stockrank/posttraining/protocol.py)，并无额外 YAML 配置入口。E单独最终模型包仍记录`joint_protocol_frozen=false`；阶段7另建联合freeze/binding父链，不回写旧包来伪装已联合冻结。

独立诊断实际执行已知线性/非线性/关系变化、三 seeds 与完整 A+B 周内置乱后的重新初始化和训练，V 标签不改；所有模式都是模拟数据且不产生研究选择。阶段 E Notebook 显式使用缩小的合成实验预算，并在固定 B 探针上展示当前参数的 IC、奖励、评分尺度、KL 和漂移。恢复包区分训练完成与评价无效，分别保留已知成本、未知中断尾部及分段资源。标准面板现在保留来源快照清单和 synthetic 类别；旧面板可用 `--source-snapshot` 提供匹配原哈希的证据，不修改原包或默认未知来源为真实行情。

## 正式股票池与开发面板

503 个当前 S&P 500 候选按 2015 年有效日数、预热能力、中位日成交金额及发行人去重规则冻结为 50 股。来源、版本和 SHA-256 见 [candidate_source.json](configs/candidate_source.json)，名单见 [universe.csv](configs/universe.csv)，全部入选/排除理由见 [universe_selection.csv](configs/universe_selection.csv)。这是回顾性固定样本，存在生存者偏差，不是历史成分股重建。

2026-11-13 历史审计的实际开发快照包含 50 股 × 2,264 个交易日，共 113,200 行；周度面板为 417 周、20,850 行、15 个特征。各周 50 股信号资格均合格；最后一周的 50 个标签跨入 2024 年，保留为空，未请求测试期价格。20,800 个可用标签仍须通过本阶段每轮训练截止时间的过滤，不能直接整表训练。

```bash
# 先从原归档恢复完整目录，再把占位路径替换为实际目录；这些命令不下载
uv run --frozen python main.py verify-data --snapshot data/snapshots/<已恢复的开发快照>
uv run --frozen python main.py verify-panel --panel data/panels/<已恢复的原面板>
# 没有原面板但有相同快照时，可重建为一个新目录，并记录生成代码版本
uv run --frozen python main.py build-panel --snapshot data/snapshots/<已恢复的开发快照>
```

**当前输入前提。** 数据目录被 Git 忽略。2026-11-25 自检时，原选池快照、50 股开发快照和原面板均未在当前工作区恢复；现存三股小样本不能替代它们。原开发快照标识为 `20261113T212108050995Z-cac9ea5d`，原面板标识为 `20261113T212250221441Z-de7655c4`；以 [panel_audit.json](docs/panel_audit.json) 登记的 manifest SHA-256 核对，而非只看目录名称。`verify-data` 检查包内完整性后，还须确认 manifest 哈希与原登记相同。完整恢复步骤和重新采集的区别见[第 2 章 §2.9](docs/learning/02_data_and_cleaning.md#29-恢复旧快照与建立新数据版本)。

若原归档不可得，`prepare-data --config configs/development.yaml` 只获取 2015—2023 开发期新版本，保留冻结 50 股名单；随后重建面板、分区、主线和 E 的开发验证并重新冻结，保留历史审计而不覆盖。要精确复算原股票池筛选，另需原 2015 年选池快照；不能声称重新下载已恢复原筛选证据。2024—2025 留出期专用于冻结后的独立检验，获取或读取必须走阶段 7 的受控入口。完整获取/筛选命令和原理见[讲义第 2 章](docs/learning/02_data_and_cleaning.md)，面板字段及时间边界见[讲义第 3 章](docs/learning/03_features_labels_splits.md)。已合并的 [PDF 包](docs/learning-pdfs/README.md)保留其原导出版本，本阶段更新的是 Markdown 学习说明。

## 时间分区与预处理

以下命令要求已有通过审计及哈希检查的开发面板，不会下载行情或训练模型：

```bash
uv run --frozen python main.py prepare-folds --panel data/panels/<panel-id>
uv run --frozen python main.py verify-folds --folds data/folds/<run-id>
```

每次生成新的只读目录，保留输入面板副本、来源哈希、四轮全部行的分区/排除理由，以及各特征组的截尾阈值和标准化状态。按纽约时间和入场年份分区，训练标签须在验证年开始前成熟；验证只保留完整处于该年的持有期。有合格特征但缺失标签的验证行仍可预测，缺失记录不会消失。40 股门槛继续控制排名评价，不用于删减监督训练行。

```python
from stockrank.folds import load_fold

fold = load_fold("data/folds/<run-id>", 2020, "F3", model="ridge")
X_train, y_train = fold.x_train, fold.train["label"]
X_valid = fold.x_validation  # 对应 fold.validation；其中标签可能缺失
```

`model="lightgbm"` 取得同一批样本、同一训练阈值截尾后的未标准化特征。加载只恢复已保存参数，不重新拟合。JSON 的分位数插值方法、特征顺序、训练行数、均值/方差与常数特征规则均显式留存。PR #3 历史快照与后续 Colab 新开发版本分别登记。分区代码已有合成检查；后续真实 Colab 运行也已产生四折输入和开发验证记录，复用时须取回该次原始完整包，不能用这里的合成检查替代核验。

## 固定开发验证

```bash
# 无需数据，不拟合模型：核对固定预算
uv run --frozen python main.py plan-validation
# 以下为合成流程检查示例；真实开发运行使用上文已核验的实际输入
uv run --frozen python main.py validate --folds data/folds/<synthetic-fold-id> --output-dir artifacts/validation
uv run --frozen python main.py verify-validation --validation artifacts/validation/<run-id>
```

每个模型 × 特征组各8个固定候选，4轮共192次拟合。Ridge使用 `alpha=n_train*lambda`；LightGBM使用固定CPU参数，无early stopping。候选用共同股票与周次评价，按四折合并后的周等权Rank IC选择；近似平局按协议优先较简单配置。任何一折失败或任一共同周预测常数会使候选不可选，每个年度都须至少有一个共同可评价周。

输出包含192条任务记录、48个候选汇总、六个规格的选择或失败原因、每年共同评价掩码、各次预测与周指标、固定输入副本及哈希。中断保留已完成、已取消与未运行状态；没有导出最终模型权重。`validate`/`verify-validation` 的退出码为0（六规格选择完成）、2（研究运行/选择未完成），错误为1，中断为130。详见[模型原理讲义](docs/learning/04_models.md)和[评价说明](docs/learning/05_evaluation_backtest.md)。

## 最终拟合、恢复与基准预测

以下示例用于合成工程检查。正式研究已有完整入口，但必须先核验真实开发数据、完成主线和 E 开发选择、执行 `freeze`，再运行两条最终拟合并 `bind-final-models`；这些单模块命令不代替联合流程。

```bash
uv run --frozen python main.py fit-final --validation artifacts/validation/<synthetic-run-id>
uv run --frozen python main.py verify-final-models --models artifacts/final_models/<run-id>
uv run --frozen python main.py predict --models artifacts/final_models/<run-id> --panel data/panels/<synthetic-panel-id>
```

`fit-final` 先由 `verify_selection` 对照原始开发面板与保留预测重算周指标、48 个候选汇总和六个胜者，检查有效性及平局规则，不只信任 `selection.json` 或文件哈希。它不重新搜索参数：从同一完整面板选入场为纽约时间 2016—2023 年、退出/成熟/可用时刻均严格早于 2024-01-01 的合格监督行；内部跨年持有期可以保留，不能拼接四折训练表。跨入 2024 的空标签行留在排除记录中，40 股排名门槛不删减监督训练行。

在这批行上重新拟合 **F1/F2/F3 三组预处理**，每组由 Ridge 和 LightGBM 共用；随后只拟合 R1/R2/R3/L1/L2/L3 六个已选规格。Ridge 更新 `alpha=n_final*lambda`；LightGBM 不增加 early stopping。Ridge 保存系数/截距 JSON，LightGBM 保存原生模型文本，同时留存预处理状态、特征顺序、生效参数、依赖版本、来源与失败记录。完成包和失败包有不同状态，不把部分成功宣称为六模型完成。

恢复输入是严格按已保存名称与顺序排列的**原始特征列**，内部执行冻结裁剪及必要标准化，不再拟合。当前拒绝记录的 NumPy、pandas、scikit-learn、LightGBM 版本不一致；应使用保存的锁定环境复核，而不是修改版本字段绕过检查。保存前后逐行容差固定为 Ridge `atol=rtol=1e-12`、LightGBM `atol=rtol=1e-10`；这不保证任意环境逐位相同，也不等于独立重训复现。产物只读指普通文件权限，不是不可变存储或身份认证；哈希也不能防止文件与清单同时被改写。模型包拒绝符号链接，核验仍需可信来源。

`predict` **只接受通过核验的 development 面板、不拟合、不评分**，默认输出六模型及 B0/B1，保留统一行键、信号资格和预测状态。合格但缺未来标签的行仍有预测，标签缺失仍在留存输入中；不合格行保留 `NaN` 与 `signal_ineligible`。B0 为零收益，仅供 MSE 参考，其常数 Rank IC 无定义不算基准失败；B1 使用未经裁剪/标准化的原始 `ret_20`，仅作排序分数，默认不报 MSE。B2 等权组合由已实现的回测阶段生成。本入口拒绝测试期入场及测试期退出价格，不能替代阶段 7 已实现的受控 `evaluate-test`；底层仅接数值特征的加载对象本身无法辨认日期。
