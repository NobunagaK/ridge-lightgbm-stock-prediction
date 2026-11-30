# CS5487 作业项目 · 美股周度收益预测与排序

**源代码目录** [src/stockrank/](src/stockrank/)。从 [models.py](src/stockrank/models.py) 阅读 Ridge 和 LightGBM 的实现，从 [cli.py](src/stockrank/cli.py) 查看如何启动正式实验。[notebooks/](notebooks/README.md) 包含 8 个阶段 Notebook 和 1 个总工作台。阶段 Notebook 展示各自的输入、实验步骤与产物；总工作台用于准备数据和分区。

在相同的股票、价量特征和预测时点下，LightGBM 能否比岭回归（Ridge）更准确地预测下一周股票收益的高低次序？两种模型都预测从下一交易日开盘到下一次周度调仓开盘的收益。主要比较指标为周度横截面秩相关（Rank IC），同时用均方误差（MSE）检查收益预测的数值误差。

## 下载源码并运行第一个实验

这个例子在 CPU 上用 240 条合成样本各训练一个 Ridge 和 LightGBM，再对另外 80 条样本预测下一周收益。它调用本项目的模型和评价函数，无需下载股票行情。

**1. 取得源码。** 如果你拿到作业源码 ZIP，解压后在含 `pyproject.toml` 和 `uv.lock` 的文件夹中打开终端，直接进入第 2 步。有仓库读取权限时，也可以在 GitHub 点击 **Code → Download ZIP**，或用 Git 克隆：

```bash
git clone https://github.com/NobunagaK/ridge-lightgbm-stock-prediction.git
cd ridge-lightgbm-stock-prediction
```

**2. 安装依赖。** 本地运行使用 Python 3.12、uv（已验证版本 0.13.6）和 CPU。先按系统选择 [uv 安装方法](https://docs.astral.sh/uv/getting-started/installation/)，打开终端检查 uv，再在仓库根目录执行：

```bash
uv --version
uv sync --frozen
```

uv 按 [.python-version](.python-version) 选择 Python 3.12、创建 `.venv` 并按照 [uv.lock](uv.lock) 安装依赖。模型使用 scikit-learn 与 LightGBM，数据和数值计算使用 pandas、NumPy 和 SciPy，行情采集使用 yfinance，图表使用 Matplotlib。完整依赖及版本约束见 [pyproject.toml](pyproject.toml)。

**3. 运行两个模型。** 在同一终端执行：

```bash
uv run --frozen python notebooks/lesson_runner.py --lesson stage3 --step official_candidates --output artifacts/quickstart.json
```

**4. 查看预测。** 用文本编辑器打开生成的 `artifacts/quickstart.json`。在 `data.rows` 中，每行的 `target` 是合成目标收益，`ridge` 和 `lightgbm` 是两个模型对同一样本的预测。`data.reports` 给出各模型的均方误差，`data.weekly_metrics` 给出按周计算的 Rank IC。再次运行时给 `--output` 换一个文件名即可保留两次记录。

### 从哪里读主代码

| 想核对什么 | 从哪里开始 |
| --- | --- |
| 两个模型怎样拟合与预测 | [models.py](src/stockrank/models.py) 的 `fit_model` 调用 scikit-learn 的 Ridge 和 LightGBM；[metrics.py](src/stockrank/metrics.py) 计算 Rank IC 和 MSE。 |
| 15 个特征怎样生成，怎样避免未来信息进入训练 | [features.py](src/stockrank/features.py) 计算特征，[splits.py](src/stockrank/splits.py) 划分时间窗口，[preprocessing.py](src/stockrank/preprocessing.py) 用训练段拟合预处理参数。 |
| 正式实验从哪里启动，怎样选参数和最终训练 | [cli.py](src/stockrank/cli.py) 提供命令行入口；[validation.py](src/stockrank/validation.py) 的 `run_validation` 执行四轮验证，[final_fit.py](src/stockrank/final_fit.py) 的 `fit_final_models` 重训选定规格。 |
| Powell 扩展与含成本回测怎样实现 | [后训练模块](src/stockrank/posttraining) 保留对照组、SPSA 和策略梯度的实现，[回测模块](src/stockrank/backtest) 将排序转为交易、成本和净值。 |

### 复现时运行哪个入口

| 想复现的内容 | 运行入口与操作 | 能看到的结果 |
| --- | --- | --- |
| 两个模型的拟合与验证示例 | 上面的命令可在解压的源码目录运行。在 Colab 中逐格核验同一模型接口，可打开 [03 模型与验证](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/03_models_validation.ipynb)，选择 **代码执行程序 → 全部运行**。 | 合成样本上的预测、误差和周度排名指标，以及 Notebook 中的手算和图解。 |
| 从训练到报告的完整合成流程 | 在 Colab 打开 [07 冻结与复现](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/07_freeze_reproduction.ipynb)，保留默认参数，运行全部单元。该本会实际执行两轮合成实验，比 03 耗时更长。 | 冻结记录、测试评价、回测、报告表图与独立重训对照。 |
| 真实行情实验 | 在记录的 Git 提交上打开[总工作台](notebooks/colab_workflow.ipynb)，选 `MODE="existing"` 并填入与该次实验哈希匹配的开发快照目录，依次运行第 1–10 节，记下面板、快照和四折目录。随后从项目根目录用下面的 CLI 训练。 | 主线和扩展的开发选择记录，之后按冻结协议生成 2024–2025 留出测试结果。仓库保留了真实开发行情的审计记录，正式市场模型成绩待实跑。 |

Colab 可使用 CPU 运行时，Notebook 的启动单元会安装项目依赖。首次从私有仓库克隆时，在隐藏输入框中提供本仓库的只读凭据。在本地 Jupyter 运行这些 Notebook 时，使用包含 `.git` 的克隆目录和独立于项目 `.venv` 的 Notebook 内核。[Notebook 启动说明](notebooks/README.md#在-colab-或本地打开)

**真实数据的训练命令。** 正式留出数据的访问日志使用 Linux/macOS 文件锁；Windows 用户可在 WSL 的 Linux 环境或 Colab 中运行完整流程。将下例中的 `FOLDS_DIR`、`PANEL_DIR`、`SNAPSHOT_DIR` 替换为总工作台打印的实际目录。第一条命令执行主线 192 次开发验证拟合，第二条在同一开发面板上运行 Powell 扩展。

```bash
uv run --frozen stockrank validate --folds "FOLDS_DIR"
uv run --frozen stockrank validate-posttraining --panel "PANEL_DIR" --source-snapshot "SNAPSHOT_DIR"
```

保留两条命令输出的验证包路径。按照[正式运行指南第 3–7 节](docs/reproduction_report_guide.md#3-从开发选择到联合冻结)，依次运行 `freeze`、`fit-final` 和 `fit-final-posttraining`、`bind-final-models`、`build-holdout-panel`、`evaluate-test` 和 `build-report-assets`。复核报告时，从产物包中的 `tables/T4.csv` 查看两模型的配对 Rank IC，从 `tables/T5.csv` 查看含交易成本的回测结果。若原始快照无法取得，重新下载会建立新数据版本，须重新完成开发验证。[数据恢复说明](docs/learning/02_data_and_cleaning.md#29-恢复旧快照与建立新数据版本)

## 作业交付与进度

原任务书按六项分别评分，提案、技术正确性、实验、结果分析、报告和展示各占 5/30；原文将展示写为海报，后续展示形式见下述 Canvas 通知。作业要求由 2–3 人组队，由一位组员在 Canvas 提交。报告须说明各成员的实际贡献，使用第三方代码须标明出处。详细要求及周次见[作业任务书 §1.2](docs/PA-3-courseproject.pdf)。展示另有用户提供的Canvas更新：5分钟录屏视频/PPT、需开摄像头、标题`Group X: Y`、第14周周五；展示安排以 Canvas 最新通知为准，详见[报告指南](docs/reproduction_report_guide.md)。

| 交付物 | 作业要求 | 本项目的材料与待办 |
| --- | --- | --- |
| 研究提案 | 第 10 周周五，至多一页，说明问题、方法、数据、评价和成功标准 | 已有[一页英文提案](docs/CS5487_Proposal.pdf)及[中文说明](docs/proposal_bilingual.md)。 |
| 项目报告 | 第 14 周周日，至少 4 页，建议控制在 8 页以内。涵盖引言、方法、实验设置、结果与分析 | 真实行情实验完成后，比较两种模型的误差、排序、分年表现与典型成败案例，并说明局限。 |
| 展示 | 用户提供的Canvas更新：第14周周五，5分钟录屏/PPT，开摄像头，标题`Group X: Y` | 用固定素材解释问题、设计和结果。展示形式按 Canvas 最新通知执行。 |
| 源码 | 第 14 周周日，与报告一并提交 | [研究代码](src/stockrank)、[阶段 Notebook](notebooks/README.md) 和[离线测试](tests)可供复核。 |

**当前进度。** 阶段 1–7 和阶段 E 的代码、阶段 Notebook 与文档均已合入 `main`。下一步先恢复并核验原开发数据归档；原归档不可得时，另行登记开发数据新版本并重做开发选择，不能把新下载称为原实验复现。随后在云端运行主线和扩展的验证，联合冻结研究决定，再最终拟合并登记模型。正式运行顺序见[工程指南](docs/reproduction_report_guide.md)。[阶段7详细计划](docs/stage_7_development_plan.md)

**当前证据。** 历史记录中已用真实行情完成 50 只股票的开发面板审计，但该原快照与面板尚未恢复到当前工作区；仓库保留的是名单、审计和登记哈希。模型开发验证、最终拟合、阶段 E 后训练、阶段 5 统计评价和阶段 6 交易成本回测的代码均已用合成数据检验。正式的真实行情模型比较、含成本回测和 2024–2025 年封存测试仍待完成。[数据审计](docs/data_audit.md) · [实验记录](docs/experiment_log.md)

Powell 启发的后训练是本项目已纳入的探索性扩展。项目主线以 Ridge 与 LightGBM 的公平比较及对结果的解释为先。扩展将如实报告改进、无提升或失败。每个阶段交付计划、可运行的阶段 Notebook、工程指南和原理讲义。Notebook 记录如何从阶段输入得到可核对的结果，讲义解释方法的假设、推导和局限。[实施路线](docs/implementation_roadmap.md) · [知识讲义目录](docs/learning/README.md) · [阶段交付计划](docs/stage_delivery_plan.md)

## 开发环境

使用 Python **3.12** 和 [uv](https://docs.astral.sh/uv/)（本次验证版本为 0.13.6）。在仓库根目录执行：

```bash
uv sync --frozen --system-certs
source .venv/bin/activate
python -m pytest -q
```

`pyproject.toml` 声明运行和开发依赖，`uv.lock` 锁定实际版本及包哈希。云环境如无法写入默认缓存目录，可设置 `UV_CACHE_DIR=/workspace/.cache/uv`。不要手动修改锁文件；依赖变化时使用 `uv lock`，随后重新验证。

## Colab / Jupyter 分步入口

[阶段 1：数据与特征](notebooks/01_data_and_features.ipynb)、[阶段 2：时间分区与预处理](notebooks/02_splits_preprocessing.ipynb)和[阶段 3：模型与验证](notebooks/03_models_validation.ipynb)可分别独立运行。阶段 1 从合成行情核对特征和标签，阶段 2 核对时间分区和训练段预处理，阶段 3 在合成特征矩阵上拟合 Ridge 与 LightGBM、比较预测并核对选参规则。三个阶段共 29 个步骤，保留手算、图表、反例和练习。正式 192 次开发验证由 CLI 启动。[阶段 Notebook 导航](notebooks/README.md)

[阶段 4：最终拟合与持久化](notebooks/04_final_fit_persistence.ipynb)，共 13 步，连接[深入知识讲义](docs/learning/13_final_fit_persistence.md)与[工程操作/排错文档](docs/final_fit_guide.md)。**该本默认在合成数据上实际执行一次完整 192 次开发拟合，再进行 6 次最终拟合**；之后核对边界、预处理、B0/B1、新进程加载、篡改、版本不匹配和八规格冻结预测归档。相应单元重复运行会核验并复用本会话产物，重启建立新会话则重新运行。它不读取真实行情或封存测试，不改变正式研究预算。

[阶段 E Notebook（文件编号 08）](notebooks/08_powell_extension.ipynb)在阶段 4 之后、阶段 5 之前运行合成后训练实验。它配套[深入讲义](docs/learning/14_powell_posttraining.md)、[工程技术指南](docs/posttraining_guide.md)和[详细展开计划](docs/stage_e_development_plan.md)，通过 18 个步骤核验后训练更新、对照组、检查点和预测输出。第 17 步调用阶段 5 的统计接口，用六周短序列说明为什么能算平均差值，却无法估计八周区块区间。

[阶段 5 Notebook：评价与不确定性](notebooks/05_evaluation_uncertainty.ipynb)使用固定合成预测，逐步解释秩、单位、周权重、完整日历、种子层级和区块区间，默认不训练。它配套[第 15 章深入讲义](docs/learning/15_evaluation_uncertainty.md)、[评价技术指南](docs/evaluation_guide.md)和[阶段 5 详细计划](docs/stage_5_development_plan.md)。开发验证报告标为 `development_validation`，最终模型在开发历史上的报告标为 `in_sample`；都不能当作独立测试结论。

[阶段 6 Notebook：组合与成本回测](notebooks/06_backtest_costs.ipynb)从两股手算、资金守恒和执行反例进入完整合成账本，配套[第 16 章](docs/learning/16_backtest_costs.md)、[技术指南](docs/backtest_guide.md)和[详细计划](docs/stage_6_development_plan.md)。默认会实际生成合法合成快照、面板及模型/预测包，因此包含合成拟合；随后回测和只读核验不再训练。合成资源与验收另行记录，不把人工标签拼接价格表作为正式来源。

[阶段 7 Notebook：冻结与复现](notebooks/07_freeze_reproduction.ipynb)连接[第17章](docs/learning/17_freeze_holdout_reproduction.md)、[工程与报告指南](docs/reproduction_report_guide.md)和[详细计划](docs/stage_7_development_plan.md)。其 14 个实验步骤使用同源合成行情，实际执行两套开发/最终拟合以区分恢复与独立重训，测试域均为104周；前置训练资源单列，不能把合成结果写成股票研究成绩。包括 07 在内的九本 Notebook 均默认从 `main` 加载。

各阶段 Notebook 的最后一个单元格默认保存该次合成实验的 ZIP；在 Colab 设置 `DOWNLOAD_ZIP = True` 可请求浏览器下载。下载失败时归档仍保留，可按输出路径从文件列表保存；请核对浏览器实际下载结果。

打开 [notebooks/colab_workflow.ipynb](notebooks/colab_workflow.ipynb)，按顺序运行；原理和操作说明见[讲义第 9 章](docs/learning/09_colab_workflow.md)。九本 Notebook（01—08 及总工作台）均从 `main` 加载，直接链接见 [Notebook 导航](notebooks/README.md)。运行时记录实际 Git commit，已有 checkout 不自动切分支，复核开发功能时须使用包含对应接口的版本。私有仓库需要在 Colab 授权或通过 notebook 的隐藏输入提供只读凭据；也可复用已有本地 checkout。

[在 Google Colab 打开](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb)。如私有仓库授权尚未连通，也可从 GitHub 下载 `.ipynb`，再到 Colab 上传打开。

| 参数 | 默认值与用途 |
| --- | --- |
| `MODE` | `"synthetic"`：55 个虚构候选通过实际筛选代码选出 50 股，贯通审计、面板和四折预处理 |
| `EXISTING_SNAPSHOT` | `""`：选择 `MODE = "existing"` 时，填写包含 manifest 和完整文件的正式 development 快照目录 |
| `ALLOW_DOWNLOAD` | `False`：选择 `MODE = "download"` 且设为 `True`，才按 `configs/development.yaml` 获取新数据版本 |
| `RUN_SYNTHETIC_VALIDATION` | `False`：默认只查看192次搜索计划；开启后仅允许明确的合成输入 |
| `MOUNT_DRIVE` | `False`：需要在 Colab 交互授权并备份产物时再开启 |

Notebook 使用 uv 准备 Python 3.12 项目虚拟环境，通过子进程执行核心代码；无需把工程依赖装进 notebook 内核，也不需要 GPU。默认合成数据路径不访问 Yahoo，首次安装依赖和克隆仓库仍可能联网。真实模式使用冻结的 `configs/universe.csv`，不自动重选正式股票池；重新下载不等于复现已有快照。

总工作台显示数据审计、面板样例、四折统计及训练/验证极值的预处理前后数值，保存 `run_summary.json` 和本次输出 ZIP，可选 Drive 备份。**总工作台默认不拟合预测模型；可选的合成验证调用同一套完整192次搜索代码并归档全部候选。**真实行情的开发实验、最终拟合及回测尚未进行；阶段 4 合成拟合见上述独立入口。私有仓库登录、Drive 挂载和浏览器下载仍待在 Colab 网页实测。

第 11 节还提供四折时间轴、V1 训练特征相关矩阵、截尾/标准化对照和开发期年度标签分布，保留缺失标签统计。图表分别保存为 PNG/PDF，并生成独立 EDA ZIP；第 10 节的工程 ZIP 不包含这些后续文件。绘图使用独立 notebook 内核的 Matplotlib，Colab 通常已提供，本地缺少时按[第 9 章 §9.9](docs/learning/09_colab_workflow.md#99-用四组-eda-图检查数据与预处理)安装；阶段7报告CLI已将Matplotlib纳入锁定运行依赖；显示内核仍按实际环境配置。合成图明确标注来源，不能作为真实市场研究结果。

## 固定预测的评价

阶段 5 提供 `evaluate-mainline`、`evaluate-posttraining` 与对应 `verify-evaluation-mainline`、`verify-evaluation-posttraining`。评价输入二选一：完整 `--predictions` 或 `--validation` 包；`--output` 保存新运行目录，核验用 `--evaluation` 指向该目录。它们复用完整来源、保留独立日历和无效原因、按登记协议生成区间，不重新拟合或打开测试期。精确例子和字段见[评价技术指南](docs/evaluation_guide.md)。

## 小样本下载与审计

```bash
python -m stockrank.cli prepare-data --config configs/base.yaml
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
python -m stockrank.cli verify-data --snapshot data/snapshots/<run-id>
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
python -m stockrank.cli verify-data --snapshot data/snapshots/<已恢复的开发快照>
python -m stockrank.cli verify-panel --panel data/panels/<已恢复的原面板>
# 没有原面板但有相同快照时，可重建为一个新目录，并记录生成代码版本
python -m stockrank.cli build-panel --snapshot data/snapshots/<已恢复的开发快照>
```

**当前输入前提。** 数据目录被 Git 忽略。2026-11-25 自检时，原选池快照、50 股开发快照和原面板均未在当前工作区恢复；现存三股小样本不能替代它们。原开发快照标识为 `20261113T212108050995Z-cac9ea5d`，原面板标识为 `20261113T212250221441Z-de7655c4`；以 [panel_audit.json](docs/panel_audit.json) 登记的 manifest SHA-256 核对，而非只看目录名称。`verify-data` 检查包内完整性后，还须确认 manifest 哈希与原登记相同。完整恢复步骤和重新采集的区别见[第 2 章 §2.9](docs/learning/02_data_and_cleaning.md#29-恢复旧快照与建立新数据版本)。

若原归档不可得，`prepare-data --config configs/development.yaml` 只获取 2015—2023 开发期新版本，保留冻结 50 股名单；随后重建面板、分区、主线和 E 的开发验证并重新冻结，保留历史审计而不覆盖。要精确复算原股票池筛选，另需原 2015 年选池快照；不能声称重新下载已恢复原筛选证据。2024—2025 留出期专用于冻结后的独立检验，获取或读取必须走阶段 7 的受控入口。完整获取/筛选命令和原理见[讲义第 2 章](docs/learning/02_data_and_cleaning.md)，面板字段及时间边界见[讲义第 3 章](docs/learning/03_features_labels_splits.md)。已合并的 [PDF 包](docs/learning-pdfs/README.md)保留其原导出版本，本阶段更新的是 Markdown 学习说明。

## 时间分区与预处理

以下命令要求已有通过审计及哈希检查的开发面板，不会下载行情或训练模型：

```bash
python -m stockrank.cli prepare-folds --panel data/panels/<panel-id>
python -m stockrank.cli verify-folds --folds data/folds/<run-id>
```

每次生成新的只读目录，保留输入面板副本、来源哈希、四轮全部行的分区/排除理由，以及各特征组的截尾阈值和标准化状态。按纽约时间和入场年份分区，训练标签须在验证年开始前成熟；验证只保留完整处于该年的持有期。有合格特征但缺失标签的验证行仍可预测，缺失记录不会消失。40 股门槛继续控制排名评价，不用于删减监督训练行。

```python
from stockrank.folds import load_fold

fold = load_fold("data/folds/<run-id>", 2020, "F3", model="ridge")
X_train, y_train = fold.x_train, fold.train["label"]
X_valid = fold.x_validation  # 对应 fold.validation；其中标签可能缺失
```

`model="lightgbm"` 取得同一批样本、同一训练阈值截尾后的未标准化特征。加载只恢复已保存参数，不重新拟合。JSON 的分位数插值方法、特征顺序、训练行数、均值/方差与常数特征规则均显式留存。真实股票池的 PR #3 快照当前未恢复到本工作区，本阶段使用合成数据完成单元与端到端检查，没有生成真实行情的 fold 统计或模型结果。

## 固定开发验证

```bash
# 无需数据，不拟合模型：核对固定预算
python -m stockrank.cli plan-validation
# 目前仅用明确的合成分区包检查执行流程
python -m stockrank.cli validate --folds data/folds/<synthetic-fold-id> --output-dir artifacts/validation
python -m stockrank.cli verify-validation --validation artifacts/validation/<run-id>
```

每个模型 × 特征组各8个固定候选，4轮共192次拟合。Ridge使用 `alpha=n_train*lambda`；LightGBM使用固定CPU参数，无early stopping。候选用共同股票与周次评价，按四折合并后的周等权Rank IC选择；近似平局按协议优先较简单配置。任何一折失败或任一共同周预测常数会使候选不可选，每个年度都须至少有一个共同可评价周。

输出包含192条任务记录、48个候选汇总、六个规格的选择或失败原因、每年共同评价掩码、各次预测与周指标、固定输入副本及哈希。中断保留已完成、已取消与未运行状态；没有导出最终模型权重。`validate`/`verify-validation` 的退出码为0（六规格选择完成）、2（研究运行/选择未完成），错误为1，中断为130。详见[模型原理讲义](docs/learning/04_models.md)和[评价说明](docs/learning/05_evaluation_backtest.md)。

## 最终拟合、恢复与基准预测

以下示例用于合成工程检查。正式研究已有完整入口，但必须先核验真实开发数据、完成主线和 E 开发选择、执行 `freeze`，再运行两条最终拟合并 `bind-final-models`；这些单模块命令不代替联合流程。

```bash
python -m stockrank.cli fit-final --validation artifacts/validation/<synthetic-run-id>
python -m stockrank.cli verify-final-models --models artifacts/final_models/<run-id>
python -m stockrank.cli predict --models artifacts/final_models/<run-id> --panel data/panels/<synthetic-panel-id>
```

`fit-final` 先由 `verify_selection` 对照原始开发面板与保留预测重算周指标、48 个候选汇总和六个胜者，检查有效性及平局规则，不只信任 `selection.json` 或文件哈希。它不重新搜索参数：从同一完整面板选入场为纽约时间 2016—2023 年、退出/成熟/可用时刻均严格早于 2024-01-01 的合格监督行；内部跨年持有期可以保留，不能拼接四折训练表。跨入 2024 的空标签行留在排除记录中，40 股排名门槛不删减监督训练行。

在这批行上重新拟合 **F1/F2/F3 三组预处理**，每组由 Ridge 和 LightGBM 共用；随后只拟合 R1/R2/R3/L1/L2/L3 六个已选规格。Ridge 更新 `alpha=n_final*lambda`；LightGBM 不增加 early stopping。Ridge 保存系数/截距 JSON，LightGBM 保存原生模型文本，同时留存预处理状态、特征顺序、生效参数、依赖版本、来源与失败记录。完成包和失败包有不同状态，不把部分成功宣称为六模型完成。

恢复输入是严格按已保存名称与顺序排列的**原始特征列**，内部执行冻结裁剪及必要标准化，不再拟合。当前拒绝记录的 NumPy、pandas、scikit-learn、LightGBM 版本不一致；应使用保存的锁定环境复核，而不是修改版本字段绕过检查。保存前后逐行容差固定为 Ridge `atol=rtol=1e-12`、LightGBM `atol=rtol=1e-10`；这不保证任意环境逐位相同，也不等于独立重训复现。产物只读指普通文件权限，不是不可变存储或身份认证；哈希也不能防止文件与清单同时被改写。模型包拒绝符号链接，核验仍需可信来源。

`predict` **只接受通过核验的 development 面板、不拟合、不评分**，默认输出六模型及 B0/B1，保留统一行键、信号资格和预测状态。合格但缺未来标签的行仍有预测，标签缺失仍在留存输入中；不合格行保留 `NaN` 与 `signal_ineligible`。B0 为零收益，仅供 MSE 参考，其常数 Rank IC 无定义不算基准失败；B1 使用未经裁剪/标准化的原始 `ret_20`，仅作排序分数，默认不报 MSE。B2 等权组合由已实现的回测阶段生成。本入口拒绝测试期入场及测试期退出价格，不能替代阶段 7 已实现的受控 `evaluate-test`；底层仅接数值特征的加载对象本身无法辨认日期。
