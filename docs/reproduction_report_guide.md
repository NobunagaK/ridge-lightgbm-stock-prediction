# 阶段7工程指南：冻结、测试获取、报告素材与云端/本地复现

[详细计划](stage_7_development_plan.md)说明范围与验收；[第17章](learning/17_freeze_holdout_reproduction.md)解释选择偏差、哈希、时间、容差、T4追溯和迁移练习；[阶段 7 Notebook](../notebooks/07_freeze_reproduction.ipynb)用完整同源合成链执行冻结、最终拟合、受控测试和复现验证。阶段7已合入main，原开发分支`feat/freeze-reproduction`及实际检查、合并记录见[开发记录](experiment_log.md)。2026-12-07 上传的 `stock-ranking-02` 运行记录标记 `origin=market`、`status=completed`，包含联合冻结、最终拟合、模型绑定、受控测试及报告素材，测试与报告步骤已记录核验通过，见[结果与证据索引](../results/stock-ranking-02/README.md)。本次留出结果已写入[提交版报告](submission/report.pdf)，典型案例分析见第 8 页。跨机器独立重训尚无记录。

## 1. 环境与操作边界

**留出期**是特意留到最后、用来检验已选模型的一段行情。本项目以 2016–2023 年的数据拟合与选择参数；先冻结研究决定，完成最终拟合并绑定模型，才打开 2024–2025 年行情。若看到这两年的结果后修改特征、模型或阈值，应记录这次接触，后续成绩按探索性结果解释。

使用Python3.12，在项目根目录执行 `uv sync --frozen --system-certs`，从根目录的 [main.py](../main.py) 启动，运行 `uv run --frozen python main.py --help` 可查看子命令。下列命令可直接在终端执行，原有的 `stockrank` 与 `python -m stockrank.cli` 使用同一套子命令。Matplotlib纳入锁定运行依赖，报告CLI在无图形桌面的环境生成PNG/PDF；Notebook自己的显示内核与工程虚拟环境仍可分开。不需要GPU；CPU、线程与底层库版本要记录，不能凭同一随机种子承诺不同机器逐位相同。

新的获取/测试执行必须在已核验冻结包后检查当前完整源码映射、Git commit、锁文件、Python及实际依赖版本（含yfinance/Matplotlib），执行完成发布前再次检查，防止中途漂移。synthetic与market都受此规则；CPU、平台、线程及BLAS记录允许变化，以便实际跨机器比较。历史只读核验不套用“必须是当前开发源码”的新执行门槛，模型原生格式仍要求支持的版本。

阶段7的公开入口位于 [reproduction](../src/stockrank/reproduction/)。开发期 `prepare-data`、`build-panel` 和开发预测的日期护栏仍保留。读取或获取测试价格只能通过明确的冻结/绑定入口，不通过放宽普通下载配置完成。

获取日志使用Linux/macOS的`fcntl`文件锁，云端Linux、Colab和本机macOS可用；不支持该锁的平台会明确报错，不静默取消并发保护。Windows需在支持该接口的Linux环境执行获取步骤。不要删除日志来“重置”测试接触状态。

## 2. 先准备哪几类包

| 包 | 内容 | 是否训练 |
| --- | --- | --- |
| 主线开发验证 | 192任务、完整候选、六个全局赢家及输入 | 已由阶段3实际拟合产生 |
| E开发验证 | 144核心曲线、576节点、18消融、实际预算/状态与选择 | 已由E实际拟合产生 |
| freeze | 两开发包与`frozen_protocol.yaml` | 否 |
| 最终模型 | 六主线规格；E五方法/最终五随机种子身份 | 按冻结规则实际重新拟合 |
| binding | 两最终包与冻结父哈希 | 否 |
| holdout | 固定测试快照、日历、面板和访问/重叠审计 | 否 |
| test | 固定推理、统计与三档成本账本 | 否 |
| report | T1–T5、F1–F4、案例、T4追溯、资源与输入副本 | 否 |
| comparison | 两条证据链的加载或独立重训差异 | 比较本身不训练 |

市场来源不能混入合成数据或教学预算；来源未知不能默认当真实。两条开发链必须绑定同一个面板和价格来源。冻结前不要生成测试成绩；最终模型尚未生成时也不要用占位哈希修改冻结文件。

### Colab 工作台交接的开发包

总工作台第 12 节（输入核验与主线验证）和第 13 节（E 验证与独立备份）可调用同一套生产接口；其 `main` 入口、`off/run/reuse` 参数与恢复方式见[工作台指南 §9.13](learning/09_colab_workflow.md#913-可选真实开发验证第-1213-节)。`main` 运行模板与保留真实输出的记录分支分别使用，不把某次单元输出当成完整输入包。

`main` 上的 Colab 总工作台提供 `WORKFLOW="restore_and_evaluate"`：从 `DRIVE_BACKUP_DIR` 自动识别、解压并核验同源三个 ZIP，第 12/13 节固定复用，第 14 节执行阶段 5 开发统计；[入口与参数见 §9.14](learning/09_colab_workflow.md#914-从三个-zip-自动恢复并评价开发结果)。表单 `REPO_REF` 默认使用 `main`；稳定 `standard` 路线仍保留；`train_and_evaluate` 则从真实开发数据执行完整训练，再接阶段5。选择训练预设即按2015—2023启动采集，无需另勾下载开关；`MODE="existing"` 时必须提供完整原快照。扫描仅限 `DRIVE_BACKUP_DIR` 和 `experiments/<name>/` 顶层ZIP，不递归正式留出或检查点目录。`ARCHIVE_RUN_ID` 以原工程编号选择，新旧归档命名都需内容及来源核验；多组时不能留空让程序猜测。

从该入口交接时，保存三类原包：含 `snapshot/`、`panel/`、`folds/` 的工程 ZIP，含 `mainline_validation/<run-id>/` 的主线 ZIP，以及含 `posttraining_validation/<run-id>/` 的 E ZIP。先解压到各自目录，核对原输入及结果清单，再把直接含 `manifest.json` 的两类结果目录传给下面的核验/冻结命令。主线选择摘要、E 配置/预算和各自归档回执独立于较早的第 10 节 `run_summary.json`；第 10 节当时的 `models_trained=false` 不会被后续训练自动改写。

第 14 节只对已有开发预测重算 `L3−R3`、H1/H2、登记区间和覆盖/来源诊断，输出完整评价包及 `summary.json` / `summary.md`，不重训或开测试期。这些结果标记 `development_validation`，报告年份曾用于选参，不能据此宣布正式改善。IC偏低时先核对来源、按年共同周和失效原因，再看配对差值及种子稳定性；不能把IC当收益率，或为了改善同一验证分数自动重训。本轮不宣称已读取或核验用户私人Drive包。

E 运行中的本地检查点用于同一输入、源码和环境下的恢复；验证完成并核验后生成的 ZIP 才是完整开发交接包。标准流程的Drive挂载只决定已生成归档的备份位置，不代表训练期间持续同步。新连续路线另使用下述固定实验目录，不能把旧步骤的本地检查点误称为已保存到Drive。恢复包或重放验证不能替代新的联合冻结与后续时序要求；以上步骤均在开发期，未打开留出数据。

### 固定实验目录与表单正式入口

连续流程使用 **`DRIVE_BACKUP_DIR/experiments/<EXPERIMENT_NAME>/`**，默认实验名 `stock-ranking-01`，先显示目录再执行。在Colab自动请求挂载，但Google授权仍须本人操作；原有四类ZIP不改写。目录中的 **`运行索引.md`** 和 `experiment.json` 登记数据、验证、统计及正式包/报告路径与状态。新名字用于独立实验；同名先读进度、核验完成包，再按生产规则继续可恢复步骤。失败或中断不能靠删记录重置，索引也不代替完整包核验。

`FINAL_ACTION="off"` 默认不进入留出流程。明确选 `freeze_fit_test_report` 后，还须给出 `HOLDOUT_ACCESS_STATUS` 的真实非 `choose` 声明；三种含义见下一节。完整正式路线先在 `RUN_DIR/development_backtests/` 自动生成并核验开发折0/10/25bp成本回测，无需额外开关；`off`终点只做开发统计。随后表单运行在原开发执行版本的独立环境中，仍按本指南的联合冻结→两类最终拟合→绑定→受控获取→测试/核验→报告/核验顺序，不跳过检查或改研究预算。恢复已有开发选择不等于已完成冻结后最终拟合。`HOLDOUT_SNAPSHOT` 为空时走绑定后的受控获取；已有完整原快照时可显式指定并核验。正式产物放在本实验的 `formal/`，共用访问记录则在 `DRIVE_BACKUP_DIR/holdout-access/`，不随实验改名重置。

中断主线开发或最终拟合若已通过来源/状态核验，可用默认关闭的 `RESTART_INCOMPLETE_FIT` 明确重启并保留旧尝试，新增拟合成本不能计成零；E开发仍按原checkpoint恢复。未知或已接触的历史不能填写 `untouched`。

来源/源码/环境不一致、缺少可恢复状态或已有不相容接触历史都会停止；不能把换实验名作为新的未接触测试声明。接口细节见[工作台§9.15](learning/09_colab_workflow.md#915-从头训练固定目录与可选正式流程)。本轮入口开发使用离线验证，不宣称已替用户训练真实行情、授权Drive或执行正式留出测试；实际运行与报告结论以完整证据为准。

## 3. 从开发选择到联合冻结

先完成全部约定工程与离线检查，再按研究运行安排执行真实开发实验。以下命令是操作模板，路径须替换为实际目录；不能复制示例路径后把错误包当成输入。

```bash
uv run --frozen python main.py verify-validation --validation artifacts/validation/main-run
uv run --frozen python main.py verify-posttraining --run artifacts/posttraining/extension-run
uv run --frozen python main.py freeze \
  --mainline-validation artifacts/validation/main-run \
  --extension-validation artifacts/posttraining/extension-run \
  --holdout-access-status unknown \
  --output artifacts/reproduction/freezes
```

程序打印新冻结目录。`unknown`是说明式示例，不是替研究者判断历史。三种值：

- `untouched`：研究者声明未将测试信息用于设计；程序不独立证明这一声明。
- `unknown`：既往接触无法确认，保留探索性解释。
- `accessed_exploratory`：已接触，明确探索性解释。

[历史接触记录](holdout_access_log.md)不因本次声明而删除。合成来源始终为机制演示，不因填写`untouched`变成市场确认。冻结会核对代码/依赖记录和来源，真实市场包不得以修改元数据的方法绕过漂移检查。

```bash
uv run --frozen python main.py verify-freeze --freeze artifacts/reproduction/freezes/FREEZE_ID
```

## 4. 最终拟合与追加模型绑定

主线与E仍用已有最终拟合接口；它们各自输出完整模型包，并不单独构成全项目测试门槛。

```bash
uv run --frozen python main.py fit-final \
  --validation artifacts/validation/main-run --output-dir artifacts/final-models
uv run --frozen python main.py fit-final-posttraining \
  --validation artifacts/posttraining/extension-run --output-dir artifacts/posttraining-final
uv run --frozen python main.py bind-final-models \
  --freeze artifacts/reproduction/freezes/FREEZE_ID \
  --mainline-models artifacts/final-models/MAIN_MODELS_ID \
  --extension-models artifacts/posttraining-final/EXT_MODELS_ID \
  --output artifacts/reproduction/bindings
```

冻结顶层`artifact_type=joint_protocol_freeze`，绑定为`final_model_binding`，schema_version=1、status=completed。共同字段包括`origin`、`mode`、`development_panel_sha256`、`universe_sha256`、`rules_sha256`；`confirmation_eligible`只表示来源/接触声明满足前置解释条件，不是模型成功判决。YAML将规则放在`rules`、赢家放在`selected.mainline/extension`。两类来源均要求最终拟合开始不早于冻结创建；这些时间来自本地记录，不是外部可信时间认证。

绑定核对模型选择、训练来源、预处理/规格及冻结规则，记录`freeze_manifest_sha256`、两最终模型清单哈希、`development_snapshot_manifest_sha256`、`origin`、`holdout_access_status`。绑定内保留 `models/mainline` 与 `models/extension`。父冻结包与绑定包一同保管；不覆盖旧包“更新权重”。

```bash
uv run --frozen python main.py verify-binding \
  --freeze artifacts/reproduction/freezes/FREEZE_ID \
  --binding artifacts/reproduction/bindings/BINDING_ID
```

主线低层模型恢复仍用Ridge JSON和LightGBM原生文本；E恢复冻结A变换、截距、尺度和参数。加载不调用fit，不重新估计截尾或标准化。

## 5. 测试数据获取SOP：先登记，再读数据

### 5.1 获取策略

必须提供冻结时绑定的原开发快照 `--development-snapshot`。测试价格采用一个新的完整2015-01-01至2026-01-01（右开）快照，在同一调整尺度上重建预热特征和测试标签；仍使用旧开发快照训练出的固定模型。新历史不回写训练，不据测试表现选股、缩窗口、改变缩放或重新拟合。

已有快照与新下载严格二选一，漏填不会自动联网：

```bash
# 已有完整且可核验的holdout_snapshot，先记访问再读取
uv run --frozen python main.py build-holdout-panel \
  --freeze artifacts/reproduction/freezes/FREEZE_ID \
  --binding artifacts/reproduction/bindings/BINDING_ID \
  --development-snapshot data/snapshots/DEVELOPMENT_ID \
  --snapshot data/holdout-snapshots/SNAPSHOT_ID \
  --output artifacts/reproduction/holdouts
```

```bash
# 仅在正式流程到达此处时显式请求真实Yahoo行情
uv run --frozen python main.py build-holdout-panel \
  --freeze artifacts/reproduction/freezes/FREEZE_ID \
  --binding artifacts/reproduction/bindings/BINDING_ID \
  --development-snapshot data/snapshots/DEVELOPMENT_ID \
  --download-holdout \
  --output artifacts/reproduction/holdouts
```

合成来源不允许下载市场holdout。快照要求purpose=`holdout_snapshot`、同50股、同股票池文件哈希、XNYS、固定区间/请求语义与完整来源。普通CSV或手改`purpose`的旧包不符合契约。

### 5.2 日志、下载失败和重试

同一研究应使用同一份持久访问记录。默认位置是原开发快照父目录下的 `.holdout-access/`。原始数据位于只读存储时，可从第一次运行起用 `--access-dir` 指向持久、可写的研究归档，后续重试与重放沿用该目录。同一冻结规则、开发快照、股票池及来源对应同一份首次访问记录。换输出目录或重新绑定同一组权重，均保留原记录。在 `<访问归档>/<研究身份>/journal.json` 中查看 `first_binding_manifest_sha256` 与首次接触的冻结协议，`bindings` 逐项记录各次模型绑定。新建面板的清单标明 `first_access` 或 `same_snapshot_replay`。

新下载在该目录下保存 acquisition进度、每次请求尝试和每股成功文件。重跑相同命令时复核已成功文件哈希，复用成功部分并继续失败部分；不会为了“更完整”静默重新获取成功股票。已绑定来源、原开发输入或快照哈希不能在重试时替换。完成包已原子发布而日志末步中断时，重跑先核验该包再补记完成，不重新下载。

日志包含本地绝对路径，运行中断后的继续应保留原工作区布局。将完成包移动到另一机器后使用核验/重放入口；不要把复制后的日志当成新的未接触证明。Linux/macOS本地锁不提供跨机器全局锁，删除日志也不能消除已经发生的接触。

旧版的按绑定记录保存在原绑定父目录。迁移时保留原日志、产物和未完成的采集缓存。相容的既往记录可被接入同一研究；不同测试快照产生的冲突日志需先核查。恢复归档时，连同首次访问记录保管原快照和对应的绑定、面板。第一次获取的快照清单哈希固定后，后续模型可以从同一份行情重算，并各自保留其模型父链。对于重新拟合并另行冻结的模型，已有接触应如实使用 `accessed_exploratory` 或 `unknown`；复制同一测试快照只增加一份重放证据。不同机器或不同归档之间的历史仍须由研究者如实申报。

### 5.3 核对面板与供应商修订

开盘到开盘标签与回测成交都核对 `open_adj = open × (adj_close / close)`，日终估值单独核对 `close_adj = adj_close`。一个字段即使为正数，只要与原始报价的复权关系矛盾，该字段即记为不可用。选股时仍只读信号日资格和冻结评分。

输出包括 `panel.csv`、`weekly_summary.csv`、`calendar.csv`、`excluded_windows.csv`、`overlap_audit.json`、`access_receipt.json`、`snapshot/`、`inputs/development_snapshot/`及两父清单。

正式和07合成演示均用104周、5200行，按入场年53/51；最后完整持有期在2025-12-29开盘退出。排除退出落入2026的末周，不读取2026价格补标签。跨2024/2025边界的完整周保留。完整注册行不等于全部有效，资格、标签和预测失败另列。

`overlap_audit.json`逐股逐字段登记旧/新重叠历史：open/high/low/close/adj_close/volume/adjustment_factor/open_adj/close_adj，含比较行数、变动行数、最大绝对差、缺失变化与旧快照独有会话。`training_inputs_replaced=false`；`point_in_time_vendor_history=false`明确供应商历史不保证当时版本。不能把新快照历史修订当成旧模型训练时已见的值。

重叠审计自身`schema_version=2`（holdout包schema另计），还包含`overlap_window`、两快照清单SHA、`tolerances`、逐股`tickers`与`classification_counts`。逐股内容：

- `coverage`：预期XNYS会话、缺失/重复/非交易日及不可用调整收盘价，不能先删缺行再缩短收益窗口。
- `adjusted_daily_returns`：`close_adj[t]/close_adj[前一预期会话]−1`，比较可用性、超容差变化及最大差。日收益`atol=1e-12,rtol=1e-9`。
- `adjusted_price_scale`：新/旧调整开盘与收盘比值共同中位数和最大偏差；完整覆盖才判断稳定比例，比例`atol=1e-10,rtol=1e-8`。
- `corporate_actions`：原有`dividends`/`stock_splits`列的事件日期/值、变化与可得性；缺列或非有限值标`unknown_missing_columns`/`partially_available`等，不能当成零事件。
- `classification`区分`incomplete_or_ambiguous_overlap`、`corporate_action_revision`、`local_or_nonuniform_history_revision`、`unknown_action_evidence`、`stable_adjusted_price_scale_change`、`other_quote_revision`与`unchanged_within_tolerance`；`findings`保留并存问题，`source_evidence`绑定旧/新派生文件哈希。

分类是描述性证据，不自动修复、筛股或给出“供应商正确”的pass/fail。即使所有调整价格看起来同倍缩放，缺公司行动证据仍保持unknown，不猜测缩放原因。真实历史修订不使原训练数据被自动替换。

```bash
uv run --frozen python main.py verify-holdout \
  --freeze artifacts/reproduction/freezes/FREEZE_ID \
  --binding artifacts/reproduction/bindings/BINDING_ID \
  --holdout artifacts/reproduction/holdouts/HOLDOUT_ID
```

## 6. 固定测试、统计和交易账户

```bash
uv run --frozen python main.py evaluate-test \
  --freeze artifacts/reproduction/freezes/FREEZE_ID \
  --binding artifacts/reproduction/bindings/BINDING_ID \
  --holdout artifacts/reproduction/holdouts/HOLDOUT_ID \
  --output artifacts/reproduction/tests
uv run --frozen python main.py verify-test \
  --freeze artifacts/reproduction/freezes/FREEZE_ID \
  --binding artifacts/reproduction/bindings/BINDING_ID \
  --holdout artifacts/reproduction/holdouts/HOLDOUT_ID \
  --test artifacts/reproduction/tests/TEST_ID
```

`evaluate-test`恢复固定模型，不fit；输出主线8个预测身份、E17个最终身份。`mainline/`与`extension/`各含 `predictions.csv`、`evaluation/`、`backtest/`。主线Rank IC/MSE及B0/B1政策、E归一化评分与收益单位分离沿用既定接口。

测试统计完整日历为104周。主线L3−R3用4周块、2000次、95%；E H1/H2用8周块、5000次、97.5%，敏感性4/13。短段、不可估区间、覆盖缺失、全部种子及失败保留。主线与E分别使用原登记门槛，不因进入测试临时改变统计方法。

市场来源且接触声明为`untouched`时，允许按登记条件解释：主线平均差值为正、95%区间下界严格大于0、两入场年均正、共同缺周不超过5%；E还需差值至少0.005、97.5%下界为正、两年均正、至少4/5种子为正与覆盖要求，MSE比值严格大于1.05单列校准代价。程序同时记录`holdout_access_status_is_self_declared=true`和`untouched_status_independently_proven=false`。其他接触状态解释为探索，合成为`synthetic_mechanism_only`；所有观察值仍保留，不能把禁用确认解释成没有计算结果。

回测把两年视作一个单独账户区间，按0/10/25bp计算六模型+B1/B2及E每seed账户，末期在最后完整退出开盘清仓，不在2025年初重新入金。五本账、T5/F3与种子汇总沿用[回测指南](backtest_guide.md)。无效账户保留前缀与原因，不报告虚假的全期收益。

同平台 `verify-test`不仅查SHA，还从绑定权重重新推理、计算指标和账本。跨平台比较参考侧有只核验完整性/父链的证据路径，避免用新机器浮点结果覆盖原平台参考；参考包仍须在原平台完成语义核验，不能把证据核验说成已重新计算原结果。

## 7. 报告素材与T4的复核

```bash
uv run --frozen python main.py build-report-assets \
  --freeze artifacts/reproduction/freezes/FREEZE_ID \
  --binding artifacts/reproduction/bindings/BINDING_ID \
  --holdout artifacts/reproduction/holdouts/HOLDOUT_ID \
  --test artifacts/reproduction/tests/TEST_ID \
  --output artifacts/reproduction/reports
uv run --frozen python main.py verify-report-assets \
  --freeze artifacts/reproduction/freezes/FREEZE_ID \
  --binding artifacts/reproduction/bindings/BINDING_ID \
  --holdout artifacts/reproduction/holdouts/HOLDOUT_ID \
  --test artifacts/reproduction/tests/TEST_ID \
  --report artifacts/reproduction/reports/REPORT_ID
```

| 文件 | 内容与复核用途 |
| --- | --- |
| `tables/T1.csv`与`T1_scope.json` | 开发/测试规模、资格、标签可得性与来源 |
| `tables/T2.csv`与`trace/T2_selection.json` | 全192条trial逐行，关联48候选全局汇总及selected_globally；另存六规格赢家 |
| `tables/T3.csv` | 测试规格和年度结果，未定义值保留 |
| `tables/T4.csv` | 主比较L3−R3总体/年度、区间与有效支持；年度不临时加独立区间 |
| `tables/T5.csv` | R3/L3/B1/B2三档成本主表；完整账户仍在test包 |
| `figures/F1–F4.png`、`.pdf` | 时间轴；R3/L3周IC及13周滚动；四账户10bp净值/回撤；预定4/11/15特征增量比较 |
| `figures/F3_cost_0bp.png/pdf`、`F3_cost_25bp.png/pdf` | 预登记0/25bp敏感性附图；数值源`trace/F3_cost_0bp_paths.csv`、`F3_cost_25bp_paths.csv`，主F3仍10bp |
| `trace/T4_weekly.csv` | 每周两IC、差值、共同支持与状态 |
| `trace/T4_stock_predictions.csv` | row_id、股票、时间、预测/标签、平均秩及是否进入配对 |
| `trace/T4_bootstrap.json`、`T4_summary.json` | 重抽样参数、段、区间状态与比较汇总 |
| `provenance.json` | 四父包精确清单哈希、各图数值来源、T4反向链 |
| `cases/` | 固定规则选出的案例、股票例子和候选证据；无可用案例也保留原因 |
| `extension/` | E结果、区间、seed、账户、逐周和配对表 |
| `resources.json` | 原开发/最终/测试包中实际存在的资源字段及缺项；不倒推训练成本，报告没有拟合模型 |
| `inputs/{freeze,binding,holdout,test}/` | 四个完整输入副本，供完成包移动后核验 |
| `index.json`、`manifest.json` | 素材索引、策略与文件清单 |

完成report内含四父包，因此也支持可移动包的独立核验：

```bash
uv run --frozen python main.py verify-report-assets --report artifacts/reproduction/reports/REPORT_ID
```

T4复核操作：选择总体L3−R3行 → 查T4_summary中支持周与数值 → 对T4_weekly共同有效周均值复算 → 查T4_stock_predictions对应row_id/平均秩 → 回到inputs/test的原预测与inputs/holdout面板 → 对照bootstrap支持段和冻结参数。先按机器精度计算，再按显示精度排版。

正/负例按L3同号IC的中位附近选；最大模型差异按绝对周差，成本例按预定四账户0与10bp收益差；E排序更好但收益MSE更差的例子单独筛选。平局用事前登记的日期、方法、ticker顺序；无候选标 unavailable，不手挑另一规则。示例只解释已观察机制，不附加未经登记的显著性检验或投资建议。

典型正负周按 L3 周指标选定。若同周的 R3 评分部分缺失，个股案例在双方共有的有限行上重新计算实际收益和预测的平均秩，并记录覆盖范围；没有可配对股票时，保留该周与缺失原因，其他表图照常导出。

案例共七类：上述典型正周、典型负周、最大模型差异、最大账户成本损失、E排序/校准背离，加合法高换手周与毛正净负周。`cases/weekly_cost_candidates.csv`保留全部合法周signal/entry/exit、entry_fee/pre_nav/q及0bp毛收益/10bp净收益；`weekly_cost_trades.csv`保留所选周实际成交，`weekly_cost_definition.json`固定定义。周收益为退出前NAV/入场前NAV−1，包含本周入场费、不包含下一周入场费；最终退出使用清仓后的NAV，计入最终费用。0/10bp是分别运行的账户，不能把路径差直接说成某一次交易费用的因果效应。不存在毛正净负周时保留unavailable。

合成图有明确水印，PDF不以生成时间元数据制造不必要差异。图像字节是否完全相同不等于科学结论是否相同；数值源和规则才是复核主体。

测试引擎当前没有单独内置完整wall-time日志；冻结producer记录环境，Notebook对实际步骤计时。`resources.json`只转录上游已有字段，未记录时间保持缺项，不能把它描述成完整的测试/绘图端到端成本。

## 8. 云端/本地比较描述文件

两侧JSON都必须且只能含四个键；相对路径以该JSON所在目录解析，而不是当前shell目录：

```json
{
  "freeze": "cloud/freezes/FREEZE_ID",
  "binding": "cloud/bindings/BINDING_ID",
  "holdout": "cloud/holdouts/HOLDOUT_ID",
  "test": "cloud/tests/TEST_ID"
}
```

```bash
uv run --frozen python main.py compare-reproduction \
  --reference artifacts/cloud.json --candidate artifacts/local-reload.json \
  --mode reload --output artifacts/reproduction/comparisons
uv run --frozen python main.py compare-reproduction \
  --reference artifacts/cloud.json --candidate artifacts/local-retrain.json \
  --mode retrain --output artifacts/reproduction/comparisons
```

`reload`使用相同保存模型；跨硬件原收益前向诊断采用冻结的`atol=1e-6, rtol=1e-4`，适用模型均按此比较，另列排序变化、top20%名单变化及变化股票间原分数间距。这个范围是本项目事先规定的跨平台诊断，**不同于**阶段4同环境Ridge双1e−12、LightGBM双1e−10/E双1e−12的保存恢复检查；也不以通过allclose掩盖近并列翻转。

比较另保存`account_differences.csv`、可比较/缺失收益计数、`observed_criteria`及`confirmation_status`差异，避免只看一个整体布尔值。

输出`reproduction_diff.json`集中记录两侧包身份、选择、平台、前向差异计数与结论；两族分别有`prediction_diff.csv`。重训额外输出`weekly_metric_differences.csv`、`nav_differences.csv`和`interval_differences.json`，对应观察值而非只比较文件字节。

`retrain`必须实际重新产生主线/E开发包与最终模型包，保持同代码、锁定环境约定、原始快照和冻结规则。报告赢家、逐周IC/MSE/MAE、主区间、逐日NAV和结论差异；不承诺一个通用浮点阈值能判所有独立重训成功。来源/规则身份是精确条件，运行ID和时间戳应反映新运行。复制参考权重不是独立重训证据。

正式比较在执行前核对两侧归档与当前接收机的源码、Git 提交、锁文件、Python 和依赖版本。报告保存实际运行环境及逐项差异，CPU 和 BLAS 信息另行记录。若专门研究版本变更，可显式传 `--allow-version-drift`，仅在原生模型能够加载且实际计算成功时产生诊断结果。跨版本诊断应在报告中单列。

## 9. 完整本地SOP与归档

1. 保存云端完整代码commit、锁文件、开发原快照/面板、两开发选择、freeze、最终模型/binding、holdout、test及report；同时保留访问日志和运行资源。
2. 本地检出同commit，`uv sync --frozen`，核对CPU/库/线程。复制固定快照，先verify；不要默认联网下载最新历史。
3. 先恢复相同模型，生成本地固定预测/报告，再做reload比较，区分数值误差与排名差异。
4. 新目录从开发原输入重新执行主线192任务、E完整登记实验及最终拟合；保留新拟合、失败和资源证据。
5. 沿用冻结研究规则，绑定本地新模型；对同一holdout快照执行固定评价，做retrain比较。不根据比较结果挑有利平台或重新选测试参数。
6. 保存差异说明。未运行的环节明确标未执行；同一测试的重复评价不会产生第二份独立数据。

普通文件只读而目录保持可遍历，哈希是相对清单完整性检查，不是签名或永久不可变存储。完成包原子发布；失败不得留下看似完成的目录。数据/模型保存在Git忽略目录，代码push不会自动上传大型研究产物。Notebook的轻量导出ZIP用于查看证据与图表，不应假定它总含所有原始行情/父包；完整复现需另外保留上述固定输入。

## 10. 常见故障与恢复

| 现象 | 诊断与处理 |
| --- | --- |
| source/lock漂移或两研究来源不一致 | 回到对应版本/快照，重新核验合法开发包；不改清单伪装一致 |
| market冻结拒绝教学预算 | 用完整正式实验生成research包；合成教学不转成市场结果 |
| 未知来源或缺原开发快照 | 找回原包及绑定SHA；不以同股票同日期CSV代替 |
| 获取并发冲突 | 检查原进程，保留日志；结束后重跑同输入 |
| 请求失败/中断 | 查看journal和acquisition尝试；同命令复用成功ticker，不删日志重新取更好版本 |
| 已绑定快照变动 | 保留原版本，解释差异；不能重试时切换源 |
| 104周中有缺失/无效 | 日历不缩短；按字段原因判断指标或账户状态，保留失败 |
| 区间不可估/账户invalid | 报告原因与有效支持；不要只导出成功种子 |
| 版本不支持 | 回保存环境恢复，或另记升级实验；不手改版本metadata |
| compare数值近似但排名改变 | 查近并列分数间距、top-k、逐周IC和NAV；不得仅凭allclose下结论 |
| PDF/图片与数值不符 | 从核验输入重建素材；不手工修图来改结果 |

## 11. 报告、PPT和课程提交

### 11.1 要求来源与两种报告

原[课程任务书 §1.2，第 2–3 页](PA-3-courseproject.pdf#page=2)要求报告至少 4 页，**没有硬性页数上限，建议不超过 8 页**。报告应解释问题、方法及其优缺点、数据与预处理、实验设置、结果、分析、典型成功与失败案例，并说明实际成员贡献和第三方代码来源。不能把“建议 8 页”改写成强制上限，也不能为压页而删除支撑结论的技术内容。

本次核对依据 Canvas 作业页面截图。[书面报告作业](https://cityu-dg.instructure.com/courses/806/assignments/3167)与[展示作业](https://cityu-dg.instructure.com/courses/806/assignments/3169)。

本项目同时维护两个版本，便于完整阅读与简洁呈现。

| 版本 | PDF 与可编辑源文件 | 应保留的内容 |
| --- | --- | --- |
| 详尽版 | [完整报告 PDF（17 页）](submission/report_full.pdf) · [LaTeX 源文件](submission/report_full.tex) | 方法推导、数据处理依据、参数实验、结果分析、案例和复现边界，保留理解与核验结论所需的细节。 |
| Canvas 书面提交版 | [提交报告 PDF（9 页）](submission/report.pdf) · [LaTeX 源文件](submission/report.tex) | 合并重复解释，保留研究问题、方法、核心实验、区间、案例与局限。按内容安排页数。 |

两个版本使用同一套实验数据、模型身份、数值与结论。精简通过合并重复说明、压缩表述和选择核心图表完成，详细论证仍可在详尽版定位。详尽版加入新分析时，保留已有的实验解释、推导和诊断，按内容扩页。新增或修正事实时同时核对两版及对应展示材料。正式提交文件与截止时间按当前 Canvas 作业页面确认。

### 11.2 按课程评分维度核对内容

任务书的六项评分各为 **5/30，约 16.7%**。与报告正文直接对应的四项合计 20/30；下表用于自查覆盖与证据，不是预测教师给分。

| 评分维度 | 分值 | 两版中应可定位的证据主题 |
| --- | --- | --- |
| 技术正确性 | 5/30 | Ridge 的 MAP 与正则化解释、LightGBM 学习机制及局限、信号与标签时点、训练段预处理、相同样本比较、指标与统计口径。 |
| 实验 | 5/30 | 四折时间验证、三个特征组、每模型八组参数及 192 次主线拟合、选择依据、固定测试、非学习基准、扩展对照和种子、成本敏感性。 |
| 实验分析 | 5/30 | 参数改变带来的结果差异、配对 IC 区间与年度稳定性、排序与 MSE 的区别、成本与回撤、代表和极端案例、负结果及局限。 |
| 书面报告质量 | 5/30 | 清楚的研究问题、完整方法与设置、可读表图与单位、连贯论证、贡献、引用及可追溯实验来源。 |

另两项分别是 **proposal 5/30** 和 **展示 5/30**。仓库保存了[英文一页 proposal](CS5487_Proposal.pdf)及[项目提案说明](proposal_bilingual.md)。正式提交过的提案以 Canvas 留档版本为准。提案中的成功定义是完成有效、可复核的比较与有依据的分析，不要求模型必须胜出或组合必须盈利。展示单独检查时长、表达、画面、身份和实际上传，不能由书面报告的检查结果代替。

### 11.3 每次修订都重新核对并留下记录

每次修订报告后，对照 [PA-3 §1.2](PA-3-courseproject.pdf#page=2)、[原提案](proposal_bilingual.md)和上表四项评分标准进行复查。

1. 给引言、方法、实验设置、结果和典型成败案例各找出具体章节。读者读完应能说明问题为何重要、算法如何工作、有哪些局限，以及哪项观察支持哪条结论。
2. 对照冻结结果核对两版共用的样本、指标单位、参数、对照、点估计和区间。报告中区分实测事实和待验证的解释。若本轮修改涉及展示中引用的结果，同时复核对应幻灯片和讲稿。
3. 重新编译并阅读两份 PDF。检查表图、公式、图例、来源链接和换页，并按实际版面记录证据位置。修订记录列出四项核对结果、数值更正和尚待完成的工作。

**2026-12-07 双版本复查**。本轮使用 PA-3 §1.2、上列两张 Canvas 评分页截图与已提交的 proposal 核对。以下页码取自编译后的英文 PDF。

| 核对项 | 精简版 | 详版 | 本轮核验 |
| --- | --- | --- | --- |
| 技术正确性 | 第 1–2、5–6 页 | 第 1–4、8–10 页 | 核对目标和价格时点、训练段预处理、Ridge/MAP、提升树，以及 PFA 的决策、反馈和优化目标。 |
| 实验充分性 | 第 3–4、6–7 页 | 第 5–7、9–13 页 | 核对 48 个主线候选、192 次拟合、五组后训练对照、不同种子、0/10/25 bp。教材结果与本项目留出结果分别标示。 |
| 实验分析 | 第 4、6–9 页 | 第 6–7、11–17 页 | 从 104 行周度差值复算 L3 − R3 为 +0.00382，周胜负各 52。逐项核对后训练区间、成本和按固定规则选择的正负案例。 |
| 报告质量 | 全文 9 页 | 全文 17 页 | 两份 PDF 均检查章节、公式、图表、单位、贡献、参考资料和实验来源。主结果也与已有展示材料核对。 |

**因果解释与特征研究复查。** 精简版第 9 页与详版第 16 页比较四个历史收益特征（F1）和全部 15 个价量特征（F3）的留出期 Rank IC。按 PA-3 与报告评分项核对算法、参数设置、真实结果、成败案例和证据来源。López de Prado §§3.2–3.3 和 §7.4 说明经济机制如何指导提出可检验的假设，也允许代理变量具有预测价值。详版保留 §7.1 图 14–15 的模拟例子。下一项候选特征是信号收盘前已公开的盈利意外；与价量模型的对照尚待在新时期检验。

**详尽版修订。** 第 15 页恢复自首份详尽版，保留特征重叠、预测尺度与误差、选参波动及后训练对照的完整讨论。第 16 页单列因果解释和盈利意外的研究设计，第 17 页给出结论、复现依据及参考文献。已按 PA-3 核对原有算法、实验、案例和新增讨论，正文实测结果均可追溯至同一轮市场实验。

**Canvas 提交版终检。** 第 1–2 页写明股票池的 200 个交易日最低门槛、成员回溯偏差和开发期数据覆盖，第 4 页给出 5,200 个留出期观测。第 3 页区分拟合损失与选参指标，第 5–6 页交代初始 Ridge 的独立选参、KL 权重及跨种子统计口径。第 7–8 页核对成本、回撤与具体成败案例。第 9 页说明因果假设的证据边界、个人贡献和第三方软件来源。按冻结记录复算主比较的 104 个配对差值及 95% 区间，金额、收益率及股票排名与原记录逐项核对。时间轴、周度 IC 和成本回测图从同一批归档明细重绘，供 A4 页面阅读。

两版均使用同一批冻结的 Colab 市场实验结果。展示录制与提交、本地独立重训不在本轮书面报告核对范围内。

### 11.4 展示与正式提交

用户提供的 Canvas 最新展示通知为 **5 分钟 PPT 录屏、需开摄像头、标题按 `Group X: Y`、Week 14 周五**。原任务书的 poster 与可选展示表述保留为历史来源，具体形式与时间依当前课程通知。原任务书列报告及源码截止为 Week 14 周日，提交前再次核对 Canvas。

本项目在 Canvas 的组名为 `CS5487_Individual`，成员为 **Zefeng CHEN**。展示标题采用 **Group Individual: Weekly Stock Return Prediction and Ranking**，开场说出姓名与组名。用 Mac 录制时，下载 [Keynote 原生文件包](submission/spotlight_keynote_mac.zip)，在 Finder 中解压，双击里面的 `Weekly Stock Ranking.key`。每页是一张铺满画面的高清图，英文讲稿保存在各页的讲者备注中。包内的 `Keynote-Local-Build` 文件夹还包含同一套图、讲稿和在本机创建演示稿的步骤。要改图表底层数据，可用 [PowerPoint 版](submission/spotlight.pptx)。排练时可打印[单页英文讲稿](submission/spotlight_script_one_page.pdf)和[六张幻灯片同页讲义](submission/spotlight_handout.pdf)。[逐页 PDF](submission/spotlight.pdf)保留图表的大图，[录制清单](submission/spotlight_script.md)列出六段英文原文与证据来源。将录好的视频上传到 **CS5487 Project Presentations [assignments]**。

**2026-12-07 展示复查。** 对照 Canvas 五分钟展示要求和 PA-3，第 1–2 页说明选股问题、模型、时间切分与 192 次开发拟合。第 3 页给出两模型的平均周度 Rank IC、104 周各胜 52 周，以及差值的 95% 区间，讲稿用正、负 IC 周举例。第 4 页逐柱标注三档费率下的累计回报，用百分点比较 Ridge 与等权基准，并举出一周扣费后由盈转亏的案例。第 5 页在同一零线旁展示两种后训练相对于监督重拟合的平均差值和 97.5% 区间。第 6 页区分特征相关与因果推断，说明如何用新时期的数据检验盈利意外因子。最终版使用作者确认可以打开的六页演示排版，备注采用定稿英文讲稿。第 3 页用 Cisco 与通用汽车说明整周 IC 和个股预测误差的区别，名次按收益由低到高计算。

引用包括课程任务书、scikit-learn/LightGBM、数据来源、MLFT 与 Powell 对应方法，实际复制或改编代码另留许可。教材方法与本项目自定协议的区别见[对照文档](learning/book_alignment.md)。报告、源码及展示分别按 Canvas 当前入口提交，并记录真实提交状态。

## 12. 验证与证据边界

本轮定向测试、全量测试、07完整kernel、图表/ZIP、CI和人工复核结果分别见[开发记录](experiment_log.md)，不预填通过数量。07会真实执行两套合成前置拟合以演示独立重训，工厂缓存命中必须核验；主线与E训练、测试重放、绘图和安装各自披露资源。Colab网页身份/Drive/下载仍需实际浏览器验证。合成验收、代码合并、真实研究实验和课程提交是四种不同状态。
