# 阶段 E 复核清单：行为、证据与交付边界

本页为阶段 E 合并时的历史复核记录。下文“本轮”、六本默认 main、93 个代码格及链接检查数字均指当时版本；当前阶段 5 新增 05 并修改 08，实际分支与新验收见[阶段 5 计划](stage_5_development_plan.md)和[Notebook 导航](../notebooks/README.md)，不将旧证据覆盖新版本。

当前发布说明：阶段5—7已陆续合入main，01—08及总工作台共九本入口已统一为main；阶段7联合冻结/测试实现见[阶段7计划](stage_7_development_plan.md)。下文“仍待实现”等状态保留为阶段E合并时的历史事实。真实云端实验 `stock-ranking-02` 已完成，见[结果索引](../results/stock-ranking-02/README.md)；本地独立重训证据尚未提供。

复核基线：`d84142b`。本页记录修订要求和实际证据，不代替测试报告。代码修订、定向测试、完整离线检查、Notebook 执行、技术审查和发布版本分别登记，汇总见[开发记录](experiment_log.md)。E 已完成技术审查并合入 main，当时六本 Notebook 入口同步为 main；尚未运行真实行情训练或解封测试。

这些记录支持课程项目的技术正确性和可复现性；模拟诊断、工程通过数及教学图表不能替代正式市场实验和课程结果分析。

详细设计见[阶段 E 展开计划](stage_e_development_plan.md)，研究约束见[扩展协议](powell_prediction_posttraining_research_plan.md)，操作契约见[工程指南](posttraining_guide.md)，原理、反例和练习见[第 14 章](learning/14_powell_posttraining.md)。四类交付均须覆盖受影响部分，不能以一张检查表替代讲义或教学实验。

## 1. 八项问题的复验标准

以下行为已纳入本轮修订和定向检查，已执行的专项与教学证据见第 5 节；最终全量 pytest 和对应提交远程 CI 单独核对，不预填总数。

| 编号 | 问题与必须保持的行为 | 可复核证据 | 状态登记边界 |
| --- | --- | --- | --- |
| E-R1 | 恢复时不能把另一折/另一角色的 A 参考或 C-SUP 复制进当前折；保存的参数、列数及版本一致仍不足以证明来源一致 | 当前 split、fold/role、A 原始行和实际监督行、内部训练/验证输入指纹、固定 A 变换及 d0；核验不重新 fit；串折交换必须拒绝 | 修复落盘与拒绝测试分别核对 |
| E-R2 | 标准数据→审计→面板链保留 synthetic 来源，教学模式不能靠手工补标记才能运行，也不能把真实来源重标为合成 | 来源清单到面板清单的布尔标记与哈希关联；真实/混合来源不能进入缩减教学入口 | 合成来源不是研究成绩；不由名字猜用途 |
| E-R3 | 消融的训练执行完成不等于排序评价有效；常数预测、无可评价周或部分无效周必须保留 | 独立训练状态、评价状态、各周无效原因/数量；完整预定种子及端点；不删坏周改善均值 | 无效评价可作为被观察结果报告，但不能展示为有效分数或零 IC |
| E-R4 | 中断、状态发布失败和恢复的物理成本不能被抹去；全局已知状态必须涵盖所有账本 | 已提交逻辑步、实际已知 reward/pair 调用、未知尾部、验证/诊断事件、恢复 attempt；核心和消融预算须绑定各自 checkpoint | 未知不是零；能恢复轨迹不等于能还原所有实耗 |
| E-R5 | SPSA 两侧扰动奖励平均不冒充当前 theta 的目标值 | 扰动观测字段与当前策略固定探针字段分开；公式、图例、单位一致；探针 RNG 独立计费 | 不以一条误标的下降/上升曲线宣称优化成功 |
| E-R6 | 标签置乱诊断必须真正重新初始化并训练，而不是只打乱固定预测的评价标签 | 完整 A+B 各训练周内重排标签，原 V 不变；原标签/置乱两条件、多种子、线性/非线性/关系变化场景；训练和控制组都留档 | 全部属于模拟诊断；不选最好 seed，不要求每次恰好得到零 IC |
| E-R7 | 可比的优化机制图使用固定 B 探针；资源报告覆盖峰值内存、阶段耗时和跨恢复累计 | 固定周/股票集合、均值 IC、评分标准差、KL、theta 漂移、带噪声探针 reward；峰值测量范围、分段时间、已知累计与未知中断尾部 | 进程历史峰值不等于单曲线增量；教学耗时不是正式实验已测时间 |
| E-R8 | A 和 C-SUP 的内部八 lambda 选择也要有逐行时间证据，不能只有外层 membership | 两套内部训练/验证 membership、每周唯一与一致时点、共同评价周、候选状态及输入指纹；按入场时点归属而非信号年份粗切 | 内部变换、全 A 重拟合与 C-SUP 冻结 A 变换的职责不同 |

## 2. 另外四项口径核对

1. **C-SUP 跨界标签。** 某标签在 A 年末入场、B 年初退出，在 A/B 分界尚未成熟，不能进入 A 初始化；到 V 起点已经严格成熟，可以进入 C-SUP 的完整历史重拟合。最终 A/B 的截止则是预定测试起点。不能写成在 A/B 分界已经成熟。
2. **Gaussian 动作的范围。** 三种优化方法都抽取 8 个完整 B 周，但只有 E-PG 与 E-SPSA 采样 Gaussian 动作。C-RANK 用确定性成对损失，C-FROZEN/C-SUP 不执行奖励后训练。KL 的分布解释不意味着每一组都要采样。
3. **排序与误差单位。** Rank IC 取 `score_norm`；MSE/MAE 取 `y_pred_return`。排序路径不能先计算一个错误单位的 MSE 再覆盖，因为中间计算也可能溢出。有限精度下收益值可能因共同大截距发生并列，故不能未经检查就用其代替归一化排序分数。
4. **Notebook 与运行源码版本一致。** 开发期总工作台新增 `snapshot_provenance` 时，当时的 main 尚无该接口；新版 Notebook 若仍克隆旧 main，会在冷启动中失败。因此开发复核时总工作台和 08 本曾共同指向 `feat/powell-extension`。阶段 E 发布时，工程、来源接口和两本入口一起同步回 main，当前六本的默认 ref 与 Colab 链接统一为 main。已有 checkout 不自动更新，仍须核对实际 commit/`EXPECTED_COMMIT`；历史日志保留当时分支。

## 3. 静态与运行验收的次序

本轮源码/测试定位（存在文件不等于本轮测试已通过）：

| 范围 | 实现 | 定向检查入口 |
| --- | --- | --- |
| 来源与分类 | [data.py](../src/stockrank/data.py)、[panel.py](../src/stockrank/panel.py)、[artifacts.py](../src/stockrank/posttraining/artifacts.py) | [test_data.py](../tests/test_data.py)、[test_panel_provenance.py](../tests/test_panel_provenance.py) |
| 参考与内部会员表 | [initialization.py](../src/stockrank/posttraining/initialization.py)、[splits.py](../src/stockrank/posttraining/splits.py) | [test_initialization.py](../tests/posttraining/test_initialization.py) |
| 探针、SPSA 与发布/恢复 | [trainer.py](../src/stockrank/posttraining/trainer.py)、[spsa.py](../src/stockrank/posttraining/spsa.py) | [test_trainer.py](../tests/posttraining/test_trainer.py)、[test_review_accounting.py](../tests/posttraining/test_review_accounting.py) |
| 评价状态、全局成本与资源 | [runner.py](../src/stockrank/posttraining/runner.py)、[measurement.py](../src/stockrank/posttraining/measurement.py) | [test_runner.py](../tests/posttraining/test_runner.py)、[test_runner_interruptions.py](../tests/posttraining/test_runner_interruptions.py) |
| 完整标签置乱重训 | [diagnostics.py](../src/stockrank/posttraining/diagnostics.py) | [test_diagnostics.py](../tests/posttraining/test_diagnostics.py) |
| 单位与 Notebook 核验 | [metrics.py](../src/stockrank/metrics.py)、[stage_e.py](../notebooks/lessons/stage_e.py) | [test_stage_e_lessons.py](../tests/test_stage_e_lessons.py)、18 步独立内核执行及图/ZIP 检查 |

1. 核对源码的公开 API、配置来源、CLI 名称、产物目录与文档逐项一致；未实现的阶段 5—7 接口明确标注未来状态。
2. 对每项问题运行最小有意义的定向检查，保留故障条件和拒绝原因；不要只对正常路径返回值断言成功。
3. 在固定合成输入上核对核心网格、控制组、消融、来源绑定、恢复、模型包、预测包及诊断包；失败/中断包也有诚实可读的状态。
4. 检查 18 步 Notebook 的图题、公式、统计口径与实际输出，不用手写成功记录冒充训练；顺序执行与单步机制核验分别保留证据。
5. 全仓检查文档相对链接、当前状态和计划入口。GitHub 下载链接的查询参数不属于本地文件名；代码块中的示例路径按其标注的工作目录判断。
6. 根 README、学习索引、Notebook 导航、研究/实施/阶段计划与四类 E 交付逐项复查，更新受影响内容并记录无需改动的理由。历史提交版 proposal、旧 PDF 和有日期的既往实验记录不机械追改。

文档影响已按当前接口补充：README/导航和阶段计划反映九个入口、六本已执行证据及分层验收状态；第 2、3、4、5、6、7、9、12、14 章分别修订来源、实现状态、NumPy 后端、排序/误差单位、恢复、Gaussian 范围、工作台边界、学习衔接和深层推导；工程指南与研究协议解释完整重训诊断及资源/失败语义。四类阶段交付与先离线检查、后真实研究的顺序保持不变；Notebook 按输入、实验/核验、输出核对，知识讲义保留原有深度。第 1、8、10、11、13 章及来源索引已复查，本轮没有改变其工程原理/既定主线接口或新增教材核验；保留原文并由 E 讲义提供新增知识，不机械改写历史。

完整正式研究预算保持原登记：144 条核心曲线、576 个登记节点、18 条消融、三种优化方法各五个最终种子，以及完整五组对照。新增明确化的机制诊断独立记账，不从核心预算中扣除；缩减教学模式不能代替正式研究。任何性能优化都须保持这些身份、算法语义、失败披露和恢复要求。

## 4. 本轮交付仍不能宣称的结果

- 合成检查不能证明真实股票预测有效，也不能替代真实开发实验和最终留出评价。
- 本地/云端 Notebook 内核顺序执行不能替代 Colab 网页私库授权、Drive 挂载或浏览器下载实测。
- E 的最终 A/B 包和开发选择不构成主线与 E 的联合协议冻结；阶段 7 的统一测试门控仍待实现。
- 保存后恢复同一模型、恢复同一训练轨迹、在本机从头独立重训是不同证据，分别报告。
- 实现、检查、技术审查和发布版本分别记录，不由其中一项通过推断其他项已经完成。

## 5. 本轮已确证的专项证据

以下各项已有实际执行记录，包括主线/扩展定向检查及六本最终版 Notebook。最终全量 pytest 和新提交远程 CI 结果以[开发记录](experiment_log.md)及对应 commit 的 [GitHub Actions](https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/actions) 为准，本页不预填总数或提前宣称远程通过；人工审查与合并仍分别登记。

### 5.1 用旧代码实际生成包，再由新版只读复核

在 `/tmp` 临时目录使用旧提交 `d84142b` 的原代码，实际运行完整合成开发、最终拟合和预测流程，生成三类旧格式包。之后由新版代码独立复核这三类包，复核期间禁止 `Ridge.fit`、`FoldPreprocessor.fit` 及网络访问；三类核验均通过。

该证据说明本轮新版能够按旧包保留的来源及旧 schema 语义，只读检查这组实际生成的历史产物，没有重新拟合预处理或模型。它不支持用新版继续旧 v1 的训练轨迹，不把旧 SPSA 扰动日志改称当前策略目标，也不等同于所有潜在历史环境和包都已验证兼容。

### 5.2 三场景、三种子、完整五组的合成诊断

完整诊断 CLI 的教学预算运行已完成 **90/90 条记录**：三种场景、原标签/完整 A+B 周内置乱两条件、三个固定 seeds、五组，共 **54 条优化曲线和 36 个确定性控制记录**。置乱条件实际重新初始化和训练，验证段 V 的标签保持不变。

| 已记录计算类别 | 次数 | 解释 |
| --- | ---: | --- |
| 随机方法训练 reward | 18,432 | 教学预算下 PG/SPSA 的实际训练调用；不冒充正式核心预算 |
| C-RANK 股票对计算 | 1,407,966 | 按实际活动股票和非并列标签累计，不能替换为虚构 reward 次数 |
| 固定 B 探针 IC | 3,888 | 54 条曲线各 72 次，独立于训练随机流与训练 reward |
| V 诊断 IC | 720 | 90 条记录各 8 个验证周，独立列账 |
| 初始化内部验证 IC | 2,304 | A 与 C-SUP 的内部选择另计，不藏进训练 reward |

本次包的 `all_calls_known=true`；初始化的 Ridge 拟合及其他资源仍查看包内各自账本，不能将上表某一项称为全部计算成本。示例汇总中，线性场景 PG 的平均 IC 从原标签约 **0.93055** 降至完整置乱重训约 **0.10688**；关系变化场景 PG 约 **−0.52576**。完整场景、方法和种子明细均保留，不能只报告这些例子。

这些数值只说明已知关系与置乱条件经过了实际合成训练/评价流程。有限置乱后的 IC 不必恰好为零，关系变化下也可能出现明显负相关；结果用于检查和解释学习路径，不构成市场预测能力、普遍改进或真实股票收益的证据。它们不产生正式研究选择，不改变核心 144 曲线、18 消融及最终种子预算，也没有访问封存测试。

### 5.3 六本 Notebook 的分支与直达入口

| Notebook | 当前默认 `REPO_REF` 与 Colab 分支 | 生命周期依据 |
| --- | --- | --- |
| [01_data_and_features.ipynb](../notebooks/01_data_and_features.ipynb) | `main` | 阶段 1 已合并 |
| [02_splits_preprocessing.ipynb](../notebooks/02_splits_preprocessing.ipynb) | `main` | 阶段 2 已合并 |
| [03_models_validation.ipynb](../notebooks/03_models_validation.ipynb) | `main` | 阶段 3 已合并 |
| [04_final_fit_persistence.ipynb](../notebooks/04_final_fit_persistence.ipynb) | `main` | 阶段 4 已合入 main |
| [08_powell_extension.ipynb](../notebooks/08_powell_extension.ipynb) | `main` | 阶段 E 已完成技术审查，合并时同步入口 |
| [colab_workflow.ipynb](../notebooks/colab_workflow.ipynb) | `main` | 来源接口随 E 进入主干，入口同步同一版本 |

当前直达链接统一见 [Notebook 导航](../notebooks/README.md)。本轮核对实际参数单元、根 README、Notebook 导航、学习入口、第 9 章、实施及研究/阶段计划；静态链接/默认值一致仅证明入口指向正确，不等同于 Colab 登录、Drive 或浏览器下载已实机验证。冷克隆契约测试与六本完整顺序执行证据见下节；真实 Colab 浏览器交互仍未以此替代。

本轮合并入口静态复核已实际读取六本参数单元，确认默认值全部为 main；当前文档中的 9 个本仓库 Colab 直达链接全部匹配。全仓 34 份 Markdown 与 6 本 Notebook 共 614 个本地文件链接及 14 个章节锚点没有缺失，`git diff --check` 通过；历史实验日志中的当时分支保留，不纳入当前入口替换。

### 5.4 六本最终版全部顺序执行通过

本轮六本 Notebook 均在独立内核实际顺序执行，合计 **93 个代码格**。源码 Notebook 继续保持空输出，执行副本与产物在忽略目录/临时工作区保留；下表统计执行证据，不是正式研究样本量或全量测试数量。

| 最终版范围 | 实际执行与产物证据 | 结论边界 |
| --- | --- | --- |
| 01—04 四本专项 | 56 个代码格通过，630 项产物哈希核验通过 | 合成机制/工程流程；01—04 默认入口仍为 main |
| 08 阶段 E | 21 个代码格、18 步通过；19 张 PNG＋19 份图表 PDF 视觉检查通过；ZIP 342 成员，其中 341 项文件 SHA-256 及 CRC 通过 | 固定 B 探针、重训负例、恢复与导出实际执行；未运行真实行情 |
| 总工作台 | 16 个代码格通过；50 股、20,850 行、417 周；工程 ZIP 366 成员/351 项哈希，EDA ZIP 10 成员/9 项哈希，CRC 通过 | 新分支参数和来源链实际贯通；默认不启动模型训练 |

08 的单线性场景诊断实际使用三 seeds、两条件，完成 108 次 Ridge 拟合、六条 PG 曲线共 48 步及 3,072 次训练 reward；它是完整三场景诊断的教学子集。训练恢复核对参数/RNG 精确一致，独立新进程加载预测误差为 0。总工作台四幅 EDA 图经视觉核对，与前次相同计算的文件哈希一致；08 的同一 seed 在不同方法图中使用同一颜色，图例不把换色暗示为换种子。

这些证据在本地已有 checkout 上执行；首次克隆参数另由下述契约测试覆盖。真实 Colab 私库授权、Drive 挂载和浏览器下载仍未实机核验；六本通过不替代最终全量 pytest、对应提交远程 CI、技术审查、真实研究或独立本地重训。

### 5.5 附带问题、修订行为与已执行检查

| 发现的问题 | 修订行为 | 本轮已执行证据 |
| --- | --- | --- |
| 主线数值输入隐式转换可能丢掉复数虚部，或把布尔特征/标签当作数值 | 面板/数值入口拒绝复数和布尔输入，合法实数继续处理；不通过 `astype(float)` 静默修正 | 主线定向拒绝与正常路径检查通过 |
| 自定义 fetcher、混合 backend 或来源缺失被误称市场数据 | 保存 acquisition backend；未确认 custom/mixed/unknown 不进入新研究/教学，来源清单沿输入链传递；完整合成复用保留类别，部分合成不借网络补齐 | 来源传播、旧快照证据、unknown 拒绝及标准工作台合成链检查通过 |
| 已有 checkout 掩盖开发期首次克隆旧 main 缺新接口 | 开发复核时总台与 08 使用开发分支；阶段 E 发布时与工程一起同步回 main，实际参数和 clone 函数始终须同版 | 开发期模拟 token/git 的冷克隆契约测试通过，确认 `clone --branch` 且凭据不进入命令；合并入口另核对六本默认 main 与当前 Colab 链接，不改写旧运行分支 |
| 不同方法绘图给同一 seed 换颜色，难以逐 seed 对照 | 跨方法固定 seed—颜色映射，仍独立展示全部种子结果 | 最终版 08 顺跑及 19 对图表视觉检查通过 |
| 教学后续单元中断可能重复执行已完成训练，诊断只缓存摘要不能继续审计 | 同会话保留并核验完整训练/诊断包，复用已完成项、中断接续缺失工作，失败 seed 留档；源码/输入不一致时拒绝误复用 | 教学缓存/中断、诊断完整包复用及 sidecar 恢复检查通过；完整顺跑与 ZIP 带出相应证据 |
| 新版核验过严使实际旧包无法只读审计，或把只读兼容误当训练恢复 | 按保留来源与旧 schema 回放；当前 v2 才能按严格源码/环境约束继续，新旧语义分别解释 | d84142b 原代码生成的开发/最终/预测三类旧包全部通过禁 fit/禁网络的新进程只读核验；来源变化拒绝继续训练等定向检查通过 |

诊断专项还核对了 V 内容变化后重算哈希的篡改、缺 seed、失败 seed 保留和中断侧记录恢复；不因包文件存在就接受不完整证据。上述附带修订未改变主线 192 次开发拟合、六最终规格或 E 的正式预算。各项测试、Notebook 和产物证据分别保留实际工作树/源码哈希；最终提交编号、完整 pytest 总数及远程 CI 状态由开发记录与对应提交 Actions 补充，不能沿用旧提交的通过数。


### 5.6 GitHub Actions 执行环境

提交 `eb034c8` 的全量 CI 通过，GitHub 同时提示旧版 checkout 和 setup-python 声明了已弃用的 Node.js 20。工作流的这两个准备步骤已更新至使用 Node.js 24 的官方 v6。Python 模型环境仍按 3.12 和原 uv 锁文件安装。此项对应的实际验收是最终分支提交上完成 checkout、解释器准备、离线测试、独立合成机制检查及打包。[CI 工作流](../.github/workflows/tests.yml)
