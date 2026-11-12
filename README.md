# ridge-lightgbm-stock-prediction
Stock return prediction and ranking with Ridge regression and LightGBM, using price-volume features, time-based validation, and transaction-cost-aware backtesting.

当前阶段：**工程骨架与小样本数据可行性验证**。已实现下载、快照、数据审计及交易日历/标签基础函数；尚未实现正式 50 股面板、15 个特征、模型搜索或回测。没有研究实验结果。

PR #1 交付这一阶段的基础代码、学习材料与 proposal。后续先完成本轮范围内全部代码和离线正确性测试，再在 Codex 云端运行完整训练流程，最后在本机使用同一代码、数据与配置重训复现。具体范围、训练顺序和待办见[实施路线](docs/implementation_roadmap.md)。

## 开发环境

使用 Python **3.12** 和 [uv](https://docs.astral.sh/uv/)（本次验证版本为 0.13.6）。在仓库根目录执行：

```bash
uv sync --frozen --system-certs
source .venv/bin/activate
python -m pytest -q
```

`pyproject.toml` 声明运行和开发依赖，`uv.lock` 锁定实际版本及包哈希。云环境如无法写入默认缓存目录，可设置 `UV_CACHE_DIR=/workspace/.cache/uv`。不要手动修改锁文件；依赖变化时使用 `uv lock`，随后重新验证。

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

本次核对的主快照为 `data/snapshots/20261112T052523414952Z-d2f3b9c4`。两次下载的 OHLC、成交量和公司行动字段完全一致，但 AAPL/MSFT 的 `Adj Close` 在原始 Yahoo 响应中已有微小差异（最大绝对差约 `9.16e-5` 美元）。**重新下载不等于复现**：后续工作复用固定快照，不覆盖、混合或四舍五入旧数据来消除差异。实际下载记录和公司行动核对见数据审计报告。

离线测试使用合成数据、不访问 Yahoo，也不读取测试期行情。当前 `exchange-calendars` 调用 pandas 时会发出未来 API 弃用提示；时区、节假日和提前收市测试已通过，提示未被隐藏。

详细进度见 [数据审计](docs/data_audit.md) 与 [开发记录](docs/experiment_log.md)。

## 研究文档与后续工作

- [实施路线与云端／本地训练顺序](docs/implementation_roadmap.md)：区分本 PR 交付、后续开发、已确定方案和备选研究思路。
- [从工程基础到完整复现：学习路线](docs/learning/README.md)：八章讲解原理、手算例子、代码入口与验证方法，明确已实现和待实现内容。
- [两本书与项目的对应关系](docs/learning/book_alignment.md) / [原书与源码索引](docs/learning/reference_index.md)：已核对 MLFT 第三版和 Powell 2022 的关键页，记录官方代码版本及迁移差异。
- [Powell 教材机制实验](docs/learning/08_book_labs.md)：可离线运行 SPSA、Gaussian 策略梯度与 KL 的独立 NumPy 核对。
- [模型实现方式与 Ridge 教学例子](docs/learning/04_models.md)：正式基线使用本地模型库，项目负责数据和实验流程。
- [项目开发约定](AGENTS.md)：每个阶段同步维护学习文档，关键逻辑注释保持简洁。
- [新版 proposal 源稿与中文说明](docs/proposal_bilingual.md) / [英文一页 PDF](docs/CS5487_Proposal.pdf)：Ridge/LightGBM 为主线，Powell 后训练为有条件的探索性扩展。
- [主研究开发计划](docs/research_development_plan.md)
- [Powell 后训练扩展计划](docs/powell_prediction_posttraining_research_plan.md)
- [测试集接触记录](docs/holdout_access_log.md)

下一阶段按 2015 年流动性确定正式股票池，核实量价口径并构建周度面板。`build-panel`、`validate`、`freeze`、`evaluate-test`、`build-report-assets` 尚未实现，不能当作现成命令运行。
