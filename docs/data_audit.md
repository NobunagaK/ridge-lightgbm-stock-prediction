# 数据审计：正式股票池与开发面板

**归档可用性说明（2026-11-25）。** 下文保留各次历史审计的原日期、数字和结论；它们不表示原行情文件仍在当前机器。当前工作区尚未恢复 2015 年选池快照、50 股开发快照和原面板。复现前按 [panel_audit.json](panel_audit.json) 的登记哈希恢复并核验；原归档不可得时，另建开发数据版本并重做开发选择，见[恢复与新版本步骤](learning/02_data_and_cleaning.md#29-恢复旧快照与建立新数据版本)。本说明不改写下面的原审计记录。

## 2026-11-13（UTC）：本阶段结果

本轮完成正式股票池、2015—2023 年开发快照与周度特征/标签面板，只进行了数据工程和离线正确性检查，没有训练模型或生成策略成绩。机器可读摘要见 [panel_audit.json](panel_audit.json)。下文原有 2020 年小样本审计作为历史记录保留。

| 产物 | 固定标识 | 结果 |
| --- | --- | --- |
| 候选源 | `datasets/s-and-p-500-companies`，commit `05c998c3e714b8dc9b621239bbdef92bccefc376` | 503 个证券、500 个 CIK；原始 Git blob 与取得内容一致 |
| 2015 年筛选快照 | `20261113T211424457755Z-9e74adeb` | 464 个证券有历史，共 115,863 行；39 个当前证券的供应商上市起点晚于 2015 年 |
| 冻结股票池 | `configs/universe.csv` | 50 个发行人；只使用 2015 年有效日、预热和流动性 |
| 开发行情快照 | `20261113T212108050995Z-cac9ea5d` | 50 × 2,264 = 113,200 行，自动审计通过 |
| 周度面板 | `20261113T212250221441Z-de7655c4` | 417 周 × 50 股 = 20,850 行，15 个特征 |

候选来源于当前 S&P 500 名单，版本日期为 2026-11-05，取得时间及许可见 [candidate_source.json](../configs/candidate_source.json)。原始 CSV SHA-256 为 `5307d7ebfe868913b59c53463993b4ce4544a9bd031cf9d4fe4f093d743c4995`；规范化只保留证券身份，不使用当前行业、指数加入日期筛选历史股票。原代码、Yahoo 点号/连字符映射和 CIK 已留档；没有可靠的带有效日期证券主表或退市回报库，不能声称重建了历史成员。

### 资格筛选与失败分类

筛选结果为：50 股入选、405 股流动性排名不足、2 个较低流动性的同发行人类别排除、7 股有效记录不足 200 天（其中 2 股也无法形成完整预热窗口）、39 股供应商上市起点晚于 2015 年。完整逐证券原因见 [universe_selection.csv](../configs/universe_selection.csv)。同发行人先比较流动性，平局按 ticker 排序；年内至少一个完整 61 会话窗口能计算全部 15 个特征即可，不用未来完整度筛选。

筛选下载原始状态仍为 `download_or_audit_failed`：39 个无 2015 年历史的请求返回空结果，未把原下载状态篡改为成功。冻结入口逐一确认这些记录的 `instrumentType=EQUITY`、`currency=USD` 与晚于 2015 年的 `firstTradeDate`，没有未解决的传输失败。7 个部分年度记录的缺失被保留。开发期 50 股全部成功，且没有缺失会话、重复日期、异常 OHLC、无效价格/成交量或超过 50% 的单日调整后收盘跳变；这些事后完整度统计没有参与选股，也没有用于替换股票。

### 量价单位核对及限度

Yahoo 的 [Adjusted close 说明](https://help.yahoo.com/kb/SLN28256.html)区分公司行动调整；yfinance 协作者在 [#2929](https://github.com/ranaroussi/yfinance/issues/2929)解释返回数据通常已做拆股调整，`auto_adjust` 主要处理股息。官方 [Price Repair 文档](https://ranaroussi.github.io/yfinance/advanced/price_repair.html)及锁定版本的 `_fix_bad_stock_splits` 同时讨论价格与成交量的反向缩放，也说明供应商可能漏调或错调。因此本项目按供应商的拆股相容量价单位使用 `Close × Volume`，不使用股息调整后的 `Adj Close × Volume`，不对成交量再乘股息因子。

实际逐字段核对全部成功返回的 2015 年和开发期数据：OHLC、Volume、Adj Close 与保留的 chart JSON 在 `1e-12` 绝对/相对容差内一致，共核对 229,063 行，没有差异；派生调整仅应用一次。2015 年候选共记录 23 个拆股/供应商等价公司行动事件，开发期 50 股共 15 个。例如 NFLX 2015-07-15 的 7:1 事件前后 Close 为 10.0371、9.8130，Volume 为 197,365,000、308,986,000；AMZN 2022-06-06 的 20:1 事件前后 Close 为 122.3500、124.7900，Volume 为 97,604,000、135,269,000。量价未出现机械地再次应用拆股比例的断层。

这些证据确认实现遵守供应商口径及快照内部一致性，不能独立证明每个历史成交金额都等于交易所原始记录。公司行动调整和供应商修订仍具有回顾性，当前候选仍有生存者偏差；保留这些限制，不将自动审计通过包装成独立历史数据库认证。

### 面板与完整性

面板从 2015-12-31 的信号（2016-01-04 入场）开始，到 2023-12-22 的信号结束。20,850 行信号资格均合格，每周均有 50 股，低于 40 股门槛的周数为 0。最后一周 50 个标签计划在 2024-01-02 成熟，但测试期价格没有获取，标签为空、原因 `exit_outside_development`；其余 20,800 个标签可用。此处“可用”不表示任意训练截止时都已成熟，后续分区仍必须过滤。

快照和面板哈希检查通过；最终代码重算 2015 年筛选，名单及逐证券筛选表逐字节一致。原始响应、行情、面板和逐事件核对细节留在忽略的 `data/`，只提交来源、冻结配置和审计摘要。本轮 yfinance 时区发现取得了 500 条 2026-11-13 辅助单日记录，未进入研究计算；没有取得本项目 2024—2025 年历史序列。接触边界见 [holdout_access_log.md](holdout_access_log.md)。

## 历史记录：小样本数据可行性

**第一步的数据获取与审计已完成。** 网络规则生效后，相同配置的两次真实下载均成功；AAPL、MSFT、TSLA 各获得 2020-01-02 至 2020-12-31 的 253 个交易日，共 759 行。缺失交易日、重复日期、异常 OHLC 顺序、非正价格、无效成交量及超过 50% 的单日调整后收盘收益均为 0。

这仅证明三只股票、一个年度的数据获取可行，不代表正式 50 股/2015–2025 样本已准备好。

## 固定快照与复跑证据

- 主快照：`data/snapshots/20261112T052523414952Z-d2f3b9c4`
- 复跑快照：`data/snapshots/20261112T052715579844Z-12a50b99`
- 本地核对记录：`data/validation/20261112T052523414952Z-d2f3b9c4.json`
- 两次下载分别存储，旧失败快照及成功快照均未被覆盖；原始数据仍被 Git 忽略。
- 逐列核对 chart JSON 和 yfinance 表，确认 2020 年 OHLCV、Adj Close、分红和拆股字段一致。派生表按 `Adj Close / Close` 调整开盘和收盘，成交量保持原值。
- 快照文件 SHA-256 校验通过，27 项离线测试通过。

**跨请求逐位一致检查未通过。** 两次请求的 OHLC、成交量、分红、拆股字段完全相同；AAPL/MSFT 的 `Adj Close` 存在下表差异。差异在 Yahoo 原始响应中已经存在，不能归因于本地计算，也不能把再次下载视为逐位复现。仅凭这两次请求不能确定供应商内部差异机制。

| 股票 | Adj Close 变化行数 | 最大绝对差（美元） | 最大相对差 |
| --- | ---: | ---: | ---: |
| AAPL | 206 | 4.577636719e-05 | 6.5880804e-07 |
| MSFT | 215 | 9.155273438e-05 | 5.1075797e-07 |
| TSLA | 0 | 0 | 0 |

后续引用主快照。不要拼接两次快照或通过额外四舍五入掩盖差异；数据未来修订时生成新版本并记录原因。

## 公司行动核对与边界

- AAPL 在 2020-08-31 的拆股比例为 4:1，TSLA 为 5:1；拆股日的调整后收盘收益分别约为 3.3912% 和 12.5689%，没有因再次应用拆股比例产生虚假的价格暴跌。
- AAPL 与 MSFT 各有四条分红记录；TSLA 该年无分红。检查 `a_previous / a_current ≈ 1 - dividend / previous_close`，AAPL/MSFT 最大绝对误差分别为 `2.34e-7`、`2.49e-7`，均小于核对容差 `1e-6`。
- Yahoo 返回的 Close 不能笼统称为“未复权价格”：在这些拆股场景中，它已具有拆股调整口径；不能再按 Stock Splits 除一次。分红金额也使用供应商的历史每股单位。
- 已确认程序没有给成交量乘以股息因子，且成交量逐项等于原始 chart 响应。仅凭这些检查不能独立证明所有年份的供应商量价单位均正确；正式流动性筛选前仍需核实口径。
- 本次属于供应商内部一致性核对，不是与独立交易所或发行人数据源的全面交叉验证。
- yfinance 时区发现附带获取了 2026-11-11 的单日 chart；它仅保存在原始记录中，未进入 2020 年表或研究计算。未请求 2024–2025 历史序列、构造测试标签或评价模型。
- 初次网络失败及本次复跑结果均保留；没有将失败记录改写为成功。

## 离线复核

在仓库根目录执行：

```bash
source .venv/bin/activate
python -m stockrank.cli verify-data --snapshot data/snapshots/20261112T052523414952Z-d2f3b9c4
```

下面是主快照原样保存的自动审计内容；其中公司行动检查仍保留其“供应商内部诊断”的解释边界。

---

# Data feasibility audit

Snapshot: `20261112T052523414952Z-d2f3b9c4`
Completed (UTC): 2026-11-12T05:25:25.861979+00:00
Status: **checks_passed**

This is a small feasibility sample, not the frozen 50-stock universe. No model, holdout metric, portfolio or selection experiment was run.

Request: 2020-01-01 through 2021-01-01 (exclusive), daily; auto_adjust=False, back_adjust=False, actions=True, repair=False, keepna=True.

| Ticker | Status | Rows | Valid quotes | First | Last | Missing sessions |
| --- | --- | ---: | ---: | --- | --- | ---: |
| AAPL | checks_passed | 253 | 253 | 2020-01-02 | 2020-12-31 | 0 |
| MSFT | checks_passed | 253 | 253 | 2020-01-02 | 2020-12-31 | 0 |
| TSLA | checks_passed | 253 | 253 | 2020-01-02 | 2020-12-31 | 0 |

## Issues and corporate actions

### AAPL

Automated field, session and quote checks passed.

| Session | Dividend | Split | Previous close | Close | Adjusted return | Previous volume | Volume |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-02-07 | 0.1925 | 0.0 | 81.30249786376953 | 80.00749969482422 | -0.01359268679171044 | 105425600.0 | 117684000.0 |
| 2020-05-08 | 0.205 | 0.0 | 75.93499755859375 | 77.53250122070312 | 0.023801472772884358 | 115215200.0 | 133838400.0 |
| 2020-08-07 | 0.205 | 0.0 | 113.90249633789062 | 111.11250305175781 | -0.022735880449508028 | 202428800.0 | 198045600.0 |
| 2020-08-31 | 0.0 | 4.0 | 124.80750274658203 | 129.0399932861328 | 0.03391209306074927 | 187630000.0 | 225702700.0 |
| 2020-11-06 | 0.205 | 0.0 | 119.02999877929688 | 118.69000244140625 | -0.0011361108105526485 | 126387100.0 | 114457900.0 |

### MSFT

Automated field, session and quote checks passed.

| Session | Dividend | Split | Previous close | Close | Adjusted return | Previous volume | Volume |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-02-19 | 0.51 | 0.0 | 187.22999572753906 | 187.27999877929688 | 0.0029991413995704708 | 27792200.0 | 29997500.0 |
| 2020-05-20 | 0.51 | 0.0 | 183.6300048828125 | 185.66000366210938 | 0.013870932155871207 | 26799100.0 | 31261300.0 |
| 2020-08-19 | 0.51 | 0.0 | 211.49000549316406 | 209.6999969482422 | -0.006066719080174865 | 21336200.0 | 27627600.0 |
| 2020-11-18 | 0.56 | 0.0 | 214.4600067138672 | 211.0800018310547 | -0.013183577201405838 | 24154100.0 | 28372800.0 |

### TSLA

Automated field, session and quote checks passed.

| Session | Dividend | Split | Previous close | Close | Adjusted return | Previous volume | Volume |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-08-31 | 0.0 | 5.0 | 147.55999755859375 | 166.10667419433594 | 0.1256890549105465 | 301218000.0 | 355123200.0 |

## Interpretation and remaining work

- Provider chart response bodies and unmodified yfinance tables are retained where returned. Cookie/crumb responses and HTTP authentication headers are not saved.
- Derived open/close use Adj Close / Close once; volume is unchanged. No missing prices are filled, no rows are silently removed, and no automatic repair is enabled.
- Corporate-action rows are diagnostics, not independent confirmation of vendor semantics. Verify split-compatible price/volume units before liquidity selection.
- Weekly 61-session feature eligibility, exclusions and the 40-stock threshold are not evaluated in this pilot; they belong to the panel stage.
- Current-candidate survivorship bias and non-point-in-time Yahoo adjustments remain limitations.
- Reuse this snapshot in later work; downloading again creates a different snapshot.
- manifest.json records versions, parameters, provenance, errors and SHA-256 file digests.
