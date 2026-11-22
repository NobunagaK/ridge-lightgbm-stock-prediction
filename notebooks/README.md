# 教学 Notebook 与项目工作台

这些 Notebook 用于逐步理解工程和算法。专项本使用虚构的小数据及已知答案，调用真实项目函数或明确标注的手算参考实现；它们不是新的正式研究方案，也不生成真实市场结论。所有图标注 `SYNTHETIC`，源码不保存执行输出。

| 入口 | 解决的问题 | 对应深入讲义 |
| --- | --- | --- |
| [01_data_and_features.ipynb](01_data_and_features.ipynb) | 一行原始行情怎样经过审计、调整、历史窗口和日历成为一个训练样本？ | [数据、特征与标签实验](../docs/learning/10_data_features_lab.md) |
| [02_splits_preprocessing.ipynb](02_splits_preprocessing.ipynb) | 某一训练截止点能看到什么？为什么阈值和标准化只能由训练行估计？ | [时间边界与预处理实验](../docs/learning/11_temporal_preprocessing_lab.md) |
| [03_models_validation.ipynb](03_models_validation.ipynb) | Ridge 如何收缩，树如何分裂，提升如何修正残差，如何选择一个固定候选？ | [模型与选择实验](../docs/learning/12_models_validation_lab.md) |
| [colab_workflow.ipynb](colab_workflow.ipynb) | 怎样在固定输入上贯通工程、检查产物并运行可选的合成完整验证？ | [总工作台操作](../docs/learning/09_colab_workflow.md) |

建议先逐段读和运行阶段 1、2、3 的专项本，再回到总工作台识别相同概念在完整流程中的位置。三个专项本均可独立启动，不必先运行另外两个或生成完整 50 股快照。学习记录中的代码版本和合成来源须保留。

## 在 Colab 或本地打开

- [Colab：阶段 1](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/temporal-splits-preprocessing/notebooks/01_data_and_features.ipynb)
- [Colab：阶段 2](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/temporal-splits-preprocessing/notebooks/02_splits_preprocessing.ipynb)
- [Colab：阶段 3](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/feat/temporal-splits-preprocessing/notebooks/03_models_validation.ipynb)

私有仓库的页面授权与运行时 clone 是两个环节。若 Colab 无法直接打开，可从 GitHub 下载 `.ipynb` 后上传 Colab；克隆时仍需要本仓库 `Contents: Read` 的只读 token。Notebook 隐藏输入 token，通过临时 `GIT_ASKPASS` 传递，不写入 URL、配置或输出。已有 checkout 可以通过 `REPO_PATH` 指定，也会自动从当前目录向上寻找；不会自动 pull、切换分支或覆盖本地修改。`EXPECTED_COMMIT` 可固定需要复核的完整 SHA。

当前四本 Notebook 的默认 ref 和这些链接均指向待复核的开发分支。用户明确通知合并时，须同时更新四个 `REPO_REF`、本页三个及根 README 的总工作台 Colab 链接、根 README 和第 9 章的当前分支说明，并确认 `main` 已包含对应文件后再考虑删除旧分支。历史实验记录中的分支名保留。

本地 Jupyter 使用项目 `.venv` **之外**的独立内核。共享启动代码检查解释器边界后，用 uv 0.13.6 和 `uv.lock` 建立项目 Python 3.12 环境；每个 `lab.run(...)` 在这个环境的独立子进程中计算。内核只负责控制、表格和 Matplotlib 绘图；首次克隆/安装可能联网，教学计算不请求行情。Colab 通常自带 Matplotlib，本地缺少时在独立内核运行 `%pip install matplotlib`，不加入工程依赖锁。

初次运行可从顶部逐段执行。每一小节先读“问题/预测”，再观察表图，最后解释和核对练习。整本“全部运行”只执行固定的小型合成教学步骤；阶段 3 会拟合合成 Ridge/树/LightGBM 例子，**不运行真实行情训练，也不自动执行完整 192 次搜索**。完整合成网格仍由总工作台的显式开关控制。

## 中间结果与下载

每次启动创建独立目录 `data/teaching_runs/<time>-<stage>-<id>/`，步骤重复执行会保留新的 JSON，而不是覆盖旧结果。图表同时保存 PNG/PDF；合成水印按实际轴标题、图例等内容的边界放在下方，留出 10 pt 间距。末尾 `lab.export(download=False)` 仅打包本次的步骤结果、图表、会话信息及文件哈希清单，不打包整个仓库、凭据、环境或缓存。

末格 `DOWNLOAD_ZIP = False` 默认只保存归档；在 Colab 改为 `True` 会通过 `google.colab.files.download` 请求浏览器下载，也可以直接调用 `lab.export(download=True)`。该选项只接受真正的布尔值，字符串 `"False"` 会在写归档前报错。非 Colab 或下载请求异常时，已生成的 ZIP 不丢失，仍返回路径并提示手动保存；请求成功也需确认浏览器实际落盘。Colab 不再显示无法可靠下载的绝对路径 `FileLink`，仍可从左侧文件列表保存。

本地使用显示的归档路径；Notebook 自身保存到 Drive 不等于保存运行产物，临时运行时结束前应另存 ZIP。产物含代码 commit、未提交修改标记、源码/依赖锁哈希、工程与绘图环境版本，方便定位差异；它们保存在 Git 忽略的数据目录。

## 共享代码与检查边界

- [_teaching_bootstrap.py](_teaching_bootstrap.py)：三个专项本相同的启动单元源文件，只包含仓库定位/安全克隆和共享环境调用；更改时同步三个 notebook，测试会核对一致性。
- [teaching.py](teaching.py)：共享的环境、调用、展示、保存与归档，不实现模型或特征算法。
- [lesson_runner.py](lesson_runner.py)：只接受阶段 1—3 的教学模块，在项目环境执行、拒绝教学步骤中的 Python socket 请求，并写入严格 JSON。
- [lessons/](lessons/)：各阶段独立合成实验。正式计算复用 `src/stockrank/`；手算参考明确注明适用条件，不冒充完整正式模型。

运行步骤中的检查只支持其所验证的机制、边界或接口；不证明股票预测有效。Notebook 顺序执行、离线测试、Colab 私库认证和浏览器下载分别记录证据，不能用其中一项通过代替其他项。合并仍等待用户与 Neon 复核及用户明确通知。

这里的 audit hook 拦截指定的 Python `socket.connect` / `socket.getaddrinfo` 事件，不是能限制任意原生库或外部子进程的网络沙箱。独立手算、NumPy 矩阵/SVD 和树/提升参考例子与正式项目接口分别注明，不能把全部课程计算都说成直接调用 `src/`。
