# 复现

本页统一提供环境安装、输入校验、公开模型集成推理、测试和代码地图。完整且唯一的权威流程见
审稿包根目录中的 `REPRODUCTION.md`。

## 在浏览器中运行

[打开浏览器本地 Demo](../local-demo.md){ .md-button .md-button--primary }

无需安装 Python。预测使用浏览者电脑的 CPU，CSV 留在本机。原 HF 云端体验已停用。

## 可选：本机 Python 界面

```bash
cd /path/to/review-package
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-demo.txt
python demo/app.py
```

应用会读取并校验 `demo/checkpoints/` 中的五个模型，在 CPU 上加载模型和冻结训练先验，
并自动预览合成样例。模型加载无需外部账号或网络下载。
`WLCR_SEA_CHECKPOINT_DIR` 可用于指定包含已校验副本的其他目录。

## 输入格式 { #input-format }

Demo 只接收同一个小区连续 336 小时的数据。必须使用以下表头：

```text
时间,小区名称,小区上行平均激活用户数,小区下行平均激活用户数,下行平均使用的PRB个数,上行平均使用的PRB个数
```

| 字段 | 规则 |
| --- | --- |
| `时间` | `YYYY/MM/DD HH:MM`，严格按小时递增 |
| `小区名称` | 336 行使用同一个非空值 |
| 四项指标 | 有限非负数、`NIL` 或空白 |
| 编码 | UTF-8 或带 BOM 的 UTF-8 |
| 本地 CSV | 不超过 5 MB，在本机处理 |

预测从最后一行的下一小时开始，覆盖未来 24 小时。`NIL` 和空白表示缺失观测；掩码会
阻止占位值进入专家汇总。

[查看合成请求](../assets/local-demo/sample.csv){ .md-button }

## 研究数据集

研究流程使用[华为官方托管的线上阶段数据压缩包](https://res-static.hc-cdn.cn/cloudbu-site/china/zh-cn/wuxian-gaoxiao2026/1780886490950118786.zip)
中的 `线上阶段数据集/AI数据集/train_data.csv`。请将它解压到
`data/train_data.csv`。

| 文件 | SHA-256 |
| --- | --- |
| 来源 ZIP | `17d87ae40a9ddfd263ea60cba7f2a4ff05037b92cebdd37f9bb89a6c9e3094bf` |
| 解压后的 `train_data.csv` | `d274407a3db51ba4871851ab447bcc75202bb567337464d85ea280662f3bf1da` |

压缩包未附单独的数据许可文件。本项目不重新分发该数据；Apache-2.0 只覆盖本仓库代码，
不授予数据使用权。使用前请遵守来源方适用条款。完整下载、校验和解压命令见
审稿包中的 `REPRODUCTION.md`。

## 模型资源

审稿包包含种子 42–46 的五个检查点。每个文件保存所选配置和轮次、冻结的
`(24, 4)` 训练先验以及 CPU `state_dict`。集成规则是在原始流量空间对五个
预测执行算术平均。检查点文件名保留论文内部编号 `A6_mixed_aug`，用于精确追溯；网站
其他位置统一称为 **WLCR-SEA 五模型集成**。

[查看固定版本模型权重](../assets/local-demo/model.json){ .md-button }
[打开浏览器本地 Demo](../local-demo.md){ .md-button .md-button--primary }

## 验证

```bash
PYTHONPATH=. python -m unittest tests.test_wlcr_sea_model -v
PYTHONPATH=. python -m unittest tests.test_hf_space_demo -v
PYTHONPATH=. python -m unittest tests.test_request_locality_audit -v
```

Python 运行时一致性测试会通过核心模型路径独立计算固定样例，再将五成员的原始流量空间平均值与 Demo
运行时输出进行比较。

严格构建中英文网站：

```bash
python -m pip install -r requirements-docs.txt
mkdocs build --strict
```

## 完整研究流程

Git 不保存研究数据。请将校验后的数据放到 `data/train_data.csv`，安装
`requirements.txt`，并把新结果写入 `artifacts/reproduction/`。完整五种子训练需要
GPU。权威指南列出了主模型训练、基线、缺失、请求内计算、小区不重叠、可审计性和延迟
各阶段的准确命令。

完整命令见审稿包根目录中的 `REPRODUCTION.md`。

## 代码地图 { #code-map }

| 路径 | 职责 |
| --- | --- |
| `experiments/wlcr_sea_model.py` | 季节专家、掩码、Entmax 路由、有界残差、损失和指标 |
| `experiments/missingness_protocol.py` | 可重复的遥测缺失模式 |
| `experiments/train_wlcr_sea.py` | 多种子训练、模型选择、评估和检查点结构 |
| `experiments/train_neural_baselines.py` | DLinear、PatchTST 和 GRU-D 对照 |
| `experiments/audit_method_evidence.py` | 请求内计算、掩码、删除和边界审计 |
| `experiments/serving_audit_record.py` | 单请求五成员审计记录序列化与校验 |
| `experiments/benchmark_end_to_end_latency.py` | 匹配 CPU 延迟和模型资源大小 |
| `experiments/benchmark_parallel_audit_latency.py` | 含完整审计记录编码的并行 CPU 推理延迟 |
| `experiments/benchmark_gpu_audit_latency.py` | 含审计记录编码的单 GPU 与多 GPU 推理延迟 |
| `experiments/cache_downstream_predictions.py` | 下游 PRB 规划评估的冻结预测缓存 |
| `experiments/analyze_downstream_prb.py` | 缺失场景下的下游逐日恒定 PRB 规划代价评估 |
| `experiments/analyze_clean_metric_intervals.py` | 清洁输入指标的小区聚类自助置信区间分析 |
| `experiments/evaluate_rebuttal_controls.py` | 按 WAPE 重选的 DLinear、PatchTST 与静态路由对照 |
| `experiments/evaluate_rebuttal_grud.py` | 按 WAPE 重选的 GRU-D 对照与下游 PRB 代价评估 |
| `experiments/evaluate_rebuttal_cell_disjoint_loss.py` | 50% 严重缺失下的五折小区不重叠泛化评估 |
| `experiments/evaluate_rebuttal_nonmidnight.py` | 非零点（12:00 与 18:00）起报的直接迁移与同起点重训评估 |
| `Model/traffic_window_forecasting.py` | 六列 CSV 解析和请求窗口校验 |
| `demo/model_loader.py` | 包内模型读取、完整性检查和一次性 CPU 加载 |
| `demo/runtime.py` | 五成员推理、图片、表格、CSV 与 JSON 导出 |
| `tests/test_hf_space_demo.py` | 公开检查点和本机 Python 一致性检查 |

生成模型、NumPy 文件、日志和结果目录均不进入版本化源码。公开流程不包含也不构建未发表
论文正文。
