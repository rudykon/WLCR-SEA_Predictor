<p align="center">
  <img src="docs/assets/brand/logo-horizontal.svg" width="540" alt="WLCR-SEA Predictor 项目 Logo">
</p>

<p align="center">
  <strong>面向遥测缺失与低算力 CPU 服务的单小区可审计蜂窝流量预测器。</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="Apache 2.0 许可证"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.8%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.8+"></a>
</p>


<p align="center">
  <a href="docs/index.md">项目网站</a> ·
  <a href="docs/local-demo.md">本地 Demo</a> ·
  <a href="paper/main.pdf">匿名论文 PDF</a> ·
  <a href="MODEL_CARD.md">模型卡</a> ·
  <a href="demo/checkpoints/">固定权重</a> ·
  <a href="#研究数据集">数据集</a> ·
  <a href="README.md">English</a>
</p>

WLCR-SEA 读取单个小区过去 **336 小时 × 4 项流量指标**，预测未来
**24 小时 × 4 项指标**。推理无状态且严格限定在单次请求内：仅读取目标小区的数值与掩码、
冻结训练先验及共享参数，不查询邻近小区或历史请求缓存。公开 Demo 运行与论文完全一致的
五模型集成（总计 `148.8 KiB`）。

## 为什么使用 WLCR-SEA

- **单小区隔离**：打分器从不将小区 ID 作为特征或查表键，也不访问邻区流量、拓扑、元数据
  或请求缓存。在 256 次分层隔离测试中，改动其他所有请求后输出保持逐比特一致。
- **严重遥测缺失与起报时刻迁移**：八个可手算核验的季节专家（三类滞后、两个同小时中位数、
  限幅周趋势、窗口中位数及冻结训练先验）在缺失证据时被硬掩码置零。相对滞后索引还使冻结的
  午夜检查点可直接迁移至 12:00 与 18:00 起报时刻，而冻结神经基线会出现明显崩塌。
- **可回放逐成员审计记录**：每次响应可导出各成员的专家值、可用性、稀疏路由权重、有界修正、
  检查点哈希与边界检查。如同购物小票，记录可证明所记数值加总恰好等于预测值；若需直接核验
  14 天中位数等单个汇总专家，还需留存对应原始输入与掩码。路由权重刻画内部权重分配，不代表
  因果效应或经过校准的不确定性。

这是面向受限数据访问与缺失遥测的探索性研究实现，不是“完整历史下最准”的通用预测器，也不等同
于隐私保护系统。

## 方法

<p align="center">
  <a href="docs/images/paper_figure_framework.png">
    <img src="docs/images/paper_figure_framework.png" width="94%" alt="WLCR-SEA 架构：八个季节专家、严格可用性掩码、稀疏路由、有界残差、预测与审计记录">
  </a>
</p>

模型先在 `log1p` 空间基于 336 小时请求与各检查点的冻结 `(24, 4)` 训练先验构造八个具名季节专家；
再仅对可用专家集合执行带可靠度的 Entmax 1.5 稀疏路由，使不可用专家严格保持零权重；最后叠加
有界残差以维持可核验包络，五个成员在逆变换回原始流量空间并截断下界后逐元素平均。

完整专家定义、可用条件、公式与回放核验边界见[方法页面](docs/guide/method.md)。

## 证据

在单一匿名地区 736 个小区、527,760 条小时记录（727 个可评估小区；因 8 月 12–18 日评估周曾用于
研发迭代，精度结论均为**探索性**）上：

| 问题 | 报告结果 |
| --- | --- |
| 完整历史 | DLinear 的**四指标宏平均 WAPE** 最低（**0.1854** 对比 WLCR-SEA **0.1955**）；WLCR-SEA 与 73D LightGBM（0.1951）持平。 |
| 中度缺失（20–30%） | WLCR-SEA 与 DLinear-Aug、PatchTST-Aug 持平（原选模与对齐 WAPE 选模下 6/6 区间均跨零）；优于 GRU-D-Direct-Aug 与 Static-Aug。 |
| 严重缺失（50%，4 种模式） | 在原选模与统一 WAPE 选模下，WLCR-SEA 在与 DLinear-Aug、PatchTST-Aug、GRU-D-Direct-Aug 的 **12/12** 项四指标宏平均 WAPE 对比（**0.2196** 连续区块、**0.2460** 时间线尾部、**0.2172** 指标异步、**0.2169** MCAR）与 **18/18** 项 PRB 规划成本（$C_3, C_9$）对比中均显著胜出（对齐 WAPE 下 $C_3$ 降本 2.2–9.2%，$C_9$ 降本 7.4–24.8%）。 |
| 机制归因（Static-Aug） | 共享季节专家、硬掩码与缺失增强贡献了 50% 缺失四指标宏平均 WAPE 收益的 **87.5–99.8%**（四项严重缺失中有三项与 Static-Aug 跨零），而动态路由在完整与中度缺失日恢复 **0.0051–0.0071** 四指标宏平均 WAPE，并降低完整历史 $C_3$、50% 区块与 50% 异步下的规划成本。 |
| 未见小区与非午夜起报 | 五折小区不重叠重训（种子 42）在完整历史达 **0.1967** 四指标宏平均 WAPE，50% 缺失下赢得 **16/16** 项神经基线区间（先验权重 5.20–6.74%）。冻结午夜模型直接迁移至 **12:00 / 18:00** 起报时赢得 **30/30** 项主要神经基线对比（神经基线发生崩塌）；按起报重训赢得 **15/16** 项严重缺失神经对比。 |
| 可审计性 | 不可用专家权重为 **0**，越界次数为 **0**；删除最高权重专家带来的四指标宏平均 WAPE 增量接近随机删除的 6 倍（+0.00595 对比 +0.00104）；屏蔽单条异常上周 PRB 读数使五成员预测由 **9.738 降至 9.185 PRB**。 |
| 低算力 CPU 服务 | 五个检查点总计 **148.8 KiB**。在 **5 核通用 CPU** 上，batch=1 仅预测中位延迟 **8.827 ms**，含完整 JSON 审计编码 **26.089 ms**（平均 210.7 KiB）——快于单核 CPU（34.644 / 44.138 ms）与 **4 张 Tesla P40 GPU**（22.406 / 32.505 ms）。全量 736 小区每日推理仅需 **19.2 秒/天**（审计记录 **151.4 MiB/天**）。 |

完整表格、置信区间、图表与适用边界见[实验结果](docs/research/evidence.md)，或直接阅读双盲
[匿名论文 PDF](paper/main.pdf)。

## 运行

[浏览器本地 Demo](docs/local-demo.md)无需安装模型依赖；在本机启动网站的方法见 [REVIEW.md](REVIEW.md)。五个模型使用你的电脑算力运行，CSV 内容不会上传服务器。原 Hugging Face 云端体验已停用。

<details>
<summary>可选：在本机运行 Python 界面</summary>

```bash
cd /path/to/review-package
python -m pip install -r requirements-demo.txt
python demo/app.py
```

应用会读取并校验包内五个模型检查点，并自动预览一个 336 小时合成样例。点击
**运行预测**后才会生成可下载的预测 CSV 与带版本的审计 JSON。本机 Python 界面的
CSV 文件大小上限为 5 MB。

</details>

## 研究数据集

实验使用[华为官方托管的线上阶段数据压缩包](https://res-static.hc-cdn.cn/cloudbu-site/china/zh-cn/wuxian-gaoxiao2026/1780886490950118786.zip)
中的 `线上阶段数据集/AI数据集/train_data.csv`。请将该文件解压到
`data/train_data.csv`，并校验 SHA-256：
`d274407a3db51ba4871851ab447bcc75202bb567337464d85ea280662f3bf1da`。
来源压缩包未附单独的数据许可文件；本项目不重新分发该数据，Apache-2.0 代码许可证也不
授予数据使用权。使用前请遵守来源方适用条款。下载包哈希与完整命令见
[`REPRODUCTION.md`](REPRODUCTION.md#3-input-data)。

## 复现、引用与许可

- **复现**：按照 [`REPRODUCTION.md`](REPRODUCTION.md) 完成数据准备、环境安装、公开
  检查点校验、测试、训练、补充对照评估与证据生成。
- **引用：** 匿名审稿期间隐去作者信息；使用发布标识 `ensemble-v1` 和
  `demo/checkpoints/SHA256SUMS` 中的校验和。机器可读元数据见 [`CITATION.cff`](CITATION.cff)。
- **许可**：Apache License 2.0，详见 [`LICENSE`](LICENSE)。
