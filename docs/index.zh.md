---
hide:
  - toc
---

<section class="project-hero">
  <div class="project-copy">
    <h1>WLCR-SEA</h1>
    <p class="project-subtitle">面向遥测缺失与低算力 CPU 服务的单小区可审计预测器</p>
    <p class="project-lead">仅用单个小区过去 336 小时的历史与观测掩码预测未来 24 小时，无需跨小区查询。缺失的季节参考经硬掩码严格置零，每次响应导出可回放逐成员审计记录，五核通用 CPU 上含 JSON 审计的中位延迟仅 26.1 ms。</p>
    <div class="project-actions">
      <a class="md-button md-button--primary" href="local-demo/">本地运行 Demo</a>
      <a class="md-button" href="guide/method/">方法</a>
      <a class="md-button" href="research/evidence/">实验结果</a>
      <a class="md-button" href="../assets/local-demo/model.json" target="_blank" rel="noopener">模型权重</a>
    </div>
  </div>
  <div class="project-wordmark">
    <img class="wordmark-light" src="../assets/brand/logo.svg" alt="WLCR-SEA Predictor">
    <img class="wordmark-dark" src="../assets/brand/logo-dark.svg" alt="WLCR-SEA Predictor">
  </div>
</section>

## 研究设定与方法

<div class="setting-layout">
  <figure class="paper-figure">
    <a href="../images/paper_figure_framework.png" target="_blank" rel="noopener">
      <img src="../images/paper_figure_framework.png" alt="WLCR-SEA 从单小区请求到八个季节专家、严格掩码路由、有界预测与审计记录的架构">
    </a>
    <figcaption>单个小区的历史数据与冻结共享资源共同生成未来 24 小时预测与可回放逐成员审计记录。</figcaption>
  </figure>
  <div>
    <p>WLCR-SEA 是面向遥测缺失场景的无状态请求内蜂窝流量预测器。打分器只读取目标小区的数值与掩码、冻结训练先验及共享参数，不查询邻近小区或历史请求缓存。</p>
    <ul class="fact-list">
      <li><strong>单小区隔离</strong><span>256 次跨请求测试逐比特一致</span></li>
      <li><strong>336 小时 × 4</strong><span>历史数据与二值观测掩码</span></li>
      <li><strong>八个季节专家</strong><span>三滞后、两中位数、周趋势、窗中位数、先验</span></li>
      <li><strong>24 小时 × 4</strong><span>五模型集成（总计 148.8 KiB）</span></li>
      <li><strong>可回放审计</strong><span>逐成员专家值、掩码、权重、残差与检查</span></li>
    </ul>
  </div>
</div>

## 主要发现

| 问题 | 报告结果（单一匿名地区探索性轨迹，727 个可评估小区） |
| --- | --- |
| 完整历史 | DLinear 的**四指标宏平均 WAPE** 更低（0.1854 对比 WLCR-SEA 0.1955）；WLCR-SEA 与 73D LightGBM（0.1951）持平。 |
| 中度缺失（20–30%） | WLCR-SEA 与 DLinear-Aug、PatchTST-Aug 持平（原选模与对齐 WAPE 选模下 6/6 区间跨零），优于 GRU-D-Direct-Aug 与 Static-Aug。 |
| 严重缺失（50%，4 种模式） | 两种选模规则下，WLCR-SEA 在与三类神经基线的 **12/12** 项四指标宏平均 WAPE 对比与 **18/18** 项 PRB 规划成本（$C_3, C_9$）对比中均显著胜出（对齐 WAPE 下 $C_3$ 降本 2.2–9.2%，$C_9$ 降本 7.4–24.8%）。 |
| 静态底座与动态路由 | 相对匹配五种子 Static-Aug，共享季节专家、硬掩码与缺失增强贡献了 50% 缺失四指标宏平均 WAPE 收益的 **87.5–99.8%**，而动态路由在完整与中度缺失日恢复 **0.0051–0.0071** 四指标宏平均 WAPE。 |
| 未见小区与 12:00 / 18:00 起报 | 五折小区不重叠重训在 50% 缺失下赢得 **16/16** 项神经基线区间（完整历史四指标宏平均 WAPE 0.1967；严重缺失 0.2218–0.2509）。冻结午夜模型直接迁移至 12:00 与 18:00 起报赢得 **30/30** 项主要神经基线对比（冻结神经基线发生崩塌）。 |
| 可审计性 | 不可用专家权重为 **0**，越界次数为 **0**；删除最高权重专家带来的四指标宏平均 WAPE 增量接近随机删除的 6 倍（+0.00595 对比 +0.00104）；屏蔽单条异常上周 PRB 读数使五成员预测由 **9.738 降至 9.185 PRB**。 |
| 低算力 CPU 服务 | 在 **5 核通用 CPU** 上，batch=1 仅预测中位延迟 **8.827 ms**，含 JSON 审计 **26.089 ms**（平均 210.7 KiB）——快于单核 CPU（34.644 / 44.138 ms）与 **4 张 Tesla P40 GPU**（22.406 / 32.505 ms）。全量 736 小区每日推理仅需 **19.2 秒/天**（**151.4 MiB/天**）。 |

[查看完整协议、实验表格、区间与适用边界 →](research/evidence.md)

## 适用边界

<div class="scope-box">
  <ul>
    <li><strong>探索性精度结论：</strong> 仅在单一匿名地区（2024 年 7 月 20 日至 8 月 18 日）上验证，且评估周曾用于设计迭代；确证性评估需在后续未见新周上运行冻结流程。</li>
    <li><strong>回放核验边界：</strong> 审计记录可证明所记专家值、权重与修正加总恰好等于预测值；直接核验单个汇总专家（如 14 天中位数）还需留存原始输入历史与掩码。</li>
    <li><strong>不确定性与突发激增：</strong> 路由熵与误差相关系数接近零（-0.0196），并非校准不确定性分数；无先兆突发需求激增尚未实测。</li>
    <li><strong>隐私与运营范围：</strong> 请求内推理本身不构成隐私或安全保证，离线 PRB 规划成本也不等同于真实调度收益或 SLA 保证。</li>
  </ul>
</div>
