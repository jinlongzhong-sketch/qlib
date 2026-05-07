# 基于 Qlib 的 CCF-A 类与 LLM 量化论文合集

本文件夹收集了基于 Microsoft Qlib 量化投资平台发表的高水平论文，包括：
- **CCF-A 类会议论文**（KDD / AAAI / ICML 等）
- **LLM × 量化** 方向的代表性工作（Qlib 团队 R&D-Agent 系列 + 学术界 LLM 因子挖掘前沿）

可作为学术研究、复现实验、写论文的参考资料。

---

## 文件夹结构

论文按语言分类存放，**两个文件夹中文件名一一对应**，便于对照阅读：

```
paper/
├── README.md              ← 本说明文件
├── english/               ← 原始英文 PDF（12 篇）
│   ├── Qlib_Platform.pdf
│   ├── TRA_KDD2021.pdf
│   ├── DDG-DA_AAAI2022.pdf
│   ├── OPDS_AAAI2021.pdf
│   ├── TCTS_ICML2021.pdf
│   ├── MASTER_AAAI2024.pdf
│   ├── HIST_arxiv2021.pdf
│   ├── RD-Agent-Quant_2025.pdf
│   ├── Alpha-GPT_2023.pdf
│   ├── AlphaAgent_2025.pdf
│   ├── AlphaJungle-MCTS_2025.pdf
│   └── QuantaAlpha_2026.pdf
└── chinese/               ← 中文翻译 PDF（12 篇，文件名与英文版相同）
    ├── Qlib_Platform.pdf
    ├── TRA_KDD2021.pdf
    └── ...（同上 12 个文件）
```

中文翻译由 [pdf2zh](https://github.com/Byaidu/PDFMathTranslate) + Google 翻译生成，**保留原始双栏布局、公式、图表、引用**。

### 翻译质量统计

| 论文 | 页数 | 中文版大小 | 中文字符占比 |
|---|---|---|---|
| `Alpha-GPT_2023.pdf` | 11 | 1.2MB | 32.0% |
| `AlphaAgent_2025.pdf` | 10 | 1.8MB | 44.8% |
| `AlphaJungle-MCTS_2025.pdf` | 31 | 4.7MB | 34.8% |
| `DDG-DA_AAAI2022.pdf` | 14 | 2.4MB | 37.0% |
| `HIST_arxiv2021.pdf` | 10 | 1.0MB | 46.5% |
| `MASTER_AAAI2024.pdf` | 9 | 462KB | 41.9% |
| `OPDS_AAAI2021.pdf` | 9 | 2.0MB | 43.7% |
| `Qlib_Platform.pdf` | 8 | 598KB | 49.9% |
| `QuantaAlpha_2026.pdf` | 23 | 22.2MB | 36.4% |
| `RD-Agent-Quant_2025.pdf` | 42 | 3.3MB | 37.8% |
| `TCTS_ICML2021.pdf` | 18 | 848KB | 30.7% |
| `TRA_KDD2021.pdf` | 10 | 3.2MB | 46.4% |

> 中文字符占比 30%-50% 是合理的，剩余字符为：数学公式、参考文献引用、英文专有名词、代码片段等（这些按惯例不翻译）。

### 翻译特点

| 项目 | 说明 |
|---|---|
| 布局保留 | 双栏排版、图表位置、表格、参考文献完整保留 |
| 公式 | 数学公式保留为原始 LaTeX 渲染（如 \(r_u\)、\(\tau\)） |
| 引用文献 | 不翻译，保留原始格式（如 `[Yang et al. 2020]`） |
| 翻译瑕疵 | 个别专业术语机器翻译略生硬（如 "Stock Transformer" → "股票变压器"），但不影响理解 |

> **建议阅读方式**：`chinese/` 中的中文版用于快速通读理解大意，`english/` 中的原文用于精读关键章节（公式推导、实验细节）。

### 重新生成翻译（可选）

如果需要重新翻译某篇论文：

```bash
cd /Users/intern/Desktop/qlib
source .pdf2zh_venv/bin/activate
cd paper/english
pdf2zh xxx.pdf --service google --lang-out zh-CN --thread 4
mv xxx-zh.pdf ../chinese/xxx.pdf
rm -f xxx-dual.pdf
```

或者使用项目根目录的批量脚本：

```bash
./translate_pdfs.sh xxx1.pdf xxx2.pdf ...
```

---

## 一、Qlib 平台与 CCF-A 经典论文

> **下述每篇论文的文件名同时对应 `english/<文件名>` 和 `chinese/<文件名>` 两个版本。**

### 1. Qlib 平台奠基论文

| 文件名 | `Qlib_Platform.pdf` |
|---|---|
| 标题 | Qlib: An AI-oriented Quantitative Investment Platform |
| 作者 | Xiao Yang, Weiqing Liu, Dong Zhou, Jiang Bian, Tie-Yan Liu |
| 发表 | arXiv 2009.11189 (2020) |
| 链接 | https://arxiv.org/abs/2009.11189 |
| 备注 | Qlib 平台的基础论文，写作时务必引用 |

---

### 2. TRA — KDD 2021 (CCF-A)

| 文件名 | `TRA_KDD2021.pdf` |
|---|---|
| 标题 | Learning Multiple Stock Trading Patterns with Temporal Routing Adaptor and Optimal Transport |
| 作者 | Hengxu Lin, Dong Zhou, Weiqing Liu, Jiang Bian |
| 发表 | KDD 2021 |
| 链接 | https://arxiv.org/abs/2106.12950 |
| 关键词 | Temporal Routing、Optimal Transport、多交易模式 |
| Qlib 实现 | `examples/benchmarks/TRA/` |

**核心思想**：股票市场存在多种潜在的交易模式（pattern），TRA 通过一个路由器（router）+ 最优传输（optimal transport）算法将不同样本动态分配到对应模式的预测分支。

---

### 3. DDG-DA — AAAI 2022 (CCF-A)

| 文件名 | `DDG-DA_AAAI2022.pdf` |
|---|---|
| 标题 | DDG-DA: Data Distribution Generation for Predictable Concept Drift Adaptation |
| 作者 | Wendi Li, Xiao Yang, Weiqing Liu, Yingce Xia, Jiang Bian |
| 发表 | AAAI 2022 |
| 链接 | https://arxiv.org/abs/2201.04038 |
| 关键词 | Concept Drift、Meta-Learning、数据分布生成 |
| Qlib 实现 | `examples/benchmarks_dynamic/DDG-DA/` |

**核心思想**：金融数据存在概念漂移，DDG-DA 训练一个预测器估计未来数据分布，并据此生成训练样本以改善模型对未来数据的适应能力。

---

### 4. OPDS — AAAI 2021 (CCF-A)

| 文件名 | `OPDS_AAAI2021.pdf` |
|---|---|
| 标题 | Universal Trading for Order Execution with Oracle Policy Distillation |
| 作者 | Yuchen Fang, Kan Ren, Weiqing Liu, Dong Zhou, Weinan Zhang, Jiang Bian, Yong Yu, Tie-Yan Liu |
| 发表 | AAAI 2021 |
| 链接 | https://arxiv.org/abs/2103.10860 |
| 关键词 | Reinforcement Learning、Order Execution、Policy Distillation |
| Qlib 实现 | `examples/rl_order_execution/exp_configs/backtest_opds.yml` |

**核心思想**：将订单执行问题建模为 MDP，用 Oracle 策略（基于未来真实价格）作为教师网络蒸馏给学生网络，提升 RL 在订单执行上的样本效率。

---

### 5. TCTS — ICML 2021 (CCF-A)

| 文件名 | `TCTS_ICML2021.pdf` |
|---|---|
| 标题 | Temporally Correlated Task Scheduling for Sequence Learning |
| 作者 | Xueqing Wu, Lewen Wang, Yingce Xia, Weiqing Liu, Lijun Wu, Shufang Xie, Tao Qin, Tie-Yan Liu |
| 发表 | ICML 2021 |
| 链接 | https://arxiv.org/abs/2007.05290 |
| 关键词 | Multi-task Learning、Bi-level Optimization、辅助任务调度 |
| Qlib 实现 | `examples/benchmarks/TCTS/` |

**核心思想**：序列学习中存在多个时间相关辅助任务（如预测明天 vs 后天），TCTS 通过 bi-level optimization 自动学习一个调度器选择辅助任务，提升主任务表现。

---

### 6. MASTER — AAAI 2024 (CCF-A)

| 文件名 | `MASTER_AAAI2024.pdf` |
|---|---|
| 标题 | MASTER: Market-Guided Stock Transformer for Stock Price Forecasting |
| 作者 | Tong Li, Zhaoyang Liu, Yanyan Shen, Xue Wang, Haokun Chen, Sen Huang |
| 发表 | AAAI 2024 |
| 链接 | https://arxiv.org/abs/2312.15235 |
| 代码 | https://github.com/SJTU-DMTai/MASTER (基于 Qlib) |
| 关键词 | Transformer、Cross-time Stock Correlation、市场引导特征选择 |

**核心思想**：传统方法只考虑时间对齐的股票相关性，MASTER 引入跨时间相关性建模和市场信息引导的自动特征选择，在 CSI300/CSI800 上显著超过此前 SOTA。**适合作为最新 baseline 学习。**

---

### 7. HIST — arXiv 2021（Qlib 官方 baseline）

| 文件名 | `HIST_arxiv2021.pdf` |
|---|---|
| 标题 | HIST: A Graph-based Framework for Stock Trend Forecasting via Mining Concept-Oriented Shared Information |
| 作者 | Wentao Xu, Weiqing Liu, Lewen Wang, Yingce Xia, Jiang Bian, Jiang Bian, Tie-Yan Liu |
| 发表 | arXiv 2110.13716 |
| 链接 | https://arxiv.org/abs/2110.13716 |
| 关键词 | Graph Neural Network、Concept-oriented、动态行业关联 |
| Qlib 实现 | `examples/benchmarks/HIST/` |

**核心思想**：股票之间通过预定义概念（行业、主题）和隐式概念存在动态共享信息，HIST 用图神经网络建模这种动态关系。**虽然只是 arXiv 工作，但作为 Qlib 官方 baseline 影响力较大。**

---

### 8. R&D-Agent-Quant — 2025 最新前沿（Qlib 官方 LLM 工作）

| 文件名 | `RD-Agent-Quant_2025.pdf` |
|---|---|
| 标题 | R&D-Agent-Quant: A Multi-Agent Framework for Data-Centric Factors and Model Joint Optimization |
| 作者 | Yuante Li, Xu Yang, Xiao Yang, Minrui Xu, Xisen Wang, Weiqing Liu, Jiang Bian |
| 发表 | arXiv 2505.15155 (2025)，关联 Microsoft RD-Agent 项目 |
| 链接 | https://arxiv.org/abs/2505.15155 |
| 关键词 | LLM Agent、自动因子挖掘、多智能体协同 |

**核心思想**：用大语言模型驱动的多智能体系统，自动完成因子挖掘和模型优化的迭代闭环。**这是 Qlib 团队 2025 年的最新方向，LLM + 量化的代表作。**

---

## 二、Qlib × LLM 专题（学术界扩展）

下面 4 篇是学术界基于 Qlib 平台开展 LLM 量化研究的代表性论文，按时间顺序排列，与上面 R&D-Agent-Quant 共同构成完整的「LLM × Qlib」研究脉络。

### 9. Alpha-GPT — 2023（LLM 因子挖掘奠基工作）

| 文件名 | `Alpha-GPT_2023.pdf` |
|---|---|
| 标题 | Alpha-GPT: Human-AI Interactive Alpha Mining for Quantitative Investment |
| 作者 | Saizhuo Wang, Hang Yuan, Leon Zhou, Lionel M. Ni, Heung-Yeung Shum, Jian Guo |
| 发表 | arXiv 2308.00016 (2023)，EMNLP 2025 Demo |
| 链接 | https://arxiv.org/abs/2308.00016 |
| 关键词 | Human-AI Interaction、Prompt Engineering、Alpha 因子挖掘 |

**核心思想**：首次提出"人机交互式因子挖掘"范式，用 LLM 理解 quant researcher 的研究 idea，自动生成可解释的符号化 alpha 因子表达式。**LLM × 因子挖掘的开山之作**，后续工作（AlphaAgent / LLM-MCTS / QuantaAlpha 等）都基于这个范式拓展。在 WorldQuant 国际量化大赛 2024 中，41,000+ 队伍中排名前 10。

---

### 10. AlphaAgent — KDD 2025 (CCF-A)

| 文件名 | `AlphaAgent_2025.pdf` |
|---|---|
| 标题 | AlphaAgent: LLM-Driven Alpha Mining with Regularized Exploration to Counteract Alpha Decay |
| 作者 | Ziyi Tang, Zechuan Chen, Jiarui Yang, Jiayao Mai, Yongsen Zheng, Keze Wang, Jinrui Chen, Liang Lin |
| 发表 | KDD 2025（CCF-A） |
| 链接 | https://arxiv.org/abs/2502.16789 |
| 代码 | https://github.com/RndmVariableQ/AlphaAgent |
| 关键词 | LLM Agent、Alpha Decay、AST 正则化、多智能体 |
| Qlib 依赖 | 在 Qlib 框架上完成 CSI 500 / S&P 500 回测（2021–2024） |

**核心思想**：解决 LLM 因子挖掘的「alpha decay（因子失效）」问题，提出三种正则化机制：(i) 基于 AST 子树同构检测的**原创性约束**；(ii) 假设-因子**语义一致性对齐**；(iii) AST 结构**复杂度约束**，防止过拟合。框架由 Idea Agent / Factor Agent / Eval Agent 闭环协作。**KDD 2025 录用，是首篇 CCF-A 上的「LLM × Qlib 因子挖掘」工作**。

---

### 11. Alpha Jungle (LLM-MCTS) — 2025

| 文件名 | `AlphaJungle-MCTS_2025.pdf` |
|---|---|
| 标题 | Navigating the Alpha Jungle: An LLM-Powered MCTS Framework for Formulaic Factor Mining |
| 作者 | Yu Shi, Yitong Duan, Jian Li（清华大学交叉信息研究院） |
| 发表 | arXiv 2505.11122 (2025) |
| 链接 | https://arxiv.org/abs/2505.11122 |
| 关键词 | LLM + MCTS、Symbolic Factor、Frequent Subtree Avoidance |
| Qlib 依赖 | 用 Qlib 的 top-k/drop-n 组合策略与 Alpha158/Alpha360 作为 baseline |

**核心思想**：把因子挖掘建模为 MCTS 搜索问题，每个节点是一个候选 alpha 公式，由 LLM 作为生成先验、回测结果作为奖励信号引导搜索。引入 **frequent subtree avoidance（频繁子树规避）** 机制，防止 LLM 反复生成结构同质化的因子。可解释性显著优于 GP / RL 方法。

---

### 12. QuantaAlpha — 2026（最新 LLM 进化框架）

| 文件名 | `QuantaAlpha_2026.pdf` |
|---|---|
| 标题 | QuantaAlpha: An Evolutionary Framework for LLM-Driven Alpha Mining |
| 作者 | Jun Han, Shuo Zhang, Wei Li 等（SUFE / QuantaAlpha / Stanford / PKU / SYSU / SEU） |
| 发表 | arXiv 2602.07085 (2026) |
| 链接 | https://arxiv.org/abs/2602.07085 |
| 代码 | https://github.com/QuantaAlpha/QuantaAlpha |
| 关键词 | 进化算法、轨迹级 mutation/crossover、跨市场迁移 |
| Qlib 依赖 | 全流程基于 Qlib 框架（CSI 300/500、S&P 500 回测） |

**核心思想**：把每次端到端的因子挖掘运行视为一条「轨迹」，用**轨迹级 mutation 与 crossover** 操作复用历史成功经验。强调三个一致性约束：hypothesis ↔ factor expression ↔ executable code。在 GPT-5.2 上 CSI 300 实现 IC=0.1501、年化 27.75%、最大回撤 7.98%，并跨市场迁移到 CSI 500 / S&P 500 表现稳定。**当前 LLM × 因子挖掘的 SOTA。**

---

## 论文阅读建议顺序

> 下述文件名同时存在于 `english/` 和 `chinese/` 两个文件夹，按需选择阅读。

### 路线 A：传统深度学习量化（推荐入门）

1. **`Qlib_Platform.pdf`** — 先了解 Qlib 平台整体设计（必读）
2. **`TRA_KDD2021.pdf`** — Qlib 团队第一篇代表性 KDD 工作（建模思想清晰）
3. **`HIST_arxiv2021.pdf`** — 入门图神经网络在选股上的应用
4. **`OPDS_AAAI2021.pdf`** — 入门强化学习在订单执行上的应用
5. **`DDG-DA_AAAI2022.pdf`** — 进阶学习概念漂移建模
6. **`TCTS_ICML2021.pdf`** — 进阶学习多任务学习与 bi-level optimization
7. **`MASTER_AAAI2024.pdf`** — 学习最新 SOTA 模型设计思路

### 路线 B：LLM × 量化（前沿方向）

1. **`Qlib_Platform.pdf`** — 平台基础（必读）
2. **`Alpha-GPT_2023.pdf`** — 理解 LLM 因子挖掘的基本范式（人机交互）
3. **`RD-Agent-Quant_2025.pdf`** — Qlib 团队官方多智能体框架，因子+模型联合优化
4. **`AlphaAgent_2025.pdf`** — 学习如何用 AST 正则化对抗 alpha decay（KDD 2025）
5. **`AlphaJungle-MCTS_2025.pdf`** — 学习 LLM + MCTS 的搜索式因子挖掘
6. **`QuantaAlpha_2026.pdf`** — 学习进化框架下的 LLM 因子挖掘 SOTA

## 写论文时的引用建议

- **必引** Qlib 平台论文（`Qlib_Platform.pdf`），说明实验基于该平台
- **如果做模型创新**，引用 TRA、MASTER、HIST 作为 baseline 对比
- **如果做概念漂移/在线学习**，必引 DDG-DA
- **如果做强化学习/订单执行**，必引 OPDS
- **如果做多任务学习**，必引 TCTS
- **如果做 LLM 因子挖掘**，建议同时引用：
  - **Alpha-GPT**（范式奠基）
  - **R&D-Agent-Quant**（Qlib 官方 LLM 框架）
  - **AlphaAgent**（CCF-A，针对 alpha decay 的正则化）
  - **AlphaJungle / LLM-MCTS**（搜索式 LLM 因子挖掘）
  - **QuantaAlpha**（进化式 LLM 因子挖掘 SOTA）

## 数据集与对比

所有论文基本都使用 Qlib 提供的标准数据集：
- **Alpha158**：158 个手工因子
- **Alpha360**：60 天 × 6 维原始价量
- **CSI300 / CSI500 / CSI800**：中国 A 股不同股票池

性能对比表请参见 Qlib 仓库的 [`examples/benchmarks/README.md`](../examples/benchmarks/README.md)。
