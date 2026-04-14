# 预算-质量因果归因反事实系统

## 项目简介

**budget-quality-causal-attribution** 是一个因果推断工具，用于分析医院科室行为与费用/质量结果之间的因果关系。系统读取 HIS 业务数据、质控评分和财务预算数据，构建「科室行为 → 费用/质量结果」因果 DAG，执行 do-算子反事实推断，生成「如果 X 不变而 Y 优化 Z，结果会如何变化」的归因报告，供院长办和绩效办季度谈话使用。

## 核心功能

- **因果 DAG 构建**：基于领域知识定义科室行为变量（手术量、住院天数、均次费用等）与结果变量（院感率、再入院率、预算执行率等）之间的因果关系
- **Do-算子反事实推断**：使用 DoWhy 引擎执行 do-算子推断，计算平均处理效应（ATE）和条件处理效应（CATE）
- **归因分解**：将结果变化分解到各个 treatment 节点，计算直接效应和中介路径效应
- **EWMA 控制图**：检测科室指标的时间序列漂移
- **敏感性分析**：测试未测混杂因子对结论的影响程度（E-value + Rosenbaum bounds）
- **多格式报告**：支持 CLI 彩色报告、HTML 可视化、JSON API

## 技术栈

| 层次 | 技术 |
|------|------|
| 因果推断 | DoWhy、NetworkX、pandas、numpy、scipy |
| Web API | FastAPI、uvicorn |
| CLI | TypeScript、Commander.js、ts-node |
| 可视化 | 内嵌 SVG/CSS 单文件 HTML（无外部依赖） |

## 目录结构

```
budget-quality-causal-attribution/
├── README.md
├── README_EN.md              # 英文版（由 Phase 6 自动生成）
├── .gitignore
├── buymeacoffee.png           # 打赏二维码
├── data/                      # 模拟数据目录
│   ├── his_monthly.csv        # HIS 业务数据（10科室×12月）
│   ├── quality_monthly.csv    # 质控数据（10科室×12月）
│   └── finance_monthly.csv    # 财务预算数据（10科室×12月）
├── config/
│   └── dag_config.yaml        # 因果 DAG 配置（节点、边、分析预设）
├── src/
│   ├── python/                # Python 后端
│   │   ├── adapters/          # 数据加载适配器
│   │   │   ├── his_loader.py       # HIS 数据加载器
│   │   │   ├── quality_loader.py   # 质控数据加载器
│   │   │   ├── finance_loader.py   # 财务数据加载器
│   │   │   └── unified_loader.py   # 统一数据加载器
│   │   ├── engine/            # 因果推断引擎
│   │   │   ├── dag_builder.py        # 因果 DAG 构建器
│   │   │   ├── dowhy_model.py        # DoWhy 模型包装器
│   │   │   ├── do_operator_engine.py # do-算子推断引擎
│   │   │   ├── counterfactual_enumerator.py  # 反事实场景枚举器
│   │   │   ├── attribution_engine.py # 归因分解引擎
│   │   │   ├── ewma_engine.py        # EWMA 控制图引擎
│   │   │   └── sensitivity_analysis.py # 敏感性分析模块
│   │   ├── reports/           # 报告生成器
│   │   │   ├── cli_reporter.py        # CLI 彩色报告
│   │   │   ├── counterfactual_reporter.py # 反事实报告
│   │   │   └── html_visualizer.py     # HTML 可视化生成器
│   │   ├── api/               # FastAPI 服务
│   │   │   └── api.py         # REST API 端点
│   │   ├── data/              # 数据模拟器
│   │   │   ├── his_simulator.py
│   │   │   ├── quality_simulator.py
│   │   │   └── finance_simulator.py
│   │   ├── main.py            # Python 主入口
│   │   └── requirements.txt   # Python 依赖
│   └── ts/                    # TypeScript CLI
│       ├── package.json       # npm 依赖
│       ├── tsconfig.json      # TypeScript 配置
│       └── src/
│           ├── index.ts       # CLI 入口
│           ├── cli.ts         # 命令定义
│           ├── pythonbridge.ts # Python 子进程桥接
│           ├── api_client.ts  # API 客户端
│           ├── json_exporter.ts # JSON 导出器
│           └── reportviewer.ts # HTML 报告查看器
└── memory/                    # 跨轮记忆（round 元数据）
```

## 技术架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                        用户交互层 (TypeScript CLI)                     │
├─────────────────────────────────────────────────────────────────────┤
│  ts-node src/index.ts <command> [options]                           │
│       ├── attribution   归因分析命令                                   │
│       ├── counterfactual 反事实推断命令                               │
│       ├── sensitivity   敏感性分析命令                                │
│       ├── ewma          EWMA 控制图命令                              │
│       ├── dag           DAG 可视化命令                               │
│       ├── export        JSON 导出命令                                │
│       └── view          HTML 报告查看命令                            │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Python 桥接层 (pythonbridge.ts)                    │
│              child_process.spawn → python main.py [args]              │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      数据层 (adapters/)                               │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐                  │
│  │HisDataLoader │ │QualityLoader │ │FinanceLoader │                  │
│  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘                  │
│         └────────────────┼────────────────┘                          │
│                          ▼                                           │
│              ┌───────────────────────┐                               │
│              │  UnifiedDataLoader    │                               │
│              │  (按科室×月份对齐)     │                               │
│              └───────────┬───────────┘                               │
└──────────────────────────┼───────────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      因果引擎层 (engine/)                             │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐         │
│  │ CausalDAGBuilder│  │DoWhyModelWrap  │  │DoOperatorEngine │         │
│  │ (YAML→NetworkX) │  │ (DAG→DoWhy)    │  │ (do-算子推断)   │         │
│  └────────────────┘  └────────────────┘  └────────────────┘         │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐         │
│  │AttributionEngine│  │ EWMAEngine     │  │SensitivityAnalyzer│     │
│  │ (归因分解)      │  │ (控制图)       │  │ (E-value等)     │         │
│  └────────────────┘  └────────────────┘  └────────────────┘         │
└─────────────────────────────────────────────────────────────────────┘
                           │
            ┌──────────────┴──────────────┐
            ▼                              ▼
┌─────────────────────────┐  ┌─────────────────────────┐
│     报告层 (reports/)    │  │     API 层 (api/)        │
│ ┌─────────────────────┐ │  │ ┌─────────────────────┐ │
│ │  CLI Reporter       │ │  │ │ GET /attribution    │ │
│ │  (彩色ASCII表格)     │ │  │ │ GET /counterfactual │ │
│ ├─────────────────────┤ │  │ │ GET /dag            │ │
│ │  HTML Visualizer    │ │  │ │ GET /health         │ │
│ │  (SVG内嵌单文件)     │ │  │ └─────────────────────┘ │
│ ├─────────────────────┤ │  └─────────────────────────┘
│ │CounterfactualReporter│ │          │
│ │  (反事实叙事)        │ │          ▼
│ └─────────────────────┘ │  ┌─────────────────────────┐
└─────────────────────────┘  │  JSON / HTML / CLI 输出  │
                              └─────────────────────────┘
```

## 快速开始

### 环境要求

- Python 3.9+
- Node.js 18+ / npm 9+
- TypeScript 5+

### Python 环境安装

```bash
# 进入 Python 源码目录
cd src/python

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 验证安装
python main.py --help
```

### TypeScript CLI 安装

```bash
# 进入 TypeScript 源码目录
cd src/ts

# 安装 npm 依赖
npm install

# 验证 TypeScript 编译
npx tsc --noEmit

# 验证 CLI
npx ts-node src/index.ts --help
```

### 一键生成示例报告

```bash
# Python 方式
cd src/python
python main.py --outcome avg_cost_per_case --output html --dept all

# TypeScript 方式
cd src/ts
npx ts-node src/index.ts attribution --outcome avg_cost_per_case --dept all --output cli
```

## 使用示例（7个命令场景）

### 1. 归因分析（分析所有科室均次费用归因）

```bash
# CLI 输出
ts-node src/index.ts attribution --outcome avg_cost_per_case --dept all

# HTML 报告（含可视化图表）
python main.py --outcome avg_cost_per_case --output html --dept all --html-path data/attribution_report.html

# JSON 导出（供 BI 工具使用）
ts-node src/index.ts export --type attribution --outcome avg_cost_per_case --output results/
```

### 2. 反事实推断（如果手术量增加 10%，均次费用会如何变化？）

```bash
# 指定科室 D001 反事实推断
ts-node src/index.ts counterfactual --treatment surgery_volume --value +10 --outcome avg_cost_per_case --dept D001

# 输出示例：
# 实际均次费用: 8676.92 元
# 反事实均次费用 (surgery_volume +10): 变化率 +2.3%
```

### 3. EWMA 控制图（检测科室指标时间序列漂移）

```bash
# 生成科室 D001 感染率 EWMA 控制图
ts-node src/index.ts ewma --dept D001 --indicator infection_rate --output cli

# 生成均次费用 EWMA 控制图
ts-node src/index.ts ewma --dept D001 --indicator avg_cost_per_case --output json
```

### 4. 敏感性分析（测试未测混杂因子的影响）

```bash
# 对均次费用归因结果做敏感性分析
ts-node src/index.ts sensitivity --outcome avg_cost_per_case --method path_analysis

# 支持三种归因方法：path_analysis / counterfactual / variance_decomposition
ts-node src/index.ts sensitivity --outcome avg_cost_per_case --method counterfactual
```

### 5. DAG 可视化

```bash
# 导出 DOT 格式（用于 Graphviz）
ts-node src/index.ts dag --format dot --output data/causal_dag.dot

# 导出 SVG 格式（矢量图）
ts-node src/index.ts dag --format svg --path data/dag.svg

# Python 方式生成 SVG
cd src/python
python main.py --dag --output svg --svg-path ../data/dag.svg
```

### 6. API 服务（启动 FastAPI 服务器）

```bash
cd src/python
uvicorn api.api:app --reload --host 0.0.0.0 --port 8000

# 访问 http://localhost:8000/docs 查看 API 文档（Swagger UI）
# 访问 http://localhost:8000/attribution?outcome=avg_cost_per_case 获取归因结果
```

### 7. HTML 报告查看

```bash
# 用默认浏览器打开 HTML 报告
ts-node src/index.ts view --report data/attribution_report.html
```

## 配置文件说明

### dag_config.yaml 结构

```yaml
# 节点定义
nodes:
  <变量名>:
    type: behavior | quality | finance | resource | patient
    label: 中文标签
    description: 变量描述
    source: 数据源 (his_monthly | quality_monthly | finance_monthly | simulated)

# 边定义
edges:
  - from: <因变量>
    to: <果变量>
    description: 因果关系描述
    weight_range: [最小效应, 最大效应]  # 用于敏感性分析

# 分析预设
analysis_presets:
  <预设名>:
    outcome: 结果变量
    treatments: [干预变量列表]
    confounders: [混杂因子列表]
```

### 可用变量（节点）

| 变量名 | 类型 | 含义 |
|--------|------|------|
| `patient_count` | behavior | 住院患者数 |
| `avg_stay_days` | behavior | 平均住院天数 |
| `surgery_volume` | behavior | 手术量 |
| `antibiotic_ddd` | behavior | 抗菌药物使用强度 |
| `infection_rate` | quality | 院感发生率 |
| `readmission_rate` | quality | 非计划再入院率 |
| `emr_quality_rate` | quality | 病历质控合格率 |
| `avg_cost_per_case` | finance | 均次费用 |
| `execution_rate` | finance | 预算执行率 |
| `surplus_deficit` | finance | 科室结余/超支 |
| `staff_cost` | resource | 人员成本 |
| `material_cost` | resource | 材料成本 |
| `patient_severity` | patient | 患者病情复杂度（模拟） |

## 输出格式说明

### CLI 报告

```
┌─────────────────────────────────────────────────────────────┐
│           归因分析报告 — avg_cost_per_case (均次费用)         │
├──────────────┬──────────┬──────────┬──────────────────────┤
│ 干预变量     │ 效应值   │ 归因占比 │ 说明                 │
├──────────────┼──────────┼──────────┼──────────────────────┤
│ avg_stay_days│  0.0452   │  45.2%   │ 住院天数是主要驱动因素│
│ surgery_vol  │  0.0281   │  28.1%   │ 手术量次要驱动因素   │
│ patient_cnt  │  0.0153   │  15.3%   │ 患者数量影响较小     │
│ antibiotic   │  0.0114   │  11.4%   │ 抗菌药物影响有限     │
└──────────────┴──────────┴──────────┴──────────────────────┘
```

### HTML 报告

单文件 HTML（~25KB），包含：
- **因果 DAG 图**：SVG 矢量图，节点按类型着色
- **归因柱状图**：各干预变量的归因占比
- **EWMA 控制图**：带 UCL/LCL 控制限的时间序列
- **敏感性分析雷达图**：E-value 和 Rosenbaum bounds 可视化

### JSON API 响应

```json
{
  "outcome": "avg_cost_per_case",
  "method": "path_analysis",
  "attributions": [
    {"treatment": "avg_stay_days", "effect": 0.0452, "percentage": 45.2},
    {"treatment": "surgery_volume", "effect": 0.0281, "percentage": 28.1}
  ],
  "ewma": {
    "current_value": 1.23,
    "ucl": 1.45,
    "lcl": 0.89,
    "drift_detected": false
  },
  "sensitivity": {
    "evalue": 2.34,
    "worst_case_confounder_strength": 0.15
  }
}
```

## Credits

### 核心技术栈

- [DoWhy](https://github.com/py-why/dowhy) — 因果推断框架
- [NetworkX](https://networkx.org/) — 图论与 DAG 构建
- [FastAPI](https://fastapi.tiangolo.com/) — 现代 Python Web 框架
- [Commander.js](https://github.com/tj/commander.js) — Node.js CLI 框架
- [TypeScript](https://www.typescriptlang.org/) — 类型安全 JavaScript

### 数据模拟

- 10 个医院科室（消化内科、呼吸内科、心内科、神经内科、骨科、普外科、泌尿外科、妇产科、儿科、重症医学科）
- 12 个月度时间序列数据（2025年1月-12月）
- 变量间因果关系参考国内三级医院实际业务场景设定

### 设计思路

本项目参考院长办公会「预算-质量对话」实际场景，将抽象的因果推断理论转化为业务人员可理解的归因报告，帮助医院管理层量化科室行为对费用和质量结果的影响。

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
