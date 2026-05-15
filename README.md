# Eggy Quant Research Platform

Phase 9 scaffold for a local dual-market research and backtesting platform.

## Structure

- `backend/`: FastAPI service, SQLite storage, A-share and US-stock import/backtest services
- `frontend/`: React + Vite 双市场研究面板，A 股页面保持原样，美股页面独立新增

## Backend with Conda

```bash
CONDA_PKGS_DIRS=$PWD/.conda-pkgs conda env create --prefix ./backend/.conda -f environment.yml
conda activate /Users/susu/Desktop/NIPS2026/eggy/backend/.conda
cp backend/.env.example backend/.env
cd backend
uvicorn app.main:app --reload
```

Backend runs on `http://127.0.0.1:8000`.

## Tushare configuration

Edit `backend/.env` and set:

```bash
TUSHARE_TOKEN=your_token
TUSHARE_BASE_URL=
```

默认留空时走 Tushare 官方地址；只有在你确实有可用代理或镜像地址时，才需要显式填写 `TUSHARE_BASE_URL`。

## Alpaca configuration

Edit `backend/.env` and set:

```bash
ALPACA_API_KEY=your_api_key
ALPACA_SECRET_KEY=your_secret_key
ALPACA_DATA_BASE_URL=https://data.alpaca.markets/v2
ALPACA_TRADING_BASE_URL=https://paper-api.alpaca.markets
ALPACA_DATA_FEED=iex
```

当前美股导入链路默认使用 Alpaca 日线 bars 接口，并启用复权调整；同时会结合 SEC 官方披露补充行业、股本和基础财务字段。

## DeepSeek configuration

Edit `backend/.env` and set:

```bash
DEEPSEEK_API_KEY=your_api_key
DEEPSEEK_BASE_URL=https://openrouter.fans/v1
DEEPSEEK_MODEL=deepseek-chat
```

The single-agent decision layer uses an OpenAI-compatible chat completion API. If the LLM call fails, the system falls back to rule-based ranking.

## 美股数据导入

美股页面支持：

- 内置样例数据集 `sample_us_stock_v1`
- `Alpaca` 导入入口：`POST /api/us/data/import/alpaca`
- 备用 `yfinance` 导入入口：`POST /api/us/data/import/yfinance`

`Alpaca` 现在作为美股主导入源，负责价格数据；系统会额外使用 SEC 官方披露补充行业、股本和基础财务指标，`yfinance` 仅保留为备用。

## Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs on `http://127.0.0.1:5173`.

## Phase 9 scope

- Built-in sample dataset plus real-data import entry for Tushare
- Built-in US sample dataset plus `yfinance` import entry for US stocks
- SQLite persistence for datasets and experiments
- Day-level backtest engine with A-share execution constraints
- 独立的美股回测链路：不影响现有 A 股页面、API 与实验结果
- 市场隔离：数据集和实验都带有 `market_id`，A 股与美股页面按市场独立读取
- 数据层扩展：`daily_basic`、`financial_indicators`、`dataset_events` 已进入本地数据仓和样例数据集
- 事件源扩展：支持停复牌、分红、业绩预告、业绩快报、披露计划等结构化事件
- 因子层扩展：多因子策略已纳入估值、规模、质量、成长和现金流因子
- 市场上下文：benchmark 走势、市场广度、估值中位数等会进入回测和 agent 输入
- 事件标签层：系统会基于估值、财务、流动性和趋势信号生成结构化 event tags
- 独立风险引擎：总仓位、行业权重和预估换手率约束已从回测执行逻辑中拆出
- 单 agent 候选决策层：规则先生成候选股票，LLM 再做二次筛选与权重建议
- 规则基线对照：启用 agent overlay 时，会自动生成同区间规则基线用于收益/风险对照
- 数据集覆盖视图：前端可直接查看某个数据集的日线、基础面、财务、事件和停牌覆盖情况
- 单研究助手输出结构化结论，可用于单次回测和实验对比
- Research dashboard with dataset library, dataset coverage, strategy controls, market context, event tags, rule-vs-agent comparison, risk overlays, agent decisions, experiment comparison, and robustness views

## Key API endpoints

- `GET /api/datasets`
- `POST /api/data/import/tushare`
- `POST /api/backtests/run`
- `GET /api/experiments`
- `GET /api/experiments/{experiment_id}`
- `POST /api/experiments/compare`
- `GET /api/us/datasets`
- `POST /api/us/data/import/alpaca`
- `POST /api/us/data/import/yfinance`
- `POST /api/us/backtests/run`
- `GET /api/us/experiments`
- `GET /api/us/experiments/{experiment_id}`
