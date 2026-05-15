import { useState } from "react";

const strategyCatalog = {
  basis_rotation: {
    name: "Basis Rotation",
    description:
      "围绕永续资金费率、期限结构和库存压力设计的轮动模板，适合后续接入相对价值和多空配置研究。",
    parameters: {
      basis_decay: { label: "基差衰减权重", value: 0.38, step: 0.01 },
      funding_bias: { label: "资金费偏置", value: 0.22, step: 0.01 },
      inventory_pressure: { label: "库存压力阈值", value: 0.14, step: 0.01 },
    },
  },
  trend_breakout: {
    name: "Trend Breakout",
    description:
      "围绕趋势确认、波动收缩和放量突破设计的方向性模板，适合后续接入 breakout 类信号和执行研究。",
    parameters: {
      breakout_window: { label: "突破观察窗", value: 24, step: 1 },
      volatility_gate: { label: "波动压缩阈值", value: 0.33, step: 0.01 },
      squeeze_weight: { label: "挤压权重", value: 0.28, step: 0.01 },
    },
  },
  funding_carry: {
    name: "Funding Carry",
    description:
      "围绕资金费率和持仓成本设计的 carry 模板，适合后续接入 funding、open interest 与对冲组合研究。",
    parameters: {
      carry_half_life: { label: "Carry 半衰期", value: 18, step: 1 },
      funding_bias: { label: "资金费偏置", value: 0.31, step: 0.01 },
      open_interest_weight: { label: "持仓权重", value: 0.19, step: 0.01 },
    },
  },
};

const defaultForm = {
  workspace_name: "OKX Quant Workspace",
  venue: "okx",
  universe: "",
  benchmark_symbol: "BTC",
  start_date: "",
  end_date: "",
  bar_size: "4H",
  strategy_id: "basis_rotation",
  initial_capital: 250000,
  target_leverage: 1.8,
  rebalance_hours: 8,
  max_positions: 4,
  long_short_mode: "market_neutral",
  quote_currency: "USDT",
  fee_bps: 5,
  slippage_bps: 3,
  include_funding: true,
  include_weekend: true,
  execution_style: "TWAP Bucket",
  parameters: {
    basis_decay: 0.38,
    funding_bias: 0.22,
    inventory_pressure: 0.14,
    breakout_window: 24,
    volatility_gate: 0.33,
    squeeze_weight: 0.28,
    carry_half_life: 18,
    open_interest_weight: 0.19,
  },
};

function MetricCard({ label, value, tone = "neutral" }) {
  return (
    <div className={`metric-card tone-${tone}`}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
    </div>
  );
}

function EmptyResultPanel({ title, description, message, pill }) {
  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>{title}</h3>
          <p>{description}</p>
        </div>
        {pill ? <div className="panel-pill">{pill}</div> : null}
      </div>
      <div className="empty-cell">{message}</div>
    </div>
  );
}

function OKXPage() {
  const [form, setForm] = useState(defaultForm);
  const [prototypeMessage, setPrototypeMessage] = useState(
    "当前为 OKX 空状态工作台，仅保留前端界面结构，尚未接入任何后端数据。",
  );

  const selectedStrategy = strategyCatalog[form.strategy_id];

  function updateField(key, value) {
    setForm((current) => ({ ...current, [key]: value }));
  }

  function updateParameter(key, value) {
    setForm((current) => ({
      ...current,
      parameters: {
        ...current.parameters,
        [key]: value,
      },
    }));
  }

  function handlePrototypeRun(event) {
    event.preventDefault();
    setPrototypeMessage(
      `已更新 OKX 页面配置：${selectedStrategy.name} / ${form.bar_size} / ${form.long_short_mode.replace(
        "_",
        " ",
      )}。当前仍为纯前端空状态，不展示任何结果数据。`,
    );
  }

  const universeCount = form.universe
    .split(/[\n,，]+/)
    .map((item) => item.trim())
    .filter(Boolean).length;

  return (
    <div className="app-shell okx-page-shell">
      <aside className="control-panel">
        <div className="brand">
          <div className="eyebrow okx-eyebrow">OKX Crypto</div>
          <h1>币圈量化控制台</h1>
          <p>
            这一页目前只搭前端界面，不设计后端链路。视觉结构围绕永续合约、资金费率、杠杆和 24/7
            市场节奏来组织。
          </p>
        </div>

        <form className="config-form" onSubmit={handlePrototypeRun}>
          <div className="form-card">
            <div className="section-title">交易宇宙</div>
            <label>
              工作区名称
              <input
                type="text"
                value={form.workspace_name}
                onChange={(event) => updateField("workspace_name", event.target.value)}
              />
            </label>
            <label>
              交易所
              <select value={form.venue} onChange={(event) => updateField("venue", event.target.value)}>
                <option value="okx">OKX</option>
              </select>
            </label>
            <label>
              合约池
              <textarea
                value={form.universe}
                onChange={(event) => updateField("universe", event.target.value.toUpperCase())}
                placeholder="BTC-USDT-SWAP, ETH-USDT-SWAP"
              />
            </label>
            <div className="split-fields">
              <label>
                开始日期
                <input
                  type="date"
                  value={form.start_date}
                  onChange={(event) => updateField("start_date", event.target.value)}
                />
              </label>
              <label>
                结束日期
                <input
                  type="date"
                  value={form.end_date}
                  onChange={(event) => updateField("end_date", event.target.value)}
                />
              </label>
            </div>
            <div className="split-fields">
              <label>
                Bar 粒度
                <select value={form.bar_size} onChange={(event) => updateField("bar_size", event.target.value)}>
                  <option value="1H">1H</option>
                  <option value="4H">4H</option>
                  <option value="1D">1D</option>
                </select>
              </label>
              <label>
                基准锚点
                <select
                  value={form.benchmark_symbol}
                  onChange={(event) => updateField("benchmark_symbol", event.target.value)}
                >
                  <option value="BTC">BTC</option>
                  <option value="ETH">ETH</option>
                  <option value="TOTAL3">TOTAL3</option>
                </select>
              </label>
            </div>
          </div>

          <div className="form-card">
            <div className="section-title">仓位与执行</div>
            <div className="split-fields">
              <label>
                初始资金
                <input
                  type="number"
                  value={form.initial_capital}
                  onChange={(event) => updateField("initial_capital", Number(event.target.value))}
                />
              </label>
              <label>
                目标杠杆
                <input
                  type="number"
                  step="0.1"
                  value={form.target_leverage}
                  onChange={(event) => updateField("target_leverage", Number(event.target.value))}
                />
              </label>
            </div>
            <div className="split-fields">
              <label>
                调仓间隔(小时)
                <input
                  type="number"
                  value={form.rebalance_hours}
                  onChange={(event) => updateField("rebalance_hours", Number(event.target.value))}
                />
              </label>
              <label>
                最大持仓数
                <input
                  type="number"
                  value={form.max_positions}
                  onChange={(event) => updateField("max_positions", Number(event.target.value))}
                />
              </label>
            </div>
            <div className="split-fields">
              <label>
                多空模式
                <select
                  value={form.long_short_mode}
                  onChange={(event) => updateField("long_short_mode", event.target.value)}
                >
                  <option value="market_neutral">Market Neutral</option>
                  <option value="long_bias">Long Bias</option>
                  <option value="short_bias">Short Bias</option>
                </select>
              </label>
              <label>
                计价货币
                <select
                  value={form.quote_currency}
                  onChange={(event) => updateField("quote_currency", event.target.value)}
                >
                  <option value="USDT">USDT</option>
                  <option value="USDC">USDC</option>
                </select>
              </label>
            </div>
            <div className="split-fields">
              <label>
                手续费(bps)
                <input
                  type="number"
                  value={form.fee_bps}
                  onChange={(event) => updateField("fee_bps", Number(event.target.value))}
                />
              </label>
              <label>
                滑点(bps)
                <input
                  type="number"
                  value={form.slippage_bps}
                  onChange={(event) => updateField("slippage_bps", Number(event.target.value))}
                />
              </label>
            </div>
            <label>
              执行方式
              <select
                value={form.execution_style}
                onChange={(event) => updateField("execution_style", event.target.value)}
              >
                <option value="TWAP Bucket">TWAP Bucket</option>
                <option value="Passive Maker">Passive Maker</option>
                <option value="Aggressive Sweep">Aggressive Sweep</option>
              </select>
            </label>
            <div className="toggle-group">
              <label className="toggle-row">
                <input
                  type="checkbox"
                  checked={form.include_funding}
                  onChange={(event) => updateField("include_funding", event.target.checked)}
                />
                <span>纳入资金费率收益</span>
              </label>
              <label className="toggle-row">
                <input
                  type="checkbox"
                  checked={form.include_weekend}
                  onChange={(event) => updateField("include_weekend", event.target.checked)}
                />
                <span>保留周末时段</span>
              </label>
            </div>
          </div>

          <div className="form-card">
            <div className="section-title">策略设置</div>
            <label>
              策略模板
              <select
                value={form.strategy_id}
                onChange={(event) => updateField("strategy_id", event.target.value)}
              >
                {Object.entries(strategyCatalog).map(([strategyId, strategy]) => (
                  <option key={strategyId} value={strategyId}>
                    {strategy.name}
                  </option>
                ))}
              </select>
            </label>
            <div className="strategy-note">
              <p>{selectedStrategy.description}</p>
            </div>
            <div className="parameter-fields">
              {Object.entries(selectedStrategy.parameters).map(([key, schema]) => (
                <label key={key}>
                  {schema.label}
                  <input
                    type="number"
                    step={schema.step}
                    value={form.parameters[key] ?? schema.value}
                    onChange={(event) => updateParameter(key, Number(event.target.value))}
                  />
                </label>
              ))}
            </div>
          </div>

          <button className="run-button okx-run-button" type="submit">
            更新 OKX 页面配置
          </button>
        </form>
      </aside>

      <main className="workspace">
        <section className="hero-panel okx-hero-panel">
          <div>
            <div className="eyebrow okx-eyebrow">OKX Quant Lab</div>
            <h2>{form.workspace_name}</h2>
            <p>
              {selectedStrategy.name} · {form.bar_size} · {form.long_short_mode.replace("_", " ")} ·
              Universe {universeCount}
            </p>
          </div>
          <div className="hero-stats">
            <div>
              <span>交易所</span>
              <strong>OKX</strong>
            </div>
            <div>
              <span>目标杠杆</span>
              <strong>{form.target_leverage.toFixed(1)}x</strong>
            </div>
            <div>
              <span>执行方式</span>
              <strong>{form.execution_style}</strong>
            </div>
          </div>
        </section>

        <div className="prototype-banner">{prototypeMessage}</div>

        <section className="metrics-grid">
          <MetricCard label="近 30 日收益" value="--" />
          <MetricCard label="年化波动" value="--" />
          <MetricCard label="Sharpe" value="--" />
          <MetricCard label="最大回撤" value="--" tone="warning" />
          <MetricCard label="资金费贡献" value="--" />
          <MetricCard label="胜率" value="--" />
        </section>

        <EmptyResultPanel
          title="权益曲线与基准锚点"
          description="后续接入 OKX 回测结果后，在这里显示权益曲线、基准锚点和超额收益。"
          message="暂无权益曲线。当前 OKX 页面未连接任何回测或行情后端。"
          pill="Empty State"
        />

        <section className="split-panel">
          <EmptyResultPanel
            title="策略叙事"
            description="后续在这里展示策略摘要、研究结论和风险提示。"
            message="暂无策略研究输出。接入后端后可展示策略解释、风险点和下一步建议。"
          />
          <EmptyResultPanel
            title="信号堆栈"
            description="后续在这里拆解 funding、basis、趋势或 carry 等信号贡献。"
            message="暂无信号分层结果。当前仅保留可视化位置，不展示任何 mock 信号值。"
          />
        </section>

        <section className="split-panel">
          <EmptyResultPanel
            title="当前组合"
            description="后续在这里展示永续合约持仓、方向、名义敞口和建仓逻辑。"
            message="暂无组合持仓。接入 OKX 数据和回测引擎后再填充。"
          />
          <EmptyResultPanel
            title="风险护栏"
            description="后续在这里展示 gross/net exposure、清算缓冲和周末风险。"
            message="暂无风险统计。当前页面不会伪造任何风险数值。"
          />
        </section>

        <section className="split-panel">
          <EmptyResultPanel
            title="执行与成本假设"
            description="后续在这里展示手续费、滑点、资金费和调仓成本拆解。"
            message="暂无执行成本结果。当前仅保留参数输入，不生成结果面板数据。"
          />
          <EmptyResultPanel
            title="观察名单"
            description="后续在这里展示候选合约、事件标签和观察结论。"
            message="暂无观察池内容。当前不使用任何虚构币对或标签。"
          />
        </section>

        <EmptyResultPanel
          title="阶段性实验快照"
          description="后续在这里展示 OKX 页面自己的实验记录和对比结果。"
          message="暂无实验快照。接入后端后再按 OKX 维度展示历史实验。"
        />
      </main>
    </div>
  );
}

export default OKXPage;
