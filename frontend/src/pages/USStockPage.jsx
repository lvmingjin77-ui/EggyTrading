import { useEffect, useMemo, useState } from "react";
import { EquityLineChart, formatBenchmarkDescription } from "../components/EquityLineChart.jsx";

const API_BASE = "/api/us";

/** 规则基线对照面板；后端仍会返回 overlay_benchmark，仅控制是否展示。 */
const SHOW_RULE_BASELINE_PANEL = false;

const defaultBacktestForm = {
  experiment_name: "",
  market_id: "us_stock",
  dataset_id: "sample_us_stock_v1",
  strategy_id: "us_multi_agent",
  initial_capital: 100000,
  commission_rate: 0.0005,
  stamp_duty_rate: 0,
  slippage_rate: 0.0003,
  execution_profile: "research",
  llm_seed: "",
  reset_agent_memory: false,
  max_positions: 4,
  rebalance_interval: 5,
  min_listing_days: 30,
  min_turnover: 5000000,
  max_position_weight: 0.3,
  max_gross_exposure: 0.95,
  max_industry_weight: 0.4,
  max_estimated_turnover_ratio: 0.9,
  use_limit_price_guard: false,
  use_one_price_board_guard: false,
  enable_agent_overlay: true,
  agent_max_candidates: 8,
  agent_model: "",
  symbol_whitelist: [],
  symbol_whitelist_text: "",
  market_whitelist: [],
  industry_whitelist: [],
  industry_blacklist: [],
  parameters: {},
};

const defaultImportForm = {
  name: "",
  start_date: "2025-12-01",
  end_date: "2026-04-08",
  benchmark_symbol: "SPY",
  symbol_limit: 10,
  symbols_text: "AAPL, MSFT, NVDA, JPM, XOM",
};

const parameterLabels = {
  short_window: "短周期 short_window",
  long_window: "长周期 long_window",
  lookback: "回看周期 lookback",
  vol_lookback: "波动窗口 vol_lookback",
  momentum_weight: "动量权重",
  trend_weight: "趋势权重",
  low_vol_weight: "低波权重",
  turnover_weight: "成交额权重",
  value_weight: "估值权重",
  size_weight: "市值权重",
  quality_weight: "质量权重",
  growth_weight: "成长权重",
  cashflow_weight: "现金流权重",
};

function parseListInput(value) {
  return value
    .split(/[\n,，]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function toTextAreaValue(list) {
  return (list || []).join(", ");
}

function formatPct(value) {
  return `${(Number(value || 0) * 100).toFixed(2)}%`;
}

function formatNumber(value, digits = 2) {
  return Number(value || 0).toFixed(digits);
}

function formatMoney(value) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(Number(value || 0));
}

function formatDateTime(value) {
  if (!value) return "--";
  return new Date(value).toLocaleString("zh-CN", { hour12: false });
}

async function parseApiResponse(response) {
  const rawText = await response.text();
  let payload = null;
  try {
    payload = rawText ? JSON.parse(rawText) : null;
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const detail =
      payload?.detail ||
      payload?.message ||
      rawText ||
      `请求失败（HTTP ${response.status}）`;
    throw new Error(detail);
  }
  return payload;
}

function buildDeepResearchInsightPayload(backtestResult) {
  const req = backtestResult.request || {};
  const sid = req.strategy_id;
  const payload = {
    metrics: backtestResult.metrics,
    risk_report: backtestResult.risk_report,
    robustness_report: backtestResult.robustness_report,
    meta: {
      experiment_id: backtestResult.experiment_id,
      strategy_id: typeof sid === "string" ? sid : sid?.value ?? `${sid ?? ""}`,
      dataset_id: req.dataset_id ?? "",
      experiment_name: req.experiment_name || null,
    },
    latest_positions: backtestResult.latest_positions ?? [],
    rule_based_insight: backtestResult.agent_insight ?? null,
    overlay_benchmark: backtestResult.overlay_benchmark ?? null,
  };
  const model = req.agent_model?.trim?.();
  if (model) {
    payload.agent_model = model;
  }
  return payload;
}

function findLastBy(list, predicate) {
  if (!list?.length) return null;
  for (let index = list.length - 1; index >= 0; index -= 1) {
    if (predicate(list[index])) {
      return list[index];
    }
  }
  return null;
}

function MetricCard({ label, value, tone = "neutral" }) {
  return (
    <div className={`metric-card tone-${tone}`}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
    </div>
  );
}

function InsightPanel({ insight, title, pill }) {
  if (!insight) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>{title}</h3>
            <p>等待回测结果生成后再做研究总结。</p>
          </div>
        </div>
        <div className="empty-cell">暂无研究助手结论。</div>
      </div>
    );
  }

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>{title}</h3>
          <p>{insight.headline}</p>
        </div>
        {pill ? <div className="panel-pill">{pill}</div> : null}
      </div>
      <div className="insight-summary">{insight.summary}</div>
      <div className="insight-columns">
        <div className="insight-block">
          <div className="section-title">优势判断</div>
          <ul className="notes-list">
            {(insight.strengths || []).map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
        <div className="insight-block">
          <div className="section-title">风险提示</div>
          <ul className="notes-list">
            {(insight.risks || []).map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </div>
      <div className="insight-block">
        <div className="section-title">下一步建议</div>
        <ul className="notes-list">
          {(insight.next_steps || []).map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </div>
      <div className="confidence-row">
        <span>结论置信度</span>
        <strong>{formatPct(insight.confidence)}</strong>
      </div>
    </div>
  );
}

function StanceBar({ distribution }) {
  const entries = Object.entries(distribution || {}).filter(([, count]) => count > 0);
  if (!entries.length) {
    return <div className="stance-bar empty">无 stance 样本</div>;
  }
  const total = entries.reduce((sum, [, count]) => sum + Number(count || 0), 0) || 1;
  const palette = {
    bull: "#1d73d1",
    hold: "#8395aa",
    bear: "#d14b6a",
    reduce: "#e49d37",
    exit: "#c0392b",
    add: "#2fa06d",
    pass: "#98a2b3",
  };
  return (
    <div className="stance-bar">
      {entries.map(([stance, count]) => {
        const pct = (Number(count) / total) * 100;
        return (
          <span
            key={stance}
            className="stance-segment"
            style={{ width: `${pct}%`, background: palette[stance] || "#5d6c7b" }}
            title={`${stance}: ${count}`}
          >
            {pct >= 16 ? `${stance} ${count}` : ""}
          </span>
        );
      })}
    </div>
  );
}

function BottomAgentCard({ signal, rank, isTop }) {
  const influence = Number(signal.influence_weight || 0);
  return (
    <div className={`bottom-agent-card ${isTop ? "top-ranked" : ""}`}>
      <div className="agent-card-head">
        <div className="agent-card-rank">#{rank}</div>
        <div className="agent-card-title">
          <strong>{signal.agent_label}</strong>
          <span>{signal.persona_summary || signal.agent_id}</span>
        </div>
        <div className="agent-card-pill">
          {signal.used_fallback ? "Fallback" : "LLM"} · 置信 {formatPct(signal.confidence)}
        </div>
      </div>

      <div className="agent-card-influence">
        <span>Top 可信度权重</span>
        <div className="influence-track">
          <div
            className="influence-fill"
            style={{ width: `${Math.min(100, influence * 100).toFixed(0)}%` }}
          />
        </div>
        <strong>{formatPct(influence)}</strong>
      </div>

      <div className="agent-card-metrics">
        <div>
          <span>虚拟 7d</span>
          <strong className={signal.virtual_return_7d >= 0 ? "up" : "down"}>
            {formatPct(signal.virtual_return_7d)}
          </strong>
        </div>
        <div>
          <span>虚拟 30d</span>
          <strong className={signal.virtual_return_30d >= 0 ? "up" : "down"}>
            {formatPct(signal.virtual_return_30d)}
          </strong>
        </div>
        <div>
          <span>累计</span>
          <strong className={signal.virtual_total_return >= 0 ? "up" : "down"}>
            {formatPct(signal.virtual_total_return)}
          </strong>
        </div>
        <div>
          <span>7d Sharpe</span>
          <strong>{formatNumber(signal.virtual_sharpe_7d, 2)}</strong>
        </div>
        <div>
          <span>Regime 命中</span>
          <strong>{formatPct(signal.regime_accuracy)}</strong>
        </div>
        <div>
          <span>虚拟最大回撤</span>
          <strong className="down">{formatPct(signal.virtual_max_drawdown)}</strong>
        </div>
        <div>
          <span>持仓数</span>
          <strong>{signal.position_count || 0}</strong>
        </div>
        <div>
          <span>现金偏好</span>
          <strong>{formatPct(signal.cash_bias)}</strong>
        </div>
      </div>

      <div className="agent-card-stance">
        <div className="section-title small">Stance 分布</div>
        <StanceBar distribution={signal.stance_distribution} />
      </div>

      {signal.market_view ? (
        <div className="agent-card-view">
          <span>市场判断</span>
          <p>{signal.market_view}</p>
        </div>
      ) : null}

      {signal.top_picks?.length ? (
        <div className="agent-card-picks">
          <div className="section-title small">重点持仓候选</div>
          <table className="mini-table">
            <thead>
              <tr>
                <th>股票</th>
                <th>立场</th>
                <th>目标权重</th>
                <th>置信</th>
                <th>期限</th>
              </tr>
            </thead>
            <tbody>
              {signal.top_picks.map((pick) => (
                <tr key={pick.symbol}>
                  <td>{pick.symbol}</td>
                  <td>{pick.final_stance}</td>
                  <td>{formatPct(pick.target_weight)}</td>
                  <td>{formatPct(pick.final_confidence)}</td>
                  <td>{pick.horizon_days}d</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </div>
  );
}

function TopAgentSummaryPanel({ decision, trace }) {
  if (!decision) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>Top Agent · Meta-Arbitrage</h3>
            <p>Top Agent 综合三位 Bottom 的虚拟盘与市场状态给出最终仓位。</p>
          </div>
        </div>
        <div className="empty-cell">暂无多智能体决策记录。</div>
      </div>
    );
  }

  return (
    <div className="panel top-agent-panel">
      <div className="panel-header">
        <div>
          <h3>Top Agent · Meta-Arbitrage 裁决</h3>
          <p>{decision.summary || "综合三位 Bottom 的虚拟业绩与市场状态进行信用分配。"}</p>
        </div>
        <div className="panel-pill">
          {decision.used_fallback ? "Top Fallback" : "LLM 决策"} · 置信 {formatPct(decision.confidence)}
        </div>
      </div>

      {decision.market_view ? (
        <div className="decision-note">市场判断：{decision.market_view}</div>
      ) : null}

      <div className="stats-list">
        <div>
          <span>调仓日</span>
          <strong>{decision.rebalance_date}</strong>
        </div>
        <div>
          <span>Regime</span>
          <strong>{decision.regime_label || "--"}</strong>
        </div>
        <div>
          <span>Top 现金偏好</span>
          <strong>{formatPct(decision.cash_bias)}</strong>
        </div>
        <div>
          <span>持仓现金权重</span>
          <strong>{formatPct(decision.portfolio_cash_weight || 0)}</strong>
        </div>
        <div>
          <span>最终入选</span>
          <strong>{decision.selected_symbols.join(", ") || "--"}</strong>
        </div>
        <div>
          <span>剔除</span>
          <strong>{decision.rejected_symbols.join(", ") || "--"}</strong>
        </div>
      </div>

      {trace?.key_reasoning ? (
        <div className="decision-note section-top-gap">
          <strong>Top 推理要点：</strong> {trace.key_reasoning}
        </div>
      ) : null}

      {(trace?.consensus_symbols?.length || trace?.divergence_symbols?.length) ? (
        <div className="top-signal-grid section-top-gap">
          <div>
            <div className="section-title small">共识（bottom 一致看好）</div>
            <div className="chip-row">
              {trace.consensus_symbols?.length
                ? trace.consensus_symbols.map((sym) => (
                    <span key={sym} className="chip chip-consensus">
                      {sym}
                    </span>
                  ))
                : <span className="chip empty">无</span>}
            </div>
          </div>
          <div>
            <div className="section-title small">分歧（观点不一致）</div>
            <div className="chip-row">
              {trace.divergence_symbols?.length
                ? trace.divergence_symbols.map((sym) => (
                    <span key={sym} className="chip chip-divergence">
                      {sym}
                    </span>
                  ))
                : <span className="chip empty">无</span>}
            </div>
          </div>
        </div>
      ) : null}

      {decision.fallback_reason ? (
        <div className="decision-note">回退原因：{decision.fallback_reason}</div>
      ) : null}

      {decision.candidate_signals?.length ? (
        <table className="section-top-gap">
          <thead>
            <tr>
              <th>股票</th>
              <th>总分</th>
              <th>近期事件</th>
              <th>行业</th>
              <th>Top 权重</th>
            </tr>
          </thead>
          <tbody>
            {decision.candidate_signals.map((item) => (
              <tr key={item.symbol}>
                <td>{item.symbol}</td>
                <td>{formatNumber(item.total_score, 4)}</td>
                <td>{item.recent_event_types?.join(", ") || "--"}</td>
                <td>{item.industry}</td>
                <td>{formatPct(decision.target_weights[item.symbol] || 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </div>
  );
}

function BottomAgentsPanel({ trace }) {
  if (!trace?.bottom_signals?.length) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>Bottom Agents · 异质交易员（虚拟盘）</h3>
            <p>三位 Bottom 各自独立交易，Top Agent 据其虚拟业绩分配可信度。</p>
          </div>
        </div>
        <div className="empty-cell">暂无 Bottom Agent 信号快照。</div>
      </div>
    );
  }

  return (
    <div className="panel bottom-agents-panel">
      <div className="panel-header">
        <div>
          <h3>Bottom Agents · 异质交易员（虚拟盘）</h3>
          <p>
            三位 persona 并行独立交易，业绩在影子账户里滚动；Top Agent 的可信度权重即为
            "隐性竞争"的结果。
          </p>
        </div>
        {trace.credibility_ranking?.length ? (
          <div className="panel-pill">
            可信度排序：{trace.credibility_ranking.join(" > ")}
          </div>
        ) : null}
      </div>
      <div className="bottom-agent-grid">
        {trace.bottom_signals.map((signal, index) => (
          <BottomAgentCard
            key={signal.agent_id}
            signal={signal}
            rank={index + 1}
            isTop={index === 0}
          />
        ))}
      </div>
    </div>
  );
}

function MultiAgentDecisionSection({ decisions }) {
  if (!decisions?.length) {
    return (
      <>
        <TopAgentSummaryPanel decision={null} trace={null} />
        <BottomAgentsPanel trace={null} />
      </>
    );
  }
  const latest = decisions[decisions.length - 1];
  const latestActive =
    findLastBy(decisions, (item) => item.candidate_signals?.length > 0) || latest;
  const trace = latestActive.multi_agent_trace || null;
  return (
    <>
      <TopAgentSummaryPanel decision={latestActive} trace={trace} />
      <BottomAgentsPanel trace={trace} />
    </>
  );
}

function MarketContextPanel({ contexts, overlays }) {
  const latestContext = contexts?.length ? contexts[contexts.length - 1] : null;
  const latestOverlay = overlays?.length ? overlays[overlays.length - 1] : null;
  const latestActiveOverlay =
    findLastBy(overlays, (item) => Object.keys(item.adjusted_weights || {}).length > 0) || latestOverlay;
  const isShowingFinalOverlay = latestActiveOverlay === latestOverlay;

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>市场状态与组合约束</h3>
          <p>Top Agent 读取市场状态，再由风险覆盖层把多智能体的权重裁到可执行区间。</p>
        </div>
      </div>
      {latestContext ? (
        <>
          <div className="stats-list">
            <div>
              <span>基准20日收益</span>
              <strong>{formatPct(latestContext.benchmark_20d_return)}</strong>
            </div>
            <div>
              <span>基准60日收益</span>
              <strong>{formatPct(latestContext.benchmark_60d_return)}</strong>
            </div>
            <div>
              <span>市场广度</span>
              <strong>{formatPct(latestContext.universe_breadth)}</strong>
            </div>
            <div>
              <span>平均成交额</span>
              <strong>{formatMoney(latestContext.average_turnover)}</strong>
            </div>
            <div>
              <span>中位 PB</span>
              <strong>{formatNumber(latestContext.median_pb, 2)}</strong>
            </div>
            <div>
              <span>中位 PE</span>
              <strong>{formatNumber(latestContext.median_pe_ttm, 2)}</strong>
            </div>
            <div>
              <span>宏观 regime</span>
              <strong>{latestContext.macro_regime || "--"}</strong>
            </div>
            <div>
              <span>波动 regime</span>
              <strong>{latestContext.vol_regime || "--"}</strong>
            </div>
            <div>
              <span>VIX</span>
              <strong>{formatNumber(latestContext.vix, 2)}</strong>
            </div>
            <div>
              <span>10Y-2Y</span>
              <strong>{formatNumber(latestContext.yield_curve_10y2y, 2)}</strong>
            </div>
          </div>
          {latestContext.macro_news_summary ? (
            <div className="decision-note section-top-gap">
              宏观事件：{latestContext.macro_news_event_type || "--"} / {latestContext.macro_news_polarity || "--"} /{" "}
              {latestContext.macro_news_importance || "--"}。{latestContext.macro_news_summary}
            </div>
          ) : null}
        </>
      ) : (
        <div className="empty-cell">暂无 market context。</div>
      )}
      {latestActiveOverlay ? (
        <>
          <div className="section-title section-top-gap">风险覆盖结果</div>
          {!isShowingFinalOverlay && latestOverlay && Object.keys(latestOverlay.adjusted_weights || {}).length === 0 ? (
            <div className="decision-note">
              最后一次调仓日风险覆盖为空；当前展示的是最近一次非空风险覆盖结果。
            </div>
          ) : null}
          <div className="stats-list">
            <div>
              <span>总仓位</span>
              <strong>{formatPct(latestActiveOverlay.gross_exposure)}</strong>
            </div>
            <div>
              <span>预估换手率</span>
              <strong>{formatPct(latestActiveOverlay.estimated_turnover_ratio)}</strong>
            </div>
            <div>
              <span>移除标的</span>
              <strong>{latestActiveOverlay.removed_symbols.join(", ") || "--"}</strong>
            </div>
            <div>
              <span>降权标的</span>
              <strong>{latestActiveOverlay.capped_symbols.join(", ") || "--"}</strong>
            </div>
          </div>
          {latestActiveOverlay.industry_exposures?.length ? (
            <table className="section-top-gap">
              <thead>
                <tr>
                  <th>行业</th>
                  <th>权重</th>
                </tr>
              </thead>
              <tbody>
                {latestActiveOverlay.industry_exposures.map((item) => (
                  <tr key={item.industry}>
                    <td>{item.industry}</td>
                    <td>{formatPct(item.weight)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
          {latestActiveOverlay.notes?.length ? (
            <ul className="notes-list section-top-gap">
              {latestActiveOverlay.notes.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          ) : null}
        </>
      ) : null}
    </div>
  );
}

function OverlayBenchmarkPanel({ comparison }) {
  if (!comparison) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>规则基线对照</h3>
            <p>开启多智能体 overlay 后，会自动生成同区间规则基线。</p>
          </div>
        </div>
        <div className="empty-cell">当前结果没有规则基线对照。</div>
      </div>
    );
  }

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>规则基线对照</h3>
          <p>{comparison.summary}</p>
        </div>
      </div>
      <div className="stats-list">
        <div>
          <span>规则累计收益</span>
          <strong>{formatPct(comparison.baseline_metrics.total_return)}</strong>
        </div>
        <div>
          <span>收益差值</span>
          <strong>{formatPct(comparison.total_return_delta)}</strong>
        </div>
        <div>
          <span>年化差值</span>
          <strong>{formatPct(comparison.annual_return_delta)}</strong>
        </div>
        <div>
          <span>回撤差值</span>
          <strong>{formatPct(comparison.max_drawdown_delta)}</strong>
        </div>
        <div>
          <span>夏普差值</span>
          <strong>{formatNumber(comparison.sharpe_ratio_delta, 3)}</strong>
        </div>
        <div>
          <span>超额收益差值</span>
          <strong>{formatPct(comparison.excess_return_delta)}</strong>
        </div>
      </div>
    </div>
  );
}

function EventTagPanel({ tags }) {
  if (!tags?.length) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>事件标签</h3>
            <p>研究链路会把事件、财务与趋势信号折叠成结构化标签。</p>
          </div>
        </div>
        <div className="empty-cell">当前结果没有事件标签。</div>
      </div>
    );
  }

  const latestTags = tags.slice(-12).reverse();
  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>事件标签</h3>
          <p>最近一次回测生成的结构化事件标签。</p>
        </div>
      </div>
      <div className="tag-grid">
        {latestTags.map((tag, index) => (
          <div
            key={`${tag.symbol}-${tag.trade_date}-${tag.label}-${index}`}
            className={`tag-card ${tag.sentiment === "negative" ? "tag-negative" : "tag-positive"}`}
          >
            <span>{tag.symbol}</span>
            <strong>{tag.label}</strong>
            <em>{tag.category}</em>
          </div>
        ))}
      </div>
    </div>
  );
}

function DatasetCoveragePanel({ detail }) {
  if (!detail) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>数据集覆盖</h3>
            <p>选择数据集后，这里会显示美股数据层覆盖情况。</p>
          </div>
        </div>
        <div className="empty-cell">暂无数据集详情。</div>
      </div>
    );
  }

  const { summary, coverage } = detail;
  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>数据集覆盖</h3>
          <p>{summary.name}</p>
        </div>
        <div className="panel-pill">{summary.source_type}</div>
      </div>
      <div className="stats-list">
        <div>
          <span>股票日线</span>
          <strong>{coverage.bar_count}</strong>
        </div>
        <div>
          <span>daily_basic</span>
          <strong>{coverage.daily_basic_count}</strong>
        </div>
        <div>
          <span>财务指标</span>
          <strong>{coverage.financial_count}</strong>
        </div>
        <div>
          <span>结构化事件</span>
          <strong>{coverage.event_count}</strong>
        </div>
        <div>
          <span>新闻事件</span>
          <strong>{coverage.news_event_count}</strong>
        </div>
        <div>
          <span>财报事件</span>
          <strong>{coverage.earnings_event_count}</strong>
        </div>
        <div>
          <span>电话会</span>
          <strong>{coverage.transcript_event_count}</strong>
        </div>
        <div>
          <span>分析师预期</span>
          <strong>{coverage.estimate_event_count}</strong>
        </div>
        <div>
          <span>停牌记录</span>
          <strong>{coverage.suspension_days}</strong>
        </div>
        <div>
          <span>分红事件</span>
          <strong>{coverage.dividend_events}</strong>
        </div>
        <div>
          <span>业绩事件</span>
          <strong>{coverage.earnings_events}</strong>
        </div>
        <div>
          <span>披露计划</span>
          <strong>{coverage.disclosure_events}</strong>
        </div>
      </div>
      {summary.notes?.length ? (
        <ul className="notes-list section-top-gap">
          {summary.notes.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function RiskReportPanel({ report }) {
  if (!report) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>风险与约束命中</h3>
            <p>运行回测后显示组合约束和过滤命中情况。</p>
          </div>
        </div>
        <div className="empty-cell">暂无风险报告。</div>
      </div>
    );
  }

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>风险与约束命中</h3>
          <p>重点检查集中度、换手、约束命中和回撤窗口。</p>
        </div>
      </div>
      <div className="stats-list">
        <div>
          <span>平均持仓数</span>
          <strong>{formatNumber(report.avg_position_count)}</strong>
        </div>
        <div>
          <span>峰值集中度</span>
          <strong>{formatPct(report.peak_position_weight)}</strong>
        </div>
        <div>
          <span>换手比</span>
          <strong>{formatNumber(report.turnover_ratio)}</strong>
        </div>
        <div>
          <span>流动性过滤</span>
          <strong>{report.liquidity_filtered_signals}</strong>
        </div>
        <div>
          <span>上市天数过滤</span>
          <strong>{report.listing_filtered_signals}</strong>
        </div>
        <div>
          <span>仓位上限约束</span>
          <strong>{report.weight_capped_orders}</strong>
        </div>
      </div>
      {report.drawdown_windows?.length ? (
        <table className="section-top-gap">
          <thead>
            <tr>
              <th>开始</th>
              <th>低点</th>
              <th>恢复</th>
              <th>回撤</th>
            </tr>
          </thead>
          <tbody>
            {report.drawdown_windows.map((window) => (
              <tr key={`${window.start_date}-${window.trough_date}`}>
                <td>{window.start_date}</td>
                <td>{window.trough_date}</td>
                <td>{window.end_date || "未恢复"}</td>
                <td>{formatPct(window.drawdown)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </div>
  );
}

function RobustnessPanel({ report }) {
  if (!report) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>稳健性与 OOS 摘要</h3>
            <p>运行回测后显示样本内外摘要、年度和月度表现。</p>
          </div>
        </div>
        <div className="empty-cell">暂无稳健性报告。</div>
      </div>
    );
  }

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>稳健性与 OOS 摘要</h3>
          <p>当前先接出现有 robustness report，后续可继续升级成 walk-forward 视图。</p>
        </div>
      </div>
      <div className="stats-list">
        <div>
          <span>样本内收益</span>
          <strong>{formatPct(report.in_sample_return)}</strong>
        </div>
        <div>
          <span>样本外收益</span>
          <strong>{formatPct(report.out_of_sample_return)}</strong>
        </div>
        <div>
          <span>基准全周期收益</span>
          <strong>{formatPct(report.full_period_benchmark_return)}</strong>
        </div>
        <div>
          <span>正收益月份</span>
          <strong>{report.positive_months}</strong>
        </div>
        <div>
          <span>负收益月份</span>
          <strong>{report.negative_months}</strong>
        </div>
      </div>
      {report.yearly_returns?.length ? (
        <table className="section-top-gap">
          <thead>
            <tr>
              <th>年份</th>
              <th>策略收益</th>
              <th>基准收益</th>
              <th>超额收益</th>
            </tr>
          </thead>
          <tbody>
            {report.yearly_returns.map((item) => (
              <tr key={item.year}>
                <td>{item.year}</td>
                <td>{formatPct(item.return_rate)}</td>
                <td>{formatPct(item.benchmark_return)}</td>
                <td>{formatPct(item.excess_return)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      {report.monthly_returns?.length ? (
        <div className="month-grid section-top-gap">
          {report.monthly_returns.map((item) => (
            <div
              key={item.month}
              className={`month-card ${item.return_rate >= 0 ? "month-up" : "month-down"}`}
            >
              <span>{item.month}</span>
              <strong>{formatPct(item.return_rate)}</strong>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function NotesPanel({ notes, llmHealth }) {
  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>工作台状态</h3>
          <p>这里同时显示模型连接状态和最近一次回测备注，方便快速判断研究链路是否可用。</p>
        </div>
        {llmHealth ? (
          <div className={`panel-pill ${llmHealth.status === "ok" ? "status-ok" : "status-warning"}`}>
            LLM {llmHealth.status}
          </div>
        ) : null}
      </div>
      {llmHealth ? (
        <div className="stats-list">
          <div>
            <span>模型</span>
            <strong>{llmHealth.model || "--"}</strong>
          </div>
          <div>
            <span>Base URL</span>
            <strong>{llmHealth.base_url || "--"}</strong>
          </div>
          <div>
            <span>连接状态</span>
            <strong>{llmHealth.detail || "--"}</strong>
          </div>
        </div>
      ) : null}
      {notes?.length ? (
        <ul className="notes-list section-top-gap">
          {notes.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      ) : (
        <div className="empty-cell">暂无运行备注。</div>
      )}
    </div>
  );
}

function RecentTradesPanel({ trades }) {
  if (!trades?.length) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>最近成交</h3>
            <p>展示最近 10 笔成交，便于检查调仓与成交口径。</p>
          </div>
        </div>
        <div className="empty-cell">当前回测没有成交记录。</div>
      </div>
    );
  }

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>最近成交</h3>
          <p>展示最近 10 笔成交。</p>
        </div>
      </div>
      <table>
        <thead>
          <tr>
            <th>日期</th>
            <th>股票</th>
            <th>方向</th>
            <th>数量</th>
            <th>价格</th>
          </tr>
        </thead>
        <tbody>
          {trades.slice(-10).reverse().map((trade, index) => (
            <tr key={`${trade.trade_date}-${trade.symbol}-${trade.side}-${index}`}>
              <td>{trade.trade_date}</td>
              <td>{trade.symbol}</td>
              <td>{trade.side}</td>
              <td>{trade.quantity}</td>
              <td>{formatNumber(trade.price, 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function USStockPage() {
  const [datasets, setDatasets] = useState([]);
  const [strategies, setStrategies] = useState([]);
  const [experiments, setExperiments] = useState([]);
  const [datasetDetail, setDatasetDetail] = useState(null);
  const [result, setResult] = useState(null);
  const [compareResult, setCompareResult] = useState(null);
  const [selectedExperimentIds, setSelectedExperimentIds] = useState([]);
  const [activeExperimentId, setActiveExperimentId] = useState("");
  const [llmHealth, setLlmHealth] = useState(null);
  const [loadingBacktest, setLoadingBacktest] = useState(false);
  const [loadingImport, setLoadingImport] = useState(false);
  const [loadingCompare, setLoadingCompare] = useState(false);
  const [error, setError] = useState("");
  const [importMessage, setImportMessage] = useState("");
  const [backtestForm, setBacktestForm] = useState(defaultBacktestForm);
  const [importForm, setImportForm] = useState(defaultImportForm);
  const [deepInsight, setDeepInsight] = useState(null);
  const [deepInsightLoading, setDeepInsightLoading] = useState(false);
  const [deepInsightError, setDeepInsightError] = useState("");

  const activeDataset = useMemo(
    () => datasets.find((item) => item.dataset_id === backtestForm.dataset_id),
    [datasets, backtestForm.dataset_id],
  );

  const resolvedBenchmarkSymbol = useMemo(
    () => datasetDetail?.summary?.benchmark_symbol ?? activeDataset?.benchmark_symbol ?? null,
    [datasetDetail, activeDataset],
  );

  useEffect(() => {
    setDeepInsight(null);
    setDeepInsightError("");
  }, [result?.experiment_id]);

  const selectedStrategy = useMemo(
    () => strategies.find((item) => item.strategy_id === backtestForm.strategy_id),
    [strategies, backtestForm.strategy_id],
  );

  async function loadWorkbench() {
    const response = await fetch(`${API_BASE}/workbench/bootstrap?limit=20`);
    const payload = await parseApiResponse(response);
    setDatasets(payload.datasets || []);
    setStrategies(payload.strategies || []);
    setExperiments(payload.experiments || []);
    setLlmHealth(payload.llm_health || null);
  }

  useEffect(() => {
    loadWorkbench().catch(() => {
      setError("美股页面初始化失败，请确认后端服务已经启动。");
    });
  }, []);

  useEffect(() => {
    if (!datasets.length) return;
    const currentExists = datasets.some((item) => item.dataset_id === backtestForm.dataset_id);
    if (!currentExists) {
      setBacktestForm((current) => ({ ...current, dataset_id: datasets[0].dataset_id }));
    }
  }, [datasets, backtestForm.dataset_id]);

  useEffect(() => {
    if (!strategies.length) return;
    const currentExists = strategies.some((item) => item.strategy_id === backtestForm.strategy_id);
    if (!currentExists) {
      setBacktestForm((current) => ({ ...current, strategy_id: strategies[0].strategy_id }));
    }
  }, [strategies, backtestForm.strategy_id]);

  useEffect(() => {
    if (!backtestForm.dataset_id) return;
    fetch(`${API_BASE}/datasets/${backtestForm.dataset_id}`)
      .then((response) => parseApiResponse(response))
      .then((payload) => setDatasetDetail(payload))
      .catch(() => setDatasetDetail(null));
  }, [backtestForm.dataset_id]);

  useEffect(() => {
    if (!selectedStrategy) return;
    const nextParameters = {};
    Object.entries(selectedStrategy.parameter_schema || {}).forEach(([key, schema]) => {
      nextParameters[key] = backtestForm.parameters[key] ?? schema.default;
    });
    setBacktestForm((current) => ({ ...current, parameters: nextParameters }));
  }, [backtestForm.strategy_id, selectedStrategy]);

  async function refreshExperiments() {
    const response = await fetch(`${API_BASE}/experiments?limit=20`);
    setExperiments(await parseApiResponse(response));
  }

  async function runBacktest(event) {
    event.preventDefault();
    setLoadingBacktest(true);
    setError("");
    try {
      const payload = {
        ...backtestForm,
        symbol_whitelist: parseListInput(backtestForm.symbol_whitelist_text || ""),
      };
      delete payload.symbol_whitelist_text;
      const seedRaw = String(backtestForm.llm_seed ?? "").trim();
      payload.llm_seed = seedRaw === "" ? null : Number.parseInt(seedRaw, 10);
      if (Number.isNaN(payload.llm_seed)) payload.llm_seed = null;
      const response = await fetch(`${API_BASE}/backtests/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await parseApiResponse(response);
      setResult(data);
      setCompareResult(null);
      setSelectedExperimentIds([]);
      setActiveExperimentId(data.experiment_id);
      setImportMessage("");
      await refreshExperiments();
    } catch (runError) {
      setError(runError.message || "美股回测失败");
    } finally {
      setLoadingBacktest(false);
    }
  }

  async function fetchDeepResearchInsight() {
    if (!result) return;
    setDeepInsightLoading(true);
    setDeepInsightError("");
    try {
      const response = await fetch("/api/research/deep-insight", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildDeepResearchInsightPayload(result)),
      });
      const payload = await parseApiResponse(response);
      setDeepInsight(payload);
    } catch (insightError) {
      setDeepInsight(null);
      setDeepInsightError(
        typeof insightError?.message === "string" ? insightError.message : "深度解读请求失败。",
      );
    } finally {
      setDeepInsightLoading(false);
    }
  }

  async function importFmp(event) {
    event.preventDefault();
    setLoadingImport(true);
    setError("");
    setImportMessage("");
    try {
      const payload = {
        market_id: "us_stock",
        ...importForm,
        symbols: parseListInput(importForm.symbols_text),
      };
      const response = await fetch(`${API_BASE}/data/import/fmp`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await parseApiResponse(response);
      setImportMessage(`数据集 ${data.dataset_id} 导入完成，已写入本地数据库。`);
      await loadWorkbench();
      setBacktestForm((current) => ({ ...current, dataset_id: data.dataset_id }));
    } catch (importError) {
      setError(importError.message || "FMP 美股数据导入失败");
    } finally {
      setLoadingImport(false);
    }
  }

  async function loadExperiment(experimentId) {
    setError("");
    try {
      const response = await fetch(`${API_BASE}/experiments/${experimentId}`);
      const data = await parseApiResponse(response);
      setResult(data.result);
      setBacktestForm({
        ...data.result.request,
        symbol_whitelist_text: toTextAreaValue(data.result.request.symbol_whitelist || []),
      });
      setActiveExperimentId(experimentId);
      setCompareResult(null);
    } catch (loadError) {
      setError(loadError.message || "加载美股实验失败");
    }
  }

  function toggleExperimentSelection(experimentId) {
    setSelectedExperimentIds((current) => {
      if (current.includes(experimentId)) {
        return current.filter((item) => item !== experimentId);
      }
      if (current.length >= 5) {
        return current;
      }
      return [...current, experimentId];
    });
  }

  async function compareExperiments() {
    if (selectedExperimentIds.length < 2) {
      setError("至少选择两个实验才能对比。");
      return;
    }
    setLoadingCompare(true);
    setError("");
    try {
      const response = await fetch(`${API_BASE}/experiments/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ experiment_ids: selectedExperimentIds }),
      });
      const payload = await parseApiResponse(response);
      setCompareResult(payload);
    } catch (compareError) {
      setError(compareError.message || "实验对比失败。");
    } finally {
      setLoadingCompare(false);
    }
  }

  return (
    <div className="app-shell us-page-shell">
      <aside className="control-panel">
        <div className="brand">
          <div className="eyebrow us-eyebrow">US Multi-Agent</div>
          <h1>美股多智能体研究台</h1>
          <p>
            三位异质 Bottom Agents 并行虚拟交易，Top Agent 做 Meta-Arbitrage 综合决策。
            工作流按数据导入、多智能体回测、风险审查和实验对比来组织。
          </p>
        </div>

        <div className="strategy-note us-status-card">
          <div className="section-title">工作台状态</div>
          <div className="workbench-status">
            <div>
              <span>研究引擎</span>
              <strong>{selectedStrategy?.name || backtestForm.strategy_id}</strong>
            </div>
            <div>
              <span>LLM 状态</span>
              <strong>{llmHealth?.status || "--"}</strong>
            </div>
            <div>
              <span>历史实验</span>
              <strong>{experiments.length} 个</strong>
            </div>
          </div>
        </div>

        <form className="config-form compact-gap" onSubmit={importFmp}>
          <div className="form-card">
            <div className="section-title">数据导入</div>
            <label>
              数据集名称
              <input
                type="text"
                value={importForm.name}
                onChange={(event) => setImportForm((current) => ({ ...current, name: event.target.value }))}
                placeholder="可选，默认自动命名"
              />
            </label>
            <label>
              股票代码列表
              <textarea
                rows={4}
                value={importForm.symbols_text}
                onChange={(event) =>
                  setImportForm((current) => ({ ...current, symbols_text: event.target.value.toUpperCase() }))
                }
                placeholder="AAPL, MSFT, NVDA, JPM, XOM"
              />
            </label>
            <div className="split-fields">
              <label>
                开始日期
                <input
                  type="date"
                  value={importForm.start_date}
                  onChange={(event) =>
                    setImportForm((current) => ({ ...current, start_date: event.target.value }))
                  }
                />
              </label>
              <label>
                结束日期
                <input
                  type="date"
                  value={importForm.end_date}
                  onChange={(event) =>
                    setImportForm((current) => ({ ...current, end_date: event.target.value }))
                  }
                />
              </label>
            </div>
            <div className="split-fields">
              <label>
                基准 ETF
                <input
                  type="text"
                  value={importForm.benchmark_symbol}
                  onChange={(event) =>
                    setImportForm((current) => ({
                      ...current,
                      benchmark_symbol: event.target.value.toUpperCase(),
                    }))
                  }
                />
              </label>
              <label>
                最多导入
                <input
                  type="number"
                  min="1"
                  max="50"
                  value={importForm.symbol_limit}
                  onChange={(event) =>
                    setImportForm((current) => ({
                      ...current,
                      symbol_limit: Number(event.target.value) || current.symbol_limit,
                    }))
                  }
                />
              </label>
            </div>
            <button className="secondary-button" type="submit" disabled={loadingImport}>
              {loadingImport ? "导入中..." : "从 FMP 导入"}
            </button>
          </div>
        </form>

        <form className="config-form" onSubmit={runBacktest}>
          <div className="form-card">
            <div className="section-title">回测配置</div>
            <label>
              实验名称
              <input
                type="text"
                value={backtestForm.experiment_name || ""}
                onChange={(event) =>
                  setBacktestForm((current) => ({
                    ...current,
                    experiment_name: event.target.value,
                  }))
                }
                placeholder="可选，默认自动命名"
              />
            </label>
            <div className="split-fields">
              <label>
                数据集
                <select
                  value={backtestForm.dataset_id}
                  onChange={(event) =>
                    setBacktestForm((current) => ({ ...current, dataset_id: event.target.value }))
                  }
                >
                  {datasets.map((item) => (
                    <option key={item.dataset_id} value={item.dataset_id}>
                      {item.name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                调仓间隔
                <input
                  type="number"
                  value={backtestForm.rebalance_interval}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      rebalance_interval: Number(event.target.value) || current.rebalance_interval,
                    }))
                  }
                />
              </label>
            </div>
            <div className="split-fields">
              <label>
                初始资金
                <input
                  type="number"
                  value={backtestForm.initial_capital}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      initial_capital: Number(event.target.value) || current.initial_capital,
                    }))
                  }
                />
              </label>
              <label>
                最大持仓数
                <input
                  type="number"
                  value={backtestForm.max_positions}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      max_positions: Number(event.target.value) || current.max_positions,
                    }))
                  }
                />
              </label>
            </div>
            <div className="split-fields">
              <label>
                单票权重上限
                <input
                  type="number"
                  step="0.01"
                  value={backtestForm.max_position_weight}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      max_position_weight: Number(event.target.value) || current.max_position_weight,
                    }))
                  }
                />
              </label>
              <label>
                最低成交额
                <input
                  type="number"
                  value={backtestForm.min_turnover}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      min_turnover: Number(event.target.value) || current.min_turnover,
                    }))
                  }
                />
              </label>
            </div>
            <div className="split-fields">
              <label>
                候选上限
                <input
                  type="number"
                  value={backtestForm.agent_max_candidates}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      agent_max_candidates: Number(event.target.value) || current.agent_max_candidates,
                    }))
                  }
                />
              </label>
              <label>
                总仓位上限
                <input
                  type="number"
                  step="0.01"
                  value={backtestForm.max_gross_exposure}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      max_gross_exposure: Number(event.target.value) || current.max_gross_exposure,
                    }))
                  }
                />
              </label>
            </div>
            <div className="split-fields">
              <label>
                执行档位
                <select
                  value={backtestForm.execution_profile}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      execution_profile: event.target.value,
                    }))
                  }
                >
                  <option value="research">research · 研究默认（去印花税/终止惩罚）</option>
                  <option value="frictionless">frictionless · 零成本（对齐学术基线）</option>
                  <option value="realistic">realistic · 严格成本（稳健性检验）</option>
                </select>
              </label>
              <label>
                LLM 种子
                <input
                  type="number"
                  min="0"
                  value={backtestForm.llm_seed}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      llm_seed: event.target.value,
                    }))
                  }
                  placeholder="留空=不固定；填 int 则可复现"
                />
              </label>
            </div>
            <div className="split-fields">
              <label>
                清空 Agent 记忆
                <select
                  value={backtestForm.reset_agent_memory ? "on" : "off"}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      reset_agent_memory: event.target.value === "on",
                    }))
                  }
                >
                  <option value="off">保留（跨回测学习）</option>
                  <option value="on">清空（可复现实验）</option>
                </select>
              </label>
              <label>
                Agent Overlay
                <select
                  value={backtestForm.enable_agent_overlay ? "on" : "off"}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      enable_agent_overlay: event.target.value === "on",
                    }))
                  }
                >
                  <option value="on">开启</option>
                  <option value="off">关闭</option>
                </select>
              </label>
            </div>
            <div className="split-fields">
              <label>
                行业权重上限
                <input
                  type="number"
                  step="0.01"
                  value={backtestForm.max_industry_weight}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      max_industry_weight: Number(event.target.value) || current.max_industry_weight,
                    }))
                  }
                />
              </label>
            </div>
            <label>
              股票白名单
              <input
                type="text"
                value={backtestForm.symbol_whitelist_text}
                onChange={(event) =>
                  setBacktestForm((current) => ({
                    ...current,
                    symbol_whitelist_text: event.target.value.toUpperCase(),
                  }))
                }
                placeholder="AAPL, MSFT, NVDA"
              />
            </label>
          </div>

          <div className="strategy-note">
            <div className="section-title">研究引擎</div>
            <p>{selectedStrategy?.description || "当前后端尚未返回策略说明。"}</p>
          </div>

          <details className="strategy-note advanced-panel">
            <summary className="details-summary">高级设置</summary>
            <div className="parameter-fields section-top-gap">
              <label>
                后端 strategy_id
                <select
                  value={backtestForm.strategy_id}
                  onChange={(event) =>
                    setBacktestForm((current) => ({ ...current, strategy_id: event.target.value }))
                  }
                >
                  {strategies.map((item) => (
                    <option key={item.strategy_id} value={item.strategy_id}>
                      {item.name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                LLM 模型覆盖
                <input
                  type="text"
                  value={backtestForm.agent_model || ""}
                  onChange={(event) =>
                    setBacktestForm((current) => ({ ...current, agent_model: event.target.value }))
                  }
                  placeholder="留空则使用后端默认模型"
                />
              </label>
            </div>
            {selectedStrategy && Object.keys(selectedStrategy.parameter_schema || {}).length ? (
              <div className="parameter-group section-top-gap">
                <div className="section-title">策略参数</div>
                <div className="parameter-fields">
                  {Object.entries(selectedStrategy.parameter_schema).map(([key, schema]) => (
                    <label key={key}>
                      {parameterLabels[key] || key}
                      <input
                        type="number"
                        step={schema.type === "float" ? "0.01" : "1"}
                        value={backtestForm.parameters[key] ?? schema.default}
                        onChange={(event) =>
                          setBacktestForm((current) => ({
                            ...current,
                            parameters: {
                              ...current.parameters,
                              [key]:
                                schema.type === "integer"
                                  ? Number.parseInt(event.target.value, 10) || 0
                                  : Number(event.target.value) || 0,
                            },
                          }))
                        }
                      />
                    </label>
                  ))}
                </div>
              </div>
            ) : null}
          </details>

          <button className="run-button us-run-button" type="submit" disabled={loadingBacktest}>
            {loadingBacktest ? "回测中..." : "运行多智能体美股回测"}
          </button>
        </form>
      </aside>

      <main className="workspace">
        <section className="hero-panel us-hero-panel">
          <div>
            <div className="eyebrow us-eyebrow">US Research Lab</div>
            <h2>日频多智能体回测工作台</h2>
            <p>
              当前数据集：{activeDataset?.name || "--"} · 研究引擎：
              {selectedStrategy?.name || backtestForm.strategy_id}
            </p>
          </div>
          <div className="hero-stats">
            <div>
              <span>市场</span>
              <strong>US Stock</strong>
            </div>
            <div>
              <span>基准</span>
              <strong>{activeDataset?.benchmark_symbol || "SPY"}</strong>
            </div>
            <div>
              <span>数据集股票数</span>
              <strong>{activeDataset?.symbol_count ?? "--"}</strong>
            </div>
          </div>
        </section>

        {error ? <div className="error-banner">{error}</div> : null}
        {importMessage ? <div className="success-banner">{importMessage}</div> : null}

        <section className="metrics-grid">
          <MetricCard
            label="累计收益"
            value={result ? formatPct(result.metrics.total_return) : "--"}
            tone={result?.metrics.total_return > 0 ? "positive" : "neutral"}
          />
          <MetricCard
            label="年化收益"
            value={result ? formatPct(result.metrics.annual_return) : "--"}
            tone={result?.metrics.annual_return > 0 ? "positive" : "neutral"}
          />
          <MetricCard
            label="最大回撤"
            value={result ? formatPct(result.metrics.max_drawdown) : "--"}
            tone="warning"
          />
          <MetricCard
            label="超额收益"
            value={result ? formatPct(result.metrics.excess_return) : "--"}
            tone={result?.metrics.excess_return > 0 ? "positive" : "warning"}
          />
          <MetricCard label="夏普比率" value={result ? formatNumber(result.metrics.sharpe_ratio) : "--"} />
          <MetricCard label="成交笔数" value={result ? result.metrics.trade_count : "--"} />
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3>净值与基准</h3>
              <p>
                纵轴为相对期初的累计收益率（%），横轴为交易日；悬停可查看该日策略与基准的收益率及日期。
                {resolvedBenchmarkSymbol
                  ? ` 黄线为基准：${formatBenchmarkDescription(resolvedBenchmarkSymbol)}。`
                  : " 选择数据集后，将显示该数据集绑定的基准指数。"}
              </p>
            </div>
            <div className="panel-pill">{result ? result.experiment_id : "等待运行"}</div>
          </div>
          <EquityLineChart
            points={result?.equity_curve}
            dataKey="equity"
            compareKey="benchmark_equity"
            primaryStroke="#1d73d1"
            compareStroke="#e49d37"
            benchmarkSymbol={resolvedBenchmarkSymbol}
            strategyLineHint="蓝线"
            emptyText="运行美股回测后显示净值曲线。"
          />
        </section>

        <section
          className={SHOW_RULE_BASELINE_PANEL ? "split-panel" : "single-panel"}
        >
          <div>
            <InsightPanel
              insight={result?.agent_insight}
              title="研究助手结论"
              pill={result ? `置信度 ${formatPct(result.agent_insight.confidence)}` : null}
            />
            {result ? (
              <>
                <div className="deep-insight-actions">
                  <button
                    type="button"
                    className="secondary-button"
                    disabled={deepInsightLoading}
                    onClick={() => {
                      void fetchDeepResearchInsight();
                    }}
                  >
                    {deepInsightLoading ? "深度解读中…" : "用 LLM 深度解读"}
                  </button>
                  {deepInsightError ? <span className="muted-error">{deepInsightError}</span> : null}
                </div>
                {deepInsight ? (
                  <>
                    <div className="llm-disclaimer-banner">{deepInsight.disclaimer_zh}</div>
                    <div className="deep-insight-nested">
                      <InsightPanel
                        insight={deepInsight.insight}
                        title="LLM 深度解读"
                        pill="模型生成 · 请核对原始数据"
                      />
                    </div>
                  </>
                ) : null}
              </>
            ) : null}
          </div>
          {SHOW_RULE_BASELINE_PANEL ? (
            <OverlayBenchmarkPanel comparison={result?.overlay_benchmark} />
          ) : null}
        </section>

        <section className="single-panel">
          <MultiAgentDecisionSection decisions={result?.agent_decisions} />
        </section>

        <section className="single-panel">
          <MarketContextPanel contexts={result?.market_contexts} overlays={result?.risk_overlays} />
        </section>

        <section className="split-panel">
          <RiskReportPanel report={result?.risk_report} />
          <RobustnessPanel report={result?.robustness_report} />
        </section>

        <section className="single-panel">
          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>当前持仓</h3>
                <p>展示最近一次回测结果的最终持仓。</p>
              </div>
            </div>
            {result?.latest_positions?.length ? (
              <table>
                <thead>
                  <tr>
                    <th>代码</th>
                    <th>名称</th>
                    <th>行业</th>
                    <th>数量</th>
                    <th>市值</th>
                    <th>权重</th>
                  </tr>
                </thead>
                <tbody>
                  {result.latest_positions.map((item) => (
                    <tr key={`${item.symbol}-${item.trade_date}`}>
                      <td>{item.symbol}</td>
                      <td>{item.name?.trim() ? item.name : "—"}</td>
                      <td>{item.industry?.trim() ? item.industry : "—"}</td>
                      <td>{item.quantity}</td>
                      <td>{formatMoney(item.market_value)}</td>
                      <td>{formatPct(item.weight)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="empty-cell">当前结果最终为空仓。</div>
            )}
          </div>
        </section>

        <section className="single-panel">
          <DatasetCoveragePanel detail={datasetDetail} />
        </section>

        <section className="split-panel">
          <EventTagPanel tags={result?.event_tags} />
          <NotesPanel notes={result?.notes} llmHealth={llmHealth} />
        </section>

        <section className="split-panel">
          <RecentTradesPanel trades={result?.trades} />
          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>历史美股实验</h3>
                <p>支持加载单个实验，或选择多个实验生成对比。</p>
              </div>
              <button
                className="secondary-button small-button"
                type="button"
                disabled={loadingCompare}
                onClick={compareExperiments}
              >
                {loadingCompare ? "对比中..." : "生成实验对比"}
              </button>
            </div>
            <div className="experiment-list">
              {experiments.length ? (
                experiments.map((experiment) => (
                  <div
                    key={experiment.experiment_id}
                    className={`experiment-item ${
                      activeExperimentId === experiment.experiment_id ||
                      selectedExperimentIds.includes(experiment.experiment_id)
                        ? "selected"
                        : ""
                    }`}
                  >
                    <label className="experiment-check">
                      <input
                        type="checkbox"
                        checked={selectedExperimentIds.includes(experiment.experiment_id)}
                        onChange={() => toggleExperimentSelection(experiment.experiment_id)}
                      />
                      <span>加入对比</span>
                    </label>
                    <button
                      type="button"
                      className="experiment-open"
                      onClick={() => loadExperiment(experiment.experiment_id)}
                    >
                      <div className="experiment-header">
                        <strong>{experiment.name || experiment.experiment_id}</strong>
                        <span>{formatPct(experiment.total_return)}</span>
                      </div>
                      <div className="experiment-meta">
                        <span>{experiment.strategy_id}</span>
                        <span>{formatDateTime(experiment.created_at)}</span>
                      </div>
                    </button>
                  </div>
                ))
              ) : (
                <div className="empty-cell">暂无美股实验。</div>
              )}
            </div>
          </div>
        </section>

        <section className="split-panel compare-layout">
          <div className="compare-column">
            <InsightPanel
              insight={compareResult?.agent_insight}
              title="对比研究助手"
              pill={
                compareResult?.agent_insight
                  ? `置信度 ${formatPct(compareResult.agent_insight.confidence)}`
                  : null
              }
            />
          </div>
          <div className="panel compare-table-panel">
            <div className="panel-header">
              <div>
                <h3>实验对比结果</h3>
                <p>收益、回撤、夏普和超额收益并列展示，避免只看单一指标。</p>
              </div>
            </div>
            {compareResult?.experiments?.length ? (
              <table>
                <thead>
                  <tr>
                    <th>实验</th>
                    <th>累计收益</th>
                    <th>年化收益</th>
                    <th>最大回撤</th>
                    <th>夏普</th>
                    <th>超额收益</th>
                  </tr>
                </thead>
                <tbody>
                  {compareResult.experiments.map((item) => (
                    <tr key={item.summary.experiment_id}>
                      <td>{item.summary.name || item.summary.experiment_id}</td>
                      <td>{formatPct(item.summary.total_return)}</td>
                      <td>{formatPct(item.summary.annual_return)}</td>
                      <td>{formatPct(item.summary.max_drawdown)}</td>
                      <td>{formatNumber(item.summary.sharpe_ratio, 3)}</td>
                      <td>{formatPct(item.result.metrics.excess_return)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="empty-cell">选择两个以上实验后生成对比。</div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default USStockPage;
