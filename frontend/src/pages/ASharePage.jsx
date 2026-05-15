import { useEffect, useMemo, useState } from "react";
import { EquityLineChart, formatBenchmarkDescription } from "../components/EquityLineChart.jsx";

const API_BASE = "/api";

/** 规则基线对照面板；后端仍会返回 overlay_benchmark，仅控制是否展示。 */
const SHOW_RULE_BASELINE_PANEL = false;

const defaultBacktestForm = {
  experiment_name: "",
  dataset_id: "sample_a_share_v1",
  strategy_id: "multi_factor",
  initial_capital: 1000000,
  commission_rate: 0.0003,
  stamp_duty_rate: 0.001,
  slippage_rate: 0.0005,
  max_positions: 3,
  rebalance_interval: 5,
  min_listing_days: 120,
  min_turnover: 50000000,
  max_position_weight: 0.4,
  max_gross_exposure: 0.95,
  max_industry_weight: 0.45,
  max_estimated_turnover_ratio: 0.75,
  use_limit_price_guard: true,
  use_one_price_board_guard: true,
  enable_agent_overlay: true,
  agent_max_candidates: 8,
  agent_model: "",
  symbol_whitelist: [],
  market_whitelist: [],
  industry_whitelist: [],
  industry_blacklist: [],
  parameters: {
    short_window: 10,
    long_window: 30,
    quality_weight: 0.15,
    growth_weight: 0.1,
    cashflow_weight: 0.05,
  },
};

const defaultImportForm = {
  name: "",
  start_date: "2024-01-02",
  end_date: "2024-03-29",
  benchmark_symbol: "000300.SH",
  symbol_limit: 10,
  symbols_text: "",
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

function formatPct(value) {
  return `${(Number(value || 0) * 100).toFixed(2)}%`;
}

function formatMoney(value) {
  return new Intl.NumberFormat("zh-CN", {
    style: "currency",
    currency: "CNY",
    maximumFractionDigits: 0,
  }).format(Number(value || 0));
}

function formatDateTime(value) {
  if (!value) return "--";
  return new Date(value).toLocaleString("zh-CN", { hour12: false });
}

function formatNumber(value, digits = 2) {
  return Number(value || 0).toFixed(digits);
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

function toTextAreaValue(list) {
  return (list || []).join(", ");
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

/** 组装 POST /api/research/deep-insight 的请求体（与后端 DeepResearchInsightRequest 对齐）。 */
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
            <p>等待回测或实验对比结果。</p>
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

function AgentDecisionPanel({ decisions }) {
  if (!decisions?.length) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>Agent 决策</h3>
            <p>当前结果尚未记录智能体决策步骤。</p>
          </div>
        </div>
        <div className="empty-cell">暂无决策记录。</div>
      </div>
    );
  }

  const latest = decisions[decisions.length - 1];
  const latestActive =
    findLastBy(
      decisions,
      (item) =>
        (item.candidate_signals?.length > 0) ||
        (item.multi_agent_trace?.bottom_signals?.length > 0),
    ) || latest;
  const isShowingFinalState = latestActive === latest;
  const trace = latestActive.multi_agent_trace;
  const isMulti = Boolean(trace?.bottom_signals?.length);
  const topT = trace?.top_trace;
  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>{isMulti ? "多智能体决策" : "Agent 候选组合"}</h3>
          <p>{latestActive.summary}</p>
        </div>
        <div className="panel-pill">
          {isMulti ? "Bottom×4 + Top" : "规则候选"}{" "}
          {latestActive.used_fallback ? "· Fallback" : "· LLM"} · {formatPct(latestActive.confidence)}
        </div>
      </div>
      {!isShowingFinalState &&
      !(latest.candidate_signals?.length > 0) &&
      !(latest.multi_agent_trace?.bottom_signals?.length > 0) ? (
        <div className="decision-note">
          最后一次调仓日 {latest.rebalance_date} 无可用决策明细；当前展示的是最近一条有内容的调仓记录。
        </div>
      ) : null}
      {isMulti && topT ? (
        <>
          <div className="section-title section-top-gap">Top（CIO）阶段</div>
          <div className="stats-list">
            <div>
              <span>阶段</span>
              <strong>{topT.phase === "execute" ? "执行微调" : "战略重算"}</strong>
            </div>
            <div>
              <span>再规划触发</span>
              <strong>{topT.replan_trigger || "—"}</strong>
            </div>
            {topT.strategic_plan_id ? (
              <div>
                <span>战略 ID</span>
                <strong style={{ fontSize: "0.85em" }}>{topT.strategic_plan_id}</strong>
              </div>
            ) : null}
            {trace.credibility_ranking?.length ? (
              <div>
                <span>可信度序</span>
                <strong>{trace.credibility_ranking.join(" > ")}</strong>
              </div>
            ) : null}
            {trace.consensus_symbols?.length ? (
              <div>
                <span>共识标的</span>
                <strong>{trace.consensus_symbols.join("、")}</strong>
              </div>
            ) : null}
            {trace.divergence_symbols?.length ? (
              <div>
                <span>分歧标的</span>
                <strong>{trace.divergence_symbols.join("、")}</strong>
              </div>
            ) : null}
          </div>
          {trace.key_reasoning ? <div className="decision-note section-top-gap">{trace.key_reasoning}</div> : null}
        </>
      ) : null}
      {isMulti ? (
        <>
          <div className="section-title section-top-gap">Bottom 影子组合（逐风格）</div>
          <p className="decision-note" style={{ margin: "0 0 0.5rem" }}>
            下表为各 Bottom 在影子账户上的相对基准 α 与 30 日收益、影响权重，供 Top 参考；与最终成交组合可能不同。
          </p>
          <table>
            <thead>
              <tr>
                <th>风格</th>
                <th>α_30d</th>
                <th>30d 收益</th>
                <th>市占</th>
                <th>影响权重</th>
              </tr>
            </thead>
            <tbody>
              {trace.bottom_signals.map((b) => (
                <tr key={b.agent_id}>
                  <td>
                    {b.agent_label}
                    {b.used_fallback ? " (FB)" : ""}
                  </td>
                  <td>{formatPct(b.virtual_alpha_30d)}</td>
                  <td>{formatPct(b.virtual_return_30d)}</td>
                  <td>{formatPct(b.in_market_ratio)}</td>
                  <td>{formatNumber(b.influence_weight, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ) : null}
      <div className="stats-list" style={isMulti ? { marginTop: "1rem" } : undefined}>
        <div>
          <span>调仓日</span>
          <strong>{latestActive.rebalance_date}</strong>
        </div>
        <div>
          <span>规则候选数</span>
          <strong>{latestActive.candidate_signals?.length ?? 0}</strong>
        </div>
        <div>
          <span>最终入选</span>
          <strong>{(latestActive.selected_symbols || []).join("、") || "--"}</strong>
        </div>
        <div>
          <span>剔除标的</span>
          <strong>{(latestActive.rejected_symbols || []).join("、") || "--"}</strong>
        </div>
      </div>
      {latestActive.fallback_reason ? (
        <div className="decision-note">回退原因：{latestActive.fallback_reason}</div>
      ) : null}
      {latestActive.candidate_signals?.length > 0 ? (
        <table>
          <thead>
            <tr>
              <th>股票</th>
              <th>总分</th>
              <th>行业</th>
              <th>建议权重</th>
            </tr>
          </thead>
          <tbody>
            {latestActive.candidate_signals.map((item) => (
              <tr key={item.symbol}>
                <td>{item.symbol}</td>
                <td>{formatNumber(item.total_score, 4)}</td>
                <td>{item.industry}</td>
                <td>{formatPct(latestActive.target_weights[item.symbol] || 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : isMulti ? (
        <div className="decision-note">本调仓日无展开的规则候选行；组合由多因子候选经 Top/执行层与约束后生成。</div>
      ) : (
        <div className="empty-cell">本调仓日无候选股票明细。</div>
      )}
    </div>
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
            <h3>市场与风险上下文</h3>
            <p>纳入基准宽基走势、全市场统计与风险覆盖；数据层可含停复牌、分红、业绩与披露等结构化信息。</p>
          </div>
        </div>
      {latestContext ? (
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
        </div>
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
              <strong>{latestActiveOverlay.removed_symbols.join("、") || "--"}</strong>
            </div>
            <div>
              <span>降权标的</span>
              <strong>{latestActiveOverlay.capped_symbols.join("、") || "--"}</strong>
            </div>
          </div>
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
            <p>启用多智能体叠加时，会并行跑同区间、同参数下的纯规则组合，用于评估 overlay 是否提升收益或改善风险。</p>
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
            <p>标签来自财务、估值、流动性与趋势等结构化字段。</p>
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
          <p>基于财务、估值、流动性和趋势信号自动生成的结构化标签。</p>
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
            <p>选择数据集后，这里会显示数据层覆盖情况。</p>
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

function App() {
  const [datasets, setDatasets] = useState([]);
  const [strategies, setStrategies] = useState([]);
  const [experiments, setExperiments] = useState([]);
  const [datasetDetail, setDatasetDetail] = useState(null);
  const [backtestForm, setBacktestForm] = useState(defaultBacktestForm);
  const [importForm, setImportForm] = useState(defaultImportForm);
  const [result, setResult] = useState(null);
  const [compareResult, setCompareResult] = useState(null);
  const [selectedExperimentIds, setSelectedExperimentIds] = useState([]);
  const [loadingBacktest, setLoadingBacktest] = useState(false);
  const [loadingImport, setLoadingImport] = useState(false);
  const [loadingCompare, setLoadingCompare] = useState(false);
  const [error, setError] = useState("");
  const [importMessage, setImportMessage] = useState("");
  const [deepInsight, setDeepInsight] = useState(null);
  const [deepInsightLoading, setDeepInsightLoading] = useState(false);
  const [deepInsightError, setDeepInsightError] = useState("");

  async function bootstrap() {
    const [datasetsRes, strategiesRes, experimentsRes] = await Promise.all([
      fetch(`${API_BASE}/datasets`),
      fetch(`${API_BASE}/strategies`),
      fetch(`${API_BASE}/experiments`),
    ]);
    const [datasetsData, strategiesData, experimentsData] = await Promise.all([
      datasetsRes.json(),
      strategiesRes.json(),
      experimentsRes.json(),
    ]);
    setDatasets(datasetsData);
    setStrategies(strategiesData);
    setExperiments(experimentsData);
  }

  useEffect(() => {
    bootstrap().catch(() => {
      setError("后端服务暂不可用，请先启动 FastAPI 服务。");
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
    if (!backtestForm.dataset_id) return;
    fetch(`${API_BASE}/datasets/${backtestForm.dataset_id}`)
      .then((response) => response.json())
      .then((payload) => setDatasetDetail(payload))
      .catch(() => setDatasetDetail(null));
  }, [backtestForm.dataset_id]);

  useEffect(() => {
    const selected = strategies.find((item) => item.strategy_id === backtestForm.strategy_id);
    if (!selected) return;
    const nextParameters = {};
    Object.entries(selected.parameter_schema).forEach(([key, schema]) => {
      nextParameters[key] = backtestForm.parameters[key] ?? schema.default;
    });
    setBacktestForm((current) => ({ ...current, parameters: nextParameters }));
  }, [backtestForm.strategy_id, strategies]);

  const activeStrategy = useMemo(
    () => strategies.find((item) => item.strategy_id === backtestForm.strategy_id),
    [strategies, backtestForm.strategy_id],
  );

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

  async function runBacktest(event) {
    event.preventDefault();
    setLoadingBacktest(true);
    setError("");
    try {
      const response = await fetch(`${API_BASE}/backtests/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(backtestForm),
      });
      const payload = await parseApiResponse(response);
      setResult(payload);
      setCompareResult(null);
      setSelectedExperimentIds([]);
      setImportMessage("");
      const experimentsRes = await fetch(`${API_BASE}/experiments`);
      setExperiments(await parseApiResponse(experimentsRes));
    } catch (runError) {
      setError(runError.message || "回测执行失败。");
    } finally {
      setLoadingBacktest(false);
    }
  }

  async function fetchDeepResearchInsight() {
    if (!result) return;
    setDeepInsightLoading(true);
    setDeepInsightError("");
    try {
      const response = await fetch(`${API_BASE}/research/deep-insight`, {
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

  async function importDataset(event) {
    event.preventDefault();
    setLoadingImport(true);
    setError("");
    setImportMessage("");
    try {
      const symbols = parseListInput(importForm.symbols_text);
      const response = await fetch(`${API_BASE}/data/import/tushare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: importForm.name || null,
          start_date: importForm.start_date,
          end_date: importForm.end_date,
          benchmark_symbol: importForm.benchmark_symbol,
          symbol_limit: Number(importForm.symbol_limit),
          symbols,
        }),
      });
      const payload = await parseApiResponse(response);
      setImportMessage(`数据集 ${payload.dataset_id} 导入完成，已写入本地数据库。`);
      await bootstrap();
      setBacktestForm((current) => ({ ...current, dataset_id: payload.dataset_id }));
    } catch (importError) {
      setError(importError.message || "真实数据导入失败。");
    } finally {
      setLoadingImport(false);
    }
  }

  async function loadExperiment(experimentId) {
    setError("");
    try {
      const response = await fetch(`${API_BASE}/experiments/${experimentId}`);
      const payload = await parseApiResponse(response);
      setResult(payload.result);
      setBacktestForm(payload.result.request);
      setCompareResult(null);
    } catch (detailError) {
      setError(detailError.message || "实验详情加载失败。");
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
    <div className="app-shell">
      <aside className="control-panel">
        <div className="brand">
          <div className="eyebrow">Eggy Quant</div>
          <h1>A 股多智能体实验台</h1>
          <p>
            以多因子规则为底仓，可选启用 LLM 多智能体叠加（四位 Bottom + Top
            allocator），并配套规则基线对照、风险与数据层约束。
          </p>
        </div>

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
                placeholder="例如：多因子-行业过滤"
              />
            </label>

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
              策略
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

            <div className="split-fields">
              <label>
                初始本金
                <input
                  type="number"
                  value={backtestForm.initial_capital}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      initial_capital: Number(event.target.value),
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
                      max_positions: Number(event.target.value),
                    }))
                  }
                />
              </label>
            </div>

            <div className="split-fields">
              <label>
                调仓周期
                <input
                  type="number"
                  value={backtestForm.rebalance_interval}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      rebalance_interval: Number(event.target.value),
                    }))
                  }
                />
              </label>
              <label>
                单票仓位上限
                <input
                  type="number"
                  step="0.01"
                  value={backtestForm.max_position_weight}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      max_position_weight: Number(event.target.value),
                    }))
                  }
                />
              </label>
            </div>

            <div className="split-fields">
              <label>
                最大总仓位
                <input
                  type="number"
                  step="0.01"
                  value={backtestForm.max_gross_exposure}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      max_gross_exposure: Number(event.target.value),
                    }))
                  }
                />
              </label>
              <label>
                行业权重上限
                <input
                  type="number"
                  step="0.01"
                  value={backtestForm.max_industry_weight}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      max_industry_weight: Number(event.target.value),
                    }))
                  }
                />
              </label>
            </div>

            <label>
              预估换手上限
              <input
                type="number"
                step="0.01"
                value={backtestForm.max_estimated_turnover_ratio}
                onChange={(event) =>
                  setBacktestForm((current) => ({
                    ...current,
                    max_estimated_turnover_ratio: Number(event.target.value),
                  }))
                }
              />
            </label>
          </div>

          <div className="form-card">
            <div className="section-title">A股约束</div>
            <div className="split-fields">
              <label>
                手续费率
                <input
                  type="number"
                  step="0.0001"
                  value={backtestForm.commission_rate}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      commission_rate: Number(event.target.value),
                    }))
                  }
                />
              </label>
              <label>
                印花税率
                <input
                  type="number"
                  step="0.0001"
                  value={backtestForm.stamp_duty_rate}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      stamp_duty_rate: Number(event.target.value),
                    }))
                  }
                />
              </label>
            </div>

            <div className="split-fields">
              <label>
                滑点率
                <input
                  type="number"
                  step="0.0001"
                  value={backtestForm.slippage_rate}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      slippage_rate: Number(event.target.value),
                    }))
                  }
                />
              </label>
              <label>
                最少上市天数
                <input
                  type="number"
                  value={backtestForm.min_listing_days}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      min_listing_days: Number(event.target.value),
                    }))
                  }
                />
              </label>
            </div>

            <label>
              最低成交额
              <input
                type="number"
                value={backtestForm.min_turnover}
                onChange={(event) =>
                  setBacktestForm((current) => ({
                    ...current,
                    min_turnover: Number(event.target.value),
                  }))
                }
              />
            </label>

            <div className="toggle-group">
              <label className="toggle-row">
                <input
                  type="checkbox"
                  checked={backtestForm.use_limit_price_guard}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      use_limit_price_guard: event.target.checked,
                    }))
                  }
                />
                <span>启用涨跌停阻断</span>
              </label>
              <label className="toggle-row">
                <input
                  type="checkbox"
                  checked={backtestForm.use_one_price_board_guard}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      use_one_price_board_guard: event.target.checked,
                    }))
                  }
                />
                <span>启用一字板阻断</span>
              </label>
            </div>
          </div>

          <div className="form-card">
            <div className="section-title">多智能体叠加</div>
            <div className="toggle-group">
              <label className="toggle-row">
                <input
                  type="checkbox"
                  checked={backtestForm.enable_agent_overlay}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      enable_agent_overlay: event.target.checked,
                    }))
                  }
                />
                <span>启用 LLM 多智能体（Bottom×4 + Top，与规则基线对照）</span>
              </label>
            </div>
            <div className="split-fields">
              <label>
                候选池上限
                <input
                  type="number"
                  value={backtestForm.agent_max_candidates}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      agent_max_candidates: Number(event.target.value),
                    }))
                  }
                />
              </label>
              <label>
                Agent 模型
                <input
                  type="text"
                  value={backtestForm.agent_model || ""}
                  onChange={(event) =>
                    setBacktestForm((current) => ({
                      ...current,
                      agent_model: event.target.value,
                    }))
                  }
                  placeholder="留空则使用后端默认模型"
                />
              </label>
            </div>
          </div>

          <div className="form-card">
            <div className="section-title">股票池过滤</div>
            <label>
              指定股票白名单
              <textarea
                value={toTextAreaValue(backtestForm.symbol_whitelist)}
                onChange={(event) =>
                  setBacktestForm((current) => ({
                    ...current,
                    symbol_whitelist: parseListInput(event.target.value),
                  }))
                }
                placeholder="例如：600519.SH, 000333.SZ"
              />
            </label>
            <label>
              板块白名单
              <textarea
                value={toTextAreaValue(backtestForm.market_whitelist)}
                onChange={(event) =>
                  setBacktestForm((current) => ({
                    ...current,
                    market_whitelist: parseListInput(event.target.value),
                  }))
                }
                placeholder="例如：主板, 创业板"
              />
            </label>
            <label>
              行业白名单
              <textarea
                value={toTextAreaValue(backtestForm.industry_whitelist)}
                onChange={(event) =>
                  setBacktestForm((current) => ({
                    ...current,
                    industry_whitelist: parseListInput(event.target.value),
                  }))
                }
                placeholder="例如：银行, 有色金属"
              />
            </label>
            <label>
              行业黑名单
              <textarea
                value={toTextAreaValue(backtestForm.industry_blacklist)}
                onChange={(event) =>
                  setBacktestForm((current) => ({
                    ...current,
                    industry_blacklist: parseListInput(event.target.value),
                  }))
                }
                placeholder="例如：传媒, 房地产"
              />
            </label>
          </div>

          {activeStrategy ? (
            <div className="parameter-group">
              <div className="section-title">策略说明</div>
              <div className="strategy-note">
                <p>{activeStrategy.description}</p>
              </div>
              {Object.keys(activeStrategy.parameter_schema).length > 0 ? (
                <div className="parameter-fields">
                  {Object.entries(activeStrategy.parameter_schema).map(([key, schema]) => (
                    <label key={key}>
                      {parameterLabels[key] ?? key}
                      <input
                        type="number"
                        min={schema.min}
                        max={schema.max}
                        step={schema.type === "float" ? "0.01" : "1"}
                        value={backtestForm.parameters[key] ?? schema.default}
                        onChange={(event) =>
                          setBacktestForm((current) => ({
                            ...current,
                            parameters: {
                              ...current.parameters,
                              [key]: Number(event.target.value),
                            },
                          }))
                        }
                      />
                    </label>
                  ))}
                </div>
              ) : (
                <div className="empty-cell">当前策略没有额外参数。</div>
              )}
            </div>
          ) : null}

          <button className="run-button" type="submit" disabled={loadingBacktest}>
            {loadingBacktest ? "回测运行中..." : "运行 A 股回测"}
          </button>
        </form>

        <form className="config-form compact-gap" onSubmit={importDataset}>
          <div className="form-card">
            <div className="section-title">真实数据导入</div>
            <label>
              数据集名称
              <input
                type="text"
                value={importForm.name}
                onChange={(event) =>
                  setImportForm((current) => ({ ...current, name: event.target.value }))
                }
                placeholder="留空则自动生成"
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
                基准指数
                <input
                  type="text"
                  value={importForm.benchmark_symbol}
                  onChange={(event) =>
                    setImportForm((current) => ({
                      ...current,
                      benchmark_symbol: event.target.value,
                    }))
                  }
                />
              </label>
              <label>
                股票数量上限
                <input
                  type="number"
                  value={importForm.symbol_limit}
                  onChange={(event) =>
                    setImportForm((current) => ({
                      ...current,
                      symbol_limit: Number(event.target.value),
                    }))
                  }
                />
              </label>
            </div>

            <label>
              指定股票列表
              <textarea
                value={importForm.symbols_text}
                onChange={(event) =>
                  setImportForm((current) => ({
                    ...current,
                    symbols_text: event.target.value,
                  }))
                }
                placeholder="例如：000001.SZ, 600519.SH"
              />
            </label>

            <button className="secondary-button" type="submit" disabled={loadingImport}>
              {loadingImport ? "数据导入中..." : "导入 Tushare 数据集"}
            </button>
          </div>
        </form>
      </aside>

      <main className="workspace">
        <section className="hero-panel">
            <div>
              <div className="eyebrow">A-share multi-agent</div>
              <h2>多因子 + 多智能体叠加</h2>
              <p>
                结果区展示净值与基准、规则基线对照、市场上下文与风险覆盖；若开启叠加，可查看多智能体留痕与 Bottom
                影子指标。
              </p>
            </div>
          <div className="hero-stats">
            <div>
              <span>当前数据集</span>
              <strong>{activeDataset?.name || "未选择"}</strong>
            </div>
            <div>
              <span>数据范围</span>
              <strong>
                {activeDataset ? `${activeDataset.start_date} ~ ${activeDataset.end_date}` : "--"}
              </strong>
            </div>
            <div>
              <span>历史实验</span>
              <strong>{experiments.length} 个</strong>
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
            tone={result?.metrics.excess_return > 0 ? "positive" : "neutral"}
          />
          <MetricCard
            label="夏普比率"
            value={result ? formatNumber(result.metrics.sharpe_ratio) : "--"}
          />
          <MetricCard
            label="成交笔数"
            value={result ? result.metrics.trade_count : "--"}
          />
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
            {result ? <div className="panel-pill">{result.experiment_id}</div> : null}
          </div>
          <EquityLineChart
            points={result?.equity_curve}
            dataKey="equity"
            compareKey="benchmark_equity"
            primaryStroke="#117e69"
            compareStroke="#e49d37"
            benchmarkSymbol={resolvedBenchmarkSymbol}
            strategyLineHint="绿线"
            emptyText="运行一次回测后，这里会显示净值和基准曲线。"
          />
        </section>

        <section className="split-panel">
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
          <AgentDecisionPanel decisions={result?.agent_decisions} />
        </section>

        <section
          className={SHOW_RULE_BASELINE_PANEL ? "split-panel" : "single-panel"}
        >
          <DatasetCoveragePanel detail={datasetDetail} />
          {SHOW_RULE_BASELINE_PANEL ? (
            <OverlayBenchmarkPanel comparison={result?.overlay_benchmark} />
          ) : null}
        </section>

        <section className="split-panel">
          <MarketContextPanel contexts={result?.market_contexts} overlays={result?.risk_overlays} />
          <EventTagPanel tags={result?.event_tags} />
        </section>

        <section className="single-panel">
          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>当前持仓</h3>
                <p>按市值从高到低展示回测结束时的持仓结构。</p>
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
                  {result.latest_positions.map((position) => (
                    <tr key={`${position.symbol}-${position.trade_date}`}>
                      <td>{position.symbol}</td>
                      <td>{position.name?.trim() ? position.name : "—"}</td>
                      <td>{position.industry?.trim() ? position.industry : "—"}</td>
                      <td>{position.quantity}</td>
                      <td>{formatMoney(position.market_value)}</td>
                      <td>{formatPct(position.weight)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="empty-cell">
                当前结果最终为空仓。
                {result?.trades?.length
                  ? ` 最后一笔成交发生在 ${result.trades[result.trades.length - 1].trade_date}。`
                  : ""}
              </div>
            )}
          </div>
        </section>

        <section className="split-panel">
          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>风险与约束命中</h3>
                <p>当前会把股票池过滤、A 股约束和风险覆盖结果放在同一面板里审查。</p>
              </div>
            </div>
            {result ? (
              <div className="stats-list">
                <div>
                  <span>平均持仓数</span>
                  <strong>{formatNumber(result.risk_report.avg_position_count)}</strong>
                </div>
                <div>
                  <span>峰值集中度</span>
                  <strong>{formatPct(result.risk_report.peak_position_weight)}</strong>
                </div>
                <div>
                  <span>换手比</span>
                  <strong>{formatNumber(result.risk_report.turnover_ratio)}</strong>
                </div>
                <div>
                  <span>流动性/股票池过滤</span>
                  <strong>{result.risk_report.liquidity_filtered_signals}</strong>
                </div>
                <div>
                  <span>上市天数过滤</span>
                  <strong>{result.risk_report.listing_filtered_signals}</strong>
                </div>
                <div>
                  <span>涨跌停阻断</span>
                  <strong>
                    {result.risk_report.limit_blocked_buys + result.risk_report.limit_blocked_sells}
                  </strong>
                </div>
                <div>
                  <span>一字板阻断</span>
                  <strong>
                    {result.risk_report.one_price_blocked_buys +
                      result.risk_report.one_price_blocked_sells}
                  </strong>
                </div>
                <div>
                  <span>仓位上限约束</span>
                  <strong>{result.risk_report.weight_capped_orders}</strong>
                </div>
              </div>
            ) : (
              <div className="empty-cell">运行回测后显示风险拆解。</div>
            )}
          </div>

          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>鲁棒性摘要</h3>
                <p>样本内外收益和月度胜负比，优先看稳定性而不是只看总收益。</p>
              </div>
            </div>
            {result ? (
              <div className="stats-list">
                <div>
                  <span>样本内收益</span>
                  <strong>{formatPct(result.robustness_report.in_sample_return)}</strong>
                </div>
                <div>
                  <span>样本外收益</span>
                  <strong>{formatPct(result.robustness_report.out_of_sample_return)}</strong>
                </div>
                <div>
                  <span>基准全周期收益</span>
                  <strong>{formatPct(result.robustness_report.full_period_benchmark_return)}</strong>
                </div>
                <div>
                  <span>正收益月份</span>
                  <strong>{result.robustness_report.positive_months}</strong>
                </div>
                <div>
                  <span>负收益月份</span>
                  <strong>{result.robustness_report.negative_months}</strong>
                </div>
              </div>
            ) : (
              <div className="empty-cell">运行回测后显示鲁棒性摘要。</div>
            )}
          </div>
        </section>

        <section className="split-panel">
          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>年度表现</h3>
                <p>按年份拆分策略收益、基准收益和超额收益。</p>
              </div>
            </div>
            {result?.robustness_report?.yearly_returns?.length ? (
              <table>
                <thead>
                  <tr>
                    <th>年份</th>
                    <th>策略收益</th>
                    <th>基准收益</th>
                    <th>超额收益</th>
                  </tr>
                </thead>
                <tbody>
                  {result.robustness_report.yearly_returns.map((item) => (
                    <tr key={item.year}>
                      <td>{item.year}</td>
                      <td>{formatPct(item.return_rate)}</td>
                      <td>{formatPct(item.benchmark_return)}</td>
                      <td>{formatPct(item.excess_return)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="empty-cell">当前区间暂不支持年度拆分。</div>
            )}
          </div>

          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>最近月度表现</h3>
                <p>保留最近 12 个月，便于快速看阶段波动。</p>
              </div>
            </div>
            {result?.robustness_report?.monthly_returns?.length ? (
              <div className="month-grid">
                {result.robustness_report.monthly_returns.map((item) => (
                  <div
                    key={item.month}
                    className={`month-card ${item.return_rate >= 0 ? "month-up" : "month-down"}`}
                  >
                    <span>{item.month}</span>
                    <strong>{formatPct(item.return_rate)}</strong>
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-cell">当前区间暂不支持月度拆分。</div>
            )}
          </div>
        </section>

        <section className="split-panel">
          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>回撤窗口</h3>
                <p>只展示最深的三个回撤区间，方便后续做重点复盘。</p>
              </div>
            </div>
            {result?.risk_report?.drawdown_windows?.length ? (
              <table>
                <thead>
                  <tr>
                    <th>开始</th>
                    <th>低点</th>
                    <th>恢复</th>
                    <th>回撤</th>
                  </tr>
                </thead>
                <tbody>
                  {result.risk_report.drawdown_windows.map((window) => (
                    <tr key={`${window.start_date}-${window.trough_date}`}>
                      <td>{window.start_date}</td>
                      <td>{window.trough_date}</td>
                      <td>{window.end_date || "未恢复"}</td>
                      <td>{formatPct(window.drawdown)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="empty-cell">当前回测没有可展示的回撤窗口。</div>
            )}
          </div>

          <div className="panel">
            <div className="panel-header">
              <div>
                <h3>成交记录</h3>
                <p>展示最近 10 笔成交，主要用于检查调仓逻辑和成交价口径。</p>
              </div>
            </div>
            {result?.trades?.length ? (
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
                  {result.trades.slice(-10).reverse().map((trade, index) => (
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
            ) : (
              <div className="empty-cell">当前回测没有成交记录。</div>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3>历史实验与对比</h3>
              <p>可以选择最多 5 个实验做横向比较，并生成统一研究结论。</p>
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
          <div className="split-panel compare-layout">
            <div className="experiment-list">
              {experiments.length ? (
                experiments.map((experiment) => (
                  <div
                    key={experiment.experiment_id}
                    className={`experiment-item ${
                      selectedExperimentIds.includes(experiment.experiment_id) ? "selected" : ""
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
                <div className="empty-cell">暂无历史实验。</div>
              )}
            </div>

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
              <div className="panel compare-table-panel">
                <div className="panel-header">
                  <div>
                    <h3>对比结果</h3>
                    <p>收益、回撤和夏普并列展示，避免只看单一指标。</p>
                  </div>
                </div>
                {compareResult?.experiments?.length ? (
                  <table>
                    <thead>
                      <tr>
                        <th>实验</th>
                        <th>累计收益</th>
                        <th>最大回撤</th>
                        <th>夏普</th>
                      </tr>
                    </thead>
                    <tbody>
                      {compareResult.experiments.map((item) => (
                        <tr key={item.summary.experiment_id}>
                          <td>{item.summary.name || item.summary.experiment_id}</td>
                          <td>{formatPct(item.summary.total_return)}</td>
                          <td>{formatPct(item.summary.max_drawdown)}</td>
                          <td>{formatNumber(item.summary.sharpe_ratio)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : (
                  <div className="empty-cell">选择两个以上实验后生成对比。</div>
                )}
              </div>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
