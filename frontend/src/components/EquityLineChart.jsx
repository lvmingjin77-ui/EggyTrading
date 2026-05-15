import { useCallback, useMemo, useRef, useState } from "react";

const WIDTH = 900;
const HEIGHT = 320;
const PAD = { left: 58, right: 18, bottom: 52 };

/** A 股常见指数代码 → 中文简称（用于图例与说明） */
const A_SHARE_BENCHMARK_NAMES = {
  "000300.SH": "沪深300",
  "000905.SH": "中证500",
  "000852.SH": "中证1000",
  "000016.SH": "上证50",
  "000688.SH": "科创50",
  "399006.SZ": "创业板指",
  "399001.SZ": "深证成指",
  "000001.SH": "上证指数",
};

const US_BENCHMARK_NAMES = {
  SPY: "标普500",
  QQQ: "纳斯达克100",
  IWM: "罗素2000",
  DIA: "道琼斯工业指数",
  VTI: "全美股市",
};

/**
 * @param {string | null | undefined} symbol
 * @returns {string} 例如「沪深300（000300.SH）」或「SPY」
 */
export function formatBenchmarkDescription(symbol) {
  if (!symbol) return "未指定";
  const raw = String(symbol).trim();
  const upper = raw.toUpperCase();
  const isLikelyCn = /\.(SH|SZ|BJ)$/i.test(raw) || /^\d{6}\./.test(raw);
  if (isLikelyCn) {
    const name = A_SHARE_BENCHMARK_NAMES[raw] || A_SHARE_BENCHMARK_NAMES[upper];
    return name ? `${name}（${raw}）` : raw;
  }
  const name = US_BENCHMARK_NAMES[upper];
  return name ? `${name}（${upper}）` : upper;
}

function parseTradeDate(value) {
  if (!value) return null;
  if (value instanceof Date) return value;
  const s = String(value);
  const d = new Date(s.length <= 10 ? `${s}T12:00:00` : s);
  return Number.isNaN(d.getTime()) ? null : d;
}

function formatAxisDate(d) {
  if (!d) return "--";
  return d.toLocaleDateString("zh-CN", { year: "numeric", month: "2-digit", day: "2-digit" });
}

function formatAxisDateTime(d) {
  if (!d) return "--";
  return d.toLocaleString("zh-CN", { hour12: false });
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function lerpDate(d0, d1, frac) {
  if (!d0 || !d1) return d0 || d1;
  const t0 = d0.getTime();
  const t1 = d1.getTime();
  return new Date(t0 + (t1 - t0) * frac);
}

function eventToSvgPoint(svg, clientX, clientY) {
  const pt = svg.createSVGPoint();
  pt.x = clientX;
  pt.y = clientY;
  const ctm = svg.getScreenCTM();
  if (!ctm) return null;
  return pt.matrixTransform(ctm.inverse());
}

function buildYTicks(minV, maxV, count = 5) {
  const span = maxV - minV || 1;
  const rough = span / Math.max(count - 1, 1);
  const pow10 = 10 ** Math.floor(Math.log10(Math.abs(rough) || 1));
  const nice = rough / pow10;
  let step = pow10;
  if (nice < 1.5) step = pow10;
  else if (nice < 3) step = 2 * pow10;
  else if (nice < 7) step = 5 * pow10;
  else step = 10 * pow10;
  if (!step || !Number.isFinite(step)) {
    return [minV, maxV];
  }
  const lo = Math.floor(minV / step) * step;
  const hi = Math.ceil(maxV / step) * step;
  const ticks = [];
  for (let v = lo; v <= hi + step * 0.001; v += step) {
    ticks.push(Math.round(v * 1000) / 1000);
    if (ticks.length > 12) break;
  }
  return ticks.length ? ticks : [minV, maxV];
}

/**
 * 净值曲线：纵轴为相对首日的累计收益率（%），横轴为交易日。
 * 鼠标悬停显示垂直虚线及与策略线、基准线交点的数值。
 */
export function EquityLineChart({
  points,
  dataKey = "equity",
  compareKey = "benchmark_equity",
  emptyText,
  primaryStroke = "#117e69",
  compareStroke = "#e49d37",
  primaryLabel = "策略",
  compareLabel = "基准",
  /** 数据集绑定的基准指数代码，如 000300.SH、SPY */
  benchmarkSymbol,
  /** 策略曲线在图例中的称呼：A 股为「绿线」，美股为「蓝线」 */
  strategyLineHint = "绿线",
}) {
  const svgRef = useRef(null);
  const [hover, setHover] = useState(null);

  const topPad = compareKey && benchmarkSymbol ? 46 : compareKey ? 28 : 22;

  const prepared = useMemo(() => {
    if (!points?.length) return null;
    const first = points[0];
    const baseEq = Number(first[dataKey]) || 1;
    const baseBm = compareKey ? Number(first[compareKey]) || 1 : null;
    const rows = points.map((p) => {
      const eq = Number(p[dataKey]);
      const bm = compareKey ? Number(p[compareKey]) : null;
      return {
        tradeDate: parseTradeDate(p.trade_date),
        strategyPct: ((eq / baseEq) - 1) * 100,
        benchmarkPct: bm != null && baseBm ? ((bm / baseBm) - 1) * 100 : null,
      };
    });
    const stratVals = rows.map((r) => r.strategyPct);
    const benchVals = compareKey ? rows.map((r) => r.benchmarkPct).filter((v) => v != null) : [];
    let minY = Math.min(...stratVals, ...(benchVals.length ? benchVals : stratVals));
    let maxY = Math.max(...stratVals, ...(benchVals.length ? benchVals : stratVals));
    const pad = Math.max((maxY - minY) * 0.06, 0.5);
    minY -= pad;
    maxY += pad;
    if (minY === maxY) {
      minY -= 1;
      maxY += 1;
    }
    return { rows, minY, maxY, n: rows.length };
  }, [points, dataKey, compareKey]);

  const plot = useMemo(() => {
    const w = WIDTH - PAD.left - PAD.right;
    const h = HEIGHT - topPad - PAD.bottom;
    return {
      w,
      h,
      left: PAD.left,
      top: topPad,
      right: WIDTH - PAD.right,
      bottom: HEIGHT - PAD.bottom,
    };
  }, [topPad]);

  const yTicks = useMemo(() => {
    if (!prepared) return [];
    return buildYTicks(prepared.minY, prepared.maxY, 5);
  }, [prepared]);

  const xTickIndices = useMemo(() => {
    if (!prepared || prepared.n < 2) return [0];
    const want = 5;
    const out = [];
    for (let i = 0; i < want; i += 1) {
      out.push(Math.round((i / (want - 1)) * (prepared.n - 1)));
    }
    return [...new Set(out)].sort((a, b) => a - b);
  }, [prepared]);

  const toPath = useCallback(
    (key) => {
      if (!prepared) return "";
      const { rows, minY, maxY, n } = prepared;
      const range = maxY - minY || 1;
      return rows
        .map((row, index) => {
          const v = key === "strategy" ? row.strategyPct : row.benchmarkPct;
          const x = plot.left + (index / Math.max(n - 1, 1)) * plot.w;
          const y = plot.top + ((maxY - v) / range) * plot.h;
          return `${index === 0 ? "M" : "L"} ${x.toFixed(2)} ${y.toFixed(2)}`;
        })
        .join(" ");
    },
    [prepared, plot],
  );

  const onMove = useCallback(
    (event) => {
      const svg = svgRef.current;
      if (!svg || !prepared) return;
      const p = eventToSvgPoint(svg, event.clientX, event.clientY);
      if (!p) return;
      const { rows, minY, maxY, n } = prepared;
      const range = maxY - minY || 1;
      if (p.x < plot.left || p.x > plot.right || p.y < plot.top || p.y > plot.bottom) {
        setHover(null);
        return;
      }
      const t = ((p.x - plot.left) / plot.w) * (n - 1);
      const i0 = Math.min(Math.max(0, Math.floor(t)), n - 1);
      const i1 = Math.min(i0 + 1, n - 1);
      const frac = i0 === i1 ? 0 : t - i0;
      const s0 = rows[i0].strategyPct;
      const s1 = rows[i1].strategyPct;
      const strategyPct = lerp(s0, s1, frac);
      let benchmarkPct = null;
      if (compareKey && rows[i0].benchmarkPct != null && rows[i1].benchmarkPct != null) {
        benchmarkPct = lerp(rows[i0].benchmarkPct, rows[i1].benchmarkPct, frac);
      }
      const d0 = rows[i0].tradeDate;
      const d1 = rows[i1].tradeDate;
      const atDate = lerpDate(d0, d1, frac);
      const xLine = plot.left + (t / Math.max(n - 1, 1)) * plot.w;
      const yStrat = plot.top + ((maxY - strategyPct) / range) * plot.h;
      const yBench =
        benchmarkPct != null ? plot.top + ((maxY - benchmarkPct) / range) * plot.h : null;
      setHover({
        x: xLine,
        strategyPct,
        benchmarkPct,
        atDate,
        yStrat,
        yBench,
      });
    },
    [prepared, plot, compareKey],
  );

  const onLeave = useCallback(() => setHover(null), []);

  const benchmarkLegend = useMemo(() => {
    if (!compareKey) return "";
    if (benchmarkSymbol) {
      return `${strategyLineHint}：策略累计收益；黄线：基准累计收益（${formatBenchmarkDescription(benchmarkSymbol)}）`;
    }
    return `${strategyLineHint}：策略累计收益；黄线：基准累计收益`;
  }, [compareKey, benchmarkSymbol, strategyLineHint]);

  if (!prepared) {
    return <div className="empty-chart">{emptyText}</div>;
  }

  const { rows, minY, maxY, n } = prepared;
  const range = maxY - minY || 1;
  const pathStrategy = toPath("strategy");
  const pathBench = compareKey ? toPath("benchmark") : null;

  return (
    <svg
      ref={svgRef}
      className="chart equity-line-chart"
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      onMouseMove={onMove}
      onMouseLeave={onLeave}
      role="img"
      aria-label={
        benchmarkSymbol
          ? `净值与基准累计收益率，基准为 ${formatBenchmarkDescription(benchmarkSymbol)}`
          : "净值与基准累计收益率"
      }
    >
      <rect x="0" y="0" width={WIDTH} height={HEIGHT} rx="16" className="chart-bg" />

      {benchmarkLegend ? (
        <text
          x={PAD.left}
          y={14}
          className="chart-legend-caption"
          textAnchor="start"
        >
          {benchmarkLegend.length > 72 ? `${benchmarkLegend.slice(0, 70)}…` : benchmarkLegend}
        </text>
      ) : null}

      {/* Y grid + labels */}
      {yTicks.map((tick) => {
        const y = plot.top + ((maxY - tick) / range) * plot.h;
        return (
          <g key={`yt-${tick}`}>
            <line
              x1={plot.left}
              x2={plot.right}
              y1={y}
              y2={y}
              className="chart-grid"
            />
            <text x={plot.left - 8} y={y + 4} textAnchor="end" className="chart-axis-text">
              {tick.toFixed(1)}%
            </text>
          </g>
        );
      })}

      {/* Plot frame */}
      <line
        x1={plot.left}
        y1={plot.bottom}
        x2={plot.right}
        y2={plot.bottom}
        className="chart-axis-line"
      />
      <line
        x1={plot.left}
        y1={plot.top}
        x2={plot.left}
        y2={plot.bottom}
        className="chart-axis-line"
      />

      {/* X tick labels */}
      {xTickIndices.map((idx) => {
        const x = plot.left + (idx / Math.max(n - 1, 1)) * plot.w;
        const d = rows[idx]?.tradeDate;
        return (
          <text
            key={`xt-${idx}`}
            x={x}
            y={HEIGHT - 14}
            textAnchor="middle"
            className="chart-axis-text"
          >
            {formatAxisDate(d)}
          </text>
        );
      })}

      <text x={WIDTH / 2} y={HEIGHT - 2} textAnchor="middle" className="chart-axis-caption">
        交易日
      </text>
      <text x={plot.left} y={plot.top - 4} className="chart-axis-caption" textAnchor="start">
        累计收益率（%）
      </text>

      {/* Series */}
      <path d={pathStrategy} fill="none" stroke={primaryStroke} strokeWidth="3.5" />
      {pathBench ? (
        <path d={pathBench} fill="none" stroke={compareStroke} strokeWidth="2.5" />
      ) : null}

      {/* Hover crosshair + markers */}
      {hover ? (() => {
        const flip = hover.x > WIDTH * 0.72;
        const dx = flip ? -12 : 12;
        const stratText = `${primaryLabel} ${hover.strategyPct.toFixed(2)}%`;
        const benchCaption =
          hover.benchmarkPct != null && benchmarkSymbol
            ? `${compareLabel}（${formatBenchmarkDescription(benchmarkSymbol)}）`
            : hover.benchmarkPct != null
              ? compareLabel
              : "";
        const benchText =
          hover.benchmarkPct != null ? `${benchCaption} ${hover.benchmarkPct.toFixed(2)}%` : "";
        const twStrat = Math.min(220, 10 + stratText.length * 11);
        const twBench = benchText ? Math.min(300, 10 + benchText.length * 9) : 0;
        const lxStrat = flip ? hover.x + dx - twStrat : hover.x + dx;
        const lxBench = flip ? hover.x + dx - twBench : hover.x + dx;
        return (
          <g className="chart-hover-layer" pointerEvents="none">
            <line
              x1={hover.x}
              x2={hover.x}
              y1={plot.top}
              y2={plot.bottom}
              className="chart-crosshair"
            />
            <circle cx={hover.x} cy={hover.yStrat} r="5" fill={primaryStroke} stroke="#fff" strokeWidth="1.5" />
            {hover.yBench != null ? (
              <circle cx={hover.x} cy={hover.yBench} r="5" fill={compareStroke} stroke="#fff" strokeWidth="1.5" />
            ) : null}

            <g transform={`translate(${lxStrat}, ${Math.max(plot.top + 20, hover.yStrat - 4)})`}>
              <rect x={0} y={-16} width={twStrat} height={20} rx={4} className="chart-hover-box" />
              <text x={8} y={-6} className="chart-hover-label">
                {stratText}
              </text>
            </g>
            {hover.benchmarkPct != null && hover.yBench != null ? (
              <g transform={`translate(${lxBench}, ${Math.min(plot.bottom - 26, hover.yBench + 12)})`}>
                <rect x={0} y={-16} width={twBench} height={20} rx={4} className="chart-hover-box" />
                <text x={8} y={-6} className="chart-hover-label">
                  {benchText}
                </text>
              </g>
            ) : null}

            <g transform={`translate(${hover.x}, ${plot.bottom + 30})`}>
              <rect x={-78} y={-14} width={156} height={22} rx={4} className="chart-hover-box" />
              <text x={0} y={-2} textAnchor="middle" className="chart-hover-time">
                {formatAxisDateTime(hover.atDate)}
              </text>
            </g>
          </g>
        );
      })() : null}
    </svg>
  );
}
