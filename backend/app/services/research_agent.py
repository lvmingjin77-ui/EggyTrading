from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from ..schemas import (
    AgentInsight,
    BacktestRequest,
    DeepResearchInsightRequest,
    DeepResearchInsightResponse,
    ExperimentDetail,
    MetricSnapshot,
    PositionSnapshot,
    RiskReport,
    RobustnessReport,
)


class ResearchAgentService:
    DEEP_INSIGHT_DISCLAIMER_ZH = "生成内容，请核对原始数据。"

    def analyze_backtest(
        self,
        request: BacktestRequest,
        metrics: MetricSnapshot,
        risk_report: RiskReport,
        robustness_report: RobustnessReport,
        latest_positions: List[PositionSnapshot],
        notes: List[str],
    ) -> AgentInsight:
        strengths: List[str] = []
        risks: List[str] = []
        next_steps: List[str] = []

        if metrics.excess_return > 0.05:
            strengths.append("策略在当前区间显著跑赢基准，说明选股或排序逻辑具备一定增益。")
        if metrics.max_drawdown > -0.08:
            strengths.append("最大回撤控制在较温和区间，组合波动相对可控。")
        if robustness_report.out_of_sample_return > 0:
            strengths.append("样本外收益保持为正，说明结果不完全依赖前半段行情。")
        if risk_report.avg_position_count >= 2:
            strengths.append("平均持仓数量不低，组合并非极端依赖单一股票。")

        if robustness_report.out_of_sample_return < 0:
            risks.append("样本外收益为负，策略可能存在阶段性失效或过拟合。")
        if risk_report.peak_position_weight > 0.45:
            risks.append("单票集中度偏高，收益可能过度依赖少数标的。")
        if risk_report.turnover_ratio > 8:
            risks.append("换手较高，若实盘成本上升，收益可能被侵蚀。")
        if risk_report.limit_blocked_buys or risk_report.one_price_blocked_buys:
            risks.append("买入端存在涨停或一字板阻断，回测与真实成交之间仍有落差。")
        if risk_report.drawdown_windows:
            worst = risk_report.drawdown_windows[0]
            risks.append(
                f"最深回撤窗口从 {worst.start_date} 开始，低点出现在 {worst.trough_date}，需要重点复盘。"
            )

        if request.strategy_id.value in {"dual_ma", "trend_leader"}:
            next_steps.append("建议继续测试不同 rebalance_interval，观察趋势策略是否对调仓频率敏感。")
        if request.strategy_id.value == "multi_factor":
            next_steps.append("建议围绕各因子权重做小范围参数扫描，优先检查样本外稳定性。")
        if request.industry_whitelist or request.industry_blacklist:
            next_steps.append("建议对行业过滤前后结果做对比，验证股票池过滤是否真的贡献了超额收益。")
        else:
            next_steps.append("建议引入行业白名单或黑名单，检验股票池层是否能进一步改善结果。")
        next_steps.append("建议把当前实验与一组基准策略做对比，确认增益来自策略结构而非单一区间行情。")

        headline = self._build_headline(metrics, robustness_report)
        summary = self._build_summary(request, metrics, risk_report, robustness_report, latest_positions)
        confidence = self._estimate_confidence(metrics, robustness_report, risk_report)
        return AgentInsight(
            headline=headline,
            summary=summary,
            strengths=strengths[:4],
            risks=risks[:4],
            next_steps=next_steps[:4],
            confidence=round(confidence, 2),
        )

    def compare_experiments(self, experiments: List[ExperimentDetail]) -> AgentInsight:
        best_return = max(experiments, key=lambda item: item.summary.total_return)
        best_drawdown = max(experiments, key=lambda item: item.summary.max_drawdown)
        strongest_sharpe = max(experiments, key=lambda item: item.summary.sharpe_ratio)

        headline = f"研究助手判断 {best_return.summary.name or best_return.summary.experiment_id} 的收益表现最好。"
        summary = (
            f"本轮对比中，累计收益最高的是 {best_return.summary.name or best_return.summary.experiment_id}，"
            f"最大回撤控制最好的则是 {best_drawdown.summary.name or best_drawdown.summary.experiment_id}。"
            f"如果优先考虑收益稳定性，可以重点关注夏普最高的 {strongest_sharpe.summary.name or strongest_sharpe.summary.experiment_id}。"
        )
        strengths = [
            f"{best_return.summary.name or best_return.summary.experiment_id} 的累计收益最高。",
            f"{best_drawdown.summary.name or best_drawdown.summary.experiment_id} 的回撤控制最好。",
            f"{strongest_sharpe.summary.name or strongest_sharpe.summary.experiment_id} 的风险收益比更优。",
        ]
        risks = [
            "不同实验的优劣项并不一致，说明单一指标不足以决定策略取舍。",
            "若仅按累计收益选优，可能忽略了回撤和样本外稳定性。",
        ]
        next_steps = [
            "建议优先保留收益和回撤都更均衡的实验，再继续做参数细化。",
            "建议对对比结果继续做样本内外拆分，确认最优实验是否稳健。",
        ]
        return AgentInsight(
            headline=headline,
            summary=summary,
            strengths=strengths,
            risks=risks,
            next_steps=next_steps,
            confidence=0.74,
        )

    def _build_headline(self, metrics: MetricSnapshot, robustness_report: RobustnessReport) -> str:
        if metrics.excess_return > 0.05 and robustness_report.out_of_sample_return > 0:
            return "研究助手判断这套策略当前具备继续深入研究的价值。"
        if metrics.total_return > 0 and robustness_report.out_of_sample_return <= 0:
            return "研究助手判断这套策略收益存在，但样本外稳定性不足。"
        return "研究助手判断这套策略当前更适合作为研究样本，而不是直接推进。"

    def _build_summary(
        self,
        request: BacktestRequest,
        metrics: MetricSnapshot,
        risk_report: RiskReport,
        robustness_report: RobustnessReport,
        latest_positions: List[PositionSnapshot],
    ) -> str:
        holding_desc = "、".join(item.symbol for item in latest_positions[:3]) if latest_positions else "当前无持仓"
        return (
            f"策略 {request.strategy_id.value} 在数据集 {request.dataset_id} 上取得 "
            f"{metrics.total_return:.2%} 的累计收益和 {metrics.max_drawdown:.2%} 的最大回撤，"
            f"样本外收益为 {robustness_report.out_of_sample_return:.2%}。"
            f"当前组合集中度峰值为 {risk_report.peak_position_weight:.2%}，最近持仓包括 {holding_desc}。"
        )

    def _estimate_confidence(
        self,
        metrics: MetricSnapshot,
        robustness_report: RobustnessReport,
        risk_report: RiskReport,
    ) -> float:
        score = 0.5
        if metrics.excess_return > 0:
            score += 0.15
        if robustness_report.out_of_sample_return > 0:
            score += 0.15
        if metrics.max_drawdown > -0.1:
            score += 0.1
        if risk_report.peak_position_weight < 0.45:
            score += 0.05
        if robustness_report.negative_months > robustness_report.positive_months:
            score -= 0.1
        return max(0.1, min(score, 0.95))

    def deep_insight_with_llm(
        self,
        *,
        llm_client: Any,
        payload: DeepResearchInsightRequest,
    ) -> DeepResearchInsightResponse:
        """基于前端传入的 grounding JSON 调用 LLM 生成解读（与规则版研究助手分离）。"""
        if not llm_client.enabled:
            raise ValueError("未配置 LLM 凭据，无法生成深度解读。")

        grounding: Dict[str, Any] = {
            "metrics": payload.metrics.model_dump(mode="json"),
            "risk_report": payload.risk_report.model_dump(mode="json"),
            "robustness_report": payload.robustness_report.model_dump(mode="json"),
            "latest_positions": [p.model_dump(mode="json") for p in payload.latest_positions],
        }
        if payload.meta is not None:
            grounding["meta"] = payload.meta.model_dump(mode="json")
        if payload.rule_based_insight is not None:
            grounding["rule_based_insight"] = payload.rule_based_insight.model_dump(mode="json")
        if payload.overlay_benchmark is not None:
            grounding["overlay_benchmark"] = payload.overlay_benchmark.model_dump(mode="json")

        system_prompt = (
            "你是量化回测研究助手。user 消息中的 JSON 对象字段 `grounding` 为本次实验的全部事实依据；"
            "其中数值、日期、列表均视为权威来源。\n"
            "要求：\n"
            "1) 只根据 grounding 中的内容解读，禁止编造 grounding 中不存在的数字、股票代码或日期。\n"
            "2) 若某项信息缺失，明确说「数据中未提供」而非猜测。\n"
            "3) 输出必须是单个 JSON 对象，不要使用 markdown 代码围栏，不要添加任何前缀或后缀文字。\n"
            "4) JSON 键固定为：headline（一句中文总评）、summary（2～5 句中文）、"
            "strengths（字符串数组，最多 4 条优势或亮点）、risks（最多 4 条风险）、"
            "next_steps（最多 4 条可执行的后续研究建议）、"
            "confidence（0 到 1 的小数，表示你对「本段文字与 grounding 一致」的把握，不是收益预测）。"
        )
        user_prompt = json.dumps({"grounding": grounding}, ensure_ascii=False)

        # 不使用 response_format：部分 OpenAI 兼容网关对 json_object 支持不一致，改由提示词约束 + 本地解析。
        response = llm_client.create_chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=payload.agent_model,
            temperature=0.2,
            max_tokens=2200,
        )
        content = response.get("content") or ""
        parsed = self._parse_llm_json_object(content)
        insight = self._coerce_agent_insight(parsed)
        return DeepResearchInsightResponse(
            insight=insight,
            disclaimer_zh=self.DEEP_INSIGHT_DISCLAIMER_ZH,
        )

    @staticmethod
    def _parse_llm_json_object(content: str) -> Dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)
            text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("LLM 返回内容无法解析为 JSON 对象。")
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM 返回的 JSON 无效：{exc}") from exc

    @staticmethod
    def _coerce_agent_insight(parsed: Dict[str, Any]) -> AgentInsight:
        def _str_list(key: str) -> List[str]:
            raw = parsed.get(key)
            if not isinstance(raw, list):
                return []
            out: List[str] = []
            for item in raw[:4]:
                if isinstance(item, str) and item.strip():
                    out.append(item.strip())
                elif item is not None:
                    out.append(str(item).strip())
            return [s for s in out if s]

        headline = parsed.get("headline")
        summary = parsed.get("summary")
        if not isinstance(headline, str) or not headline.strip():
            headline = "LLM 深度解读"
        else:
            headline = headline.strip()
        if not isinstance(summary, str) or not summary.strip():
            summary = "模型未给出有效 summary，请重试或检查 grounding。"
        else:
            summary = summary.strip()

        conf_raw = parsed.get("confidence", 0.5)
        try:
            confidence = float(conf_raw)
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.05, min(0.99, confidence))

        return AgentInsight(
            headline=headline,
            summary=summary,
            strengths=_str_list("strengths"),
            risks=_str_list("risks"),
            next_steps=_str_list("next_steps"),
            confidence=round(confidence, 2),
        )
