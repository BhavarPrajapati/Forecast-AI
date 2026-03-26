"""
AI Insights Generator — Gemini Edition
========================================
Uses Google Gemini API (new google-genai SDK) to generate actionable
business insights from demand forecasting results.
Falls back to rule-based insights if API quota is exhausted or key missing.
"""

import logging
import json
import re
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Models to try in order of preference
GEMINI_MODELS = [
    "gemini-2.5-flash-preview-04-17",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-flash-8b",
]

INSIGHT_PROMPT_TEMPLATE = """
You are an expert business analyst and demand forecasting specialist.
Analyze the following demand forecasting results and provide actionable business insights.

Product: {product}
Best Forecasting Model: {best_model}

Performance Metrics:
- RMSE: {rmse:.2f}
- MAPE: {mape:.2f}%
- MAE: {mae:.2f}
- R² Score: {r2:.3f}

Demand Statistics:
- Average Daily Demand: {avg_demand:.0f} units
- Peak Demand: {peak_demand:.0f} units
- Min Demand: {min_demand:.0f} units
- Trend Direction: {trend}
- Forecasted Next 30 Days Average: {forecast_avg:.0f} units
- Change vs Current: {change_pct:+.1f}%

Provide exactly 5 specific, actionable business insights in this exact JSON format:
{{
  "insights": [
    {{
      "type": "inventory|pricing|supply_chain|marketing|risk",
      "priority": "high|medium|low",
      "title": "Short title",
      "description": "Detailed actionable recommendation (2-3 sentences)",
      "impact": "Expected business impact"
    }}
  ],
  "summary": "2-sentence executive summary",
  "alert": "Any urgent action needed or null if none"
}}

Focus on: inventory optimization, pricing strategy, supply chain planning, and risk mitigation.
Return ONLY valid JSON, no extra text.
"""


class InsightsGenerator:
    def __init__(self, api_key: Optional[str] = None, provider: str = "gemini"):
        self.api_key = api_key
        self.provider = provider

    def generate(self, product: str, metrics: Dict, demand_stats: Dict, forecast: Dict) -> Dict:
        context = {
            "product": product,
            "best_model": metrics.get("best_model", "Unknown"),
            "rmse":        float(metrics.get("rmse") or 0),
            "mape":        float(metrics.get("mape") or 0),
            "mae":         float(metrics.get("mae") or 0),
            "r2":          float(metrics.get("r2") or 0),
            "avg_demand":  float(demand_stats.get("mean") or 0),
            "peak_demand": float(demand_stats.get("max") or 0),
            "min_demand":  float(demand_stats.get("min") or 0),
            "trend":       demand_stats.get("trend", "stable"),
            "forecast_avg": (
                sum(forecast.get("predictions", [0])) /
                max(len(forecast.get("predictions", [1])), 1)
            ),
            "change_pct": float(demand_stats.get("change_pct") or 0),
        }

        if self.api_key:
            try:
                result = self._gemini_insights(context)
                logger.info(f"✅ Gemini insights generated for {product}")
                return result
            except Exception as e:
                logger.warning(f"Gemini insights failed ({e}). Using rule-based fallback.")

        return self._rule_based_insights(context)

    def _gemini_insights(self, context: Dict) -> Dict:
        """Try each Gemini model until one works."""
        from google import genai as google_genai

        client = google_genai.Client(api_key=self.api_key)
        prompt = INSIGHT_PROMPT_TEMPLATE.format(**context)
        last_error = None

        for model_name in GEMINI_MODELS:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                text = response.text.strip()

                # Strip markdown code fences if present
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)

                json_match = re.search(r'\{.*\}', text, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    logger.info(f"✅ Used model: {model_name}")
                    return result

            except Exception as e:
                last_error = e
                logger.warning(f"Model {model_name} failed: {str(e)[:80]}")
                continue

        raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")

    def _rule_based_insights(self, context: Dict) -> Dict:
        """Intelligent rule-based fallback — no API needed."""
        insights = []
        mape       = context["mape"]
        change_pct = context["change_pct"]
        avg_demand = context["avg_demand"]

        # 1. Model accuracy
        if mape < 10:
            insights.append({
                "type": "supply_chain", "priority": "low",
                "title": "High Accuracy — Tighten Inventory Controls",
                "description": (
                    f"{context['best_model']} achieves {mape:.1f}% MAPE — excellent accuracy. "
                    "Reduce safety stock by 15-20% and tighten reorder points."
                ),
                "impact": "15-20% reduction in holding costs while maintaining service levels."
            })
        elif mape < 25:
            insights.append({
                "type": "supply_chain", "priority": "medium",
                "title": "Moderate Accuracy — Maintain Safety Buffer",
                "description": (
                    f"MAPE of {mape:.1f}% is acceptable for planning. "
                    "Keep 10-15% safety buffer on top of forecasted demand."
                ),
                "impact": "Balanced approach between stockout risk and inventory costs."
            })
        else:
            insights.append({
                "type": "risk", "priority": "high",
                "title": "⚠️ High Forecast Error — Increase Safety Stock",
                "description": (
                    f"MAPE of {mape:.1f}% indicates high uncertainty. "
                    "Increase safety stock by 20-25% and investigate missing demand drivers."
                ),
                "impact": "Critical to avoid stockouts or overstock situations."
            })

        # 2. Demand trend
        if change_pct > 15:
            insights.append({
                "type": "inventory", "priority": "high",
                "title": f"📈 Demand Surge Expected (+{change_pct:.1f}%)",
                "description": (
                    f"Forecast shows {change_pct:.1f}% demand increase for {context['product']}. "
                    f"Increase purchase orders by {min(change_pct * 1.1, 40):.0f}% proactively."
                ),
                "impact": "Prevent lost sales and maintain customer satisfaction during growth."
            })
        elif change_pct < -15:
            insights.append({
                "type": "pricing", "priority": "high",
                "title": f"📉 Demand Drop Predicted ({change_pct:.1f}%)",
                "description": (
                    f"Demand expected to fall {abs(change_pct):.1f}%. "
                    "Run promotions, bundle offers, or temporary price reductions."
                ),
                "impact": "Reduce markdown losses and clear inventory before obsolescence."
            })
        else:
            insights.append({
                "type": "inventory", "priority": "low",
                "title": "✅ Stable Demand — Optimize EOQ",
                "description": (
                    f"Demand is stable ({change_pct:+.1f}% projected change). "
                    f"Optimize reorder points using EOQ with avg {avg_demand:.0f} units/day."
                ),
                "impact": "2-8% reduction in total inventory costs through EOQ optimization."
            })

        # 3. Pricing
        insights.append({
            "type": "pricing", "priority": "medium",
            "title": "Dynamic Pricing Opportunity",
            "description": (
                "Implement dynamic pricing — increase 5-10% during high-demand periods, "
                "offer 1-3% discounts during predicted lows to smooth demand curve."
            ),
            "impact": "3-7% improvement in revenue per unit over static pricing."
        })

        # 4. Supply chain
        insights.append({
            "type": "supply_chain", "priority": "medium",
            "title": "Share Rolling Forecasts with Suppliers",
            "description": (
                f"Share 14-day rolling forecasts to reduce supplier lead times to 3-5 days "
                f"for fast-moving {context['product']} SKUs."
            ),
            "impact": "15-30% reduction in safety stock requirements."
        })

        # 5. Data / marketing
        if context["r2"] < 0.5:
            insights.append({
                "type": "risk", "priority": "high",
                "title": "🔴 Enrich Dataset for Better Predictions",
                "description": (
                    "Low R² suggests missing demand drivers. "
                    "Add competitor pricing, weather, and event data to improve accuracy."
                ),
                "impact": "Expected 20-40% accuracy improvement with enriched data."
            })
        else:
            insights.append({
                "type": "marketing", "priority": "low",
                "title": "Forecast-Driven Promotional Calendar",
                "description": (
                    "Schedule campaigns 2 weeks before demand peaks to amplify them. "
                    "Avoid promotions during already-peak periods to protect margins."
                ),
                "impact": "10-15% higher ROI on marketing spend."
            })

        trend_word = "rising" if change_pct > 5 else "stable" if abs(change_pct) <= 5 else "declining"
        summary = (
            f"The {context['best_model']} model forecasts {trend_word} demand for "
            f"{context['product']} over the next 30 days with {mape:.1f}% error margin. "
            f"{'Immediate inventory buildup recommended.' if change_pct > 15 else 'Current strategy remains appropriate with minor adjustments.'}"
        )

        alert = None
        if mape > 30:
            alert = "⚠️ Forecast uncertainty is HIGH. Increase safety stock and review model inputs."
        elif change_pct > 25:
            alert = f"🚨 Demand surge +{change_pct:.0f}% expected. Place emergency orders within 48 hours."
        elif change_pct < -25:
            alert = f"📦 Demand drop {abs(change_pct):.0f}% expected. Pause reorders and clear inventory."

        return {"insights": insights[:5], "summary": summary, "alert": alert}
