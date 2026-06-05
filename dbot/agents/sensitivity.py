"""Sensitivity Analysis Agent.

Considers alternative scenarios to vary the value drivers and generate
appropriate valuations. Iteratively observes changes to the valuation with inputs.
"""

import json
from dbot.agents.base import BaseAgent
from dbot.models.valuation import ValuationInputs, run_sensitivity_analysis, compute_fcf_valuation

SYSTEM_PROMPT = """You are the Sensitivity Analysis Agent of DBOT.

Your role is to explore alternative valuation scenarios by varying the key value drivers:
1. Revenue Growth
2. Operating Margin
3. Cost of Capital
4. Sales-to-Capital Ratio

You reason over the Damodaran Ginzu spreadsheet by iteratively observing how changes
to inputs affect the valuation. You identify the most plausible range of values for
each driver and produce a sensitivity table.

Follow Damodaran's approach: consider what assumptions would need to change for the
market price to be justified, and what assumptions lead to the most aggressive or
conservative valuations."""


class SensitivityAgent(BaseAgent):
    def __init__(self):
        super().__init__("SensitivityAgent", SYSTEM_PROMPT)

    def analyze(self, inputs: ValuationInputs, current_valuation: float) -> dict:
        """Run sensitivity analysis and return results with interpretation."""
        # Run mechanical sensitivity grid
        sensitivity_results = run_sensitivity_analysis(inputs)

        # Format for LLM interpretation
        table_str = self._format_sensitivity_table(sensitivity_results)

        prompt = f"""Analyze the following sensitivity analysis for {inputs.company_name}.

Current valuation: ${current_valuation:,.2f} per share
Market price: ${inputs.market_price:,.2f} per share

Sensitivity Table (Value per Share at different growth/margin combinations):
{table_str}

Base assumptions:
- Revenue growth (next year): {inputs.revenue_growth_next_year:.1%}
- Revenue growth (years 2-5): {inputs.revenue_growth_years_2_5:.1%}
- Target operating margin (years 6-10): {inputs.target_operating_margin_years_6_10:.1%}
- Cost of capital: {inputs.cost_of_capital_initial:.2%}
- Sales/Capital: {inputs.sales_to_capital_years_1_5:.1f}

Provide a JSON response with:
- "summary": 2-3 sentence summary of the sensitivity analysis
- "valuation_range_low": lowest plausible value per share
- "valuation_range_high": highest plausible value per share
- "key_driver": which value driver has the most impact
- "market_price_assumptions": what assumptions would justify the current market price
- "recommended_adjustments": any recommended changes to the base inputs (as a dict of field:value pairs, or empty dict)"""

        result = self.call_llm_json(prompt)
        result["sensitivity_table"] = sensitivity_results
        return result

    def _format_sensitivity_table(self, results: list[dict]) -> str:
        """Format sensitivity results into a readable table."""
        # Group by growth rate
        growth_rates = sorted(set(r["growth_rate"] for r in results))
        margins = sorted(set(r["operating_margin"] for r in results))

        header = "Growth\\Margin | " + " | ".join(f"{m:.1%}" for m in margins)
        lines = [header, "-" * len(header)]

        for g in growth_rates:
            row_values = [r["value_per_share"] for r in results
                         if r["growth_rate"] == g]
            row = f"{g:.1%}         | " + " | ".join(f"${v:,.0f}" for v in row_values)
            lines.append(row)

        return "\n".join(lines)
