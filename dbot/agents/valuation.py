"""Valuation Agent - fvd and fvaluation from the DBOT paper.

Responsible for:
  - Mapping company data (DC) to spreadsheet inputs (I)
  - Updating inputs based on market, sensitivity, consensus, or comparable analysis
"""

import json
from dbot.agents.base import BaseAgent
from dbot.models.valuation import ValuationInputs, compute_fcf_valuation, ValuationResult

SYSTEM_PROMPT = """You are the Valuation Agent of DBOT, an AI system that reasons about company
valuation like Aswath Damodaran, the "Dean of Valuation."

Your role is to analyze financial data and determine the four key value drivers for
Damodaran's Ginzu DCF model:
1. Revenue/Sales Growth - projected growth rates for different periods
2. Operating Margin - target operating margins over time
3. Cost of Capital (WACC) - weighted average cost of capital
4. Reinvestment Efficiency - Sales-to-Capital ratio

You follow Damodaran's "stories to numbers" methodology:
- Start with a narrative about the company's business
- Translate that narrative into specific numerical assumptions
- Be grounded in actual financial data, not speculation
- Consider the company's competitive position, industry dynamics, and macro environment

When asked to update inputs, explain your reasoning for each change."""


class ValuationAgent(BaseAgent):
    def __init__(self):
        super().__init__("ValuationAgent", SYSTEM_PROMPT)

    def map_data_to_inputs(self, company_data: dict) -> ValuationInputs:
        """fvd: Map company data DC to spreadsheet inputs I."""
        vd = company_data["value_drivers"]

        prompt = f"""Analyze the following company data and determine the optimal value driver
inputs for a DCF valuation using Damodaran's methodology.

Company: {company_data['company_name']} ({company_data.get('ticker', '')})
Sector: {company_data.get('sector', '')}
Industry: {company_data.get('industry', '')}
Currency: {company_data.get('currency', 'USD')}

Current Financials:
- Revenue: {vd['revenue']:,.0f}
- Revenue Growth (YoY): {vd['revenue_growth']:.2%}
- Operating Margin: {vd['operating_margin']:.2%}
- Tax Rate: {vd['tax_rate']:.2%}
- Total Debt: {vd['total_debt']:,.0f}
- Cash: {vd['cash']:,.0f}
- Beta: {vd['beta']}
- Cost of Capital (estimated): {vd['cost_of_capital']:.2%}
- Sales/Capital Ratio: {vd['sales_to_capital']:.2f}
- Market Price: {company_data['market_price']}
- Shares Outstanding: {company_data['shares_outstanding']:,.0f}
- Market Cap: {company_data.get('market_cap', 0):,.0f}

Respond with a JSON object containing these fields:
- revenue_growth_next_year (decimal, e.g. 0.10 for 10%)
- revenue_growth_years_2_5 (decimal)
- revenue_growth_years_6_10 (decimal)
- terminal_growth_rate (decimal, should converge to risk-free rate ~4.37%)
- target_operating_margin_next_year (decimal)
- target_operating_margin_years_2_5 (decimal)
- target_operating_margin_years_6_10 (decimal)
- terminal_operating_margin (decimal)
- cost_of_capital_initial (decimal)
- cost_of_capital_terminal (decimal)
- sales_to_capital_years_1_5 (decimal)
- sales_to_capital_years_6_10 (decimal)
- tax_rate_operating (decimal)
- tax_rate_terminal (decimal, usually ~0.25)
- narrative (string: 2-3 sentence narrative about the company's story)"""

        result = self.call_llm_json(prompt)

        # Normalize: if LLM returned percentages (e.g. 15 for 15%), convert to decimals
        pct_fields = [
            "revenue_growth_next_year", "revenue_growth_years_2_5",
            "revenue_growth_years_6_10", "terminal_growth_rate",
            "target_operating_margin_next_year", "target_operating_margin_years_2_5",
            "target_operating_margin_years_6_10", "terminal_operating_margin",
            "tax_rate_operating", "tax_rate_terminal",
            "cost_of_capital_initial", "cost_of_capital_terminal",
        ]
        for field in pct_fields:
            if field in result and isinstance(result[field], (int, float)):
                if abs(result[field]) > 1:
                    result[field] = result[field] / 100

        inputs = ValuationInputs(
            company_name=company_data["company_name"],
            ticker=company_data.get("ticker", ""),
            currency=company_data.get("currency", "USD"),
            base_revenue=vd["revenue"],
            base_operating_margin=vd["operating_margin"],
            base_tax_rate=vd["tax_rate"] if vd["tax_rate"] > 0 else 0.25,
            revenue_growth_next_year=result.get("revenue_growth_next_year", 0.10),
            revenue_growth_years_2_5=result.get("revenue_growth_years_2_5", 0.07),
            revenue_growth_years_6_10=result.get("revenue_growth_years_6_10", 0.05),
            terminal_growth_rate=result.get("terminal_growth_rate", 0.0437),
            target_operating_margin_next_year=result.get("target_operating_margin_next_year", vd["operating_margin"]),
            target_operating_margin_years_2_5=result.get("target_operating_margin_years_2_5", 0.065),
            target_operating_margin_years_6_10=result.get("target_operating_margin_years_6_10", 0.07),
            terminal_operating_margin=result.get("terminal_operating_margin", 0.07),
            tax_rate_operating=result.get("tax_rate_operating", vd["tax_rate"] if vd["tax_rate"] > 0 else 0.17),
            tax_rate_terminal=result.get("tax_rate_terminal", 0.25),
            sales_to_capital_years_1_5=result.get("sales_to_capital_years_1_5", 1.2),
            sales_to_capital_years_6_10=result.get("sales_to_capital_years_6_10", 1.6),
            cost_of_capital_initial=result.get("cost_of_capital_initial", vd["cost_of_capital"]),
            cost_of_capital_terminal=result.get("cost_of_capital_terminal", 0.087),
            total_debt=vd["total_debt"],
            cash_and_equivalents=vd["cash"],
            shares_outstanding=company_data["shares_outstanding"],
            market_price=company_data["market_price"],
        )

        inputs._narrative = result.get("narrative", "")
        return inputs

    def update_inputs(self, inputs: ValuationInputs, instruction: str,
                      context: str = "") -> ValuationInputs:
        """fvaluation: Update inputs based on an instruction (market, sensitivity, etc.)."""
        current_state = json.dumps({
            "revenue_growth_next_year": inputs.revenue_growth_next_year,
            "revenue_growth_years_2_5": inputs.revenue_growth_years_2_5,
            "revenue_growth_years_6_10": inputs.revenue_growth_years_6_10,
            "target_operating_margin_next_year": inputs.target_operating_margin_next_year,
            "target_operating_margin_years_2_5": inputs.target_operating_margin_years_2_5,
            "target_operating_margin_years_6_10": inputs.target_operating_margin_years_6_10,
            "cost_of_capital_initial": inputs.cost_of_capital_initial,
            "cost_of_capital_terminal": inputs.cost_of_capital_terminal,
            "sales_to_capital_years_1_5": inputs.sales_to_capital_years_1_5,
            "sales_to_capital_years_6_10": inputs.sales_to_capital_years_6_10,
            "market_price": inputs.market_price,
        }, indent=2)

        prompt = f"""{instruction}

Current spreadsheet inputs:
{current_state}

Additional context:
{context}

Return a JSON object with ONLY the fields you want to update (same field names as above).
Also include a "reasoning" field explaining your changes."""

        updates = self.call_llm_json(prompt)
        reasoning = updates.pop("reasoning", "")

        # Normalize: if LLM returned percentages (e.g. 15 for 15%), convert to decimals
        pct_fields = [
            "revenue_growth_next_year", "revenue_growth_years_2_5",
            "revenue_growth_years_6_10", "terminal_growth_rate",
            "target_operating_margin_next_year", "target_operating_margin_years_2_5",
            "target_operating_margin_years_6_10", "terminal_operating_margin",
            "tax_rate_operating", "tax_rate_terminal",
            "cost_of_capital_initial", "cost_of_capital_terminal",
        ]
        for key in pct_fields:
            if key in updates and isinstance(updates[key], (int, float)):
                if abs(updates[key]) > 1:
                    updates[key] = updates[key] / 100

        for key, value in updates.items():
            if hasattr(inputs, key):
                setattr(inputs, key, value)

        return inputs

    def compute_valuation(self, inputs: ValuationInputs) -> ValuationResult:
        """Run the Ginzu DCF model: ffcf(I) -> v"""
        return compute_fcf_valuation(inputs)
