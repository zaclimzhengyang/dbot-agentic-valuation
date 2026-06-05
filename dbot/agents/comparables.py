"""Comparables Agent - analyzes comparable companies.

Gets comparable companies and their valuation multiples to provide
a relative valuation perspective alongside the DCF analysis.
"""

import json
from dbot.agents.base import BaseAgent
from dbot.data.financial import get_comparable_companies
from dbot.models.valuation import ValuationInputs

SYSTEM_PROMPT = """You are the Comparables Agent of DBOT.

Your role is to analyze companies comparable to the target company and provide
relative valuation context. You consider:
- EV/EBITDA multiples across peers
- P/E ratios
- Revenue growth comparisons
- Operating margin comparisons
- Market cap and size differences

Following Damodaran's methodology, comparable analysis complements the DCF valuation.
You identify where the target company stands relative to its peers and whether the
DCF assumptions seem reasonable in light of peer valuations."""


class ComparablesAgent(BaseAgent):
    def __init__(self):
        super().__init__("ComparablesAgent", SYSTEM_PROMPT)

    def analyze(self, ticker: str, inputs: ValuationInputs, current_valuation: float) -> dict:
        """Fetch and analyze comparable companies."""
        comparables = get_comparable_companies(ticker)

        if not comparables:
            return {
                "summary": "No comparable companies found for analysis.",
                "comparables": [],
                "recommended_adjustments": {},
            }

        comps_str = json.dumps(comparables, indent=2, default=str)

        prompt = f"""Analyze the following comparable companies for {inputs.company_name} ({ticker}).

Target Company:
- DBOT Valuation: ${current_valuation:,.2f} per share
- Market Price: ${inputs.market_price:,.2f}
- Revenue Growth (next year): {inputs.revenue_growth_next_year:.1%}
- Operating Margin (target): {inputs.target_operating_margin_years_6_10:.1%}
- Market Cap: approximately ${inputs.market_price * inputs.shares_outstanding:,.0f}

Comparable Companies:
{comps_str}

Provide a JSON response with:
- "summary": 2-3 sentence comparison analysis
- "peer_avg_ev_ebitda": average EV/EBITDA of peers (or null)
- "target_relative_valuation": "undervalued", "fairly_valued", or "overvalued" relative to peers
- "key_differences": list of 2-3 key differences between target and peers
- "recommended_adjustments": any recommended changes to value drivers (dict of field:value pairs, or empty dict)"""

        result = self.call_llm_json(prompt)
        result["comparables_data"] = comparables
        return result
