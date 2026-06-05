"""Consensus Agent - obtains analyst consensus estimates.

Accesses consensus estimates and expectations of analysts from external databases.
Can update valuation inputs based on consensus data.
"""

import json
from dbot.agents.base import BaseAgent
from dbot.data.financial import get_analyst_consensus
from dbot.models.valuation import ValuationInputs

SYSTEM_PROMPT = """You are the Consensus Agent of DBOT.

Your role is to analyze analyst consensus estimates for a company and determine
how they compare to DBOT's own valuation assumptions. You consider:
- Analyst target prices and recommendations
- Earnings estimates (current and forward)
- Revenue estimates
- Number of analysts covering the stock

Following Damodaran's approach, you use consensus as a sanity check rather than
blindly following it. If consensus differs significantly from DBOT's estimates,
you should explain why and suggest whether adjustments to the value drivers are warranted."""


class ConsensusAgent(BaseAgent):
    def __init__(self):
        super().__init__("ConsensusAgent", SYSTEM_PROMPT)

    def analyze(self, ticker: str, inputs: ValuationInputs, current_valuation: float) -> dict:
        """Fetch and analyze analyst consensus estimates."""
        consensus = get_analyst_consensus(ticker)

        context = json.dumps({
            "dbot_valuation": current_valuation,
            "market_price": inputs.market_price,
            "dbot_revenue_growth": inputs.revenue_growth_next_year,
            "dbot_operating_margin": inputs.target_operating_margin_years_2_5,
        }, indent=2)

        consensus_str = json.dumps({
            "target_price": consensus["target_price"],
            "recommendation": consensus["recommendation"],
            "analyst_count": consensus["analyst_count"],
            "earnings_estimates": str(consensus.get("earnings_estimates", {}))[:500],
            "revenue_estimates": str(consensus.get("revenue_estimates", {}))[:500],
        }, indent=2)

        prompt = f"""Analyze the following analyst consensus data for {inputs.company_name} ({ticker}).

Analyst Consensus:
{consensus_str}

DBOT's Current Position:
{context}

Provide a JSON response with:
- "summary": 2-3 sentence summary comparing DBOT's view to consensus
- "consensus_target": analyst mean target price
- "consensus_recommendation": buy/hold/sell
- "alignment": "aligned", "dbot_more_bullish", or "dbot_more_bearish"
- "recommended_adjustments": any recommended changes to value drivers (dict of field:value pairs, or empty dict)
- "reasoning": why you recommend these adjustments (or why no adjustments needed)"""

        result = self.call_llm_json(prompt)
        result["raw_consensus"] = consensus
        return result
