"""ETF Supervisor Agent - runs DCF on each top holding and aggregates into a fair NAV.

When a ticker is detected as an ETF:
1. Fetch ETF holdings and weights
2. Run the full DBOT valuation pipeline on each top holding
3. Compute a weighted fair NAV from per-holding valuations
4. Compare fair NAV to market NAV/price
5. Generate an ETF-specific report with per-holding breakdowns
"""

import logging
from dbot.agents.supervisor import SupervisorAgent
from dbot.agents.base import BaseAgent
from dbot.agents.plotting import PlottingAgent
from dbot.data.financial import get_etf_holdings
from dbot.config import REPORT_OUTPUT_DIR

logger = logging.getLogger("dbot")

ETF_REPORT_SYSTEM_PROMPT = """You are the ETF Report Writer of DBOT.

You write valuation reports for ETFs using a NAV breakdown approach:
- For each top holding, DBOT has run a full DCF valuation
- You aggregate these into a weighted "fair NAV" for the ETF
- You compare fair NAV to the ETF's market price
- You assess whether the ETF is trading at a premium or discount to fair value

Write in Damodaran's clear, narrative style. Be data-driven and balanced.
Structure the report with clear sections for each holding's valuation story,
the aggregated fair NAV, and an overall investment conclusion."""


class ETFSupervisorAgent:
    """Orchestrates DBOT valuation for ETFs by valuing each underlying holding."""

    def __init__(self):
        self.stock_supervisor = SupervisorAgent()
        self.plotting_agent = PlottingAgent()
        self.report_writer = BaseAgent("ETFReportWriter", ETF_REPORT_SYSTEM_PROMPT)

    def run(self, ticker: str) -> dict:
        """Run the ETF valuation pipeline."""
        logger.info(f"ETF detected: running NAV breakdown for {ticker}")

        # Step 1: Fetch ETF metadata and holdings
        etf_data = get_etf_holdings(ticker)
        holdings = etf_data["holdings"]
        logger.info(f"ETF: {etf_data['etf_name']}")
        logger.info(f"Market Price: ${etf_data['market_price']:,.2f}")
        logger.info(f"Found {len(holdings)} top holdings")

        if not holdings:
            logger.warning("No holdings data available. Cannot perform NAV breakdown.")
            return self._empty_result(ticker, etf_data)

        # Step 2: Run DCF valuation on top 3 holdings
        holdings = holdings[:3]
        holding_results = []
        for i, holding in enumerate(holdings):
            hticker = holding["ticker"]
            weight = holding["weight"]
            logger.info(f"[{i+1}/{len(holdings)}] Valuing {hticker} "
                        f"({holding['name']}) - weight: {weight:.1%}")
            try:
                result = self.stock_supervisor.run(hticker)
                holding_results.append({
                    "ticker": hticker,
                    "name": holding["name"],
                    "weight": weight,
                    "dbot_value": result["valuation"],
                    "market_price": result["market_price"],
                    "price_pct_of_value": result["price_as_pct_of_value"],
                    "company_name": result["company_name"],
                    "iterations": result["iterations"],
                })
                logger.info(f"  -> DBOT: ${result['valuation']:,.2f} | "
                            f"Market: ${result['market_price']:,.2f} | "
                            f"Price/Value: {result['price_as_pct_of_value']:.0f}%")
            except Exception as e:
                logger.error(f"  -> Failed to value {hticker}: {e}")
                holding_results.append({
                    "ticker": hticker,
                    "name": holding["name"],
                    "weight": weight,
                    "dbot_value": None,
                    "market_price": None,
                    "price_pct_of_value": None,
                    "company_name": holding["name"],
                    "iterations": 0,
                    "error": str(e),
                })

        # Step 3: Compute weighted fair NAV assessment
        valued_holdings = [h for h in holding_results if h["dbot_value"] is not None]
        total_valued_weight = sum(h["weight"] for h in valued_holdings)

        # Weighted average price/value ratio tells us if ETF holdings are over/undervalued
        if valued_holdings and total_valued_weight > 0:
            weighted_price_to_value = sum(
                h["price_pct_of_value"] * h["weight"] / total_valued_weight
                for h in valued_holdings
            )
            # Fair NAV estimate: if holdings are X% overvalued on average,
            # fair price = market_price / (weighted_price_to_value / 100)
            if weighted_price_to_value > 0:
                fair_nav = etf_data["market_price"] / (weighted_price_to_value / 100)
            else:
                fair_nav = 0
        else:
            weighted_price_to_value = 0
            fair_nav = 0

        logger.info(f"=== ETF SUMMARY ===")
        logger.info(f"Valued {len(valued_holdings)}/{len(holdings)} holdings "
                     f"(covering {total_valued_weight:.1%} of portfolio)")
        logger.info(f"Weighted Price/Value: {weighted_price_to_value:.1f}%")
        logger.info(f"ETF Market Price: ${etf_data['market_price']:,.2f}")
        logger.info(f"Estimated Fair NAV: ${fair_nav:,.2f}")

        # Step 4: Generate plots
        plot_paths = self.plotting_agent.generate_etf_plots(
            etf_data, holding_results, fair_nav, ticker
        )

        # Step 5: Generate report
        report = self._generate_report(etf_data, holding_results,
                                        fair_nav, weighted_price_to_value, plot_paths)

        return {
            "ticker": ticker,
            "company_name": etf_data["etf_name"],
            "valuation": fair_nav,
            "market_price": etf_data["market_price"],
            "price_as_pct_of_value": weighted_price_to_value,
            "report": report,
            "plot_paths": plot_paths,
            "iterations": sum(h.get("iterations", 0) for h in holding_results),
            "holding_results": holding_results,
            "etf_data": etf_data,
            "is_etf": True,
        }

    def _generate_report(self, etf_data: dict, holding_results: list,
                          fair_nav: float, weighted_ptv: float,
                          plot_paths: list) -> str:
        """Generate the ETF valuation report using the LLM."""
        holdings_summary = ""
        for h in holding_results:
            if h.get("dbot_value") is not None:
                signal = "UNDERVALUED" if h["price_pct_of_value"] < 100 else "OVERVALUED"
                holdings_summary += (
                    f"- {h['company_name']} ({h['ticker']}): "
                    f"Weight {h['weight']:.1%} | "
                    f"DBOT Value: ${h['dbot_value']:,.2f} | "
                    f"Market: ${h['market_price']:,.2f} | "
                    f"Price/Value: {h['price_pct_of_value']:.0f}% ({signal})\n"
                )
            else:
                holdings_summary += (
                    f"- {h['name']} ({h['ticker']}): "
                    f"Weight {h['weight']:.1%} | "
                    f"Valuation failed: {h.get('error', 'unknown error')}\n"
                )

        valued = [h for h in holding_results if h.get("dbot_value") is not None]
        total_weight = sum(h["weight"] for h in valued)

        context = f"""ETF: {etf_data['etf_name']} ({etf_data['ticker']})
Category: {etf_data['category']}
Fund Family: {etf_data['fund_family']}
Expense Ratio: {etf_data.get('expense_ratio', 0):.2%}
Total Assets: ${etf_data.get('total_assets', 0):,.0f}

ETF Market Price: ${etf_data['market_price']:,.2f}
Estimated Fair NAV: ${fair_nav:,.2f}
Weighted Price/Value: {weighted_ptv:.1f}%
Holdings Valued: {len(valued)}/{len(holding_results)} (covering {total_weight:.1%})

=== PER-HOLDING VALUATIONS ===
{holdings_summary}

=== CHARTS ===
{chr(10).join(plot_paths)}"""

        prompt = f"""Write a comprehensive ETF valuation report based on this NAV breakdown analysis.

{context}

Structure the report with:
1. Executive Summary - ETF overview and fair NAV conclusion
2. Methodology - Explain the NAV breakdown approach (DCF on each holding)
3. Per-Holding Analysis - Key findings for each valued holding
4. Aggregated Fair NAV - How individual valuations roll up
5. Premium/Discount Assessment - Is the ETF fairly priced?
6. Risk Factors - ETF-specific and sector risks
7. Investment Conclusion

Reference the charts where appropriate. Target 1500-2500 words."""

        return self.report_writer.call_llm(prompt)

    def _empty_result(self, ticker: str, etf_data: dict) -> dict:
        return {
            "ticker": ticker,
            "company_name": etf_data["etf_name"],
            "valuation": 0,
            "market_price": etf_data["market_price"],
            "price_as_pct_of_value": 0,
            "report": "Unable to perform NAV breakdown: no holdings data available.",
            "plot_paths": [],
            "iterations": 0,
            "holding_results": [],
            "etf_data": etf_data,
            "is_etf": True,
        }
