"""Supervisor Agent - orchestrates all agents to produce the final valuation report.

Implements Algorithm 1 from the DBOT paper:
1. Initial waterfall: Valuation -> Sensitivity -> Consensus -> Comparables -> News
2. Iterative loop: Router decides which agent to call next until convergence
3. Final report generation with plots
"""

import json
import logging
from dbot.agents.base import BaseAgent
from dbot.agents.valuation import ValuationAgent
from dbot.agents.sensitivity import SensitivityAgent
from dbot.agents.consensus import ConsensusAgent
from dbot.agents.comparables import ComparablesAgent
from dbot.agents.news import NewsAgent
from dbot.agents.plotting import PlottingAgent
from dbot.agents.report_writer import ReportWriterAgent
from dbot.data.financial import get_company_data
from dbot.models.valuation import ValuationInputs, compute_fcf_valuation
from dbot.config import CONVERGENCE_THRESHOLD, MAX_ITERATIONS

logger = logging.getLogger("dbot")

ROUTER_SYSTEM_PROMPT = """You are the Supervisor/Router of DBOT.

After the initial waterfall analysis, you decide which agent to call next
based on two considerations:
1. The difference between DBOT's estimated value and the market price
2. What the various agents have passed back in the previous round

Choose the most appropriate next step to explain or narrow the gap between
estimated and market valuations. When the estimate is stable (changes less
than 2% between iterations), the analysis is complete.

Available routes: "market", "sensitivity", "consensus", "comparables", "news", "done"
"""


class SupervisorAgent:
    """Orchestrates the DBOT multi-agent valuation workflow."""

    def __init__(self):
        self.router = BaseAgent("Router", ROUTER_SYSTEM_PROMPT)
        self.valuation_agent = ValuationAgent()
        self.sensitivity_agent = SensitivityAgent()
        self.consensus_agent = ConsensusAgent()
        self.comparables_agent = ComparablesAgent()
        self.news_agent = NewsAgent()
        self.plotting_agent = PlottingAgent()
        self.report_writer = ReportWriterAgent()

    def run(self, ticker: str) -> dict:
        """Run the full DBOT valuation pipeline for a given ticker.

        Returns a dict with the final report, valuation, and all intermediate results.
        """
        logger.info(f"Starting DBOT valuation for {ticker}")

        # Step 1: Fetch company data (DC)
        logger.info("Fetching company data...")
        company_data = get_company_data(ticker)
        company_data["ticker"] = ticker
        logger.info(f"Company: {company_data['company_name']}")

        # Step 2: Map data to inputs: fvd(DC) -> I
        logger.info("Mapping financial data to valuation inputs...")
        inputs = self.valuation_agent.map_data_to_inputs(company_data)

        # Step 3: Initial valuation: ffcf(I) -> v
        logger.info("Computing initial valuation...")
        result = self.valuation_agent.compute_valuation(inputs)
        current_value = result.value_per_share
        logger.info(f"Initial valuation: ${current_value:,.2f} per share "
                    f"(market: ${inputs.market_price:,.2f})")

        # ============================================================
        # Step 4: Initial Waterfall (Algorithm 1, lines 6-10)
        # ============================================================
        logger.info("=== INITIAL WATERFALL ===")

        # 4a: Market valuation update
        logger.info("Running market valuation analysis...")
        inputs = self.valuation_agent.update_inputs(
            inputs,
            "Based on the current spreadsheet, analyze the market valuation. "
            "Consider if the current market price suggests any adjustments to "
            "the value drivers.",
            context=f"Market price: ${inputs.market_price:,.2f}, DBOT value: ${current_value:,.2f}"
        )
        result = compute_fcf_valuation(inputs)
        prev_value = current_value
        current_value = result.value_per_share
        logger.info(f"After market analysis: ${current_value:,.2f}")

        # 4b: Sensitivity analysis
        logger.info("Running sensitivity analysis...")
        sensitivity_result = self.sensitivity_agent.analyze(inputs, current_value)
        if sensitivity_result.get("recommended_adjustments"):
            for key, value in sensitivity_result["recommended_adjustments"].items():
                if hasattr(inputs, key):
                    setattr(inputs, key, value)
            result = compute_fcf_valuation(inputs)
            current_value = result.value_per_share
            logger.info(f"After sensitivity adjustments: ${current_value:,.2f}")

        # 4c: Consensus analysis
        logger.info("Running consensus analysis...")
        consensus_result = self.consensus_agent.analyze(ticker, inputs, current_value)
        if consensus_result.get("recommended_adjustments"):
            for key, value in consensus_result["recommended_adjustments"].items():
                if hasattr(inputs, key):
                    setattr(inputs, key, value)
            result = compute_fcf_valuation(inputs)
            current_value = result.value_per_share
            logger.info(f"After consensus adjustments: ${current_value:,.2f}")

        # 4d: Comparables analysis
        logger.info("Running comparables analysis...")
        comparables_result = self.comparables_agent.analyze(ticker, inputs, current_value)
        if comparables_result.get("recommended_adjustments"):
            for key, value in comparables_result["recommended_adjustments"].items():
                if hasattr(inputs, key):
                    setattr(inputs, key, value)
            result = compute_fcf_valuation(inputs)
            current_value = result.value_per_share
            logger.info(f"After comparables adjustments: ${current_value:,.2f}")

        # 4e: News analysis
        logger.info("Running news analysis...")
        news_result = self.news_agent.analyze(ticker, company_data["company_name"], inputs)
        if news_result.get("recommended_adjustments"):
            for key, value in news_result["recommended_adjustments"].items():
                if hasattr(inputs, key):
                    setattr(inputs, key, value)
            result = compute_fcf_valuation(inputs)
            current_value = result.value_per_share
            logger.info(f"After news adjustments: ${current_value:,.2f}")

        # ============================================================
        # Step 5: Iterative Loop (Algorithm 1, lines 12-25)
        # ============================================================
        logger.info("=== ITERATIVE REFINEMENT ===")
        iteration = 0
        agent_results = {
            "sensitivity": sensitivity_result,
            "consensus": consensus_result,
            "comparables": comparables_result,
            "news": news_result,
        }

        while iteration < MAX_ITERATIONS:
            iteration += 1
            prev_value = current_value

            # Router decides next step
            route, instruction = self._route_next_step(inputs, current_value, agent_results)
            logger.info(f"Iteration {iteration}: Router selected '{route}'")

            if route == "done":
                logger.info("Router determined analysis is complete.")
                break

            # Execute the selected route
            if route == "market":
                inputs = self.valuation_agent.update_inputs(inputs, instruction)
            elif route == "sensitivity":
                sensitivity_result = self.sensitivity_agent.analyze(inputs, current_value)
                agent_results["sensitivity"] = sensitivity_result
                if sensitivity_result.get("recommended_adjustments"):
                    for k, v in sensitivity_result["recommended_adjustments"].items():
                        if hasattr(inputs, k):
                            setattr(inputs, k, v)
            elif route == "consensus":
                consensus_result = self.consensus_agent.analyze(ticker, inputs, current_value)
                agent_results["consensus"] = consensus_result
                if consensus_result.get("recommended_adjustments"):
                    for k, v in consensus_result["recommended_adjustments"].items():
                        if hasattr(inputs, k):
                            setattr(inputs, k, v)
            elif route == "comparables":
                comparables_result = self.comparables_agent.analyze(ticker, inputs, current_value)
                agent_results["comparables"] = comparables_result
                if comparables_result.get("recommended_adjustments"):
                    for k, v in comparables_result["recommended_adjustments"].items():
                        if hasattr(inputs, k):
                            setattr(inputs, k, v)
            elif route == "news":
                news_result = self.news_agent.analyze(ticker, company_data["company_name"], inputs)
                agent_results["news"] = news_result
                if news_result.get("recommended_adjustments"):
                    for k, v in news_result["recommended_adjustments"].items():
                        if hasattr(inputs, k):
                            setattr(inputs, k, v)
            else:
                logger.info(f"Unknown route '{route}', ending iteration.")
                break

            # Recompute valuation
            result = compute_fcf_valuation(inputs)
            current_value = result.value_per_share
            logger.info(f"Iteration {iteration} valuation: ${current_value:,.2f}")

            # Check convergence
            if prev_value > 0:
                change = abs(current_value - prev_value) / prev_value
                if change < CONVERGENCE_THRESHOLD:
                    logger.info(f"Converged (change: {change:.2%} < {CONVERGENCE_THRESHOLD:.0%})")
                    break

        # ============================================================
        # Step 6: Final Valuation and Report (Algorithm 1, lines 26-30)
        # ============================================================
        logger.info("=== GENERATING FINAL REPORT ===")

        # Final valuation
        final_result = compute_fcf_valuation(inputs)
        logger.info(f"Final valuation: ${final_result.value_per_share:,.2f} per share")

        # Generate plots
        logger.info("Generating charts...")
        sensitivity_table = sensitivity_result.get("sensitivity_table", [])
        comparables_data = comparables_result.get("comparables_data", [])
        plot_paths = self.plotting_agent.generate_all_plots(
            final_result, sensitivity_table, comparables_data, ticker
        )
        logger.info(f"Generated {len(plot_paths)} charts")

        # Generate report
        logger.info("Writing report...")
        report = self.report_writer.generate_report(
            final_result, sensitivity_result, consensus_result,
            comparables_result, news_result, plot_paths
        )
        logger.info("Report complete!")

        return {
            "ticker": ticker,
            "company_name": company_data["company_name"],
            "valuation": final_result.value_per_share,
            "market_price": inputs.market_price,
            "price_as_pct_of_value": final_result.price_as_pct_of_value,
            "report": report,
            "plot_paths": plot_paths,
            "iterations": iteration,
            "sensitivity": sensitivity_result,
            "consensus": consensus_result,
            "comparables": comparables_result,
            "news": news_result,
            "final_inputs": inputs,
            "final_result": final_result,
        }

    def _route_next_step(self, inputs: ValuationInputs, current_value: float,
                         agent_results: dict) -> tuple[str, str]:
        """Use the LLM router to decide which agent to call next."""
        value_gap = ((current_value - inputs.market_price) / inputs.market_price * 100
                     if inputs.market_price > 0 else 0)

        summaries = {
            k: v.get("summary", "No summary available")
            for k, v in agent_results.items()
        }

        prompt = f"""Current state of the DBOT analysis for {inputs.company_name}:

DBOT Valuation: ${current_value:,.2f} per share
Market Price: ${inputs.market_price:,.2f} per share
Gap: {value_gap:+.1f}% ({"DBOT values higher" if value_gap > 0 else "Market values higher"})

Agent summaries from previous round:
- Sensitivity: {summaries.get('sensitivity', 'N/A')}
- Consensus: {summaries.get('consensus', 'N/A')}
- Comparables: {summaries.get('comparables', 'N/A')}
- News: {summaries.get('news', 'N/A')}

Which agent should be called next to refine the analysis?
If the valuation seems stable and well-justified, choose "done".

Respond with JSON:
- "route": one of "market", "sensitivity", "consensus", "comparables", "news", "done"
- "instruction": specific instruction for the selected agent (or empty if "done")
- "reasoning": why you chose this route"""

        result = self.router.call_llm_json(prompt)
        return result.get("route", "done"), result.get("instruction", "")
