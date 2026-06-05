"""Report Writer Agent - Writer + Critic sub-agents.

The Writer creates the final valuation report.
The Critic ensures no loose ends, data is verified, sources reported,
and the report is the right length.
"""

import json
from dbot.agents.base import BaseAgent
from dbot.models.valuation import ValuationResult

WRITER_SYSTEM_PROMPT = """You are the Report Writer of DBOT, an AI system modeled after
Aswath Damodaran's valuation approach.

Your role is to synthesize all analysis into a comprehensive, well-structured
valuation report. The report should follow Damodaran's style:
- Clear "stories to numbers" narrative
- Data-driven with specific numbers and projections
- Balanced perspective considering both upside and downside risks
- Professional and analytical tone
- Include sections for: historical performance, future projections,
  sensitivity analysis, competitive landscape, and final valuation

Keep the report focused and avoid unnecessary verbosity. Every statement
should serve the valuation narrative."""

CRITIC_SYSTEM_PROMPT = """You are the Critic sub-agent of DBOT's Report Writer.

Your role is to review the draft report and ensure:
1. No loose ends - every claim is supported
2. Data is verified - numbers in the text match the analysis
3. All sources are reported
4. The report is the right length (not too verbose, not too sparse)
5. The narrative is coherent from story to numbers
6. The valuation conclusion follows logically from the analysis

Identify specific issues and suggest corrections."""


class ReportWriterAgent:
    """Combines Writer and Critic sub-agents to produce the final report."""

    def __init__(self):
        self.writer = BaseAgent("Writer", WRITER_SYSTEM_PROMPT)
        self.critic = BaseAgent("Critic", CRITIC_SYSTEM_PROMPT, temperature=0.2)

    def generate_report(self, valuation_result: ValuationResult,
                        sensitivity_analysis: dict,
                        consensus_analysis: dict,
                        comparables_analysis: dict,
                        news_analysis: dict,
                        plot_paths: list[str]) -> str:
        """freport: Generate the final valuation report with writer-critic loop."""
        # Prepare context
        context = self._prepare_context(
            valuation_result, sensitivity_analysis,
            consensus_analysis, comparables_analysis, news_analysis, plot_paths
        )

        # Writer creates draft
        draft = self._write_draft(context)

        # Critic reviews
        critique = self._critique_draft(draft, context)

        # Writer revises based on critique
        final_report = self._revise_draft(draft, critique, context)

        return final_report

    def _prepare_context(self, result: ValuationResult, sensitivity: dict,
                         consensus: dict, comparables: dict, news: dict,
                         plot_paths: list[str]) -> str:
        inputs = result.inputs

        # Format projections table
        proj_table = "Year | Revenue | Growth | Op Margin | NOPAT | FCFF | WACC\n"
        proj_table += "-" * 80 + "\n"
        for p in result.yearly_projections:
            proj_table += (f"{p['year']:>4} | {p['revenue']:>14,.0f} | {p['growth_rate']:>6.1%} | "
                          f"{p['operating_margin']:>8.1%} | {p['nopat']:>12,.0f} | "
                          f"{p['fcff']:>12,.0f} | {p['wacc']:>5.2%}\n")

        context = f"""COMPANY: {inputs.company_name} ({inputs.ticker})
CURRENCY: {inputs.currency}

=== VALUATION SUMMARY ===
Value per Share: ${result.value_per_share:,.2f}
Market Price: ${inputs.market_price:,.2f}
Price as % of Value: {result.price_as_pct_of_value:.1f}%
Total Equity Value: ${result.total_equity_value:,.0f}
Total Operating Asset Value: ${result.total_operating_asset_value:,.0f}
PV of 10-Year Cash Flows: ${result.pv_cash_flows:,.0f}
Terminal Value: ${result.terminal_value:,.0f}
PV Terminal Value: ${result.pv_terminal_value:,.0f}

=== VALUE DRIVERS ===
Revenue (base): {inputs.base_revenue:,.0f}
Revenue Growth: {inputs.revenue_growth_next_year:.1%} (Y1), {inputs.revenue_growth_years_2_5:.1%} (Y2-5), {inputs.revenue_growth_years_6_10:.1%} (Y6-10)
Terminal Growth: {inputs.terminal_growth_rate:.1%}
Operating Margin: {inputs.base_operating_margin:.1%} (base) -> {inputs.terminal_operating_margin:.1%} (terminal)
Cost of Capital: {inputs.cost_of_capital_initial:.2%} -> {inputs.cost_of_capital_terminal:.2%}
Sales/Capital: {inputs.sales_to_capital_years_1_5:.1f} (Y1-5), {inputs.sales_to_capital_years_6_10:.1f} (Y6-10)
Debt: {inputs.total_debt:,.0f} | Cash: {inputs.cash_and_equivalents:,.0f}
Shares Outstanding: {inputs.shares_outstanding:,.0f}

=== 10-YEAR PROJECTIONS ===
{proj_table}

=== SENSITIVITY ANALYSIS ===
{sensitivity.get('summary', 'N/A')}
Valuation Range: ${sensitivity.get('valuation_range_low', 0):,.0f} - ${sensitivity.get('valuation_range_high', 0):,.0f}
Key Driver: {sensitivity.get('key_driver', 'N/A')}

=== ANALYST CONSENSUS ===
{consensus.get('summary', 'N/A')}
Consensus Target: {consensus.get('consensus_target', 'N/A')}
Recommendation: {consensus.get('consensus_recommendation', 'N/A')}
Alignment: {consensus.get('alignment', 'N/A')}

=== COMPARABLE COMPANIES ===
{comparables.get('summary', 'N/A')}
Relative Valuation: {comparables.get('target_relative_valuation', 'N/A')}

=== NEWS ANALYSIS ===
{news.get('summary', 'N/A')}
Sentiment: {news.get('sentiment', 'N/A')}
Key Themes: {', '.join(news.get('key_themes', []))}

=== CHARTS GENERATED ===
{chr(10).join(plot_paths)}"""

        return context

    def _write_draft(self, context: str) -> str:
        prompt = f"""Write a comprehensive valuation report based on the following analysis data.

{context}

Structure the report with these sections:
1. Title (creative, reflecting the key tension in the valuation story)
2. Executive Summary (2-3 paragraphs)
3. Historical Performance Review
4. Future Performance Forecast (with the value drivers and projections)
5. Sensitivity Analysis (include the valuation table)
6. Competitive Landscape & Comparables
7. News & Market Context
8. Valuation Conclusion (final value, recommendation, key risks)

Use Damodaran's "stories to numbers" approach. Reference the charts where appropriate.
Keep it professional, data-driven, and focused. Target length: 1500-2500 words."""

        return self.writer.call_llm(prompt)

    def _critique_draft(self, draft: str, context: str) -> str:
        prompt = f"""Review this draft valuation report. Check for:
1. Accuracy - do the numbers in the text match the analysis data?
2. Completeness - are all key findings included?
3. Coherence - does the story flow logically from narrative to numbers?
4. Length - is it appropriately concise (not verbose)?
5. Balance - are both upside and downside risks covered?

ANALYSIS DATA:
{context}

DRAFT REPORT:
{draft}

List specific issues and suggested corrections."""

        return self.critic.call_llm(prompt)

    def _revise_draft(self, draft: str, critique: str, context: str) -> str:
        prompt = f"""Revise this valuation report based on the critic's feedback.

ORIGINAL DRAFT:
{draft}

CRITIC'S FEEDBACK:
{critique}

ANALYSIS DATA:
{context}

Produce the final, polished report. Address all valid critique points.
Maintain the same structure but improve accuracy, clarity, and conciseness."""

        return self.writer.call_llm(prompt)
