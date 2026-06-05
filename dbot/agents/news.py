"""News Agent - scours news sources for the latest information.

Implements the 3-phase reading approach from the paper:
  Phase 1: Headline only
  Phase 2: Headline + first paragraph
  Phase 3: Full article

At each phase, the agent reflects on the importance of the news for valuation.
After collecting news from multiple sources, it assimilates into a final summary.
"""

import json
from dbot.agents.base import BaseAgent
from dbot.data.news import fetch_news, NewsArticle
from dbot.models.valuation import ValuationInputs

SYSTEM_PROMPT = """You are the News Agent of DBOT.

Your role is to scour news sources for the latest information about a company,
its industry, and any relevant political/economic activity. Unlike a standard
summarization agent, you perform task-based summarization: you ONLY extract
information that is specifically important for fundamental valuation.

You emulate human analysis by reading news in three phases:
1. Headline only - quick scan for relevance
2. Headline + first paragraph - deeper relevance check
3. Full article - extract valuation-relevant insights

At each phase, you reflect on the importance of the news for the company's
four value drivers:
- Revenue growth prospects
- Operating margin trajectory
- Cost of capital / risk factors
- Reinvestment efficiency

You focus on: competitive dynamics, regulatory changes, geopolitical factors,
industry trends, management decisions, and macroeconomic impacts."""


class NewsAgent(BaseAgent):
    def __init__(self):
        super().__init__("NewsAgent", SYSTEM_PROMPT)

    def analyze(self, ticker: str, company_name: str, inputs: ValuationInputs) -> dict:
        """Fetch news and perform 3-phase analysis. Returns fDnews output."""
        articles = fetch_news(ticker, company_name)

        if not articles:
            return {
                "summary": "No recent news articles found.",
                "valuation_relevant_news": [],
                "recommended_adjustments": {},
                "sentiment": "neutral",
            }

        # Phase 1: Headline scan - filter for relevance
        phase1_results = self._phase1_headline_scan(articles, company_name)

        # Phase 2: Headline + description for relevant articles
        relevant_articles = [a for a, relevant in zip(articles, phase1_results) if relevant]
        if not relevant_articles:
            relevant_articles = articles[:5]  # fallback to top 5

        phase2_results = self._phase2_description_scan(relevant_articles, company_name)

        # Phase 3: Full article analysis for highly relevant articles
        high_relevance = [a for a, score in zip(relevant_articles, phase2_results) if score >= 3]
        if not high_relevance:
            high_relevance = relevant_articles[:3]

        phase3_results = self._phase3_full_analysis(high_relevance, company_name, inputs)

        # Final assimilation
        return self._assimilate_news(phase3_results, inputs)

    def _phase1_headline_scan(self, articles: list[NewsArticle], company_name: str) -> list[bool]:
        """Phase 1: Scan headlines for valuation relevance."""
        headlines = "\n".join(f"{i+1}. {a.title} ({a.source})" for i, a in enumerate(articles))

        prompt = f"""Scan these headlines about or related to {company_name}.
For each, determine if it could be relevant to fundamental valuation (revenue, margins, risk, competition).

Headlines:
{headlines}

Respond with a JSON object: {{"relevant": [true/false for each headline]}}"""

        result = self.call_llm_json(prompt)
        relevant = result.get("relevant", [True] * len(articles))
        # Pad if needed
        while len(relevant) < len(articles):
            relevant.append(False)
        return relevant

    def _phase2_description_scan(self, articles: list[NewsArticle], company_name: str) -> list[int]:
        """Phase 2: Read headline + first paragraph, rate relevance 1-5."""
        summaries = "\n\n".join(
            f"Article {i+1}: {a.title}\nSource: {a.source}\nSummary: {a.description[:300]}"
            for i, a in enumerate(articles)
        )

        prompt = f"""Read these article summaries about {company_name}.
Rate each article's relevance to fundamental valuation on a scale of 1-5:
  1 = Not relevant
  3 = Moderately relevant
  5 = Highly relevant (directly impacts value drivers)

{summaries}

Respond with a JSON object: {{"scores": [score for each article]}}"""

        result = self.call_llm_json(prompt)
        scores = result.get("scores", [3] * len(articles))
        while len(scores) < len(articles):
            scores.append(1)
        return scores

    def _phase3_full_analysis(self, articles: list[NewsArticle],
                               company_name: str, inputs: ValuationInputs) -> list[dict]:
        """Phase 3: Full article analysis for valuation impact."""
        results = []
        for article in articles[:5]:  # cap at 5 to manage token usage
            prompt = f"""Analyze this full article for its impact on {company_name}'s fundamental valuation.

Title: {article.title}
Source: {article.source}
Date: {article.published_at}
Content:
{article.full_text[:3000]}

Current value driver assumptions:
- Revenue growth: {inputs.revenue_growth_next_year:.1%} next year
- Operating margin target: {inputs.target_operating_margin_years_6_10:.1%}
- Cost of capital: {inputs.cost_of_capital_initial:.2%}

Respond with JSON:
- "headline": article headline
- "impact_summary": 1-2 sentence summary of valuation impact
- "affected_drivers": list of affected value drivers (e.g. ["revenue_growth", "operating_margin"])
- "direction": "positive", "negative", or "neutral" for valuation
- "magnitude": "low", "medium", or "high"
- "source": news source name"""

            result = self.call_llm_json(prompt)
            result["url"] = article.url
            results.append(result)

        return results

    def _assimilate_news(self, phase3_results: list[dict], inputs: ValuationInputs) -> dict:
        """Assimilate all news analysis into a final summary for DBOT."""
        news_str = json.dumps(phase3_results, indent=2, default=str)

        prompt = f"""Assimilate the following news analysis for {inputs.company_name} into a
coherent summary for the DBOT valuation report.

Individual Article Analyses:
{news_str}

Current assumptions:
- Revenue growth: {inputs.revenue_growth_next_year:.1%}
- Operating margin: {inputs.target_operating_margin_years_6_10:.1%}
- Cost of capital: {inputs.cost_of_capital_initial:.2%}

Provide a JSON response with:
- "summary": 3-5 sentence synthesis of all news and its implications for valuation
- "sentiment": "bullish", "bearish", or "neutral"
- "key_themes": list of 3-5 key themes from the news
- "valuation_relevant_news": list of the most important news items (headline + impact)
- "recommended_adjustments": dict of value driver adjustments based on news (field:value pairs, or empty dict)
- "reasoning": why these adjustments are warranted"""

        result = self.call_llm_json(prompt)
        result["article_analyses"] = phase3_results
        return result
