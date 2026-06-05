"""Plotting Agent - creates visualizations for the valuation report.

Generates charts and figures to support the narrative, including:
- Revenue projection charts
- Valuation sensitivity heatmaps
- Comparable company bar charts
- Delivery/performance trend charts
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dbot.models.valuation import ValuationInputs, ValuationResult
from dbot.config import REPORT_OUTPUT_DIR


class PlottingAgent:
    """The fplot agent: generates visuals from spreadsheet data."""

    def __init__(self):
        self.output_dir = REPORT_OUTPUT_DIR

    def generate_all_plots(self, result: ValuationResult, sensitivity_data: list[dict],
                           comparables_data: list[dict], ticker: str) -> list[str]:
        """Generate all plots for the report. Returns list of file paths."""
        plots = []

        plots.append(self.plot_revenue_projections(result, ticker))
        plots.append(self.plot_fcf_projections(result, ticker))
        plots.append(self.plot_sensitivity_heatmap(sensitivity_data, ticker))

        if comparables_data:
            plots.append(self.plot_comparables(comparables_data, result.inputs, ticker))

        plots.append(self.plot_valuation_bridge(result, ticker))

        return [p for p in plots if p]

    def plot_revenue_projections(self, result: ValuationResult, ticker: str) -> str:
        """Plot projected revenue over 10 years."""
        years = [p["year"] for p in result.yearly_projections]
        revenues = [p["revenue"] / 1e6 for p in result.yearly_projections]  # in millions

        fig, ax1 = plt.subplots(figsize=(10, 6))

        color = "#2196F3"
        ax1.bar(years, revenues, color=color, alpha=0.7, label="Projected Revenue")
        ax1.set_xlabel("Year")
        ax1.set_ylabel("Revenue (Millions)", color=color)
        ax1.tick_params(axis="y", labelcolor=color)

        # Overlay growth rate
        ax2 = ax1.twinx()
        growth_rates = [p["growth_rate"] * 100 for p in result.yearly_projections]
        ax2.plot(years, growth_rates, color="#FF5722", marker="o", linewidth=2, label="Growth Rate %")
        ax2.set_ylabel("Growth Rate (%)", color="#FF5722")
        ax2.tick_params(axis="y", labelcolor="#FF5722")

        plt.title(f"{ticker} - Projected Revenue & Growth Rate (10-Year)")
        fig.tight_layout()

        path = os.path.join(self.output_dir, f"{ticker}_revenue_projections.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def plot_fcf_projections(self, result: ValuationResult, ticker: str) -> str:
        """Plot free cash flow projections."""
        years = [p["year"] for p in result.yearly_projections]
        fcff = [p["fcff"] / 1e6 for p in result.yearly_projections]
        nopat = [p["nopat"] / 1e6 for p in result.yearly_projections]
        reinvestment = [p["reinvestment"] / 1e6 for p in result.yearly_projections]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(years, nopat, color="#4CAF50", alpha=0.6, label="NOPAT")
        ax.bar(years, [-r for r in reinvestment], color="#F44336", alpha=0.6, label="Reinvestment")
        ax.plot(years, fcff, color="#2196F3", marker="s", linewidth=2, label="FCFF")
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlabel("Year")
        ax.set_ylabel("Value (Millions)")
        ax.set_title(f"{ticker} - Free Cash Flow Projections")
        ax.legend()
        fig.tight_layout()

        path = os.path.join(self.output_dir, f"{ticker}_fcf_projections.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def plot_sensitivity_heatmap(self, sensitivity_data: list[dict], ticker: str) -> str:
        """Plot sensitivity analysis as a heatmap."""
        if not sensitivity_data:
            return ""

        growth_rates = sorted(set(r["growth_rate"] for r in sensitivity_data))
        margins = sorted(set(r["operating_margin"] for r in sensitivity_data))

        # Build matrix
        matrix = np.zeros((len(growth_rates), len(margins)))
        for r in sensitivity_data:
            gi = growth_rates.index(r["growth_rate"])
            mi = margins.index(r["operating_margin"])
            matrix[gi][mi] = r["value_per_share"]

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto")

        ax.set_xticks(range(len(margins)))
        ax.set_xticklabels([f"{m:.1%}" for m in margins])
        ax.set_yticks(range(len(growth_rates)))
        ax.set_yticklabels([f"{g:.1%}" for g in growth_rates])
        ax.set_xlabel("Operating Margin")
        ax.set_ylabel("Revenue Growth Rate")

        # Add text annotations
        for i in range(len(growth_rates)):
            for j in range(len(margins)):
                ax.text(j, i, f"${matrix[i, j]:,.0f}", ha="center", va="center",
                       fontsize=8, fontweight="bold")

        plt.colorbar(im, ax=ax, label="Value per Share ($)")
        ax.set_title(f"{ticker} - Valuation Sensitivity Analysis")
        fig.tight_layout()

        path = os.path.join(self.output_dir, f"{ticker}_sensitivity_heatmap.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def plot_comparables(self, comparables: list[dict], inputs: ValuationInputs, ticker: str) -> str:
        """Plot comparable company EV/EBITDA multiples."""
        names = [c.get("name", c.get("ticker", "?"))[:15] for c in comparables if c.get("ev_to_ebitda")]
        multiples = [c["ev_to_ebitda"] for c in comparables if c.get("ev_to_ebitda")]

        if not names:
            return ""

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ["#2196F3" if n[:15] != ticker else "#FF5722" for n in names]
        bars = ax.barh(names, multiples, color=colors, alpha=0.8)
        ax.set_xlabel("EV/EBITDA Multiple")
        ax.set_title(f"{ticker} vs Peers - EV/EBITDA Comparison")

        # Add value labels
        for bar, val in zip(bars, multiples):
            ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                   f"{val:.1f}x", va="center", fontsize=10)

        fig.tight_layout()
        path = os.path.join(self.output_dir, f"{ticker}_comparables.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def generate_etf_plots(self, etf_data: dict, holding_results: list,
                            fair_nav: float, ticker: str) -> list[str]:
        """Generate all plots for an ETF report."""
        plots = []
        plots.append(self.plot_etf_holdings_weights(etf_data, ticker))
        valued = [h for h in holding_results if h.get("dbot_value") is not None]
        if valued:
            plots.append(self.plot_etf_valuation_comparison(valued, ticker))
            plots.append(self.plot_etf_nav_comparison(etf_data, fair_nav, ticker))
        return [p for p in plots if p]

    def plot_etf_holdings_weights(self, etf_data: dict, ticker: str) -> str:
        """Pie chart of ETF holdings by weight."""
        holdings = etf_data.get("holdings", [])
        if not holdings:
            return ""

        names = [h["name"][:20] for h in holdings]
        weights = [h["weight"] for h in holdings]
        other = 1.0 - sum(weights)
        if other > 0.001:
            names.append("Other")
            weights.append(other)

        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
        wedges, texts, autotexts = ax.pie(
            weights, labels=names, autopct="%1.1f%%",
            colors=colors, pctdistance=0.85, startangle=90
        )
        for text in autotexts:
            text.set_fontsize(8)
        ax.set_title(f"{ticker} - Top Holdings Breakdown")
        fig.tight_layout()

        path = os.path.join(self.output_dir, f"{ticker}_holdings_breakdown.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def plot_etf_valuation_comparison(self, holding_results: list, ticker: str) -> str:
        """Bar chart comparing DBOT value vs market price for each holding."""
        names = [h["ticker"] for h in holding_results]
        dbot_values = [h["dbot_value"] for h in holding_results]
        market_prices = [h["market_price"] for h in holding_results]

        x = np.arange(len(names))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))
        bars1 = ax.bar(x - width/2, dbot_values, width, label="DBOT Fair Value",
                       color="#4CAF50", alpha=0.8)
        bars2 = ax.bar(x + width/2, market_prices, width, label="Market Price",
                       color="#2196F3", alpha=0.8)

        ax.set_xlabel("Holding")
        ax.set_ylabel("Price per Share ($)")
        ax.set_title(f"{ticker} Holdings - DBOT Value vs Market Price")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha="right")
        ax.legend()

        for bar, val in zip(bars1, dbot_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f"${val:,.0f}", ha="center", va="bottom", fontsize=8)
        for bar, val in zip(bars2, market_prices):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f"${val:,.0f}", ha="center", va="bottom", fontsize=8)

        fig.tight_layout()
        path = os.path.join(self.output_dir, f"{ticker}_valuation_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def plot_etf_nav_comparison(self, etf_data: dict, fair_nav: float, ticker: str) -> str:
        """Bar chart comparing ETF market price to estimated fair NAV."""
        market_price = etf_data["market_price"]

        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(
            ["Market Price", "Estimated Fair NAV"],
            [market_price, fair_nav],
            color=["#2196F3", "#4CAF50"],
            alpha=0.8,
            width=0.5,
        )

        for bar, val in zip(bars, [market_price, fair_nav]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f"${val:,.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

        if fair_nav > 0:
            premium_discount = (market_price / fair_nav - 1) * 100
            label = f"{'Premium' if premium_discount > 0 else 'Discount'}: {abs(premium_discount):.1f}%"
            ax.text(0.5, 0.95, label, transform=ax.transAxes, ha="center",
                   fontsize=14, fontweight="bold",
                   color="#F44336" if premium_discount > 0 else "#4CAF50")

        ax.set_ylabel("Price ($)")
        ax.set_title(f"{ticker} - Market Price vs Fair NAV")
        fig.tight_layout()

        path = os.path.join(self.output_dir, f"{ticker}_nav_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def plot_valuation_bridge(self, result: ValuationResult, ticker: str) -> str:
        """Plot a waterfall/bridge chart showing how we get from operating value to equity value."""
        inputs = result.inputs
        categories = [
            "PV of Cash Flows",
            "PV Terminal Value",
            "Operating Assets",
            "- Debt",
            "+ Cash",
            "Equity Value",
        ]
        values = [
            result.pv_cash_flows / 1e6,
            result.pv_terminal_value / 1e6,
            result.total_operating_asset_value / 1e6,
            -inputs.total_debt / 1e6,
            inputs.cash_and_equivalents / 1e6,
            result.total_equity_value / 1e6,
        ]

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ["#4CAF50", "#4CAF50", "#2196F3", "#F44336", "#4CAF50", "#FF9800"]
        ax.bar(categories, values, color=colors, alpha=0.8)
        ax.set_ylabel("Value (Millions)")
        ax.set_title(f"{ticker} - Valuation Bridge")
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()

        path = os.path.join(self.output_dir, f"{ticker}_valuation_bridge.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
