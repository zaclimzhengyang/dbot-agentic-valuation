"""Damodaran's Ginzu DCF Valuation Model.

Implements the free cash flow valuation function (ffcf) from the DBOT paper.
The four key value drivers are:
  1. Revenue/Sales Growth
  2. Operating Margin (target)
  3. Cost of Capital (WACC)
  4. Reinvestment Efficiency (Sales-to-Capital ratio)
"""

from dataclasses import dataclass, field
import copy


@dataclass
class ValuationInputs:
    """Spreadsheet inputs (I) for the Ginzu model."""
    company_name: str = ""
    ticker: str = ""
    currency: str = "USD"

    # Base year financials
    base_revenue: float = 0.0
    base_operating_margin: float = 0.0
    base_tax_rate: float = 0.25

    # Value drivers by period
    revenue_growth_next_year: float = 0.10
    revenue_growth_years_2_5: float = 0.07
    revenue_growth_years_6_10: float = 0.05
    terminal_growth_rate: float = 0.0437

    target_operating_margin_next_year: float = 0.05
    target_operating_margin_years_2_5: float = 0.065
    target_operating_margin_years_6_10: float = 0.07
    terminal_operating_margin: float = 0.07

    tax_rate_operating: float = 0.17
    tax_rate_terminal: float = 0.25

    sales_to_capital_years_1_5: float = 1.2
    sales_to_capital_years_6_10: float = 1.6

    cost_of_capital_initial: float = 0.0889
    cost_of_capital_terminal: float = 0.087

    # Balance sheet adjustments
    total_debt: float = 0.0
    cash_and_equivalents: float = 0.0
    non_operating_assets: float = 0.0
    minority_interest: float = 0.0
    shares_outstanding: float = 1.0

    # Market data
    market_price: float = 0.0


@dataclass
class ValuationResult:
    """Output of the Ginzu DCF valuation."""
    value_per_share: float = 0.0
    total_equity_value: float = 0.0
    total_operating_asset_value: float = 0.0
    pv_cash_flows: float = 0.0
    terminal_value: float = 0.0
    pv_terminal_value: float = 0.0
    price_as_pct_of_value: float = 0.0
    yearly_projections: list = field(default_factory=list)
    inputs: ValuationInputs = field(default_factory=ValuationInputs)


def compute_fcf_valuation(inputs: ValuationInputs) -> ValuationResult:
    """Run the Ginzu free cash flow valuation model.

    This is the ffcf function from the paper: ffcf : I -> v
    """
    projections = []
    cumulative_pv_fcf = 0.0

    revenue = inputs.base_revenue
    prev_revenue = revenue
    operating_margin = inputs.base_operating_margin

    for year in range(1, 11):
        # Determine growth rate for this year
        if year == 1:
            growth = inputs.revenue_growth_next_year
        elif year <= 5:
            growth = inputs.revenue_growth_years_2_5
        else:
            growth = inputs.revenue_growth_years_6_10

        # Determine target operating margin
        if year == 1:
            target_margin = inputs.target_operating_margin_next_year
        elif year <= 5:
            target_margin = inputs.target_operating_margin_years_2_5
        else:
            target_margin = inputs.target_operating_margin_years_6_10

        # Linearly converge operating margin toward target
        operating_margin = operating_margin + (target_margin - operating_margin) * 0.5

        # Determine tax rate (linearly converge to terminal)
        tax_rate = inputs.tax_rate_operating + (inputs.tax_rate_terminal - inputs.tax_rate_operating) * (year / 10)

        # Determine WACC (linearly converge to terminal)
        wacc = inputs.cost_of_capital_initial + (
            inputs.cost_of_capital_terminal - inputs.cost_of_capital_initial
        ) * (year / 10)

        # Sales-to-capital ratio
        sales_to_capital = inputs.sales_to_capital_years_1_5 if year <= 5 else inputs.sales_to_capital_years_6_10

        # Project revenue
        revenue = revenue * (1 + growth)

        # Operating income (EBIT)
        ebit = revenue * operating_margin

        # After-tax operating income (NOPAT)
        nopat = ebit * (1 - tax_rate)

        # Reinvestment = change in revenue / sales-to-capital
        delta_revenue = revenue - prev_revenue
        reinvestment = delta_revenue / sales_to_capital if sales_to_capital > 0 else 0

        # Free cash flow to firm
        fcff = nopat - reinvestment

        # Discount factor
        discount_factor = 1 / ((1 + wacc) ** year)

        # Present value of FCFF
        pv_fcff = fcff * discount_factor

        cumulative_pv_fcf += pv_fcff

        projections.append({
            "year": year,
            "revenue": revenue,
            "growth_rate": growth,
            "operating_margin": operating_margin,
            "ebit": ebit,
            "tax_rate": tax_rate,
            "nopat": nopat,
            "reinvestment": reinvestment,
            "fcff": fcff,
            "wacc": wacc,
            "discount_factor": discount_factor,
            "pv_fcff": pv_fcff,
            "sales_to_capital": sales_to_capital,
        })

        prev_revenue = revenue

    # Terminal value (Gordon Growth Model on year 10 FCFF)
    year_10 = projections[-1]
    terminal_wacc = inputs.cost_of_capital_terminal
    terminal_growth = inputs.terminal_growth_rate
    terminal_nopat = year_10["nopat"] * (1 + terminal_growth)
    terminal_reinvestment_rate = terminal_growth / (
        inputs.terminal_operating_margin * inputs.sales_to_capital_years_6_10
    ) if (inputs.terminal_operating_margin * inputs.sales_to_capital_years_6_10) > 0 else 0
    terminal_fcff = terminal_nopat * (1 - terminal_reinvestment_rate)

    if terminal_wacc > terminal_growth:
        terminal_value = terminal_fcff / (terminal_wacc - terminal_growth)
    else:
        terminal_value = terminal_fcff * 20  # fallback cap

    pv_terminal = terminal_value * year_10["discount_factor"]

    # Total value of operating assets
    total_operating_value = cumulative_pv_fcf + pv_terminal

    # Equity value
    equity_value = total_operating_value - inputs.total_debt + inputs.cash_and_equivalents + inputs.non_operating_assets - inputs.minority_interest

    # Value per share
    value_per_share = equity_value / inputs.shares_outstanding if inputs.shares_outstanding > 0 else 0

    # Price as % of value
    price_pct = (inputs.market_price / value_per_share * 100) if value_per_share > 0 else 0

    return ValuationResult(
        value_per_share=value_per_share,
        total_equity_value=equity_value,
        total_operating_asset_value=total_operating_value,
        pv_cash_flows=cumulative_pv_fcf,
        terminal_value=terminal_value,
        pv_terminal_value=pv_terminal,
        price_as_pct_of_value=price_pct,
        yearly_projections=projections,
        inputs=inputs,
    )


def run_sensitivity_analysis(base_inputs: ValuationInputs,
                              growth_range: list[float] = None,
                              margin_range: list[float] = None) -> list[dict]:
    """Run sensitivity analysis by varying growth and margin assumptions."""
    if growth_range is None:
        growth_range = [-0.02, -0.01, 0.0, 0.01, 0.02]
    if margin_range is None:
        margin_range = [-0.01, -0.005, 0.0, 0.005, 0.01]

    results = []
    for g_delta in growth_range:
        for m_delta in margin_range:
            modified = copy.deepcopy(base_inputs)
            modified.revenue_growth_next_year += g_delta
            modified.revenue_growth_years_2_5 += g_delta
            modified.target_operating_margin_years_2_5 += m_delta
            modified.target_operating_margin_years_6_10 += m_delta

            result = compute_fcf_valuation(modified)
            results.append({
                "growth_delta": g_delta,
                "margin_delta": m_delta,
                "growth_rate": modified.revenue_growth_next_year,
                "operating_margin": modified.target_operating_margin_years_6_10,
                "value_per_share": result.value_per_share,
            })

    return results
