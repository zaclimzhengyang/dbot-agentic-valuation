"""Fetches financial data (income statement, balance sheet, cash flow) for a company."""

import yfinance as yf
import pandas as pd


def is_etf(ticker: str) -> bool:
    """Check if a ticker is an ETF."""
    stock = yf.Ticker(ticker)
    info = stock.info
    quote_type = info.get("quoteType", "").upper()
    if quote_type == "ETF":
        return True
    # Fallback heuristics: ETFs have no revenue, no employees, and fund-related fields
    if info.get("totalRevenue") is None and info.get("fullTimeEmployees") is None:
        if info.get("category") or info.get("fundFamily"):
            return True
    return False


def get_etf_holdings(ticker: str) -> dict:
    """Fetch ETF metadata and top holdings with weights.

    Returns a dict with:
      - etf_name: fund name
      - market_price: current ETF price
      - total_assets: total net assets
      - expense_ratio: annual expense ratio
      - category: fund category
      - holdings: list of {ticker, name, weight} for top holdings
    """
    etf = yf.Ticker(ticker)
    info = etf.info

    holdings = []
    try:
        top_holdings = etf.funds_data.top_holdings
        if top_holdings is not None and not top_holdings.empty:
            for hticker, row in top_holdings.iterrows():
                weight = float(row.get("Holding Percent", 0))
                name = row.get("Name", hticker)
                holdings.append({
                    "ticker": str(hticker),
                    "name": str(name),
                    "weight": weight,
                })
    except Exception:
        pass

    return {
        "etf_name": info.get("longName", ticker),
        "ticker": ticker,
        "market_price": info.get("currentPrice") or info.get("regularMarketPrice") or info.get("navPrice", 0),
        "total_assets": info.get("totalAssets", 0),
        "expense_ratio": info.get("annualReportExpenseRatio", 0),
        "category": info.get("category", "Unknown"),
        "fund_family": info.get("fundFamily", "Unknown"),
        "holdings": holdings,
    }


def get_company_data(ticker: str) -> dict:
    """Fetch comprehensive financial data for a given ticker symbol.

    Returns a dict with:
      - info: company overview
      - income_statement: annual income statements
      - balance_sheet: annual balance sheets
      - cash_flow: annual cash flow statements
      - quarterly_income: quarterly income statements
      - market_price: current market price per share
      - shares_outstanding: number of shares
      - value_drivers: extracted key value drivers for Ginzu model
    """
    stock = yf.Ticker(ticker)
    info = stock.info

    income_stmt = stock.financials
    balance_sheet = stock.balance_sheet
    cash_flow = stock.cashflow
    quarterly_income = stock.quarterly_financials

    market_price = info.get("currentPrice") or info.get("regularMarketPrice", 0)
    shares_outstanding = info.get("sharesOutstanding", 0)
    market_cap = info.get("marketCap", 0)

    value_drivers = _extract_value_drivers(info, income_stmt, balance_sheet, cash_flow)

    return {
        "info": info,
        "income_statement": income_stmt.to_dict() if income_stmt is not None else {},
        "balance_sheet": balance_sheet.to_dict() if balance_sheet is not None else {},
        "cash_flow": cash_flow.to_dict() if cash_flow is not None else {},
        "quarterly_income": quarterly_income.to_dict() if quarterly_income is not None else {},
        "market_price": market_price,
        "shares_outstanding": shares_outstanding,
        "market_cap": market_cap,
        "currency": info.get("currency", "USD"),
        "company_name": info.get("longName", ticker),
        "sector": info.get("sector", "Unknown"),
        "industry": info.get("industry", "Unknown"),
        "value_drivers": value_drivers,
    }


def _extract_value_drivers(info: dict, income_stmt: pd.DataFrame,
                           balance_sheet: pd.DataFrame, cash_flow: pd.DataFrame) -> dict:
    """Extract Damodaran's four key value drivers from financial statements."""
    drivers = {
        "revenue": 0,
        "revenue_growth": 0,
        "operating_margin": 0,
        "cost_of_capital": 0,
        "sales_to_capital": 0,
        "tax_rate": 0,
        "total_debt": 0,
        "cash": 0,
        "beta": info.get("beta", 1.0),
    }

    if income_stmt is None or income_stmt.empty:
        return drivers

    try:
        cols = income_stmt.columns.tolist()

        # Revenue
        for label in ["Total Revenue", "Revenue"]:
            if label in income_stmt.index:
                drivers["revenue"] = float(income_stmt.loc[label, cols[0]])
                if len(cols) > 1:
                    prev_rev = float(income_stmt.loc[label, cols[1]])
                    if prev_rev > 0:
                        drivers["revenue_growth"] = (drivers["revenue"] - prev_rev) / prev_rev
                break

        # Operating margin
        for label in ["Operating Income", "EBIT"]:
            if label in income_stmt.index:
                op_income = float(income_stmt.loc[label, cols[0]])
                if drivers["revenue"] > 0:
                    drivers["operating_margin"] = op_income / drivers["revenue"]
                break

        # Tax rate
        if "Tax Provision" in income_stmt.index and "Pretax Income" in income_stmt.index:
            pretax = float(income_stmt.loc["Pretax Income", cols[0]])
            tax = float(income_stmt.loc["Tax Provision", cols[0]])
            if pretax > 0:
                drivers["tax_rate"] = tax / pretax

    except Exception:
        pass

    if balance_sheet is not None and not balance_sheet.empty:
        try:
            bs_cols = balance_sheet.columns.tolist()

            # Total debt
            for label in ["Total Debt", "Long Term Debt"]:
                if label in balance_sheet.index:
                    drivers["total_debt"] = float(balance_sheet.loc[label, bs_cols[0]])
                    break

            # Cash
            for label in ["Cash And Cash Equivalents", "Cash"]:
                if label in balance_sheet.index:
                    drivers["cash"] = float(balance_sheet.loc[label, bs_cols[0]])
                    break

            # Sales to capital ratio
            total_equity = 0
            for label in ["Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity"]:
                if label in balance_sheet.index:
                    total_equity = float(balance_sheet.loc[label, bs_cols[0]])
                    break

            invested_capital = total_equity + drivers["total_debt"] - drivers["cash"]
            if invested_capital > 0:
                drivers["sales_to_capital"] = drivers["revenue"] / invested_capital

        except Exception:
            pass

    # Cost of capital (WACC estimate)
    beta = drivers["beta"] or 1.0
    risk_free = 0.0437
    erp = 0.0472
    cost_of_equity = risk_free + beta * erp
    cost_of_debt = risk_free + 0.015  # simplified spread
    if drivers["revenue"] > 0:
        debt_ratio = drivers["total_debt"] / (drivers["total_debt"] + (drivers["revenue"] * 5))  # rough proxy
    else:
        debt_ratio = 0.2
    tax = drivers["tax_rate"] if drivers["tax_rate"] > 0 else 0.25
    drivers["cost_of_capital"] = cost_of_equity * (1 - debt_ratio) + cost_of_debt * (1 - tax) * debt_ratio

    return drivers


def get_analyst_consensus(ticker: str) -> dict:
    """Fetch analyst consensus estimates."""
    stock = yf.Ticker(ticker)
    result = {
        "target_price": None,
        "recommendation": None,
        "earnings_estimates": {},
        "revenue_estimates": {},
        "analyst_count": 0,
    }

    info = stock.info
    result["target_price"] = info.get("targetMeanPrice")
    result["recommendation"] = info.get("recommendationKey")
    result["analyst_count"] = info.get("numberOfAnalystOpinions", 0)

    try:
        earnings_est = stock.earnings_estimate
        if earnings_est is not None:
            result["earnings_estimates"] = earnings_est.to_dict()
    except Exception:
        pass

    try:
        rev_est = stock.revenue_estimate
        if rev_est is not None:
            result["revenue_estimates"] = rev_est.to_dict()
    except Exception:
        pass

    return result


def get_comparable_companies(ticker: str) -> list[dict]:
    """Get comparable companies in the same sector/industry."""
    stock = yf.Ticker(ticker)
    info = stock.info
    industry = info.get("industry", "")
    sector = info.get("sector", "")

    # Use yfinance screener for peers
    comparables = []
    try:
        # yfinance doesn't have direct peer lookup; use recommendations as proxy
        recs = stock.recommendations
        if recs is not None and not recs.empty:
            pass  # recommendations don't give peers
    except Exception:
        pass

    # Fallback: use well-known industry peers from info
    peer_tickers = _get_industry_peers(ticker, industry, sector)

    for peer_ticker in peer_tickers[:5]:
        try:
            peer = yf.Ticker(peer_ticker)
            peer_info = peer.info
            comparables.append({
                "ticker": peer_ticker,
                "name": peer_info.get("longName", peer_ticker),
                "market_cap": peer_info.get("marketCap", 0),
                "pe_ratio": peer_info.get("trailingPE"),
                "ev_to_ebitda": peer_info.get("enterpriseToEbitda"),
                "revenue": peer_info.get("totalRevenue", 0),
                "operating_margin": peer_info.get("operatingMargins"),
                "price": peer_info.get("currentPrice") or peer_info.get("regularMarketPrice"),
            })
        except Exception:
            continue

    return comparables


def _get_industry_peers(ticker: str, industry: str, sector: str) -> list[str]:
    """Return a list of peer tickers based on industry. Uses LLM later for better mapping."""
    # Hardcoded peer mappings for common industries as fallback
    ev_peers = {"TSLA", "BYD", "NIO", "XPEV", "LI", "RIVN", "LCID", "FSR"}
    tech_peers = {"AAPL", "MSFT", "GOOGL", "META", "AMZN", "NVDA", "AMD", "INTC"}
    bank_peers = {"JPM", "BAC", "WFC", "GS", "MS", "C", "USB"}

    ticker_upper = ticker.upper()

    if ticker_upper in ev_peers or "auto" in industry.lower() or "vehicle" in industry.lower():
        return [t for t in ev_peers if t != ticker_upper]
    elif ticker_upper in tech_peers or "tech" in sector.lower():
        return [t for t in tech_peers if t != ticker_upper]
    elif ticker_upper in bank_peers or "bank" in industry.lower():
        return [t for t in bank_peers if t != ticker_upper]

    return []
