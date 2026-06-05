# DBOT - AI Agentic Workflow for Systematic Long-Term Investing

An AI-powered multi-agent valuation system based on the paper ["DBOT: Artificial Intelligence for Systematic Long-Term Investing"](https://arxiv.org/abs/2505.15297) by Vasant Dhar and Joao Sedoc (NYU, 2025). It performs fundamental stock valuation using Aswath Damodaran's DCF methodology, enhanced with specialized AI agents for consensus analysis, news sentiment, comparable company analysis, and sensitivity testing.

## How It Works

The system orchestrates multiple AI agents in a structured pipeline to produce a comprehensive valuation report:

```
main.py
  |
  |-- Stock detected ──> SupervisorAgent
  |                        |
  |                        |-- Phase 1: Initial Waterfall
  |                        |     |-- ValuationAgent    (maps financials to DCF inputs)
  |                        |     |-- SensitivityAgent  (scenario analysis)
  |                        |     |-- ConsensusAgent    (analyst expectations)
  |                        |     |-- ComparablesAgent  (peer benchmarking)
  |                        |     |-- NewsAgent         (sentiment & impact)
  |                        |
  |                        |-- Phase 2: Iterative Refinement
  |                        |     |-- Router decides which agent to re-run
  |                        |     |-- Loops until convergence (<2% change) or max 5 iterations
  |                        |
  |                        |-- Phase 3: Report Generation
  |                              |-- PlottingAgent     (charts & visualizations)
  |                              |-- ReportWriter      (narrative with Writer + Critic loop)
  |
  |-- ETF detected ──> ETFSupervisorAgent
                         |-- Fetches top 3 holdings
                         |-- Runs full DCF pipeline on each holding
                         |-- Aggregates weighted fair NAV
                         |-- Compares fair NAV to ETF market price
```

## Setup

### Prerequisites

- Python 3.9+
- An [Anthropic API key](https://console.anthropic.com/)

### Installation

```bash
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your-api-key-here
NEWS_API_KEY=your-newsapi-key-here   # optional, from newsapi.org
```

## Usage

```bash
python3 main.py TICKER [OPTIONS]

# Examples
python3 main.py NVDA              # Value NVIDIA
python3 main.py AAPL --verbose    # Value Apple with debug logging
python3 main.py DRAM              # Auto-detects ETF, runs NAV breakdown

# Options
#   --output-dir DIR    Directory for reports and charts (default: ./reports)
#   --verbose, -v       Enable debug logging
```

### Output

Reports are saved to the `reports/` directory:

- `{TICKER}_valuation_{TIMESTAMP}.md` - Full valuation report
- `{TICKER}_revenue_projections.png` - 10-year revenue forecast with growth rates
- `{TICKER}_fcf_projections.png` - Free cash flow breakdown (NOPAT, reinvestment, FCFF)
- `{TICKER}_sensitivity_heatmap.png` - Valuation sensitivity to growth and margin changes
- `{TICKER}_comparables.png` - Peer company EV/EBITDA comparison
- `{TICKER}_valuation_bridge.png` - Waterfall from operating value to equity value

For ETFs, additional charts are generated:

- `{TICKER}_holdings_breakdown.png` - Portfolio weight pie chart
- `{TICKER}_valuation_comparison.png` - DBOT value vs market price per holding
- `{TICKER}_nav_comparison.png` - Fair NAV vs ETF market price

## Project Structure

```
.
├── main.py                        # CLI entry point, ETF/stock routing
├── requirements.txt
├── .env                           # API keys (not committed)
│
├── dbot/
│   ├── config.py                  # Model settings, Damodaran constants
│   │
│   ├── agents/
│   │   ├── base.py                # BaseAgent - wraps Anthropic Claude API
│   │   ├── supervisor.py          # SupervisorAgent - main orchestrator
│   │   ├── etf_supervisor.py      # ETFSupervisorAgent - NAV breakdown for ETFs
│   │   ├── valuation.py           # Maps financials to DCF inputs via LLM
│   │   ├── sensitivity.py         # Scenario analysis across growth/margin grid
│   │   ├── consensus.py           # Analyst consensus comparison
│   │   ├── comparables.py         # Peer company relative valuation
│   │   ├── news.py                # 3-phase news reading & sentiment
│   │   ├── plotting.py            # Chart generation (matplotlib)
│   │   └── report_writer.py       # Writer + Critic agents for final narrative
│   │
│   ├── models/
│   │   └── valuation.py           # Ginzu DCF model (ValuationInputs, compute_fcf_valuation)
│   │
│   └── data/
│       ├── financial.py           # yfinance data fetching, ETF detection
│       └── news.py                # NewsAPI / yfinance news fetching
│
└── reports/                       # Generated reports and charts
```

## Valuation Methodology

The system implements Damodaran's **Ginzu DCF model** with four key value drivers:

| Driver | Description |
|--------|-------------|
| Revenue Growth | Projected growth rates across three periods (Y1, Y2-5, Y6-10) converging to terminal |
| Operating Margin | Target margins converging from current to sustainable terminal margin |
| Cost of Capital (WACC) | Weighted average cost of capital, declining as company matures |
| Reinvestment Efficiency | Sales-to-capital ratio determining how much revenue each dollar of investment generates |

The LLM translates a company's financial data and narrative into these four drivers, then the deterministic DCF model computes intrinsic value. This separation ensures the valuation math is exact while the LLM handles judgment calls about assumptions.

## Agent Roles

| Agent | Role |
|-------|------|
| **ValuationAgent** | Translates company financials into DCF assumptions using Damodaran's "stories to numbers" approach |
| **SensitivityAgent** | Explores what-if scenarios by varying growth and margin assumptions |
| **ConsensusAgent** | Compares DBOT's valuation against analyst targets as a sanity check |
| **ComparablesAgent** | Benchmarks against peer company multiples (EV/EBITDA, P/E) |
| **NewsAgent** | 3-phase reading (headlines, summaries, full articles) to assess valuation impact |
| **Router** | Decides which agent to re-run next based on the gap between DBOT value and market price |
| **ReportWriter** | Writer sub-agent drafts the report, Critic sub-agent reviews it, then Writer revises |
| **PlottingAgent** | Generates all visualizations from the valuation data |

## Data Sources

- **[yfinance](https://github.com/ranaroussi/yfinance)** - Financial statements, market data, analyst estimates, ETF holdings
- **[NewsAPI](https://newsapi.org/)** - News articles (optional, falls back to yfinance news)
- **[Claude API](https://docs.anthropic.com/)** - LLM reasoning for all agents
