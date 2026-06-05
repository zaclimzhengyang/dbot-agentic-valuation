import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

LLM_MODEL = "claude-opus-4-20250514"
LLM_TEMPERATURE = 0.3

# Damodaran methodology constants
DEFAULT_RISK_FREE_RATE = 0.0437  # ~4.37% US 10-year treasury
DEFAULT_EQUITY_RISK_PREMIUM = 0.0472  # ~4.72%
DEFAULT_MATURE_MARKET_PREMIUM = 0.0472
DEFAULT_TERMINAL_GROWTH_RATE = 0.0437  # converges to risk-free rate
DEFAULT_TAX_RATE = 0.25  # mature market corporate tax rate
CONVERGENCE_THRESHOLD = 0.02  # 2% change threshold for iterative loop
MAX_ITERATIONS = 5  # max iterations in the while loop

REPORT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")
os.makedirs(REPORT_OUTPUT_DIR, exist_ok=True)
