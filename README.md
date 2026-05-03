# NSE Visualization Toolkit

Generate a professional 4-chart analysis of any NSE-listed stock — price action, candlestick patterns, return distribution, and risk-adjusted equity curve — in a single command.

Built as my Module 5 capstone while learning quantitative trading from scratch. Combines matplotlib, seaborn, and mplfinance into a single command-line tool tailored for Indian markets.

## What it generates

For any ticker you pass in, this script produces four publication-quality charts saved as PNGs:

1. **Price + 20-day Moving Average** with annotated highs and lows
2. **3-month Candlestick Chart** with volume panel
3. **Daily Returns Distribution** with histogram + KDE curve
4. **Equity Curve + Drawdown Panel** with Sharpe ratio, max drawdown, and total return overlaid

## Sample output (HDFCBANK.NS, 1 year)

### Price & 20-Day MA
![Price chart](images/hdfcbank_price_ma.png)

### 3-Month Candlestick
![Candlestick](images/hdfcbank_candlestick.png)

### Returns Distribution
![Distribution](images/hdfcbank_distribution.png)

### Equity Curve & Drawdown
![Equity curve](images/hdfcbank_equity_curve.png)

## Installation

```bash
git clone https://github.com/QuantShivam/nse_visualization_toolkit.git
cd nse_visualization_toolkit
pip install -r requirements.txt
```

## Usage

Run with default settings (HDFCBANK.NS, 1 year, ₹50,000 starting capital):
```bash
python nse_visualization_toolkit.py
```

Custom ticker:
```bash
python nse_visualization_toolkit.py --ticker TCS.NS
```

Custom period and capital:
```bash
python nse_visualization_toolkit.py --ticker INFY.NS --period 6mo --capital 100000
```

All charts are saved to the `images/` folder.

## What the equity curve panel tells you

The bottom-right chart simulates investing your starting capital in the stock and holding for the full period. The metrics displayed:

- **Sharpe Ratio** — risk-adjusted return (higher is better, >1 is good)
- **Max Drawdown** — worst peak-to-trough loss during the period
- **Total Return** — final portfolio value vs starting capital

This is the chart that matters for serious analysis — raw returns alone don't tell you whether the ride was smooth or terrifying.

## Tech stack

- **pandas** for OHLC data manipulation
- **matplotlib** for the price, distribution, and equity charts
- **seaborn** for the histogram with built-in KDE overlay
- **mplfinance** for the candlestick chart
- **yfinance** for free historical data
- **numpy** for Sharpe ratio annualization

## Honest note on this project

I built the core structure of this project independently while learning Module 5 of my self-directed quant trading curriculum. The advanced matplotlib features — gridspec layout, axes-coordinate text positioning, conditional fill_between, and offset-based annotations — were polished with reference to matplotlib documentation and AI assistance. I then went back and reverse-engineered every line to make sure I could defend and extend it.

If you spot improvements or have questions, open an issue or reach out.

## Author

**Shivam Tyagi** — CMT Level I, learning Python and quantitative trading.
- GitHub: [@QuantShivam](https://github.com/QuantShivam)
- LinkedIn: [linkedin.com/in/-shivam-tyagi-](https://www.linkedin.com/in/-shivam-tyagi-/)

Building stats tools and audits for Indian retail traders. Available for freelance work.