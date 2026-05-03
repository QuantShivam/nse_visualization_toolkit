"""
╔══════════════════════════════════════════════════════════════╗
║         NSE Visualization Toolkit                           ║
║         Author : Shivam Tyagi  |  github.com/QuantShivam   ║
║         Module : 5 — Data Visualization                     ║
╚══════════════════════════════════════════════════════════════╝

Generates a professional multi-panel stock analysis chart
for any NSE equity using matplotlib, seaborn, and mplfinance.

Charts Produced
---------------
1. Price line with 20-Day Moving Average + annotated high/low
2. Candlestick chart (3 months) with volume panel
3. Daily returns distribution (histogram + KDE curve)
4. Equity curve with drawdown panel + risk-adjusted stats

Usage
-----
    python nse_data_toolkit.py
    python nse_data_toolkit.py --ticker TCS.NS --period 1y
    python nse_data_toolkit.py --ticker INFY.NS --capital 100000
"""

# ── Imports ──────────────────────────────────────────────────
import argparse                          # for terminal args like --ticker, --period
import numpy as np                       # used once: np.sqrt(252) for annualizing Sharpe
import pandas as pd                      # holds OHLC data; used for pct_change, rolling, cummax
import yfinance as yf                    # downloads NSE/BSE stock data from Yahoo Finance
import matplotlib.pyplot as plt          # main charting library for charts 1, 3, 4
import matplotlib.dates as mdates        # formats dates on x-axis (e.g., "Jan 2026")
import seaborn as sns                    # used in chart 3: sns.histplot with built-in KDE curve
import mplfinance as mpf                 # used in chart 2: mpf.plot for candlestick chart

# ── Configuration ────────────────────────────────────────────
DEFAULT_TICKER  = "HDFCBANK.NS"
DEFAULT_PERIOD  = "1y"
DEFAULT_CAPITAL = 50_000

# Color palette — single source of truth (DRY principle)
BLUE   = "#2E75B6"
ORANGE = "#E8624A"
GREEN  = "#27AE60"
RED    = "#E74C3C"
BG     = "#F8F9FA"


# ── Data ─────────────────────────────────────────────────────
def load_data(ticker: str, period: str) -> pd.DataFrame:
    """Download stock data from yfinance and prepare it for analysis."""
    
    # 1. Download raw OHLC data from Yahoo Finance
    df = yf.download(ticker, period=period, progress=False)
    
    # 2. Flatten MultiIndex columns (yfinance returns ('Close', 'TICKER') tuples)
    #    Without this, df['Close'] would not work as expected
    df.columns = [col[0] for col in df.columns]
    
    # 3. Forward-fill any holiday gaps, then drop leading NaN rows
    df = df.ffill().dropna()
    
    # 4. Calculate three derived columns from the price data
    df["return_%"] = df["Close"].pct_change() * 100      # daily % change
    df["MA_20"]    = df["Close"].rolling(20).mean()      # 20-day moving average
    df["vol_20"]   = df["return_%"].rolling(20).std()    # 20-day volatility
    
    # 5. Drop the first 19 rows (NaN from rolling window calculations)
    df = df.dropna()
    
    print(f"  ✓ {len(df)} trading days loaded for {ticker}")
    return df


# ── Chart 1: Price + MA + Annotations ───────────────────────
def chart_price_ma(df: pd.DataFrame, ticker: str, save: str) -> None:
    """Draw closing price + 20-day MA, with annotated high and low points."""
    
    # 1. Create canvas + chart area, set background colors
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # 2. Plot two lines: price (blue, thinner) + MA (orange, thicker on top)
    #    alpha=0.9 = 10% transparent so the MA doesn't fully hide the price at crossovers
    ax.plot(df.index, df["Close"],
            color=BLUE, linewidth=1.5, label="Close Price", alpha=0.9)
    ax.plot(df.index, df["MA_20"],
            color=ORANGE, linewidth=2, label="20-Day MA")

    # 3. Annotate the highest closing price
    max_price = df["Close"].max()        # the highest value
    max_date  = df["Close"].idxmax()     # the date when that high occurred
    ax.annotate(f"High: ₹{max_price:.0f}",
                xy=(max_date, max_price),                                          # arrow tip
                xytext=(max_date, max_price + (df["Close"].max() - df["Close"].min()) * 0.08),  # text 8% of range above
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5),
                fontsize=10, color=GREEN, fontweight="bold")

    # 4. Annotate the lowest closing price (mirror of above, with RED, below)
    min_price = df["Close"].min()
    min_date  = df["Close"].idxmin()
    ax.annotate(f"Low: ₹{min_price:.0f}",
                xy=(min_date, min_price),
                xytext=(min_date, min_price - (df["Close"].max() - df["Close"].min()) * 0.08),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                fontsize=10, color=RED, fontweight="bold")

    # 5. Title, axis labels, legend (auto-built from label= in plot calls), grid
    ax.set_title(f"{ticker.replace('.NS','')} — Price & 20-Day Moving Average",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Price (₹)", fontsize=11)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.25, linestyle="--")
    
    # 6. Format dates on x-axis: tick every 2 months, show as "Jan 2026"
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)

    # 7. Tight crop, high-res save, free memory
    plt.tight_layout()
    plt.savefig(save, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {save}")


# ── Chart 2: Candlestick (3 months) ─────────────────────────
def chart_candlestick(ticker: str, save: str) -> None:
    """Draw a 3-month candlestick chart with volume panel.
    
    Note: re-downloads data because mplfinance needs raw OHLC columns
    that load_data() augments with derived columns. Could be optimized
    by passing df and selecting only OHLCV columns.
    """
    
    # 1. Fresh 3-month OHLC download (separate call from load_data)
    df = yf.download(ticker, period="3mo", progress=False)
    df.columns = [col[0] for col in df.columns]
    df = df.dropna()

    # 2. Define candle colors: green = up day, red = down day
    #    wick="inherit" makes wick same color as body for clean look
    mc = mpf.make_marketcolors(up=GREEN, down=RED,
                                wick="inherit", volume="inherit")
    
    # 3. Build the full chart style (colors + grid + background)
    style = mpf.make_mpf_style(marketcolors=mc,
                                gridstyle="--", gridcolor="#CCCCCC",
                                facecolor=BG, figcolor=BG)
    
    # 4. Plot candlestick + volume panel + save to PNG
    mpf.plot(df, type="candle", volume=True, style=style,
             title=f"\n{ticker.replace('.NS','')} — 3 Month Candlestick",
             figsize=(14, 8), savefig=save)
    print(f"  ✓ Saved {save}")


# ── Chart 3: Distribution ────────────────────────────────────
def chart_distribution(df: pd.DataFrame, ticker: str, save: str) -> None:
    """Draw a histogram of daily returns with KDE curve and reference lines."""
    
    # 1. Create canvas (fig) and chart area (ax)
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # 2. Get daily returns, drop any NaN
    returns = df["return_%"].dropna()
    
    # 3. Histogram with 50 bins + smooth KDE curve overlay
    sns.histplot(returns, bins=50, kde=True,
                 color=BLUE, alpha=0.7, ax=ax)
    
    # 4. Vertical reference lines: mean (dashed) and breakeven (solid at 0)
    ax.axvline(returns.mean(), color=ORANGE, linewidth=2,
               linestyle="--", label=f"Mean: {returns.mean():.3f}%")
    ax.axvline(0, color="black", linewidth=1, linestyle="-", alpha=0.4)

    # 5. Title, axis labels, legend, grid
    ax.set_title(f"{ticker.replace('.NS','')} — Daily Returns Distribution",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Daily Return (%)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25, linestyle="--")

    # 6. Save as PNG (high dpi, tight crop), then free memory
    plt.tight_layout()
    plt.savefig(save, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {save}")


# ── Chart 4: Equity Curve + Drawdown ─────────────────────────
def chart_equity_curve(df: pd.DataFrame, ticker: str,
                       capital: float, save: str) -> None:
    """Draw equity curve (top) + drawdown (bottom) with stats overlay."""
    
    # 1. Math: build equity curve, peak tracker, drawdown series
    returns  = df["return_%"]
    equity   = capital * (1 + returns / 100).cumprod()  # compound growth
    peak     = equity.cummax()                           # running all-time high
    drawdown = (equity - peak) / peak * 100              # % below peak (always ≤ 0)

    # 2. Math: summary stats for display
    sharpe  = (returns.mean() - 0.026) / returns.std() * np.sqrt(252)  # annualized
    max_dd  = drawdown.min()                                            # worst drawdown
    total_r = (equity.iloc[-1] / capital - 1) * 100                     # total return %

    # 3. Layout: 2 panels stacked vertically, top 3x taller than bottom
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9),
                                   sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor(BG)

    # 4. Top panel: equity curve line
    ax1.plot(equity.index, equity, color=BLUE, linewidth=2, label="Portfolio Value")
    
    # 5. Top panel: green shading where in profit, red where in loss
    ax1.fill_between(equity.index, equity, capital,
                     where=equity >= capital, alpha=0.15, color=GREEN)
    ax1.fill_between(equity.index, equity, capital,
                     where=equity < capital, alpha=0.15, color=RED)
    
    # 6. Top panel: horizontal reference line at starting capital
    ax1.axhline(y=capital, color="black", linewidth=1,
                linestyle="--", alpha=0.5, label="Starting Capital")

    # 7. Stats box: text at fixed position (2% from left, 5% from bottom)
    #    using axes coordinates so it stays put regardless of price scale
    stats_text = f"Sharpe: {sharpe:.2f}  |  Max DD: {max_dd:.1f}%  |  Return: {total_r:+.1f}%"
    ax1.text(0.02, 0.05, stats_text, transform=ax1.transAxes,
             fontsize=10, verticalalignment="bottom",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85))

    # 8. Final value annotation: offset 130px left + 20px up from last point
    ax1.annotate(f"₹{equity.iloc[-1]:,.0f}  ({total_r:+.1f}%)",
                 xy=(equity.index[-1], equity.iloc[-1]),
                 xytext=(-130, 20), textcoords="offset points",
                 fontsize=10, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE))

    ax1.set_title(f"{ticker.replace('.NS','')} — Equity Curve & Drawdown",
                  fontsize=14, fontweight="bold")
    ax1.set_ylabel("Portfolio Value (₹)", fontsize=11)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.25, linestyle="--")
    ax1.set_facecolor(BG)

    # 9. Bottom panel: drawdown shaded below zero in red
    ax2.fill_between(drawdown.index, drawdown, 0,
                     where=drawdown < 0, color=RED, alpha=0.5, label="Drawdown")
    ax2.axhline(y=0, color="black", linewidth=0.8)
    
    # 10. Bottom panel: annotate the worst drawdown point
    ax2.annotate(f"Max DD: {max_dd:.1f}%",
                 xy=(drawdown.idxmin(), max_dd),
                 xytext=(30, -15), textcoords="offset points",
                 fontsize=9, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED))
    ax2.set_ylabel("Drawdown %", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.grid(True, alpha=0.25, linestyle="--")
    ax2.set_facecolor(BG)

    # 11. Format dates: show as "Jan 2026", every 2 months
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)

    # 12. Save and free memory
    plt.tight_layout()
    plt.savefig(save, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {save}")


# ── Main ─────────────────────────────────────────────────────
def parse_args():
    """Parse command-line arguments for ticker, period, and starting capital."""
    p = argparse.ArgumentParser(description="NSE Visualization Toolkit")
    p.add_argument("--ticker",  default=DEFAULT_TICKER)
    p.add_argument("--period",  default=DEFAULT_PERIOD)
    p.add_argument("--capital", default=DEFAULT_CAPITAL, type=float)
    return p.parse_args()


def main():
    """Load data and generate all four charts."""
    args   = parse_args()
    ticker = args.ticker
    name   = ticker.replace(".NS", "").lower()

    print(f"\n  NSE Visualization Toolkit")
    print(f"  Ticker : {ticker} | Period : {args.period} | Capital : ₹{args.capital:,}")

    df = load_data(ticker, args.period)

    print("\n  Generating charts...")
    chart_price_ma(df, ticker,     f"images/{name}_price_ma.png")
    chart_candlestick(ticker,       f"images/{name}_candlestick.png")
    chart_distribution(df, ticker,  f"images/{name}_distribution.png")
    chart_equity_curve(df, ticker, args.capital, f"images/{name}_equity_curve.png")

    print(f"\n  ✓ All charts saved.")
    print(f"  Author: Shivam Tyagi  |  github.com/QuantShivam\n")


if __name__ == "__main__":
    main()