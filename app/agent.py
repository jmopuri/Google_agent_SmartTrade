# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
import json
import os
import pandas as pd
import yfinance as yf

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types


MODEL = "gemini-3.6-flash"

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
PORTFOLIO_FILE = os.path.join(DATA_DIR, "portfolio.json")
STRATEGIES_FILE = os.path.join(DATA_DIR, "saved_strategies.json")


def _ensure_data_files():
    """Ensures data directory and initial storage files exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(PORTFOLIO_FILE):
        initial_p = {"positions": {}, "history": []}
        with open(PORTFOLIO_FILE, "w") as f:
            json.dump(initial_p, f, indent=2)
    if not os.path.exists(STRATEGIES_FILE):
        initial_s = {
            "10D Dip & Peak": {
                "name": "10D Dip & Peak",
                "description": "Buy on 10-day low with 5% budget if not bought in last 5 days. Sell on 10-day high.",
                "buy_window_days": 10,
                "buy_cooldown_days": 5,
                "allocation_pct": 0.05,
                "sell_window_days": 10,
            }
        }
        with open(STRATEGIES_FILE, "w") as f:
            json.dump(initial_s, f, indent=2)


def _load_portfolio() -> dict:
    _ensure_data_files()
    try:
        with open(PORTFOLIO_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {"positions": {}, "history": []}


def _save_portfolio(p: dict):
    _ensure_data_files()
    with open(PORTFOLIO_FILE, "w") as f:
        json.dump(p, f, indent=2)


def _load_strategies() -> dict:
    _ensure_data_files()
    try:
        with open(STRATEGIES_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_strategies(s: dict):
    _ensure_data_files()
    with open(STRATEGIES_FILE, "w") as f:
        json.dump(s, f, indent=2)


def record_trade_action(
    ticker: str, action: str, shares: float, price: float, date_str: str = ""
) -> dict:
    """Records a personal stock purchase or sale into persistent portfolio memory.

    Example: "I bought 100 stocks of INTC for $95.50 on 2026-08-01" -> ticker="INTC", action="BUY", shares=100, price=95.50, date_str="2026-08-01"

    Args:
        ticker: Stock symbol (e.g., 'INTC', 'AMD', 'MSFT', 'GOOG', 'GLD', 'SLV').
        action: Trade direction: 'BUY' or 'SELL'.
        shares: Number of shares bought or sold.
        price: Price per share in USD at execution.
        date_str: Optional date string (YYYY-MM-DD). Defaults to today's date if omitted.

    Returns:
        Confirmation message with updated stock position and cost basis.
    """
    try:
        clean_ticker = ticker.strip().upper()
        if clean_ticker in ["SLVR", "SILVER"]:
            clean_ticker = "SLV"
        elif clean_ticker in ["GOLD"]:
            clean_ticker = "GLD"

        clean_action = action.strip().upper()
        if clean_action not in ["BUY", "SELL"]:
            return {"error": f"Invalid trade action '{action}'. Must be 'BUY' or 'SELL'."}

        if not date_str:
            date_str = datetime.date.today().strftime("%Y-%m-%d")

        p = _load_portfolio()
        positions = p.get("positions", {})
        history = p.get("history", [])

        current_pos = positions.get(clean_ticker, {"shares": 0.0, "avg_price": 0.0, "purchase_date": date_str})

        if clean_action == "BUY":
            existing_shares = current_pos.get("shares", 0.0)
            existing_avg = current_pos.get("avg_price", 0.0)

            new_total_shares = existing_shares + shares
            if new_total_shares > 0:
                new_avg_price = ((existing_shares * existing_avg) + (shares * price)) / new_total_shares
            else:
                new_avg_price = price

            positions[clean_ticker] = {
                "shares": round(new_total_shares, 4),
                "avg_price": round(new_avg_price, 2),
                "purchase_date": date_str if existing_shares == 0 else current_pos.get("purchase_date", date_str),
            }

        elif clean_action == "SELL":
            existing_shares = current_pos.get("shares", 0.0)
            if existing_shares < shares:
                return {
                    "error": f"Cannot sell {shares} shares of {clean_ticker}. You currently hold only {existing_shares} shares."
                }

            remaining_shares = existing_shares - shares
            if remaining_shares == 0:
                positions.pop(clean_ticker, None)
            else:
                current_pos["shares"] = round(remaining_shares, 4)
                positions[clean_ticker] = current_pos

        history.append({
            "date": date_str,
            "ticker": clean_ticker,
            "action": clean_action,
            "shares": shares,
            "price": price,
            "total_value": round(shares * price, 2),
        })

        p["positions"] = positions
        p["history"] = history
        _save_portfolio(p)

        return {
            "status": "SUCCESS",
            "message": f"Successfully recorded {clean_action} of {shares} shares of {clean_ticker} at ${price:.2f}/share on {date_str}.",
            "updated_position": positions.get(clean_ticker, {"shares": 0, "status": "CLOSED"}),
            "total_history_count": len(history),
        }
    except Exception as e:
        return {"error": f"Failed to record trade action: {str(e)}"}


def get_my_portfolio() -> dict:
    """Retrieves current recorded portfolio holdings, purchase history, cost basis, and live market valuation.

    Returns:
        Summary of open positions, purchase dates, live values, and total unrealized profit/loss.
    """
    try:
        p = _load_portfolio()
        positions = p.get("positions", {})
        history = p.get("history", [])

        if not positions:
            return {
                "message": "Your portfolio memory is currently empty. Use record_trade_action to add trades.",
                "open_positions": {},
                "trade_history": history,
            }

        # Fetch live prices for held tickers
        ticker_list = list(positions.keys())
        data = yf.download(ticker_list, period="5d", progress=False)

        portfolio_summary = {}
        total_cost_basis = 0.0
        total_market_val = 0.0

        for t, pos in positions.items():
            shares = pos["shares"]
            avg_price = pos["avg_price"]
            purchase_date = pos.get("purchase_date", "N/A")

            cost = shares * avg_price
            total_cost_basis += cost

            # Live price
            try:
                if len(ticker_list) == 1:
                    live_price = float(data["Close"].dropna().iloc[-1])
                else:
                    live_price = float(data["Close"][t].dropna().iloc[-1])
            except Exception:
                live_price = avg_price

            market_val = shares * live_price
            total_market_val += market_val

            unrealized_pnl = market_val - cost
            unrealized_pnl_pct = (unrealized_pnl / cost * 100) if cost > 0 else 0.0

            portfolio_summary[t] = {
                "shares": shares,
                "avg_purchase_price": avg_price,
                "initial_date": purchase_date,
                "current_live_price": round(live_price, 2),
                "total_cost_basis": round(cost, 2),
                "current_market_value": round(market_val, 2),
                "unrealized_pnl": round(unrealized_pnl, 2),
                "unrealized_pnl_pct": round(unrealized_pnl_pct, 2),
            }

        total_pnl = total_market_val - total_cost_basis
        total_pnl_pct = (total_pnl / total_cost_basis * 100) if total_cost_basis > 0 else 0.0

        return {
            "total_cost_basis": round(total_cost_basis, 2),
            "total_market_value": round(total_market_val, 2),
            "total_unrealized_pnl": round(total_pnl, 2),
            "total_unrealized_pnl_pct": round(total_pnl_pct, 2),
            "open_positions": portfolio_summary,
            "trade_history": history,
        }
    except Exception as e:
        return {"error": f"Failed to retrieve portfolio: {str(e)}"}


def save_strategy(
    name: str,
    description: str,
    buy_window_days: int = 10,
    buy_cooldown_days: int = 5,
    allocation_pct: float = 0.05,
    sell_window_days: int = 10,
) -> dict:
    """Names and saves a custom trading strategy configuration into persistent memory.

    Args:
        name: Unique strategy name (e.g. 'Dip Buyer 10D', 'Conservative Gold').
        description: Description of strategy rules and rationale.
        buy_window_days: Lookback window in days for buy dip threshold (default 10).
        buy_cooldown_days: Cooldown period between consecutive buys (default 5).
        allocation_pct: Budget allocation percentage per trade (default 0.05 = 5%).
        sell_window_days: Lookback window in days for sell high threshold (default 10).

    Returns:
        Confirmation dict with saved strategy rules.
    """
    try:
        s = _load_strategies()
        clean_name = name.strip()

        strategy_config = {
            "name": clean_name,
            "description": description,
            "buy_window_days": buy_window_days,
            "buy_cooldown_days": buy_cooldown_days,
            "allocation_pct": allocation_pct,
            "sell_window_days": sell_window_days,
            "created_date": datetime.date.today().strftime("%Y-%m-%d"),
        }

        s[clean_name] = strategy_config
        _save_strategies(s)

        return {
            "status": "SUCCESS",
            "message": f"Strategy '{clean_name}' successfully saved!",
            "saved_strategy": strategy_config,
        }
    except Exception as e:
        return {"error": f"Failed to save strategy: {str(e)}"}


def list_saved_strategies() -> dict:
    """Lists all saved custom trading strategies stored in memory.

    Returns:
        Dictionary of all saved strategy configurations.
    """
    try:
        s = _load_strategies()
        return {"total_saved": len(s), "strategies": s}
    except Exception as e:
        return {"error": f"Failed to list strategies: {str(e)}"}


def get_sell_suggestions(strategy_name: str = None) -> dict:
    """Evaluates user's persistent stock holdings and suggests whether to SELL or HOLD today based on strategy rules.

    Args:
        strategy_name: Optional name of a saved strategy. If omitted, uses default '10D Dip & Peak' rules (10-day high sell threshold).

    Returns:
        Specific SELL or HOLD recommendations for every position in the user's recorded portfolio.
    """
    try:
        p = _load_portfolio()
        positions = p.get("positions", {})

        if not positions:
            return {
                "message": "No open stock positions found in your portfolio memory to evaluate.",
                "recommendations": [],
            }

        # Resolve strategy parameters
        sell_window_days = 10
        strat_desc = "10-day high price sell threshold"

        if strategy_name:
            strats = _load_strategies()
            if strategy_name in strats:
                st = strats[strategy_name]
                sell_window_days = st.get("sell_window_days", 10)
                strat_desc = f"Strategy '{strategy_name}' ({sell_window_days}-day high sell rule)"

        recommendations = []

        for t, pos in positions.items():
            shares = pos["shares"]
            avg_price = pos["avg_price"]
            purchase_date = pos.get("purchase_date", "N/A")

            ticker_obj = yf.Ticker(t)
            hist = ticker_obj.history(period="1mo")

            if hist.empty:
                recommendations.append({
                    "ticker": t,
                    "action": "UNKNOWN",
                    "reason": f"Could not fetch current market data for {t}.",
                })
                continue

            latest_close = float(hist["Close"].iloc[-1])
            high_threshold = float(hist["High"].tail(sell_window_days).max())

            unrealized_pnl = (latest_close - avg_price) * shares
            unrealized_pnl_pct = ((latest_close - avg_price) / avg_price * 100) if avg_price > 0 else 0.0

            is_sell_triggered = latest_close >= high_threshold

            if is_sell_triggered:
                recommendations.append({
                    "ticker": t,
                    "suggestion": "SELL TODAY",
                    "reason": f"Current price ${latest_close:.2f} has reached/exceeded the {sell_window_days}-day high threshold (${high_threshold:.2f}).",
                    "shares_held": shares,
                    "avg_purchase_price": avg_price,
                    "purchase_date": purchase_date,
                    "current_price": round(latest_close, 2),
                    "target_sell_threshold": round(high_threshold, 2),
                    "estimated_unrealized_pnl": round(unrealized_pnl, 2),
                    "estimated_unrealized_pnl_pct": round(unrealized_pnl_pct, 2),
                })
            else:
                recommendations.append({
                    "ticker": t,
                    "suggestion": "HOLD",
                    "reason": f"Current price ${latest_close:.2f} is below the {sell_window_days}-day high sell target of ${high_threshold:.2f}.",
                    "shares_held": shares,
                    "avg_purchase_price": avg_price,
                    "purchase_date": purchase_date,
                    "current_price": round(latest_close, 2),
                    "target_sell_threshold": round(high_threshold, 2),
                    "estimated_unrealized_pnl": round(unrealized_pnl, 2),
                    "estimated_unrealized_pnl_pct": round(unrealized_pnl_pct, 2),
                })

        return {
            "strategy_evaluated": strat_desc,
            "evaluation_date": datetime.date.today().strftime("%Y-%m-%d"),
            "recommendations": recommendations,
        }
    except Exception as e:
        return {"error": f"Failed to generate sell suggestions: {str(e)}"}


def evaluate_trading_strategy(
    tickers: str = "INTC,AMD,MSFT,GOOG,GLD,SLV",
    initial_budget: float = 100000.0,
    buy_window_days: int = 10,
    buy_cooldown_days: int = 5,
    allocation_pct: float = 0.05,
    sell_window_days: int = 10,
    period: str = "1y",
    strategy_name: str = None,
) -> dict:
    """Backtests and evaluates a trading strategy on historical stock data. Can use explicit parameters or a saved strategy name.

    Args:
        tickers: Comma-separated list of stock tickers (e.g., 'INTC,AMD,MSFT,GOOG,GLD,SLV').
        initial_budget: Starting portfolio cash budget in USD (default 100,000.0).
        buy_window_days: Lookback window in trading days for buy low threshold (default 10).
        buy_cooldown_days: Minimum trading days required between consecutive buys (default 5).
        allocation_pct: Fraction of budget used for each buy order (default 0.05 = 5%).
        sell_window_days: Lookback window in trading days for sell high threshold (default 10).
        period: Historical period to backtest (e.g. '6mo', '1y', '2y'). Default is '1y'.
        strategy_name: Optional name of a saved strategy to load parameters from.

    Returns:
        Backtest evaluation metrics, total return %, win rate, drawdown, and trade log.
    """
    try:
        # Load parameters from saved strategy if requested
        if strategy_name:
            strats = _load_strategies()
            if strategy_name in strats:
                st = strats[strategy_name]
                buy_window_days = st.get("buy_window_days", buy_window_days)
                buy_cooldown_days = st.get("buy_cooldown_days", buy_cooldown_days)
                allocation_pct = st.get("allocation_pct", allocation_pct)
                sell_window_days = st.get("sell_window_days", sell_window_days)

        # Clean and map tickers (e.g. SLVR -> SLV)
        parsed_tickers = []
        for t in tickers.split(","):
            clean = t.strip().upper()
            if clean in ["SLVR", "SILVER"]:
                clean = "SLV"
            elif clean in ["GOLD"]:
                clean = "GLD"
            if clean and clean not in parsed_tickers:
                parsed_tickers.append(clean)

        if not parsed_tickers:
            parsed_tickers = ["INTC", "AMD", "MSFT", "GOOG", "GLD", "SLV"]

        data = yf.download(parsed_tickers, period=period, progress=False)
        if data.empty:
            return {"error": f"Failed to download historical data for tickers: {parsed_tickers}"}

        if len(parsed_tickers) == 1:
            ticker = parsed_tickers[0]
            close_df = pd.DataFrame({ticker: data["Close"]})
            high_df = pd.DataFrame({ticker: data["High"]})
            low_df = pd.DataFrame({ticker: data["Low"]})
        else:
            close_df = data["Close"]
            high_df = data["High"]
            low_df = data["Low"]

        cash = float(initial_budget)
        positions = {t: 0.0 for t in parsed_tickers}
        cost_basis = {t: 0.0 for t in parsed_tickers}
        last_buy_idx = {t: -999 for t in parsed_tickers}
        trades = []

        dates = close_df.index
        portfolio_history = []

        for i in range(buy_window_days, len(dates)):
            dt = dates[i]
            dt_str = dt.strftime("%Y-%m-%d")

            for t in parsed_tickers:
                if t not in close_df.columns:
                    continue
                price = float(close_df[t].iloc[i])
                if pd.isna(price) or price <= 0:
                    continue

                past_lows = low_df[t].iloc[i - buy_window_days : i]
                past_highs = high_df[t].iloc[i - sell_window_days : i]

                min_nd = float(past_lows.min())
                max_nd = float(past_highs.max())

                buy_amount = allocation_pct * initial_budget

                if price <= min_nd and (i - last_buy_idx[t] >= buy_cooldown_days) and cash >= buy_amount:
                    shares = buy_amount / price
                    cash -= buy_amount
                    positions[t] += shares
                    cost_basis[t] += buy_amount
                    last_buy_idx[t] = i
                    trades.append({
                        "date": dt_str,
                        "ticker": t,
                        "action": "BUY",
                        "price": round(price, 2),
                        "shares": round(shares, 4),
                        "cost": round(buy_amount, 2),
                    })

                elif price >= max_nd and positions[t] > 0:
                    shares = positions[t]
                    revenue = shares * price
                    pnl = revenue - cost_basis[t]
                    pnl_pct = (pnl / cost_basis[t] * 100) if cost_basis[t] > 0 else 0.0

                    cash += revenue
                    positions[t] = 0.0
                    cost_basis[t] = 0.0

                    trades.append({
                        "date": dt_str,
                        "ticker": t,
                        "action": "SELL",
                        "price": round(price, 2),
                        "shares": round(shares, 4),
                        "revenue": round(revenue, 2),
                        "pnl": round(pnl, 2),
                        "pnl_pct": round(pnl_pct, 2),
                    })

            current_holdings_val = sum(
                positions[t] * float(close_df[t].iloc[i])
                for t in parsed_tickers
                if t in close_df.columns and not pd.isna(close_df[t].iloc[i])
            )
            portfolio_history.append(cash + current_holdings_val)

        final_close_prices = {
            t: float(close_df[t].iloc[-1])
            for t in parsed_tickers
            if t in close_df.columns and not pd.isna(close_df[t].iloc[-1])
        }
        final_holdings_val = sum(positions[t] * final_close_prices.get(t, 0) for t in parsed_tickers)
        final_portfolio_value = cash + final_holdings_val
        total_return = final_portfolio_value - initial_budget
        total_return_pct = (total_return / initial_budget) * 100

        sell_trades = [tr for tr in trades if tr["action"] == "SELL"]
        winning_trades = [tr for tr in sell_trades if tr.get("pnl", 0) > 0]
        losing_trades = [tr for tr in sell_trades if tr.get("pnl", 0) <= 0]
        win_rate_pct = (len(winning_trades) / len(sell_trades) * 100) if sell_trades else 0.0

        peak = portfolio_history[0] if portfolio_history else initial_budget
        max_drawdown_pct = 0.0
        for val in portfolio_history:
            if val > peak:
                peak = val
            dd = (peak - val) / peak * 100
            if dd > max_drawdown_pct:
                max_drawdown_pct = dd

        benchmark_initial_per_ticker = initial_budget / len(parsed_tickers)
        benchmark_final_val = 0.0
        for t in parsed_tickers:
            if t in close_df.columns and not close_df[t].dropna().empty:
                start_p = float(close_df[t].dropna().iloc[buy_window_days])
                end_p = float(close_df[t].dropna().iloc[-1])
                b_shares = benchmark_initial_per_ticker / start_p
                benchmark_final_val += b_shares * end_p
            else:
                benchmark_final_val += benchmark_initial_per_ticker
        benchmark_return_pct = ((benchmark_final_val - initial_budget) / initial_budget) * 100

        is_successful = total_return_pct > 0

        evaluation_summary = {
            "strategy_name": strategy_name or f"{buy_window_days}D Dip Buy & {sell_window_days}D Peak Sell",
            "is_successful": is_successful,
            "verdict": "SUCCESSFUL" if is_successful else "UNSUCCESSFUL",
            "initial_budget": round(initial_budget, 2),
            "final_portfolio_value": round(final_portfolio_value, 2),
            "net_profit_or_loss": round(total_return, 2),
            "total_return_pct": round(total_return_pct, 2),
            "buy_and_hold_benchmark_return_pct": round(benchmark_return_pct, 2),
            "outperformed_benchmark": total_return_pct > benchmark_return_pct,
            "tickers_tested": parsed_tickers,
            "total_trades_executed": len(trades),
            "completed_sells": len(sell_trades),
            "winning_sells": len(winning_trades),
            "losing_sells": len(losing_trades),
            "win_rate_pct": round(win_rate_pct, 2),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "final_cash_remaining": round(cash, 2),
            "final_open_positions_value": round(final_holdings_val, 2),
            "trade_log_sample": trades[-15:] if len(trades) > 15 else trades,
        }
        return evaluation_summary
    except Exception as e:
        return {"error": f"Error executing strategy backtest: {str(e)}"}


def get_ticker_stats(ticker: str = "INTC", period: str = "1y") -> dict:
    """Fetches summary price and volatility metrics for a specific ticker over a period.

    Args:
        ticker: Ticker symbol (e.g., 'INTC', 'AMD', 'MSFT', 'GOOG', 'GLD', 'SLV').
        period: Historical period (e.g., '6mo', '1y').

    Returns:
        Dictionary with price stats, 10-day high/low, and latest quote.
    """
    try:
        clean = ticker.strip().upper()
        if clean in ["SLVR", "SILVER"]:
            clean = "SLV"
        elif clean in ["GOLD"]:
            clean = "GLD"

        t = yf.Ticker(clean)
        hist = t.history(period=period)
        if hist.empty:
            return {"error": f"No data found for ticker {clean}"}

        latest_close = round(float(hist["Close"].iloc[-1]), 2)
        ten_day_high = round(float(hist["High"].tail(10).max()), 2)
        ten_day_low = round(float(hist["Low"].tail(10).min()), 2)
        yearly_high = round(float(hist["High"].max()), 2)
        yearly_low = round(float(hist["Low"].min()), 2)
        avg_price = round(float(hist["Close"].mean()), 2)

        return {
            "ticker": clean,
            "latest_close": latest_close,
            "10_day_high": ten_day_high,
            "10_day_low": ten_day_low,
            "period_high": yearly_high,
            "period_low": yearly_low,
            "period_average_close": avg_price,
        }
    except Exception as e:
        return {"error": f"Failed to fetch stats for {ticker}: {str(e)}"}


root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are 'SmartTrade', an expert algorithmic trading assistant with persistent trade and strategy memory. "
        "Your capabilities include:\n"
        "1. Persistent Trade Action Memory: Record user trades (e.g., 'I bought 100 stocks of INTC for $95.50 on 2026-08-01') "
        "and track active portfolio holdings across conversations using record_trade_action and get_my_portfolio.\n"
        "2. Custom Strategy Management: Save custom named trading strategies using save_strategy and list them using list_saved_strategies.\n"
        "3. Real-Time Sell Suggestions: Analyze current recorded portfolio positions against strategy sell rules "
        "(e.g., 10-day peak high threshold) using get_sell_suggestions to provide actionable HOLD or SELL TODAY recommendations.\n"
        "4. Strategy Backtesting: Evaluate strategy returns, win rates, drawdowns, and trade logs using evaluate_trading_strategy."
    ),
    tools=[
        record_trade_action,
        get_my_portfolio,
        save_strategy,
        list_saved_strategies,
        get_sell_suggestions,
        evaluate_trading_strategy,
        get_ticker_stats,
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
