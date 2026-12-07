# EMA-RTH Trading Agent

Autonomous **paper-trading agent** that ports the Pine Script v6 strategy
"9 EMA RTH Strategy (TP/SL + VWAP + Lunch Filter)" to pure-stdlib Python.
No API keys, no third-party packages, and no orders are ever sent to a broker.

## Quick start

    python ema_agent.py demo                                # offline self-test (synthetic data)
    python ema_agent.py backtest --symbol SPY --days 30    # backtest on Yahoo 5m bars
    python ema_agent.py backtest --symbol SPY --days 30 --show-trades --dump out.json
    python ema_agent.py learn --symbol SPY                 # mine losses for filters (OOS-validated)
    python ema_agent.py scan --symbol SPY --target-winrate 90   # SL/TP grid; what each WR costs
    python ema_agent.py backtest --symbol SPY --learned state/learned_SPY.json
    python ema_agent.py signal --symbol SPY                 # one-shot status report
    python ema_agent.py watch --symbol SPY                  # live paper-trading loop
    python ema_agent.py watch --symbol SPY --webhook https://hooks.example/xxx
    python ema_agent.py csv --file my_bars.csv              # your own 5m bars

## Strategy rules (5-minute bars only)

- **Signal:** close crosses over/under the 9 EMA
- **Filters (all must pass):**
  - RTH session 09:30–16:00 America/New_York, Mon–Fri
  - No new entries 11:30–13:00 NY (lunch window, toggle with `--allow-lunch`)
  - Close above (long) / below (short) the **15m 9 EMA** (higher-timeframe trend)
  - Close above (long) / below (short) **session VWAP** (anchored at 09:30; use `--vwap-anchor day` for Pine `ta.vwap` behavior)
- **Exits:** stop-loss / take-profit bracket computed from the **actual fill price**; same-bar stop+target ties resolved the way TradingView's broker emulator does (green bars dip first, red bars rip first); positions are **flattened at RTH close**
- **Sizing:** percent of current paper equity (default 10%), minus commission (default 2 bps/side) and slippage (default 0.01 pts/side)

## Fixes applied vs. the original Pine code

1. SL/TP from the actual fill price, not the signal bar's close
2. Flatten at RTH close (the original could hold overnight)
3. VWAP anchored to the 09:30 RTH open instead of the midnight day open
4. Commission and slippage modeled
5. HTF (15m) EMA uses only **fully closed** 15m bars — no lookahead, no repaint

## Pine -> Python semantics

- Signals confirm on bar close; entries fill at the **next bar's open** (Pine default)
- Only one position at a time; no pyramiding
- Entries are canceled if the fill bar is out of RTH or is the session's first bar (the original Pine would fill and instantly close)
- Yahoo returns RTH-only bars; session flatten is also triggered at the next day's RTH open

## Files

- `state/<SYMBOL>.json` — paper equity, open position, pending order (survives restarts; `--reset` clears)
- `state/<SYMBOL>.trades.jsonl` — one JSON line per closed trade (watch mode)
- `state/learned_<SYMBOL>.json` — entry filters mined by `learn`; apply with `--learned`

## Learning from losses (`learn`)

Extracts per-trade features at the signal bar (hour, side, VWAP/HTF margin,
EMA slope, after-loss streak), tests candidate filters, and **accepts a rule
only if it improves avg R on both the train split (first 60% of bars) and the
out-of-sample remainder** — no in-sample cherry-picking. Accepted rules go to
`state/learned_<SYM>.json` and are enforced identically by backtest and the
live watch loop (`--learned`).

## Win-rate reality (`scan`)

Win rate is a property of the **exit structure**, not of learning: shrinking
TP against SL buys win percentage at the cost of payoff. Breakeven win rate
for TP/SL = rr is `1/(1+rr)` — a TP = SL/10 bracket needs **90.9% wins before
costs** just to break even. On SPY 5m (Sep–Dec 2026, 59d) the measured ceiling
was ~87–88% net / ~90% gross at SL 4 / TP 0.4, with ~zero expectancy. Judge
configurations by avg R and net PnL, never by win rate alone.

## Disclaimer

Paper trading only. Backtests omit real fills, queue position, and venue fees;
past performance never guarantees future results. Not financial advice.
