#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EMA-RTH Trading Agent
=====================

An autonomous paper-trading agent that ports the Pine Script v6 strategy
"9 EMA RTH Strategy (TP/SL + VWAP + Lunch Filter)" to Python, including
the fixes from the code review:

  1. SL/TP are computed from the ACTUAL entry fill price (not signal close)
  2. Open positions are flattened at the RTH close (no overnight holds)
  3. VWAP is anchored to the 09:30 RTH open (not the midnight day open)
  4. Optional commission (bps) and slippage (points) are modeled
  5. Entries fill at the next bar's open, exactly like Pine strategies

Strategy rules (5-minute bars only):
  - Signal:  close crosses over/under the 9 EMA
  - Filters: RTH 09:30-16:00 America/New_York (Mon-Fri),
             no new entries 11:30-13:00 NY (lunch window),
             close above/below the 15m 9 EMA (higher-timeframe trend),
             close above/below session VWAP
  - Exits:   stop-loss / take-profit bracket from fill price; same-bar
             stop+target ambiguity resolved the way TradingView's broker
             emulator does (green bars dip first, red bars rip first);
             flatten at RTH close
  - Sizing:  percent of current paper equity (default 10%)

Modes:
  demo      offline backtest on seeded synthetic data (verifies install)
  backtest  backtest on free Yahoo Finance 5m bars (no API key needed)
  signal    one-shot status report on the latest closed bar
  watch     live agent loop: polls, fires alerts, manages a paper position;
            state survives restarts in ./state/
  csv       backtest your own bars (ts,open,high,low,close,volume)

Pure Python 3.9+ standard library. PAPER TRADING ONLY - no orders are ever
sent to a broker. Backtest results are not live results. Not financial advice.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BAR_SEC = 300  # 5-minute bars

# ---------------------------------------------------------------------------
# Config (mirrors the Pine inputs)
# ---------------------------------------------------------------------------


@dataclass
class Config:
    ema_len: int = 9            # "EMA Length"
    htf_len: int = 9            # "HTF EMA Length" (15m timeframe)
    use_htf: bool = True       # "Use HTF EMA Filter"
    use_vwap: bool = True      # "Use VWAP Filter"
    vwap_anchor: str = "rth"   # "rth" (session VWAP, review fix) | "day" (ta.vwap behavior)
    stop_pts: float = 0.50     # "Stop Loss (Points)"
    rr: float = 2.0            # "Risk/Reward"
    no_lunch: bool = True      # "No-Trade Lunch Window" (1130-1300 NY)
    flat_on_close: bool = True
    qty_pct: float = 10.0      # percent-of-equity sizing
    commission_bps: float = 2.0    # basis points per side
    slippage_pts: float = 0.01    # points per side
    equity0: float = 25000.0
    risk_pct: float = 0.0         # >0: risk-normalized sizing (a full stop-out = this % of equity)
    rules: list = field(default_factory=list)  # learned entry filters (from `learn` mode)

# ---------------------------------------------------------------------------
# Bars
# ---------------------------------------------------------------------------


@dataclass
class Bar:
    ts: int        # epoch seconds, bar OPEN time
    open: float
    high: float
    low: float
    close: float
    volume: float

# ---------------------------------------------------------------------------
# New York time (zoneinfo if tzdata is present, else built-in US DST rules)
# ---------------------------------------------------------------------------

try:
    from zoneinfo import ZoneInfo
    _NY = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - Windows without tzdata
    _NY = None


def _nth_sunday_utc(year: int, month: int, n: int, hour: int) -> datetime:
    first = datetime(year, month, 1, tzinfo=timezone.utc)
    days = (6 - first.weekday()) % 7
    return (first + timedelta(days=days + 7 * (n - 1))).replace(hour=hour)


def to_ny(ts: float) -> datetime:
    """Epoch seconds -> aware datetime in America/New_York."""
    dt = datetime.fromtimestamp(ts, timezone.utc)
    if _NY is not None:
        return dt.astimezone(_NY)
    # DST: 2nd Sunday of March 07:00 UTC -> 1st Sunday of November 06:00 UTC
    dst = _nth_sunday_utc(dt.year, 3, 2, 7) <= dt < _nth_sunday_utc(dt.year, 11, 1, 6)
    off = timedelta(seconds=4 * 3600 if dst else 5 * 3600)
    return dt.astimezone(timezone(off))


def _fmt_ts(ts: float) -> str:
    return to_ny(ts).strftime("%Y-%m-%d %H:%M")

# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------


def ema_series(vals, length):
    out = [None] * len(vals)
    if not vals:
        return out
    a = 2.0 / (length + 1)
    e = vals[0]
    out[0] = e
    for i in range(1, len(vals)):
        e = a * vals[i] + (1.0 - a) * e
        out[i] = e
    return out


def htf_ema_map(bars, htf_len, bucket_sec=900):
    """15m EMA mapped onto 5m bars using the last FULLY CLOSED 15m bar.

    Replicates request.security(..., barmerge.lookahead_off) without
    lookahead: the value of a 15m bucket only becomes available after
    that bucket closes.
    """
    buckets = {}
    for b in bars:
        k = b.ts // bucket_sec
        e = buckets.get(k)
        if e is None:
            buckets[k] = [b.open, b.high, b.low, b.close]
        else:
            e[1] = max(e[1], b.high)
            e[2] = min(e[2], b.low)
            e[3] = b.close
    keys = sorted(buckets)
    ema15 = ema_series([buckets[k][3] for k in keys], htf_len)
    out = []
    j = 0
    for b in bars:
        while j < len(keys) and (keys[j] + 1) * bucket_sec <= b.ts + BAR_SEC:
            j += 1
        out.append(ema15[j - 1] if j > 0 else None)
    return out


def vwap_series(bars, anchor):
    """VWAP. anchor="rth" -> resets at the 09:30 session open (review fix);
    anchor="day" -> resets at the day open (Pine ta.vwap behavior)."""
    out = []
    cpv = 0.0
    cv = 0.0
    anchored = False
    prev_rth = False
    prev_day = None
    for b in bars:
        ny = to_ny(b.ts)
        day = ny.date()
        m = ny.hour * 60 + ny.minute
        rth = ny.weekday() < 5 and 570 <= m < 960
        if anchor == "rth":
            new_anchor = rth and (not prev_rth or day != prev_day)
        else:
            new_anchor = day != prev_day
        hlc3 = (b.high + b.low + b.close) / 3.0
        if new_anchor:
            cpv = hlc3 * b.volume
            cv = b.volume
            anchored = True
        elif anchored:
            cpv += hlc3 * b.volume
            cv += b.volume
        out.append(cpv / cv if cv > 0 else None)
        prev_rth = rth
        prev_day = day
    return out

# ---------------------------------------------------------------------------
# Analysis (per-bar arrays)
# ---------------------------------------------------------------------------


def analyze(bars, cfg):
    n = len(bars)
    closes = [b.close for b in bars]
    ema9 = ema_series(closes, cfg.ema_len)
    htf = htf_ema_map(bars, cfg.htf_len)
    vwap = vwap_series(bars, cfg.vwap_anchor)

    in_rth = [False] * n
    in_lunch = [False] * n
    rth_open = [False] * n
    allow = [False] * n
    buy = [False] * n
    sell = [False] * n
    long_c = [False] * n
    short_c = [False] * n

    prev_rth = False
    prev_day = None
    for i, b in enumerate(bars):
        ny = to_ny(b.ts)
        day = ny.date()
        m = ny.hour * 60 + ny.minute
        rth = ny.weekday() < 5 and 570 <= m < 960
        in_rth[i] = rth
        in_lunch[i] = 690 <= m < 780          # 11:30 up to 13:00 bar opens
        rth_open[i] = rth and (i == 0 or not prev_rth or day != prev_day)
        allow[i] = rth and not (cfg.no_lunch and in_lunch[i])
        prev_rth = rth
        prev_day = day
        if i > 0:
            buy[i] = closes[i] > ema9[i] and closes[i - 1] <= ema9[i - 1]
            sell[i] = closes[i] < ema9[i] and closes[i - 1] >= ema9[i - 1]

    for i in range(n):
        if not allow[i]:
            continue
        h = htf[i]
        v = vwap[i]
        if buy[i]:
            ok_h = (not cfg.use_htf) or (h is not None and closes[i] > h)
            ok_v = (not cfg.use_vwap) or (v is not None and closes[i] > v)
            long_c[i] = ok_h and ok_v
        elif sell[i]:
            ok_h = (not cfg.use_htf) or (h is not None and closes[i] < h)
            ok_v = (not cfg.use_vwap) or (v is not None and closes[i] < v)
            short_c[i] = ok_h and ok_v

    return {
        "ema9": ema9, "htf": htf, "vwap": vwap,
        "in_rth": in_rth, "in_lunch": in_lunch, "rth_open": rth_open,
        "allow": allow, "buy": buy, "sell": sell,
        "long_cond": long_c, "short_cond": short_c,
    }

# ---------------------------------------------------------------------------
# Engine (shared by backtest and live watch)
# ---------------------------------------------------------------------------


def fresh_state(cfg):
    return {
        "equity": cfg.equity0,
        "position": None,   # {side, entry_ts, entry_px, qty, stop, limit, entry_fee}
        "pending": None,    # "long" | "short" | None
        "last_ts": 0,
        "trades": [],
    }


class Engine:
    """Bar-by-bar strategy engine. Same code path for backtest and watch."""

    def __init__(self, cfg, state=None):
        self.cfg = cfg
        self.state = fresh_state(cfg) if state is None else state

    def _fee(self, px, qty):
        return px * qty * self.cfg.commission_bps / 10000.0

    def _close(self, b, px, reason, ev):
        p = self.state["position"]
        pts = (px - p["entry_px"]) if p["side"] == "long" else (p["entry_px"] - px)
        fees = p["entry_fee"] + self._fee(px, p["qty"])
        pnl = pts * p["qty"] - fees
        tr = {
            "side": p["side"],
            "entry_ts": p["entry_ts"],
            "entry_px": round(p["entry_px"], 4),
            "qty": round(p["qty"], 6),
            "exit_ts": b.ts,
            "exit_px": round(px, 4),
            "reason": reason,
            "pnl": round(pnl, 2),
            "fees": round(fees, 2),
            "r": round(pts / self.cfg.stop_pts, 2) if self.cfg.stop_pts > 0 else 0.0,
        }
        self.state["equity"] += pnl
        self.state["position"] = None
        self.state["trades"].append(tr)
        ev.append({"type": "exit", "reason": reason, "side": p["side"],
                   "px": px, "pnl": round(pnl, 2), "ts": b.ts, "trade": tr})

    def _blocked(self, A, bars, i, side):
        """Learned entry filters (from `learn` mode). True = do not arm."""
        rules = self.cfg.rules
        if not rules:
            return False
        b = bars[i]
        ny = to_ny(b.ts)
        for r in rules:
            t = r.get("type")
            if t == "block_hours" and ny.hour in r.get("hours", []):
                return True
            if t == "block_side" and side == r.get("side"):
                return True
            if t == "min_htf_margin":
                h = A["htf"][i]
                if h is None or abs(b.close - h) < r.get("pts", 0.0):
                    return True
            if t == "min_vwap_margin":
                v = A["vwap"][i]
                if v is None or abs(b.close - v) < r.get("pts", 0.0):
                    return True
            if t == "min_ema_slope":
                e0 = A["ema9"][i]
                e1 = A["ema9"][i - 1] if i > 0 else None
                if e0 is None or e1 is None or abs(e0 - e1) < r.get("pts", 0.0):
                    return True
            if t == "block_after_loss":
                trs = self.state.get("trades") or []
                if trs and trs[-1]["pnl"] <= 0:
                    return True
        return False

    def on_bar(self, A, bars, i):
        cfg, st = self.cfg, self.state
        b = bars[i]
        ev = []

        # 1) fill pending entry at this bar's open (Pine default fill semantics)
        if st["pending"] is not None and st["position"] is None:
            side = st["pending"]
            st["pending"] = None
            if A["in_rth"][i] and not A["rth_open"][i]:
                slip = cfg.slippage_pts
                fill = b.open + slip if side == "long" else b.open - slip
                if cfg.risk_pct > 0:
                    # risk-normalized: a full stop-out loses exactly risk_pct of equity
                    qty = st["equity"] * cfg.risk_pct / 100.0 / cfg.stop_pts
                else:
                    qty = (st["equity"] * cfg.qty_pct / 100.0 / fill) if fill > 0 else 0.0
                if qty > 0:
                    if side == "long":
                        stop = fill - cfg.stop_pts
                        limit = fill + cfg.stop_pts * cfg.rr
                    else:
                        stop = fill + cfg.stop_pts
                        limit = fill - cfg.stop_pts * cfg.rr
                    st["position"] = {
                        "side": side, "entry_ts": b.ts, "entry_px": fill, "qty": qty,
                        "stop": stop, "limit": limit,
                        "entry_fee": self._fee(fill, qty),
                    }
                    ev.append({"type": "entry", "side": side, "px": fill, "qty": qty,
                               "stop": stop, "limit": limit, "ts": b.ts})
                else:
                    ev.append({"type": "cancel", "reason": "zero qty", "ts": b.ts})
            else:
                ev.append({"type": "cancel", "reason": "session gate", "ts": b.ts})

        # 2) flatten outside RTH / at the next session open (review fix #2)
        if st["position"] is not None and cfg.flat_on_close and (
                not A["in_rth"][i] or A["rth_open"][i]):
            slip = cfg.slippage_pts
            px = b.open - slip if st["position"]["side"] == "long" else b.open + slip
            self._close(b, px, "rth_close", ev)

        # 3) intrabar SL/TP from the actual fill price (review fix #1).
        #    Same-bar stop+target: TradingView's broker emulator infers the
        #    intrabar path from the bar itself - green bar (close >= open)
        #    moves open -> low -> high -> close (dip first), red bar moves
        #    open -> high -> low -> close (rip first). Resolve exits along
        #    that path instead of a blanket stop-first.
        elif st["position"] is not None:
            p = st["position"]
            green = b.close >= b.open
            if p["side"] == "long":
                both = b.low <= p["stop"] and b.high >= p["limit"]
                if both and green:            # dip first -> stop
                    self._close(b, p["stop"] - cfg.slippage_pts, "stop", ev)
                elif both or b.high >= p["limit"]:
                    self._close(b, p["limit"], "target", ev)
                elif b.low <= p["stop"]:
                    self._close(b, p["stop"] - cfg.slippage_pts, "stop", ev)
            else:
                both = b.high >= p["stop"] and b.low <= p["limit"]
                if both and not green:         # rip first -> stop
                    self._close(b, p["stop"] + cfg.slippage_pts, "stop", ev)
                elif both or b.low <= p["limit"]:
                    self._close(b, p["limit"], "target", ev)
                elif b.high >= p["stop"]:
                    self._close(b, p["stop"] + cfg.slippage_pts, "stop", ev)

        # 4) arm a new pending order from this bar's close
        if st["position"] is None and st["pending"] is None:
            if A["long_cond"][i] and not self._blocked(A, bars, i, "long"):
                st["pending"] = "long"
                ev.append({"type": "signal", "side": "long", "ts": b.ts})
            elif A["short_cond"][i] and not self._blocked(A, bars, i, "short"):
                st["pending"] = "short"
                ev.append({"type": "signal", "side": "short", "ts": b.ts})

        st["last_ts"] = b.ts
        return ev

# ---------------------------------------------------------------------------
# Simulation + stats
# ---------------------------------------------------------------------------


def simulate(bars, cfg, A=None):
    A = analyze(bars, cfg) if A is None else A
    eng = Engine(cfg)
    curve = []
    for i in range(len(bars)):
        eng.on_bar(A, bars, i)
        p = eng.state["position"]
        if p is not None:
            b = bars[i]
            dirn = 1.0 if p["side"] == "long" else -1.0
            curve.append(eng.state["equity"] + (b.close - p["entry_px"]) * dirn * p["qty"])
        else:
            curve.append(eng.state["equity"])
    if eng.state["position"] is not None and bars:
        eng._close(bars[-1], bars[-1].close, "end_of_data", [])
        curve[-1] = eng.state["equity"]
    return eng.state["trades"], curve, A


def summarize(trades, curve, cfg):
    n = len(trades)
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gw = sum(t["pnl"] for t in wins)
    gl = -sum(t["pnl"] for t in losses)
    net = sum(t["pnl"] for t in trades)
    fees = sum(t["fees"] for t in trades)
    eq0 = curve[0] if curve else cfg.equity0
    peak = None
    mdd = 0.0
    for v in curve:
        if peak is None or v > peak:
            peak = v
        if peak and peak > 0:
            dd = (v - peak) / peak
            if dd < mdd:
                mdd = dd
    rs = [t["r"] for t in trades]
    pf = (gw / gl) if gl > 0 else (math.inf if gw > 0 else None)
    reasons = {}
    for t in trades:
        reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
    return {
        "n": n, "wins": len(wins), "losses": len(losses),
        "win_rate": round(100.0 * len(wins) / n, 1) if n else 0.0,
        "net": round(net, 2),
        "net_pct": round(100.0 * net / eq0, 2) if eq0 else 0.0,
        "fees": round(fees, 2),
        "pf": pf,
        "avg_r": round(sum(rs) / n, 2) if n else 0.0,
        "max_dd_pct": round(-100.0 * mdd, 2),
        "reasons": reasons,
    }


def print_report(title, bars, cfg, trades, curve, show_trades=False):
    s = summarize(trades, curve, cfg)
    print()
    print(f"== EMA-RTH agent: {title} ==")
    if bars:
        print(f"bars: {len(bars)}  range: {_fmt_ts(bars[0].ts)} -> {_fmt_ts(bars[-1].ts)} ET")
    print(f"config: SL {cfg.stop_pts:g} pts | RR {cfg.rr:g} | size {cfg.qty_pct:g}% of equity | "
          f"commission {cfg.commission_bps:g} bps/side | slippage {cfg.slippage_pts:g} pts/side")
    print(f"filters: HTF {'on' if cfg.use_htf else 'off'} | VWAP {'on' if cfg.use_vwap else 'off'} "
          f"({cfg.vwap_anchor}-anchored) | lunch {'blocked' if cfg.no_lunch else 'allowed'} | "
          f"flatten at RTH close {'on' if cfg.flat_on_close else 'off'}")
    print("-" * 72)
    if not trades:
        print("no trades")
        print()
        return
    if s["pf"] is None:
        pf = "n/a"
    elif math.isinf(s["pf"]):
        pf = "inf (no losing trades)"
    else:
        pf = f"{s['pf']:.2f}"
    print(f"trades: {s['n']}  wins: {s['wins']}  losses: {s['losses']}  "
          f"win rate: {s['win_rate']}%")
    print(f"net PnL: ${s['net']:,.2f} ({s['net_pct']:+.2f}%)  fees: ${s['fees']:,.2f}")
    print(f"profit factor: {pf}  avg R per trade: {s['avg_r']:+.2f}  "
          f"max drawdown: {s['max_dd_pct']:.2f}%")
    print("exits: " + " | ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(s["reasons"].items())))
    if show_trades:
        print("-" * 72)
        print(f"{'#':>3} {'side':<5} {'entry':<17} {'px':>9} {'exit px':>9} "
              f"{'exit':<17} {'reason':<11} {'R':>6} {'PnL $':>10}")
        for k, t in enumerate(trades, 1):
            print(f"{k:>3} {t['side']:<5} {_fmt_ts(t['entry_ts']):<17} {t['entry_px']:>9.2f} "
                  f"{t['exit_px']:>9.2f} {_fmt_ts(t['exit_ts']):<17} {t['reason']:<11} "
                  f"{t['r']:>6.2f} {t['pnl']:>10.2f}")
    print()

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------


def fetch_yahoo_5m(symbol, days=5):
    """Free 5-minute bars from Yahoo Finance. RTH-only by default (no pre/post).
    Yahoo keeps at most ~60 days of 5m history."""
    days = max(1, min(int(days), 59))
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           + urllib.parse.quote(symbol)
           + f"?interval=5m&range={days}d&includePrePost=false")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ema-rth-agent)"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    err = data.get("chart", {}).get("error")
    if err:
        raise RuntimeError(f"yahoo error: {err.get('code')}: {err.get('description')}")
    res = data["chart"]["result"][0]
    ts = res.get("timestamp") or []
    q = res["indicators"]["quote"][0]
    bars = []
    for t, o, h, l, c, v in zip(ts, q["open"], q["high"], q["low"], q["close"], q["volume"]):
        if o is None or h is None or l is None or c is None:
            continue
        bars.append(Bar(int(t), float(o), float(h), float(l), float(c), float(v or 0.0)))
    return bars, res.get("meta", {})


def _parse_ts(s):
    s = s.strip()
    try:
        return int(float(s))
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        return None


def load_csv(path):
    """CSV columns: ts,open,high,low,close[,volume]. ts = epoch seconds or ISO datetime.
    A header row is detected and skipped automatically."""
    bars = []
    seen = set()
    with open(path) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    for ln in lines:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 5:
            continue
        ts = _parse_ts(parts[0])
        if ts is None:
            continue
        try:
            o, h, l, c = (float(x) for x in parts[1:5])
        except ValueError:
            continue
        v = float(parts[5]) if len(parts) > 5 and parts[5] not in ("", "NA") else 0.0
        if ts in seen:
            continue
        seen.add(ts)
        bars.append(Bar(ts, o, h, l, c, v))
    bars.sort(key=lambda b: b.ts)
    return bars


def _ny_to_epoch(y, mo, d, h, mi):
    naive = datetime(y, mo, d, h, mi, tzinfo=timezone.utc)
    g = naive.timestamp()
    off = to_ny(g).utcoffset() or timedelta(0)
    off2 = to_ny(g - off.total_seconds()).utcoffset() or off
    return int(g - off2.total_seconds())


def synth_bars(days=40, seed=7):
    """Seeded synthetic 5m bars (random walk with daily drift regimes) for
    offline testing. NOT real prices - use for pipeline verification only."""
    rng = random.Random(seed)
    d = datetime.now(timezone.utc).date()
    made = 0
    price = 480.0
    day_lists = []
    while made < days:
        if d.weekday() < 5:
            made += 1
            drift = rng.choice([-1.5, -1.0, 0.0, 1.0, 1.5]) * rng.uniform(0.0005, 0.0025)
            p = price
            day_bars = []
            for m in range(570, 960, 5):  # 09:30 .. 15:55 bar opens, NY
                ts = _ny_to_epoch(d.year, d.month, d.day, m // 60, m % 60)
                o = p
                p = p * (1.0 + drift / 54.0 + rng.gauss(0.0, 0.0022))
                c = p
                hi = max(o, c) * (1.0 + abs(rng.gauss(0.0, 0.0006)))
                lo = min(o, c) * (1.0 - abs(rng.gauss(0.0, 0.0006)))
                day_bars.append(Bar(ts, o, hi, lo, c, rng.uniform(2e5, 4e6)))
            price = p * (1.0 + rng.gauss(0.0, 0.002))  # overnight gap
            day_lists.append(day_bars)
        d -= timedelta(days=1)
    day_lists.reverse()
    return [b for day in day_lists for b in day]

# ---------------------------------------------------------------------------
# Alerts / webhook
# ---------------------------------------------------------------------------


def event_line(sym, ev):
    ts = to_ny(ev.get("ts", time.time()))
    t = ts.strftime("%H:%M:%S")
    k = ev["type"]
    if k == "signal":
        return (f"[{t}] {sym} SIGNAL {ev['side'].upper()} EMA cross confirmed "
                f"- order fills at next bar open")
    if k == "entry":
        return (f"[{t}] {sym} ENTRY {ev['side'].upper()} {ev['qty']:.4f} @ {ev['px']:.2f} "
                f"| SL {ev['stop']:.2f} TP {ev['limit']:.2f}")
    if k == "exit":
        return (f"[{t}] {sym} EXIT {ev['side'].upper()} @ {ev['px']:.2f} "
                f"({ev['reason'].replace('_', ' ')}) | PnL ${ev['pnl']:,.2f}")
    if k == "cancel":
        return f"[{t}] {sym} PENDING ORDER CANCELED ({ev.get('reason', 'session gate')})"
    return f"[{t}] {sym} {ev}"


def _webhook(url, payload):
    try:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "ema-rth-agent"})
        with urllib.request.urlopen(req, timeout=8) as r:
            r.read()
    except Exception as e:
        print("[webhook error]", type(e).__name__, e)

# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_demo(a):
    cfg = cfg_from_args(a)
    bars = synth_bars(a.days, a.seed)
    trades, curve, _ = simulate(bars, cfg)
    print_report(f"demo | SYNTHETIC data, seed {a.seed}, {a.days} days (NOT real prices)",
                 bars, cfg, trades, curve, a.show_trades)


def cmd_backtest(a):
    cfg = cfg_from_args(a)
    if a.learned:
        cfg = _load_learned(a.learned, cfg)
    bars, _ = fetch_yahoo_5m(a.symbol, a.days)
    if not bars:
        sys.exit("no bars returned for " + a.symbol)
    print(f"fetched {len(bars)} 5m bars for {a.symbol.upper()} "
          f"({_fmt_ts(bars[0].ts)} -> {_fmt_ts(bars[-1].ts)} ET)")
    trades, curve, _ = simulate(bars, cfg)
    print_report(f"backtest {a.symbol.upper()}", bars, cfg, trades, curve, a.show_trades)
    if a.dump:
        s = summarize(trades, curve, cfg)
        with open(a.dump, "w") as f:
            json.dump({"config": asdict(cfg), "stats": s, "trades": trades}, f, indent=2)
        print("results written to", a.dump)


def cmd_signal(a):
    cfg = cfg_from_args(a)
    bars, _ = fetch_yahoo_5m(a.symbol, 5)
    if len(bars) < 2:
        sys.exit("no recent bars returned for " + a.symbol)
    A = analyze(bars, cfg)
    now = time.time()
    i = max(j for j in range(len(bars)) if bars[j].ts + BAR_SEC <= now)
    b = bars[i]
    htf_v = A["htf"][i]
    vwap_v = A["vwap"][i]
    print("== EMA-RTH agent status ==")
    print(f"symbol: {a.symbol.upper()}  |  timeframe: 5m  |  fetched {len(bars)} bars")
    print(f"latest closed bar: {_fmt_ts(b.ts)} ET  O={b.open:.2f} H={b.high:.2f} "
          f"L={b.low:.2f} C={b.close:.2f} V={b.volume:,.0f}")
    print(f"9 EMA (5m):         {A['ema9'][i]:.2f}")
    print("15m {} EMA:         {}".format(cfg.htf_len, f"{htf_v:.2f}" if htf_v is not None else "n/a"))
    print("VWAP ({}-anchored):   {}".format(cfg.vwap_anchor, f"{vwap_v:.2f}" if vwap_v is not None else "n/a"))
    print(f"in RTH: {'yes' if A['in_rth'][i] else 'no'}  |  lunch window: "
          f"{'yes' if A['in_lunch'][i] else 'no'}  |  entries allowed on this bar: "
          f"{'yes' if A['allow'][i] else 'no'}")
    if A["long_cond"][i]:
        print("SIGNAL on this bar: LONG crossover confirmed -> buy fills at next bar open")
    elif A["short_cond"][i]:
        print("SIGNAL on this bar: SHORT crossunder confirmed -> sell fills at next bar open")
    else:
        print("SIGNAL on this bar: none")
    now_ny = to_ny(now)
    m = now_ny.hour * 60 + now_ny.minute
    mkt = "OPEN" if (now_ny.weekday() < 5 and 570 <= m < 960) else "closed"
    print(f"market now: {mkt} ({now_ny:%Y-%m-%d %H:%M} ET)")


def cmd_watch(a):
    cfg = cfg_from_args(a)
    if a.learned:
        cfg = _load_learned(a.learned, cfg)
    sym = a.symbol.upper()
    safe = "".join(c if c.isalnum() else "_" for c in sym)
    sdir = os.path.join(SCRIPT_DIR, "state")
    os.makedirs(sdir, exist_ok=True)
    spath = os.path.join(sdir, safe + ".json")
    tpath = os.path.join(sdir, safe + ".trades.jsonl")

    st = None
    if os.path.exists(spath) and not a.reset:
        try:
            with open(spath) as f:
                st = json.load(f)
        except Exception as e:
            print("[state] could not load, starting fresh:", e)
    if st is None:
        st = fresh_state(cfg)
    else:
        base = fresh_state(cfg)
        for k, v in base.items():
            st.setdefault(k, v)
    eng = Engine(cfg, st)

    print(f"EMA-RTH agent watching {sym} (5m bars) | poll every {a.interval}s | Ctrl+C to stop")
    print(f"state file: {spath}")
    try:
        while True:
            try:
                bars, _ = fetch_yahoo_5m(sym, 5)
                now = time.time()
                A = analyze(bars, cfg)
                closed = [j for j in range(len(bars)) if bars[j].ts + BAR_SEC <= now]
                if not closed:
                    print("[poll] no closed bars yet")
                else:
                    latest = closed[-1]
                    if eng.state["last_ts"] == 0:
                        eng.state["last_ts"] = bars[latest].ts
                        print(f"[init] starting flat; watching from bar {_fmt_ts(bars[latest].ts)} ET")
                    elif bars[latest].ts > eng.state["last_ts"]:
                        for j in range(len(bars)):
                            if eng.state["last_ts"] < bars[j].ts <= bars[latest].ts:
                                for ev in eng.on_bar(A, bars, j):
                                    print(event_line(sym, ev), flush=True)
                                    if ev["type"] == "exit":
                                        with open(tpath, "a") as f:
                                            f.write(json.dumps(ev["trade"]) + "\n")
                                    if a.webhook:
                                        _webhook(a.webhook, {"symbol": sym, "event": ev})
                    p = eng.state["position"]
                    now_ny = to_ny(time.time())
                    m = now_ny.hour * 60 + now_ny.minute
                    mkt = "OPEN" if (now_ny.weekday() < 5 and 570 <= m < 960) else "closed"
                    pos_txt = ("flat" if p is None else
                               f"{p['side']} {p['qty']:.2f} @ {p['entry_px']:.2f} "
                               f"(SL {p['stop']:.2f} / TP {p['limit']:.2f})")
                    print(f"[{now_ny:%Y-%m-%d %H:%M:%S} ET] {sym} market {mkt} | pos: {pos_txt} "
                          f"| equity ${eng.state['equity']:,.2f}", flush=True)
                eng.state["trades"] = eng.state["trades"][-200:]
                with open(spath, "w") as f:
                    json.dump(eng.state, f)
            except Exception as e:
                print(f"[poll error] {type(e).__name__}: {e}", flush=True)
            if a.once:
                break
            time.sleep(a.interval)
    except KeyboardInterrupt:
        print("\nstopped.")


def cmd_csv(a):
    cfg = cfg_from_args(a)
    bars = load_csv(a.file)
    print(f"loaded {len(bars)} bars from {a.file}")
    trades, curve, _ = simulate(bars, cfg)
    print_report(f"csv backtest {os.path.basename(a.file)}", bars, cfg, trades, curve, a.show_trades)

# ---------------------------------------------------------------------------
# Loss learning + exit-structure scan
# ---------------------------------------------------------------------------


def _load_learned(path, cfg):
    with open(path) as f:
        data = json.load(f)
    rules = data.get("rules") or []
    if rules:
        print(f"applying {len(rules)} learned filter(s) from {path}:")
        for r in rules:
            print("  - " + _rule_desc(r))
    return replace(cfg, rules=rules)


def _stats_rows(rows):
    n = len(rows)
    if not n:
        return {"trades": 0, "wins": 0, "winrate": 0.0, "avg_r": 0.0, "net": 0.0, "pf": None}
    wins = [r for r in rows if r["pnl"] > 0]
    gw = sum(r["pnl"] for r in wins)
    gl = -sum(r["pnl"] for r in rows if r["pnl"] <= 0)
    return {
        "trades": n, "wins": len(wins),
        "winrate": round(100.0 * len(wins) / n, 1),
        "avg_r": round(sum(r["r"] for r in rows) / n, 2),
        "net": round(sum(r["pnl"] for r in rows), 2),
        "pf": round(gw / gl, 2) if gl > 0 else (math.inf if gw > 0 else None),
    }


def _rule_desc(r):
    t = r.get("type")
    if t == "block_hours":
        return "block entries at " + ", ".join(f"{h}:00" for h in r.get("hours", [])) + " NY"
    if t == "block_side":
        return "block " + r.get("side", "?") + " entries"
    if t == "min_htf_margin":
        return f"require |close - HTF EMA| >= {r.get('pts', 0):g} pts"
    if t == "min_vwap_margin":
        return f"require |close - VWAP| >= {r.get('pts', 0):g} pts"
    if t == "min_ema_slope":
        return f"require EMA slope >= {r.get('pts', 0):g} pts/bar"
    if t == "block_after_loss":
        return "skip the first entry after a losing trade"
    return str(r)


def _rule_blocks(r, f, side):
    t = r.get("type")
    if t == "block_hours":
        return f["hour"] in r["hours"]
    if t == "block_side":
        return side == r["side"]
    if t == "min_htf_margin":
        return f["htf_margin"] is None or f["htf_margin"] < r["pts"]
    if t == "min_vwap_margin":
        return f["vwap_margin"] is None or f["vwap_margin"] < r["pts"]
    if t == "min_ema_slope":
        return f["ema_slope"] is None or f["ema_slope"] < r["pts"]
    if t == "block_after_loss":
        return f["prev_loss"]
    return False


def cmd_learn(a):
    """Mine losing trades for entry filters. A rule is accepted only if it
    improves avg R on BOTH the train split (first 60% of bars) and the
    out-of-sample test split (last 40%) - no cherry-picked in-sample gains."""
    cfg = cfg_from_args(a)
    bars, _ = fetch_yahoo_5m(a.symbol, 59)
    if not bars:
        sys.exit("no bars returned for " + a.symbol)
    ts_idx = {b.ts: i for i, b in enumerate(bars)}
    A = analyze(bars, cfg)
    trades, curve, _ = simulate(bars, cfg, A)
    if len(trades) < 40:
        sys.exit(f"only {len(trades)} trades in 59d - not enough to learn from")

    # feature row per trade, evaluated at the SIGNAL bar (the bar the Engine gates on)
    rows = []
    prev_loss = False
    for t in trades:
        sig = ts_idx.get(t["entry_ts"] - BAR_SEC)
        if sig is None:
            continue
        b = bars[sig]
        ny = to_ny(b.ts)
        h = A["htf"][sig]
        v = A["vwap"][sig]
        e0 = A["ema9"][sig]
        e1 = A["ema9"][sig - 1] if sig > 0 else None
        rows.append({
            "side": t["side"], "pnl": t["pnl"], "r": t["r"], "ts": t["entry_ts"],
            "hour": ny.hour, "dow": ny.weekday(),
            "htf_margin": abs(b.close - h) if h is not None else None,
            "vwap_margin": abs(b.close - v) if v is not None else None,
            "ema_slope": abs(e0 - e1) if (e0 is not None and e1 is not None) else None,
            "prev_loss": prev_loss,
        })
        prev_loss = t["pnl"] <= 0

    split_ts = bars[int(len(bars) * 0.6)].ts
    tr = [r for r in rows if r["ts"] < split_ts]
    te = [r for r in rows if r["ts"] >= split_ts]
    base_tr = _stats_rows(tr)
    base_te = _stats_rows(te)

    print()
    print(f"== learn from losses: {a.symbol.upper()} | {len(bars)} bars "
          f"({_fmt_ts(bars[0].ts)} -> {_fmt_ts(bars[-1].ts)} ET) ==")
    print(f"base: {len(rows)} trades | train {base_tr['trades']} (WR {base_tr['winrate']}%, "
          f"avgR {base_tr['avg_r']:+.2f}) | test {base_te['trades']} "
          f"(WR {base_te['winrate']}%, avgR {base_te['avg_r']:+.2f})")
    print(f"split: {_fmt_ts(split_ts)} ET (train before / test after)")
    print("-" * 74)

    candidates = []
    for h in range(9, 16):
        candidates.append({"type": "block_hours", "hours": [h]})
    candidates.append({"type": "block_side", "side": "short"})
    candidates.append({"type": "block_side", "side": "long"})
    for m in (0.25, 0.5, 1.0, 1.5, 2.0):
        candidates.append({"type": "min_htf_margin", "pts": m})
        candidates.append({"type": "min_vwap_margin", "pts": m})
    for s in (0.05, 0.1, 0.2, 0.4):
        candidates.append({"type": "min_ema_slope", "pts": s})
    candidates.append({"type": "block_after_loss"})

    evals = []
    for cand in candidates:
        ktr = [r for r in tr if not _rule_blocks(cand, r, r["side"])]
        kte = [r for r in te if not _rule_blocks(cand, r, r["side"])]
        if len(ktr) < 25 or len(kte) < 15:
            evals.append((cand, None, None, None, None))
            continue
        d_tr = _stats_rows(ktr)["avg_r"] - base_tr["avg_r"]
        d_te = _stats_rows(kte)["avg_r"] - base_te["avg_r"]
        evals.append((cand, len(ktr), d_tr, len(kte), d_te))

    print(f"{'candidate filter':<36} {'keptTr':>6} {'dTrR':>6} {'keptTe':>6} {'dTeR':>6}  verdict")
    for cand, ktr, d_tr, kte, d_te in sorted(
            evals, key=lambda x: (x[4] is not None, x[4] or 0), reverse=True):
        if d_te is None:
            print(f"{_rule_desc(cand):<36} {'-':>6} {'-':>6} {'-':>6} {'-':>6}  too few kept")
        else:
            ok = d_tr >= 0.05 and d_te >= 0.05
            print(f"{_rule_desc(cand):<36} {ktr:>6} {d_tr:>+6.2f} {kte:>6} {d_te:>+6.2f}  "
                  f"{'ACCEPT' if ok else 'reject'}")
    print("-" * 74)

    # greedy: apply accepted rules in order of out-of-sample gain, sequentially
    selected = []
    ctr, cte = list(tr), list(te)
    for cand, ktr, d_tr, kte, d_te in sorted(
            evals, key=lambda x: (x[4] is not None, x[4] or 0), reverse=True):
        if d_te is None or d_tr is None or d_tr < 0.05 or d_te < 0.05 or len(selected) >= 3:
            continue
        ntr = [r for r in ctr if not _rule_blocks(cand, r, r["side"])]
        nte = [r for r in cte if not _rule_blocks(cand, r, r["side"])]
        if len(ntr) < 25 or len(nte) < 15:
            continue
        if (_stats_rows(ntr)["avg_r"] - _stats_rows(ctr)["avg_r"] >= 0.05 and
                _stats_rows(nte)["avg_r"] - _stats_rows(cte)["avg_r"] >= 0.05):
            ctr, cte = ntr, nte
            selected.append(cand)
            print("learned: " + _rule_desc(cand))

    def _fmt_stats(s):
        pf = "n/a" if s["pf"] is None else ("inf" if math.isinf(s["pf"]) else f"{s['pf']:.2f}")
        return (f"{s['trades']} trades | WR {s['winrate']}% | avgR {s['avg_r']:+.2f} | "
                f"net ${s['net']:,.2f} | PF {pf}")

    learned_tr = _stats_rows(ctr)
    learned_te = _stats_rows(cte)
    print()
    print(f"train base:    {_fmt_stats(base_tr)}")
    print(f"train learned: {_fmt_stats(learned_tr)}")
    print(f"test  base:    {_fmt_stats(base_te)}")
    print(f"test  learned: {_fmt_stats(learned_te)}")

    sdir = os.path.join(SCRIPT_DIR, "state")
    os.makedirs(sdir, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in a.symbol.upper())
    path = os.path.join(sdir, f"learned_{safe}.json")
    with open(path, "w") as f:
        json.dump({
            "generated": datetime.now(timezone.utc).isoformat(),
            "symbol": a.symbol.upper(),
            "bars": {"from": _fmt_ts(bars[0].ts), "to": _fmt_ts(bars[-1].ts)},
            "split": _fmt_ts(split_ts),
            "base": {"train": base_tr, "test": base_te},
            "learned": {"train": learned_tr, "test": learned_te},
            "rules": selected,
        }, f, indent=2)
    print(f"\nlearned filters written to {path}")
    if selected:
        print(f"apply with: python ema_agent.py backtest --symbol {a.symbol} --learned {path}")
    else:
        print("no rule passed out-of-sample validation - losses are not concentrated")
        print("in any learnable bucket (hours, side, VWAP/HTF margin, EMA slope, streaks)")


def cmd_scan(a):
    """Sweep exit structures (SL x TP grid). Entries are identical in every
    row - only exits change - so this shows exactly what each win-rate level
    costs in payoff and expectancy."""
    cfg = cfg_from_args(a)
    if a.learned:
        cfg = _load_learned(a.learned, cfg)
    bars, _ = fetch_yahoo_5m(a.symbol, a.days)
    if not bars:
        sys.exit("no bars returned for " + a.symbol)
    A = analyze(bars, cfg)
    print()
    print(f"== exit-structure scan: {a.symbol.upper()} | {len(bars)} bars "
          f"({_fmt_ts(bars[0].ts)} -> {_fmt_ts(bars[-1].ts)} ET) ==")
    if cfg.rules:
        print("entry filters: " + "; ".join(_rule_desc(r) for r in cfg.rules))
    print(f"target win rate: {a.target:g}%")
    print("-" * 88)
    print(f"{'SL':>5} {'TP':>5} {'RR':>5} {'trades':>6} {'winrate':>8} "
          f"{'avgR':>6} {'net $':>10} {'PF':>6}  hit")
    print("-" * 88)
    for stop in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0):
        for rr in (0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
            c = replace(cfg, stop_pts=stop, rr=rr)
            trades, curve, _ = simulate(bars, c, A)
            s = summarize(trades, curve, c)
            pf = ("n/a" if s["pf"] is None else
                  "inf" if math.isinf(s["pf"]) else f"{s['pf']:.2f}")
            hit = "  <== WR >= target" if s["win_rate"] >= a.target else ""
            print(f"{stop:>5g} {stop * rr:>5g} {rr:>5g} {s['n']:>6} {s['win_rate']:>7.1f}% "
                  f"{s['avg_r']:>+6.2f} {s['net']:>10,.2f} {pf:>6}  {hit}")
    print("-" * 88)
    print("win rate is bought by shrinking TP vs SL. Breakeven WR for TP/SL = rr is")
    print("1/(1+rr): a TP = SL/10 structure needs 90.9% wins BEFORE costs just to")
    print("break even. Judge rows by avgR and net, not win rate alone. Same-bar")
    print("stop+target ties use the TV emulator path rule (green dips first).")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_cfg_flags(p):
    p.add_argument("--stop", type=float, default=0.50, help="stop loss in points (default 0.50)")
    p.add_argument("--rr", type=float, default=2.0, help="take-profit = stop x rr (default 2.0)")
    p.add_argument("--pct", type=float, default=10.0, help="position size as percent of equity")
    p.add_argument("--equity", type=float, default=25000.0, help="starting paper equity")
    p.add_argument("--commission", type=float, default=2.0, help="commission, basis points per side")
    p.add_argument("--slippage", type=float, default=0.01, help="slippage, points per side")
    p.add_argument("--ema", type=int, default=9, help="EMA length on 5m closes")
    p.add_argument("--htf-len", type=int, default=9, help="EMA length on the 15m timeframe")
    p.add_argument("--no-htf-filter", action="store_true", help="disable the 15m EMA trend filter")
    p.add_argument("--no-vwap-filter", action="store_true", help="disable the VWAP filter")
    p.add_argument("--vwap-anchor", choices=["rth", "day"], default="rth",
                   help="anchor VWAP at RTH open (rth, review fix) or day open (day, like ta.vwap)")
    p.add_argument("--allow-lunch", action="store_true", help="allow entries 11:30-13:00 NY")
    p.add_argument("--no-flatten", action="store_true", help="do not force-flat at RTH close")
    p.add_argument("--risk-pct", type=float, default=0.0,
                   help="if > 0: risk-normalized sizing (a full stop-out = this percent of equity)")


def cfg_from_args(a):
    if a.stop <= 0 or a.rr <= 0:
        sys.exit("error: --stop and --rr must be positive")
    return Config(
        ema_len=a.ema, htf_len=a.htf_len,
        use_htf=not a.no_htf_filter, use_vwap=not a.no_vwap_filter,
        vwap_anchor=a.vwap_anchor, stop_pts=a.stop, rr=a.rr,
        no_lunch=not a.allow_lunch, flat_on_close=not a.no_flatten,
        qty_pct=a.pct, commission_bps=a.commission, slippage_pts=a.slippage,
        equity0=a.equity, risk_pct=a.risk_pct,
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="ema_agent",
        description="EMA-RTH paper-trading agent (9 EMA / VWAP / 15m EMA strategy, RTH + lunch filter)")
    sub = p.add_subparsers(dest="cmd")

    b = sub.add_parser("backtest", help="backtest on Yahoo Finance 5m bars")
    b.add_argument("--symbol", default="SPY")
    b.add_argument("--days", type=int, default=30, help="days of 5m history (max 59)")
    b.add_argument("--show-trades", action="store_true")
    b.add_argument("--dump", default=None, help="write results JSON to this path")
    b.add_argument("--learned", default=None, help="apply learned filters JSON (from `learn` mode)")
    add_cfg_flags(b)

    s = sub.add_parser("signal", help="one-shot status on the latest closed bar")
    s.add_argument("--symbol", default="SPY")
    add_cfg_flags(s)

    w = sub.add_parser("watch", help="live paper-trading loop with alerts")
    w.add_argument("--symbol", default="SPY")
    w.add_argument("--interval", type=int, default=60, help="poll interval in seconds")
    w.add_argument("--once", action="store_true", help="run a single poll then exit (for testing)")
    w.add_argument("--reset", action="store_true", help="clear saved paper state")
    w.add_argument("--webhook", default=None, help="POST each alert as JSON to this URL")
    w.add_argument("--learned", default=None, help="apply learned filters JSON (from `learn` mode)")
    add_cfg_flags(w)

    d = sub.add_parser("demo", help="offline demo on seeded synthetic data")
    d.add_argument("--days", type=int, default=40)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--show-trades", action="store_true")
    add_cfg_flags(d)

    c = sub.add_parser("csv", help="backtest a CSV of 5m bars (ts,open,high,low,close,volume)")
    c.add_argument("--file", required=True)
    c.add_argument("--show-trades", action="store_true")
    add_cfg_flags(c)

    sc = sub.add_parser("scan", help="sweep SL/TP exit structures; find win-rate targets")
    sc.add_argument("--symbol", default="SPY")
    sc.add_argument("--days", type=int, default=59, help="days of 5m history (max 59)")
    sc.add_argument("--target-winrate", type=float, default=90.0, dest="target",
                    help="mark rows whose win rate is at least this (default 90)")
    sc.add_argument("--learned", default=None, help="apply learned filters JSON (from `learn` mode)")
    add_cfg_flags(sc)

    ln = sub.add_parser("learn", help="mine losses for entry filters, validated out-of-sample")
    ln.add_argument("--symbol", default="SPY")
    add_cfg_flags(ln)

    a = p.parse_args(argv)
    if not a.cmd:
        p.print_help()
        return
    {"backtest": cmd_backtest, "signal": cmd_signal, "watch": cmd_watch,
     "demo": cmd_demo, "csv": cmd_csv, "learn": cmd_learn, "scan": cmd_scan}[a.cmd](a)


if __name__ == "__main__":
    main()
