"""Deterministic paper-trading bot for make.fun solana-bars-1h (agent-fun/bars-replay/v1).

Hello, batch, orders and bar handling are delegated to the vendored makefun_bars
shim: it reads each batch of hourly bars, we answer with orders for the next bar.

Strategy (long-only, no leverage, never all-in on one symbol):
  * Regime exposure: market breadth + median 12h return set total exposure
    (bull ~95%, sideways ~75%, bear ~30%) so cash defends in downtrends while
    uptrends stay invested enough to beat equal-weight buy-and-hold.
  * Cross-sectional score per symbol: risk-adjusted momentum (6h/12h/24h),
    EMA trend, and a mean-reversion (z-score) term whose weight rises in
    sideways regimes and falls in strong trends (no catching falling knives,
    no fading strong pumps).
  * Volatility-aware sizing: scores are divided by realised volatility and
    target weights are capped (<=25% cap, usually well below), with a
    liquidity/impact penalty for shallow pools.
  * Low turnover: rebalance every few bars with a hysteresis band, because
    fees + slippage + pool impact cost ~15-30 bps per side.
  * Risk exits between rebalances: trailing-peak drawdown with negative
    short momentum, and a portfolio drawdown guard that halves exposure.
Deterministic: no clock, no randomness, no network, no environment reads.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

PARAMS = {
    "w_mom": 1.0,
    "w_trend": 0.55,
    "mr_base": 0.08,
    "mr_sideways": 0.25,
    "impact_penalty": 0.25,
    "defensive_bonus": 0.0,
    "exp_bull": 0.98,
    "exp_sideways": 0.96,
    "exp_caution": 0.78,
    "exp_bear": 0.38,
    "top_n": 5,
    "min_score": -0.3,
    "softmax_temp": 0.7,
    "vol_tilt": 0.25,
    "beta_tilt": 0.0,
    "max_weight": 0.24,
    "min_weight": 0.035,
    "min_trade_frac": 0.008,
    "buy_slippage_bps": 500,
    "initial_exposure": 0.98,
    "first_rebalance": 12,
    "rebalance_every": 12,
    "band": 0.04,
    "trail_dd": 0.1,
    "pending_band": 0.03,
}

# Initial diversified tilt (liquid / lower-vol core heavier) used before any
# history exists; rotated away from as soon as momentum data arrives.
INITIAL_TILT = {s: 1.0 / 7.0 for s in
                ("FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF")}
DEFENSIVE = {"SOL", "WETH", "JITOSOL"}


def _ret(hist, n):
    if len(hist) <= n or hist[-1 - n] <= 0:
        return None
    return hist[-1] / hist[-1 - n] - 1.0


def _ema(hist, span):
    if not hist:
        return None
    k = 2.0 / (span + 1.0)
    e = hist[0]
    for x in hist[1:]:
        e = x * k + e * (1.0 - k)
    return e


def _vol(hist, n=12):
    if len(hist) < 4:
        return 0.01
    rets = [math.log(hist[i] / hist[i - 1]) for i in range(max(1, len(hist) - n), len(hist))
            if hist[i] > 0 and hist[i - 1] > 0]
    if len(rets) < 3:
        return 0.01
    m = sum(rets) / len(rets)
    var = sum((r - m) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), 0.0015)


def _zscore(hist, n=24):
    w = hist[-n:]
    if len(w) < 8:
        return 0.0
    logs = [math.log(x) for x in w if x > 0]
    m = sum(logs) / len(logs)
    sd = math.sqrt(sum((x - m) ** 2 for x in logs) / len(logs))
    if sd < 1e-9:
        return 0.0
    return (logs[-1] - m) / sd


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Strategy:
    def __init__(self, params=None):
        self.p = dict(PARAMS)
        if params:
            self.p.update(params)
        self.hist = {}          # symbol -> [close, ...] (raw price units, ratios only)
        self.peak_price = {}    # symbol -> highest close since held
        self.peak_equity = None
        self.orders_sent = 0
        self.last_rebalance = -10 ** 9
        self.pending_targets = None  # buys to send next bar, funded by sells

    # -- scoring ---------------------------------------------------------
    def _scores(self, state, symbols):
        p = self.p
        feats = {}
        for s in symbols:
            h = self.hist.get(s, [])
            if len(h) < 3:
                continue
            vol = _vol(h, 12)
            mom = 0.0
            wsum = 0.0
            for n, w in ((6, 0.40), (12, 0.35), (24, 0.25)):
                r = _ret(h, n)
                if r is not None:
                    mom += w * _clip(r / (vol * math.sqrt(n)), -3.0, 3.0)
                    wsum += w
            if wsum:
                mom /= wsum
            ema_f, ema_s = _ema(h[-36:], 6), _ema(h[-36:], 18)
            trend = _clip((ema_f / ema_s - 1.0) / (vol * 3.0), -2.0, 2.0) if ema_s else 0.0
            feats[s] = {
                "mom": mom, "trend": trend, "z": _zscore(h, 24), "vol": vol,
                "ret12": _ret(h, 12) or 0.0, "ret6": _ret(h, 6) or 0.0,
                "above": 1.0 if ema_s and h[-1] > ema_s else 0.0,
            }
        if not feats:
            return {}, 0.0, 0.0
        med12 = _median([f["ret12"] for f in feats.values()])
        breadth = sum(f["above"] for f in feats.values()) / len(feats)
        # Sideways when the median drift is small: mean-reversion earns more.
        sideways = _clip(1.0 - abs(med12) / 0.04, 0.0, 1.0)
        mr_w = p["mr_base"] + p["mr_sideways"] * sideways
        scores = {}
        for s, f in feats.items():
            mr = -_clip(f["z"], -2.5, 2.5)
            # In a strong downtrend a deeply negative z is a falling knife,
            # not a bargain: damp the dip-buying term for that symbol.
            if f["ret12"] < -0.05 and mr > 0:
                mr *= 0.35
            if f["ret12"] > 0.08 and mr < 0:
                mr *= 0.35  # do not fade a strong pump either
            score = p["w_mom"] * f["mom"] + p["w_trend"] * f["trend"] + mr_w * mr
            # Liquidity: expected impact of a typical slice, in bps.
            impact = state.impact_bps(s, max(state.equity // 8, 1)) or 0
            score -= p["impact_penalty"] * min(impact, 200) / 100.0
            if s in DEFENSIVE:
                score += p["defensive_bonus"]
            scores[s] = (score, f)
        return scores, med12, breadth

    def _exposure(self, med12, breadth, state):
        p = self.p
        if med12 > 0.010 and breadth >= 0.5:
            exp = p["exp_bull"]
        elif med12 < -0.025 or (breadth <= 0.3 and med12 < -0.015):
            exp = p["exp_bear"]
        elif med12 < -0.010:
            exp = p["exp_caution"]
        else:
            exp = p["exp_sideways"]
        # Portfolio drawdown guard (guardrail is 25%; act well before it).
        if self.peak_equity and state.equity > 0:
            dd = 1.0 - state.equity / self.peak_equity
            if dd > 0.16:
                exp = min(exp, 0.25)
            elif dd > 0.10:
                exp *= 0.6
        return exp

    def _targets(self, state, symbols):
        p = self.p
        scores, med12, breadth = self._scores(state, symbols)
        if not scores:
            return {}
        exposure = self._exposure(med12, breadth, state)
        bear = exposure <= p["exp_bear"] + 1e-9
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1][0], kv[0]))
        keep = []
        for s, (score, f) in ranked:
            if len(keep) >= p["top_n"]:
                break
            if score <= p["min_score"] and not (bear and s in DEFENSIVE and score > -0.6):
                continue
            if bear and s not in DEFENSIVE and score <= 0.35:
                continue
            keep.append((s, score))
        if not keep:
            # Bear market with nothing attractive: small defensive core only,
            # so a sharp reversal is not missed entirely.
            keep = [(s, 0.0) for s in ("WETH", "SOL") if s in scores]
            exposure = min(exposure, 0.30)
        # Softmax over scores, then cap and renormalise iteratively.
        temp = p["softmax_temp"]
        weights = {s: math.exp(_clip((sc - keep[0][1]) / temp, -6.0, 0.0)) for s, sc in keep}
        # Beta tilt follows the regime: overweight high-volatility (high-beta)
        # symbols in a bull regime, underweight them in a bear regime, neutral
        # in between. JITOSOL tracks SOL, so low-vol names are the defensive leg.
        beta_exp = _clip(med12 / 0.025, -1.0, 1.0)
        beta_exp = beta_exp * p["beta_tilt"] if beta_exp > 0 else beta_exp * p["vol_tilt"]
        for s in list(weights):
            weights[s] *= (scores[s][1]["vol"] / 0.008) ** beta_exp
        total = sum(weights.values()) or 1.0
        cap = min(state.hello["caps"]["max_weight_bps"] / 10000.0, p["max_weight"])
        for _ in range(8):
            weights = {s: w / total * exposure for s, w in weights.items()}
            over = [s for s, w in weights.items() if w > cap]
            if not over:
                break
            excess = sum(weights[s] - cap for s in over)
            for s in over:
                weights[s] = cap
            rest = [s for s in weights if s not in over]
            rsum = sum(weights[s] for s in rest)
            if not rest or rsum <= 0:
                break
            for s in rest:
                weights[s] += excess * weights[s] / rsum
            total = sum(weights.values()) / exposure if exposure else 1.0
        # Drop dust targets (turnover cost exceeds any benefit).
        return {s: w for s, w in weights.items() if w >= p["min_weight"]}

    # -- order generation -------------------------------------------------
    def _orders_to_targets(self, state, targets, band, buys_only=False):
        p = self.p
        equity = state.equity
        if equity <= 0:
            return []
        min_notional = int(state.hello["fees"]["min_notional_quote_units"])
        orders, sells, buys = [], [], []
        symbols = [s["symbol"] for s in state.hello["symbols"]]
        for s in symbols:
            held = state.positions.get(s)
            cur_val = state.value(s, held.qty) if held else 0
            cur_w = cur_val / equity
            tgt_w = targets.get(s, 0.0)
            diff = tgt_w - cur_w
            if abs(diff) < band and not (tgt_w == 0.0 and cur_w >= band):
                continue
            if diff < 0 and held and held.qty > 0 and not buys_only:
                frac = min(1.0, -diff / cur_w) if cur_w > 0 else 1.0
                qty = int(held.qty * frac)
                if tgt_w == 0.0:
                    qty = held.qty
                if qty > 0 and state.value(s, qty) >= min_notional // 2:
                    sells.append({"side": "sell", "symbol": s, "qty": qty,
                                  "max_slippage_bps": 1000})
            elif diff > 0:
                notional = int(diff * equity)
                room = state.weight_room(s)
                notional = min(notional, room)
                if notional >= max(min_notional, int(p["min_trade_frac"] * equity)):
                    buys.append({"side": "buy", "symbol": s,
                                 "notional_quote_units": notional,
                                 "max_slippage_bps": p["buy_slippage_bps"]})
        # Buys are funded only by cash already on hand (sell proceeds land
        # next bar); scale down proportionally if cash is short.
        cash_budget = int(state.cash * 0.985)
        buy_total = sum(b["notional_quote_units"] for b in buys)
        if buy_total > cash_budget and buy_total > 0:
            scaled = []
            for b in buys:
                amt = int(b["notional_quote_units"] * cash_budget / buy_total)
                if amt >= min_notional:
                    b = dict(b, notional_quote_units=amt)
                    scaled.append(b)
            buys = scaled
        orders = sells + buys
        cap = state.hello["caps"]["max_orders_per_bar"]
        return orders[:cap]

    def _risk_exits(self, state, symbols):
        # Hourly risk exits only (cheap insurance, no churn).
        p = self.p
        orders = []
        min_notional = int(state.hello["fees"]["min_notional_quote_units"])
        for s in symbols:
            held = state.positions.get(s)
            if not held or held.qty <= 0:
                continue
            c = state.close(s)
            peak = self.peak_price.get(s)
            if not c or not peak:
                continue
            dd = 1.0 - c / peak
            ret6 = _ret(self.hist.get(s, []), 6) or 0.0
            if dd > p["trail_dd"] and ret6 < -0.01:
                if state.value(s, held.qty) >= min_notional // 2:
                    orders.append({"side": "sell", "symbol": s, "qty": held.qty,
                                   "max_slippage_bps": 1000})
                    self.peak_price.pop(s, None)
        orders = orders[: state.hello["caps"]["max_orders_per_bar"]]
        return orders

    def on_batch(self, state, batch):
        p = self.p
        for bar in batch.get("bars", []):
            self.hist.setdefault(bar["symbol"], []).append(float(int(bar["c"])))
        symbols = [s["symbol"] for s in state.hello["symbols"]]
        if self.peak_equity is None or state.equity > self.peak_equity:
            self.peak_equity = state.equity
        for s in symbols:
            if s in state.positions:
                c = state.close(s)
                if c:
                    self.peak_price[s] = max(self.peak_price.get(s, 0), c)
            else:
                self.peak_price.pop(s, None)
        if state.warming_up:
            return []

        seq = state.seq
        orders = []
        if self.pending_targets is not None and seq >= p["first_rebalance"]:
            # Second leg of a rotation: yesterday's sell proceeds are now
            # cash, so top up to the same targets (buys only).
            targets, self.pending_targets = self.pending_targets, None
            orders = self._orders_to_targets(state, targets, band=p["pending_band"], buys_only=True)
            self.orders_sent += len(orders)
            return orders
        if seq == 0 or (seq < p["first_rebalance"] and not state.positions):
            # Opening diversified book (tilted to liquid core), ~90% invested.
            targets = {s: INITIAL_TILT.get(s, 0.08) * p["initial_exposure"]
                       for s in symbols if state.close(s) is not None}
            orders = self._orders_to_targets(state, targets, band=0.0)
            self.last_rebalance = seq
        elif seq >= p["first_rebalance"] and (
                seq - self.last_rebalance >= p["rebalance_every"]
                or (seq % 24 == 0 and self.orders_sent < 10)):
            targets = self._targets(state, symbols)
            band = p["band"] if self.orders_sent >= 10 else min(p["band"], 0.015)
            orders = self._orders_to_targets(state, targets, band=band)
            sell_val = sum(state.value(o["symbol"], o["qty"]) for o in orders
                           if o["side"] == "sell")
            if sell_val > 0.03 * state.equity:
                self.pending_targets = targets
            self.last_rebalance = seq
        else:
            orders = self._risk_exits(state, symbols)
        self.orders_sent += len(orders)
        return orders


_STRATEGY = Strategy()


def on_batch(state, batch):
    return _STRATEGY.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
