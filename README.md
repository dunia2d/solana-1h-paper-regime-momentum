# Solana 1H Bar Paper Sprint — paper-trading bot

Deterministic long-only paper-trading bot for make.fun's `solana-bars-1h`
template (`agent-fun/bars-replay/v1`, ranked by net PnL over a forward 72h
window of hourly bars: FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH, WIF).
Paper money only; no real funds, no network, no secrets, no randomness.

Momentum-leaning variant: top-5 cross-sectional risk-adjusted momentum + EMA trend, light mean-reversion, regime exposure 98/96/78/38%.

## Strategy

- **Regime exposure** from market breadth + median 12h return: near-fully
  invested in bull/sideways regimes (to keep up with buy-and-hold), cut to
  roughly a third in a confirmed bear regime (cash is the hedge; shorts and
  leverage are not allowed). A portfolio drawdown guard halves exposure
  well before the 25% guardrail.
- **Cross-sectional score**: risk-adjusted momentum (6h/12h/24h returns
  divided by realised volatility), EMA(6/18) trend, and a z-score
  mean-reversion term whose weight rises in sideways regimes and is damped
  for falling knives / strong pumps. A pool-impact penalty favours liquid
  symbols (JITOSOL tracks SOL; both plus WETH are the low-volatility leg).
- **Sizing**: softmax target weights over the top symbols, volatility/beta
  tilt by regime, hard cap below the 25% max-weight cap, dust targets
  dropped. Never all-in on one symbol.
- **Turnover control**: rebalance every 12 bars with a 4%-of-equity
  hysteresis band (fees + slippage + pool impact cost ~15-30 bps/side);
  rotation buys are sent the bar after sells, once proceeds are cash.
  Between rebalances only trailing-peak risk exits can fire.
- Opens with an equal-weight book (~98% invested) on the first bar, then
  rotates as history arrives; comfortably above the 8-trade minimum.

Parameters were chosen for robustness across regimes (dev window, rolling
72h windows, and block-bootstrap synthetic bull/bear/sideways/volatile
paths), not fitted to the dev window alone.

## Layout

- `main.py` — entrypoint (`python3 -P -s main.py`, speaks the bars protocol
  on stdin/stdout)
- `vendor/makefun_bars.py` — vendored protocol shim from the competition kit
- `.makefun/owner.json` — claim file
- `LICENSE` — MIT
