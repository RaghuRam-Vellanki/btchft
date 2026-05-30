---
title: btc-microstructure
emoji: "\U0001F4C8"
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# btc-microstructure (phase A)

Live Binance BTC/USDT L2 depth ingest + microstructure features.

## Features computed (1 Hz)

- `mid` — midprice of best bid/ask
- `microprice` — qty-weighted fair price
- `spread_bps` — best-ask minus best-bid in basis points
- `obi_raw` — top-5 order book imbalance, `(bid_qty - ask_qty) / (bid_qty + ask_qty)`
- `obi_z` — z-score of `obi_raw` over a rolling 1h window
- `bid_qty_top5`, `ask_qty_top5` — raw qty totals

## Endpoints

| Path | Description |
|---|---|
| `GET /` | Live dashboard (HTML) |
| `GET /api/state` | Latest feature snapshot |
| `GET /api/history?n=120` | Recent feature history |
| `GET /api/health` | Health + WebSocket status |

## Notes

- Feed: `wss://stream.binance.com:9443/ws/btcusdt@depth20@100ms`
- All state in-memory; restarts lose history
- Rolling z-score warms up over ~1 minute (need ≥60 samples)
- No trading. This is a signal-engine only.
