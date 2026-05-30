"""
btc-microstructure — Phase A
Binance BTC/USDT L2 depth ingest + microstructure feature engine.
Deployed on Hugging Face Spaces (Docker SDK), serves a live dashboard on /.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Deque, List

import numpy as np
import websockets
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from signals import SignalGenerator
from paper import PaperTrader

SYMBOL = "btcusdt"
DEPTH_LEVELS = 20
WS_URL = f"wss://stream.binance.com:9443/ws/{SYMBOL}@depth{DEPTH_LEVELS}@100ms"
FEATURE_INTERVAL_SEC = 1.0
ROLLING_WINDOW_SEC = 3600
HISTORY_KEEP_SEC = 600


@dataclass
class BookState:
    bids: List[List[float]] = field(default_factory=list)
    asks: List[List[float]] = field(default_factory=list)
    last_update_ts: float = 0.0
    connected: bool = False


@dataclass
class FeatureSnapshot:
    ts: float
    mid: float
    microprice: float
    spread_bps: float
    obi_raw: float
    obi_z: float
    bid_qty_top5: float
    ask_qty_top5: float


book = BookState()
features_history: Deque[FeatureSnapshot] = deque(
    maxlen=int(HISTORY_KEEP_SEC / FEATURE_INTERVAL_SEC)
)
obi_raw_rolling: Deque[float] = deque(
    maxlen=int(ROLLING_WINDOW_SEC / FEATURE_INTERVAL_SEC)
)

sig_gen = SignalGenerator()
paper = PaperTrader()


async def consume_depth() -> None:
    backoff = 1.0
    while True:
        try:
            async with websockets.connect(WS_URL, ping_interval=20) as ws:
                book.connected = True
                backoff = 1.0
                async for msg in ws:
                    data = json.loads(msg)
                    book.bids = [[float(p), float(q)] for p, q in data.get("bids", [])]
                    book.asks = [[float(p), float(q)] for p, q in data.get("asks", [])]
                    book.last_update_ts = time.time()
        except Exception as e:
            book.connected = False
            print(f"[ws] error: {e}; reconnect in {backoff:.0f}s", flush=True)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30)


def compute_features() -> FeatureSnapshot | None:
    if not book.bids or not book.asks:
        return None
    best_bid, bb_qty = book.bids[0]
    best_ask, ba_qty = book.asks[0]
    if bb_qty + ba_qty == 0:
        return None

    mid = (best_bid + best_ask) / 2
    microprice = (bb_qty * best_ask + ba_qty * best_bid) / (bb_qty + ba_qty)
    spread_bps = (best_ask - best_bid) / mid * 10000

    bid_qty_5 = sum(q for _, q in book.bids[:5])
    ask_qty_5 = sum(q for _, q in book.asks[:5])
    if bid_qty_5 + ask_qty_5 == 0:
        return None
    obi_raw = (bid_qty_5 - ask_qty_5) / (bid_qty_5 + ask_qty_5)

    obi_raw_rolling.append(obi_raw)
    if len(obi_raw_rolling) >= 60:
        arr = np.fromiter(obi_raw_rolling, dtype=float)
        mu, sd = arr.mean(), arr.std()
        obi_z = float((obi_raw - mu) / sd) if sd > 1e-9 else 0.0
    else:
        obi_z = 0.0

    return FeatureSnapshot(
        ts=time.time(),
        mid=mid,
        microprice=microprice,
        spread_bps=spread_bps,
        obi_raw=obi_raw,
        obi_z=obi_z,
        bid_qty_top5=bid_qty_5,
        ask_qty_top5=ask_qty_5,
    )


async def feature_loop() -> None:
    while True:
        snap = compute_features()
        if snap is not None:
            features_history.append(snap)
            sig = sig_gen.evaluate(snap)
            paper.on_signal(sig, snap)
            paper.on_tick(snap)
        await asyncio.sleep(FEATURE_INTERVAL_SEC)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ws_task = asyncio.create_task(consume_depth())
    feat_task = asyncio.create_task(feature_loop())
    try:
        yield
    finally:
        ws_task.cancel()
        feat_task.cancel()


app = FastAPI(title="btc-microstructure", lifespan=lifespan)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "ws_connected": book.connected,
        "book_last_update": book.last_update_ts,
        "feature_history_n": len(features_history),
        "rolling_n": len(obi_raw_rolling),
    }


@app.get("/api/state")
def state():
    if not features_history:
        return JSONResponse({"status": "warming_up", "ws_connected": book.connected})
    s = features_history[-1]
    return {
        "ts": s.ts,
        "mid": s.mid,
        "microprice": s.microprice,
        "spread_bps": s.spread_bps,
        "obi_raw": s.obi_raw,
        "obi_z": s.obi_z,
        "bid_qty_top5": s.bid_qty_top5,
        "ask_qty_top5": s.ask_qty_top5,
        "ws_connected": book.connected,
        "rolling_window_n": len(obi_raw_rolling),
    }


@app.get("/api/history")
def history(n: int = 120):
    snaps = list(features_history)[-n:]
    return [
        {
            "ts": s.ts,
            "mid": s.mid,
            "microprice": s.microprice,
            "obi_z": s.obi_z,
            "spread_bps": s.spread_bps,
        }
        for s in snaps
    ]


@app.get("/api/signals")
def signals(n: int = 20):
    last = sig_gen.last_signal
    hist = list(sig_gen.history)[-n:]
    return {
        "current": (
            None
            if last is None
            else {
                "ts": last.ts,
                "direction": last.direction,
                "confidence": last.confidence,
                "obi_z": last.obi_z,
                "microprice_lean_bps": last.microprice_lean_bps,
                "reason": last.reason,
            }
        ),
        "history": [
            {
                "ts": s.ts,
                "direction": s.direction,
                "obi_z": s.obi_z,
                "microprice_lean_bps": s.microprice_lean_bps,
                "reason": s.reason,
            }
            for s in hist
        ],
    }


@app.get("/api/paper")
def paper_state(n: int = 20):
    mtm = paper.mtm(features_history[-1]) if features_history else None
    closed = list(paper.closed_trades)[-n:]
    return {
        "open": mtm,
        "stats": paper.stats(),
        "recent_trades": [
            {
                "direction": t.direction,
                "entry_ts": t.entry_ts,
                "exit_ts": t.exit_ts,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "pnl_usd": t.pnl_usd,
                "exit_reason": t.exit_reason,
                "entry_obi_z": t.entry_obi_z,
            }
            for t in closed
        ],
    }


INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"/>
<title>btc-microstructure</title>
<style>
*{box-sizing:border-box}body{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
background:#0a0e14;color:#d3d3d3;padding:24px;margin:0;}
h1{color:#5fb3b3;margin:0 0 4px;font-size:18px;letter-spacing:.04em;}
.sub{color:#7a8b99;font-size:11px;margin-bottom:18px;}
.section-title{font-size:10px;color:#7a8b99;margin:18px 0 8px;letter-spacing:.1em;text-transform:uppercase;}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;}
.cell{background:#11161c;border:1px solid #1f2937;padding:12px 14px;border-radius:6px;}
.label{color:#7a8b99;font-size:10px;text-transform:uppercase;letter-spacing:.1em;margin-bottom:6px;}
.value{font-size:20px;color:#e1e4e8;font-weight:500;}
.value.pos{color:#7bd88f;}.value.neg{color:#fc618d;}.value.flat{color:#a0a8b0;}
.value.long{color:#7bd88f;}.value.short{color:#fc618d;}.value.neutral{color:#7a8b99;}
canvas{width:100%;height:220px;background:#11161c;border:1px solid #1f2937;border-radius:6px;display:block;}
.status{font-size:11px;color:#7a8b99;margin-top:10px;}
table{width:100%;border-collapse:collapse;font-size:11px;margin-top:4px;
background:#11161c;border:1px solid #1f2937;border-radius:6px;overflow:hidden;}
th,td{padding:7px 12px;text-align:left;border-bottom:1px solid #1f2937;}
th{color:#7a8b99;text-transform:uppercase;letter-spacing:.08em;font-weight:normal;font-size:10px;}
tr:last-child td{border-bottom:none;}
td.pos{color:#7bd88f;}td.neg{color:#fc618d;}
.openpos-row{display:flex;gap:24px;flex-wrap:wrap;background:#11161c;border:1px solid #1f2937;
border-radius:6px;padding:14px;}
.openpos-row > div{min-width:90px;}
</style></head><body>
<h1>btc-microstructure</h1>
<div class="sub">phase A+B &mdash; l2 features &middot; obi signal &middot; paper trader &middot; 1Hz</div>

<div class="section-title">features (top-5 obi over 1h rolling)</div>
<div class="grid">
  <div class="cell"><div class="label">mid</div><div class="value" id="mid">&mdash;</div></div>
  <div class="cell"><div class="label">microprice</div><div class="value" id="micro">&mdash;</div></div>
  <div class="cell"><div class="label">spread (bps)</div><div class="value" id="spread">&mdash;</div></div>
  <div class="cell"><div class="label">obi raw</div><div class="value" id="obi">&mdash;</div></div>
  <div class="cell"><div class="label">obi z-score</div><div class="value" id="obiz">&mdash;</div></div>
</div>

<div class="section-title">signal &amp; paper pnl</div>
<div class="grid">
  <div class="cell"><div class="label">current signal</div><div class="value" id="sig">&mdash;</div></div>
  <div class="cell"><div class="label">total pnl ($)</div><div class="value" id="pnl">&mdash;</div></div>
  <div class="cell"><div class="label">win rate</div><div class="value" id="wr">&mdash;</div></div>
  <div class="cell"><div class="label">trades</div><div class="value" id="nt">&mdash;</div></div>
  <div class="cell"><div class="label">avg pnl ($)</div><div class="value" id="avg">&mdash;</div></div>
</div>

<div id="openpos-wrap" style="display:none;">
  <div class="section-title">open position</div>
  <div class="openpos-row">
    <div><div class="label">side</div><div class="value" id="op-side">&mdash;</div></div>
    <div><div class="label">entry</div><div class="value" id="op-entry">&mdash;</div></div>
    <div><div class="label">current</div><div class="value" id="op-cur">&mdash;</div></div>
    <div><div class="label">age (s)</div><div class="value" id="op-age">&mdash;</div></div>
    <div><div class="label">unrealized ($)</div><div class="value" id="op-pnl">&mdash;</div></div>
  </div>
</div>

<div class="section-title">obi z-score (last 5 min)</div>
<canvas id="chart"></canvas>

<div class="section-title">recent paper trades</div>
<table id="trades">
<thead><tr><th>closed</th><th>side</th><th>entry</th><th>exit</th><th>pnl ($)</th><th>reason</th><th>entry obi_z</th></tr></thead>
<tbody><tr><td colspan="7" style="color:#7a8b99;text-align:center;padding:14px;">no trades yet</td></tr></tbody>
</table>

<div class="status" id="status">connecting&hellip;</div>
<script>
const canv=document.getElementById('chart'),ctx=canv.getContext('2d');
function fit(){canv.width=canv.clientWidth;canv.height=canv.clientHeight;}
window.addEventListener('resize',fit);fit();
function fmt(n,d){if(n==null||isNaN(n))return '—';return n.toFixed(d==null?2:d);}
function tstr(t){return new Date(t*1000).toLocaleTimeString();}

async function tick(){
  try{
    const s=await(await fetch('/api/state')).json();
    if(s.status==='warming_up'){
      document.getElementById('status').textContent='warming up… ws '+(s.ws_connected?'connected':'disconnected');
      return;
    }
    document.getElementById('mid').textContent=fmt(s.mid);
    document.getElementById('micro').textContent=fmt(s.microprice);
    document.getElementById('spread').textContent=fmt(s.spread_bps);
    const o=document.getElementById('obi');o.textContent=fmt(s.obi_raw,3);
    o.className='value '+(s.obi_raw>0?'pos':'neg');
    const z=document.getElementById('obiz');z.textContent=fmt(s.obi_z);
    z.className='value '+(s.obi_z>0?'pos':'neg');

    const sig=await(await fetch('/api/signals?n=1')).json();
    const sigEl=document.getElementById('sig');
    if(sig.current){
      sigEl.textContent=sig.current.direction;
      sigEl.className='value '+sig.current.direction.toLowerCase();
    }

    const pa=await(await fetch('/api/paper?n=15')).json();
    const st=pa.stats;
    const pnlEl=document.getElementById('pnl');
    pnlEl.textContent=fmt(st.total_pnl);
    pnlEl.className='value '+(st.total_pnl>0?'pos':st.total_pnl<0?'neg':'flat');
    document.getElementById('wr').textContent=st.n_trades?((st.win_rate*100).toFixed(1)+'%'):'—';
    document.getElementById('nt').textContent=st.n_trades+' ('+st.n_long+'L/'+st.n_short+'S)';
    document.getElementById('avg').textContent=st.n_trades?fmt(st.avg_pnl):'—';

    const wrap=document.getElementById('openpos-wrap');
    if(pa.open){
      wrap.style.display='block';
      const sd=document.getElementById('op-side');
      sd.textContent=pa.open.direction;sd.className='value '+pa.open.direction.toLowerCase();
      document.getElementById('op-entry').textContent=fmt(pa.open.entry_price);
      document.getElementById('op-cur').textContent=fmt(pa.open.current_price);
      document.getElementById('op-age').textContent=Math.round(pa.open.age_sec);
      const upe=document.getElementById('op-pnl');
      upe.textContent=fmt(pa.open.unrealized_pnl_usd);
      upe.className='value '+(pa.open.unrealized_pnl_usd>0?'pos':'neg');
    } else { wrap.style.display='none'; }

    const tbody=document.querySelector('#trades tbody');
    if(pa.recent_trades.length===0){
      tbody.innerHTML='<tr><td colspan="7" style="color:#7a8b99;text-align:center;padding:14px;">no trades yet</td></tr>';
    } else {
      tbody.innerHTML='';
      pa.recent_trades.slice().reverse().forEach(t=>{
        const tr=document.createElement('tr');
        tr.innerHTML='<td>'+tstr(t.exit_ts)+'</td>'
          +'<td>'+t.direction+'</td>'
          +'<td>'+fmt(t.entry_price)+'</td>'
          +'<td>'+fmt(t.exit_price)+'</td>'
          +'<td class="'+(t.pnl_usd>0?'pos':'neg')+'">'+fmt(t.pnl_usd)+'</td>'
          +'<td>'+t.exit_reason+'</td>'
          +'<td>'+fmt(t.entry_obi_z)+'</td>';
        tbody.appendChild(tr);
      });
    }

    document.getElementById('status').textContent='ws '+(s.ws_connected?'connected':'disconnected')+' · rolling window '+s.rolling_window_n+'/3600';

    const h=await(await fetch('/api/history?n=300')).json();drawChart(h);
  }catch(e){document.getElementById('status').textContent='error: '+e.message;}
}
function drawChart(h){
  ctx.clearRect(0,0,canv.width,canv.height);if(h.length<2)return;
  const W=canv.width,H=canv.height,pad=24;
  const zs=h.map(p=>p.obi_z);
  const mn=Math.min(-3,Math.min(...zs)),mx=Math.max(3,Math.max(...zs));
  const xs=i=>pad+(W-2*pad)*i/(h.length-1);
  const ys=v=>pad+(H-2*pad)*(1-(v-mn)/(mx-mn));
  ctx.strokeStyle='#1f2937';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(pad,ys(0));ctx.lineTo(W-pad,ys(0));ctx.stroke();
  ctx.setLineDash([3,5]);
  [2,-2].forEach(v=>{ctx.beginPath();ctx.moveTo(pad,ys(v));ctx.lineTo(W-pad,ys(v));ctx.stroke();});
  ctx.setLineDash([]);
  ctx.strokeStyle='#5fb3b3';ctx.lineWidth=1.5;ctx.beginPath();
  h.forEach((p,i)=>{const x=xs(i),y=ys(p.obi_z);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});
  ctx.stroke();
}
setInterval(tick,1000);tick();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML
