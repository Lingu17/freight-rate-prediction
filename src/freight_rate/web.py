"""A small local quoting page backed by QuoteEngine (standard library only).

    freight serve --port 8000

GET /                       quoting page
GET /api/quote?pickup=&delivery=&equipment=&weight=&date=&distance=
GET /api/lane?pickup=&delivery=&equipment=
GET /api/cities?q=
GET /api/market?days=30
"""
from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .model import EQUIPMENT
from .quote import QuoteEngine

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Freight Quote Desk</title>
<style>
:root{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--bg:#f6f7fb;--card:#fff;--accent:#2563eb;--good:#15803d;--warn:#b45309}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg)}
header{background:#fff;border-bottom:1px solid var(--line);padding:14px 24px;display:flex;gap:10px;align-items:baseline}
header b{font-size:18px}header span{color:var(--muted);font-size:13px}
main{max-width:1060px;margin:24px auto;padding:0 16px;display:grid;grid-template-columns:340px 1fr;gap:20px}
@media(max-width:820px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}
h2{font-size:14px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 12px}
label{display:block;font-size:13px;color:var(--muted);margin:10px 0 4px}
input,select{width:100%;padding:9px 10px;border:1px solid var(--line);border-radius:8px;font:inherit;background:#fff}
input:focus,select:focus{outline:2px solid #bfdbfe;border-color:var(--accent)}
.row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
button{margin-top:14px;width:100%;padding:10px;border:0;border-radius:8px;background:var(--accent);color:#fff;font:600 15px system-ui;cursor:pointer}
button.ghost{background:#eef2ff;color:var(--accent)}
.big{font-size:34px;font-weight:700}.muted{color:var(--muted)}.err{color:#b91c1c}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:14px}
.stat{border:1px solid var(--line);border-radius:10px;padding:10px}.stat small{color:var(--muted);display:block}
table{width:100%;border-collapse:collapse;font-size:14px;margin-top:10px}td,th{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:500}
.pill{display:inline-block;padding:2px 8px;border-radius:99px;font-size:12px;background:#ecfdf5;color:var(--good)}
.pill.warn{background:#fffbeb;color:var(--warn)}
</style></head><body>
<header><b>Freight Quote Desk</b><span>LightGBM + XGBoost + CatBoost, market-adjusted</span></header>
<main>
<form class="card" id="f">
  <h2>New quote</h2>
  <label>Pickup</label><input name="pickup" list="cities" required placeholder="e.g. Atlanta">
  <label>Delivery</label><input name="delivery" list="cities" required placeholder="e.g. Dallas">
  <datalist id="cities"></datalist>
  <div class="row"><div><label>Equipment</label><select name="equipment">__EQUIPMENT__</select></div>
  <div><label>Weight (lb)</label><input name="weight" type="number" min="0" max="47500" placeholder="optional"></div></div>
  <div class="row"><div><label>Pickup date</label><input name="date" type="date"></div>
  <div><label>Road miles</label><input name="distance" type="number" min="1" placeholder="auto"></div></div>
  <label>Your sell price (optional)</label><input name="sell" type="number" min="1" placeholder="to see margin">
  <button>Get quote</button>
  <button type="button" class="ghost" id="swap">Swap direction</button>
</form>
<section>
  <div class="card" id="out"><h2>Quote</h2><p class="muted">Fill in a lane to see the price, a likely range and how this lane has moved.</p></div>
  <div class="card" id="hist" style="margin-top:20px;display:none"></div>
</section>
</main>
<script>
const $=s=>document.querySelector(s), f=$('#f'), money=x=>'$'+Number(x).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
f.date.valueAsDate=new Date();
fetch('/api/cities').then(r=>r.json()).then(c=>{$('#cities').innerHTML=c.map(x=>`<option value="${x}">`).join('')});
$('#swap').onclick=()=>{[f.pickup.value,f.delivery.value]=[f.delivery.value,f.pickup.value]};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
f.onsubmit=async e=>{
  e.preventDefault();
  const p=new URLSearchParams();
  for(const k of ['pickup','delivery','equipment','weight','date','distance']) if(f[k].value) p.set(k,f[k].value);
  const r=await fetch('/api/quote?'+p), q=await r.json();
  if(!r.ok){$('#out').innerHTML=`<h2>Quote</h2><p class="err">${esc(q.error)}</p>`;$('#hist').style.display='none';return}
  const sell=+f.sell.value, m=sell?((sell-q.rate)/sell*100):null;
  const b=q.breakdown;
  $('#out').innerHTML=`<h2>${esc(q.pickup)} &rarr; ${esc(q.delivery)} &middot; ${esc(q.equipment)}</h2>
   <div class="big">${money(q.rate)}</div>
   <div class="muted">${money(q.per_mile)}/mile &middot; ${q.distance.toLocaleString()} mi${q.distance_estimated?' (estimated)':''} &middot; ${q.date}</div>
   <div class="stats">
    <div class="stat"><small>Likely range</small>${money(q.low)} &ndash; ${money(q.high)}</div>
    <div class="stat"><small>Market index</small>${q.market_index}<br><small>${esc(q.market_note)}</small></div>
    <div class="stat"><small>Typical error</small>&plusmn;${q.typical_error_pct}%</div>
   </div>
   <table><tr><th>Breakdown</th><th></th></tr>
    <tr><td>Lane rate (neutral market)</td><td>${money(b.lane_rate)}</td></tr>
    <tr><td>Market adjustment</td><td>${b.market_adjustment_pct>0?'+':''}${b.market_adjustment_pct}%</td></tr>
    <tr><td>Recent baseline</td><td>${b.baseline_adjustment_pct>0?'+':''}${b.baseline_adjustment_pct}%</td></tr>
    ${m===null?'':`<tr><td>Margin at ${money(sell)}</td><td><span class="pill ${m<8?'warn':''}">${m.toFixed(1)}% (${money(sell-q.rate)})</span></td></tr>`}
   </table>`;
  const h=await (await fetch(`/api/lane?pickup=${encodeURIComponent(q.pickup)}&delivery=${encodeURIComponent(q.delivery)}`)).json();
  const box=$('#hist'); box.style.display='block';
  box.innerHTML = !h.loads ? `<h2>Lane history</h2><p class="muted">No past loads on this lane; the price comes from route geometry.</p>`
   : `<h2>Lane history &middot; ${h.loads} loads</h2><p class="muted">Median ${money(h.median_rate)} (${money(h.median_per_mile)}/mi), 10&ndash;90%: ${money(h.p10_rate)} &ndash; ${money(h.p90_rate)}</p>
   <table><tr><th>Month</th><th>Loads</th><th>Median rate</th><th>$/mile</th></tr>${h.monthly.map(r=>`<tr><td>${r.month}</td><td>${r.loads}</td><td>${money(r.median_rate)}</td><td>${money(r.median_per_mile)}</td></tr>`).join('')}</table>`;
};
</script></body></html>"""


def clean(value):
    """JSON-safe copy: NaN/inf become null, numpy scalars become Python numbers."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def make_handler(engine: QuoteEngine):
    page = PAGE.replace("__EQUIPMENT__", "".join(f"<option>{e}</option>" for e in EQUIPMENT)).encode()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data) -> None:
            self._send(status, json.dumps(clean(data)).encode(), "application/json")

        def do_GET(self):  # noqa: N802 (http.server API)
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items() if v and v[0] != ""}
            num = lambda k: float(q[k]) if k in q else None
            try:
                if url.path == "/":
                    self._send(200, page, "text/html; charset=utf-8")
                elif url.path == "/api/cities":
                    self._json(200, engine.search_cities(q.get("q", ""), limit=500))
                elif url.path == "/api/quote":
                    quote = engine.quote(q["pickup"], q["delivery"], q.get("equipment", "Dry Van"),
                                         num("weight"), q.get("date"), num("distance"))
                    self._json(200, quote.to_dict())
                elif url.path == "/api/lane":
                    self._json(200, engine.lane_history(q["pickup"], q["delivery"], q.get("equipment")))
                elif url.path == "/api/market":
                    trend = engine.market_trend(int(q.get("days", 30)))
                    self._json(200, {"beta": engine.model.beta,
                                     "days": [{"date": f"{d:%Y-%m-%d}", **r} for d, r in trend.to_dict("index").items()]})
                else:
                    self._json(404, {"error": "not found"})
            except KeyError as exc:
                self._json(400, {"error": f"missing parameter {exc.args[0]}"})
            except ValueError as exc:
                self._json(400, {"error": str(exc)})

        def log_message(self, fmt, *args):  # quieter console
            pass

    return Handler


def serve(engine: QuoteEngine, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    print(f"Quote desk on http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
