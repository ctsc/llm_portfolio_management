"""HTML shell and Study-page prompt injection."""

from __future__ import annotations

import json
from pathlib import Path

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>portstudy</title>
<style>
:root{
  --bg:#f2f4f1; --panel:#ffffff; --panel2:#eef1ed; --line:#dde3dd; --line2:#cfd8d1;
  --ink:#1d2622; --dim:#5f6f66; --faint:#8b9992;
  --green:#177a4c; --green-bg:#e2f2e8; --green-line:#b7dcc6;
  --amber:#a86e08; --amber-bg:#f8ecd4; --red:#b3372f; --red-bg:#f9e4e2;
  --blue:#2b6a8f; --blue-bg:#e2eef4;
  --mono:ui-monospace,"Cascadia Code","Cascadia Mono",Consolas,monospace;
  --sans:system-ui,-apple-system,"Segoe UI",sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--ink);font:14px/1.5 var(--sans);display:flex;min-height:100vh}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}

/* sidebar */
nav{width:196px;flex:0 0 196px;background:#1a2420;color:#cfe0d5;padding:20px 12px;position:sticky;top:0;height:100vh}
nav .brand{font-size:15px;font-weight:700;color:#fff;letter-spacing:.02em;padding:0 10px 18px}
nav .brand small{display:block;font-weight:400;font-size:10px;color:#7d968a;letter-spacing:.14em;text-transform:uppercase;margin-top:2px}
nav a{display:block;color:#a9bfae;text-decoration:none;font-size:13px;padding:8px 10px;border-radius:6px;margin:1px 0}
nav a:hover{background:#243329;color:#e6f2e9}
nav a.on{background:#2c5c46;color:#fff}
nav .foot{position:absolute;bottom:16px;left:12px;right:12px;font-size:10px;color:#6d8277}

/* main */
main{flex:1;padding:26px 32px 80px;max-width:1500px;width:100%}
main.study-on{max-width:1680px}
.topbar{display:flex;align-items:baseline;gap:14px;margin-bottom:6px}
.topbar h1{font-size:19px;font-weight:700}
.topbar .sub{color:var(--faint);font-size:12px}
.topbar .right{margin-left:auto;color:var(--faint);font-size:12px;text-align:right}
.bookbar{display:flex;gap:8px;align-items:center;margin:10px 0 22px;flex-wrap:wrap}
.bookbar .lbl{font-size:11px;color:var(--faint);letter-spacing:.1em;text-transform:uppercase}
.book{background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:4px 14px;font-size:12px;cursor:pointer;color:var(--dim)}
.book.on{background:var(--ink);color:#fff;border-color:var(--ink)}

h2{font-size:11px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--dim);margin:30px 0 12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px}

/* KPI cards */
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-family:var(--mono);font-size:23px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi .l{font-size:11px;color:var(--dim);margin-top:3px;letter-spacing:.04em;text-transform:uppercase}
.kpi .v.good{color:var(--green)} .kpi .v.warn{color:var(--amber)} .kpi .v.bad{color:var(--red)}
.kpi .d{font-size:11px;color:var(--faint);margin-top:2px}

/* tables */
table{width:100%;border-collapse:collapse;font-size:13px}
th{font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--faint);text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:8px 12px;border-bottom:1px solid #edf0ec;vertical-align:middle}
tbody tr{cursor:default}
tbody tr.click{cursor:pointer}
tbody tr.click:hover{background:var(--panel2)}
tr:last-child td{border-bottom:none}
.wrap{overflow-x:auto}

/* pills & tags */
.pill{display:inline-block;min-width:36px;text-align:center;font-family:var(--mono);font-size:10.5px;font-weight:600;padding:2px 7px;border-radius:20px;letter-spacing:.02em}
.p-done{background:var(--green-bg);color:var(--green)}
.p-pending,.p-running{background:var(--blue-bg);color:var(--blue)}
.p-failed{background:var(--red-bg);color:var(--red)}
.p-skip{background:#e6eae6;color:var(--faint)}
.tag{display:inline-block;font-size:10px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;padding:2px 8px;border-radius:20px}
.tag.ok{background:var(--green-bg);color:var(--green)}
.tag.bad{background:var(--red-bg);color:var(--red)}
.tag.info{background:var(--blue-bg);color:var(--blue)}
.tag.q0{background:#e8e4f4;color:#5d4a8a}
.tag.ctrl{background:#eee9df;color:#7a6a3f}
.tag.fallback{background:var(--amber-bg);color:var(--amber)}
.tag.steered{background:var(--green-bg);color:var(--green)}

/* bars */
.bar{height:6px;background:var(--panel2);border-radius:3px;overflow:hidden;min-width:80px;display:inline-block;vertical-align:middle}
.bar i{display:block;height:100%;background:var(--green);border-radius:3px}
.bar i.warn{background:var(--amber)} .bar i.bad{background:var(--red)} .bar i.dim{background:#b9c6bf}
.wbar{height:8px;background:var(--panel2);border-radius:4px;overflow:hidden}
.wbar i{display:block;height:100%;background:linear-gradient(90deg,#2e8f63,#57c98b)}

/* portfolio grid */
.pgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px}
.pcard{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;cursor:pointer;transition:border-color .15s,box-shadow .15s}
.pcard:hover{border-color:var(--green-line);box-shadow:0 2px 10px rgba(23,122,76,.08)}
.pcard.sel{border-color:var(--green);box-shadow:0 0 0 1px var(--green)}
.pcard .nm{font-weight:650;font-size:13.5px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.pcard .row{display:flex;justify-content:space-between;font-size:12px;color:var(--dim);margin-top:5px}
.pcard .row b{color:var(--ink);font-family:var(--mono);font-weight:500}
.pcard .pos{font-size:11px;color:var(--faint);margin-top:8px}

/* detail drawer */
#drawer{position:fixed;top:0;right:0;bottom:0;width:min(680px,92vw);background:var(--panel);border-left:1px solid var(--line);box-shadow:-8px 0 30px rgba(0,0,0,.08);transform:translateX(100%);transition:transform .2s cubic-bezier(.23,1,.32,1);z-index:50;overflow-y:auto;padding:22px 26px}
#drawer.open{transform:none}
#drawer h3{font-size:16px;font-weight:700}
#drawer .close{position:absolute;top:14px;right:18px;background:none;border:none;font-size:20px;color:var(--faint);cursor:pointer}
.holdbar{display:flex;align-items:center;gap:10px;margin:3px 0}
.holdbar .tk{width:64px;font-family:var(--mono);font-size:12.5px;font-weight:600}
.holdbar .nm2{width:110px;font-size:11.5px;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.holdbar .wv{flex:1}
.holdbar .pct{width:56px;text-align:right;font-family:var(--mono);font-size:12px}

/* attention */
.attn{color:var(--amber);font-size:12px;padding:2px 0}
.attn.bad{color:var(--red)}
.empty{color:var(--faint);padding:22px 0;font-size:13px;text-align:center}
.md{white-space:pre-wrap;font-family:var(--mono);font-size:11.5px;color:var(--dim);background:var(--panel2);border-radius:8px;padding:14px;max-height:380px;overflow:auto}
.seclbl{font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--faint);margin:14px 0 6px}
.ops{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.ops .opcard{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:4px 16px}
.ops .drow .v{max-width:62%;text-align:right;word-break:break-word}
@media(max-width:900px){.ops{grid-template-columns:1fr}}
.stchips{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 14px}
.stchip{border:1px solid var(--line);background:var(--panel);color:var(--dim);border-radius:8px;padding:7px 12px;font:inherit;font-size:12.5px;font-weight:600;cursor:pointer}
.stchip:hover{border-color:var(--line2);color:var(--ink)}
.stchip.on{background:#2c5c46;border-color:#2c5c46;color:#fff}
.kpi .d{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.spark{display:flex;align-items:flex-end;gap:3px;height:44px}
.spark i{flex:1;background:var(--green-line);border-radius:2px 2px 0 0;min-height:2px}
.spark i.hi{background:var(--green)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:1000px){.grid2{grid-template-columns:1fr}.pgrid{grid-template-columns:1fr}}
select{background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:5px 10px;font:inherit;font-size:13px}
.statusline{display:inline-flex;align-items:center;gap:7px;font-size:12px;color:var(--dim)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--faint)}
.dot.live{background:var(--green);animation:pulse 1.6s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
@media(prefers-reduced-motion:reduce){.dot.live{animation:none}}

/* motion: entrance on view switch only, refresh stays still */
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes cardIn{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
#view.anim>*{animation:rise .3s cubic-bezier(.23,1,.32,1) both}
#view.anim .pgrid .pcard{animation:cardIn .34s cubic-bezier(.23,1,.32,1) both}
#view.anim .pgrid .pcard:nth-child(3n+2){animation-delay:.45s}
#view.anim .pgrid .pcard:nth-child(3n){animation-delay:.9s}
@media (prefers-reduced-motion:reduce){#view.anim>*,#view.anim .pgrid .pcard{animation:none}}

/* interaction polish */
nav a{transition:background .15s,color .15s,transform .15s}
nav a:active{transform:scale(.98)}
.book{transition:background .15s,color .15s,border-color .15s,transform .12s}
.book:active{transform:scale(.95)}
.pcard{transition:border-color .15s,box-shadow .15s,transform .18s cubic-bezier(.23,1,.32,1)}
.pcard:hover{transform:translateY(-2px)}
.pcard:active{transform:translateY(-1px)}
.pill{transition:transform .12s}

/* drawer backdrop */
#backdrop{position:fixed;inset:0;background:rgba(18,28,23,.3);opacity:0;pointer-events:none;transition:opacity .22s;z-index:40}
#backdrop.on{opacity:1;pointer-events:auto}

/* skeleton loading */
.skel{border-radius:8px;background:linear-gradient(90deg,var(--panel2) 25%,#e2e9e4 50%,var(--panel2) 75%);background-size:200% 100%;animation:skel 1.2s linear infinite}
@keyframes skel{from{background-position:200% 0}to{background-position:-200% 0}}
@media (prefers-reduced-motion:reduce){.skel{animation:none}}

/* pipeline strip */
.pipe{display:flex;align-items:flex-start;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 8px 12px;cursor:pointer;transition:border-color .15s,box-shadow .15s}
.pipe:hover{border-color:var(--green-line);box-shadow:0 2px 10px rgba(23,122,76,.08)}
.pipe .st{flex:1;position:relative;text-align:center;min-width:0}
.pipe .st::before{content:"";position:absolute;top:10px;left:-50%;right:50%;height:2px;background:var(--line)}
.pipe .st:first-child::before{display:none}
.pipe .st.done::before{background:var(--green-line)}
.pipe .st .d2{width:20px;height:20px;border-radius:50%;margin:0 auto;display:flex;align-items:center;justify-content:center;font-family:var(--mono);font-size:9.5px;font-weight:700;background:var(--panel2);color:var(--faint);border:2px solid var(--panel);position:relative;z-index:1}
.pipe .st.done .d2{background:var(--green);color:#fff}
.pipe .st.running .d2{background:var(--blue);color:#fff;animation:pulse 1.4s infinite}
.pipe .st.pending .d2{background:var(--blue-bg);color:var(--blue);border-color:var(--blue-bg)}
.pipe .st.failed .d2{background:var(--red);color:#fff}
.pipe .st .jn{font-family:var(--mono);font-size:10px;font-weight:700;color:var(--ink);margin-top:6px}
.pipe .st .nm{font-size:10px;color:var(--faint);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:0 2px}

/* portfolio account page */
.backbtn{display:inline-flex;align-items:center;gap:6px;background:none;border:none;color:var(--dim);font:inherit;font-size:13px;cursor:pointer;padding:0;margin-bottom:12px;transition:color .15s}
.backbtn:hover{color:var(--green)}
.pfhead{padding:20px 22px}
.pfhead .pfh-top{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.pfhead h2{font-size:20px;font-weight:700}
.pfhead .bigval{font-family:var(--mono);font-size:30px;font-weight:600;font-variant-numeric:tabular-nums}
.pfhead .bigval.good{color:var(--green)} .pfhead .bigval.bad{color:var(--red)}
.eqchart{margin-top:14px}
.eqchart svg{display:block;width:100%;height:230px}
.eqlegend{display:flex;gap:18px;font-size:11.5px;color:var(--dim);margin-top:6px;flex-wrap:wrap}
.eqlegend b{font-family:var(--mono);font-weight:600;color:var(--ink)}
.pfgrid{display:grid;grid-template-columns:1.15fr .85fr;gap:16px;margin-top:16px}
@media(max-width:1100px){.pfgrid{grid-template-columns:1fr}}
.metr{display:flex;flex-direction:column;gap:14px;margin-top:16px}
.metr-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(104px,1fr));gap:10px 14px}
.metr-item{min-width:0;padding:10px 12px;background:var(--panel2);border-radius:8px;border:1px solid transparent}
.metr-item .ml{font-size:10px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--faint);margin-bottom:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.metr-item .mv{font-family:var(--mono);font-size:16px;font-weight:600;font-variant-numeric:tabular-nums;color:var(--ink);line-height:1.2}
.metr-item .mv.good{color:var(--green)} .metr-item .mv.bad{color:var(--red)} .metr-item .mv.warn{color:var(--amber)}
.metr-item.quiet{background:transparent;border-color:var(--line);padding:8px 10px}
.metr-item.quiet .mv{font-size:13.5px;font-weight:500;color:var(--dim)}
.metr-cap{font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--faint);margin:2px 0 -4px}
.drow{display:flex;justify-content:space-between;font-size:12.5px;padding:6px 0;border-bottom:1px solid #edf0ec}
.drow:last-child{border-bottom:none}
.drow .k{color:var(--dim)}
.drow .v{font-family:var(--mono);font-variant-numeric:tabular-nums}
.drow .v.good{color:var(--green)} .drow .v.bad{color:var(--red)}
.pendtag{display:inline-block;font-size:10px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;padding:2px 8px;border-radius:20px;background:var(--blue-bg);color:var(--blue)}

/* Study page */
.study-jump{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 22px;padding:10px 0;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:5}
.study-jump a{font-size:11.5px;color:var(--dim);text-decoration:none;padding:5px 10px;border-radius:6px;border:1px solid var(--line);background:var(--panel)}
.study-jump a:hover{color:var(--ink);border-color:var(--line2)}
.study-hero{padding:4px 0 10px}
.study-hero .eyebrow{font-size:10px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--faint);margin-bottom:10px}
.study-hero h3{font-size:22px;font-weight:700;line-height:1.3;letter-spacing:-.01em;margin:0 0 14px;color:var(--ink);max-width:48rem}
.study-hero p{font-size:15px;line-height:1.7;color:var(--dim);margin:0 0 12px;max-width:54rem}
.study-hero p strong{color:var(--ink);font-weight:600}
.study-meta{display:flex;flex-wrap:wrap;gap:8px 20px;margin-top:14px;font-size:12.5px;color:var(--faint)}
.study-meta b{color:var(--dim);font-weight:600}
.study-sec{margin:40px 0 10px;scroll-margin-top:56px}
.study-sec h2{margin:0 0 8px}
.study-lead{font-size:14.5px;color:var(--dim);line-height:1.65;margin:0 0 16px;max-width:54rem}
.study-prose{font-size:14.5px;color:var(--dim);line-height:1.7;margin:0 0 12px;max-width:54rem}
.study-prose strong{color:var(--ink);font-weight:600}
.study-split{display:grid;grid-template-columns:1fr 1fr;gap:24px 40px;margin:8px 0 4px}
@media(max-width:900px){.study-split{grid-template-columns:1fr}}
.study-col h4{font-size:11px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--faint);margin:0 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.study-col p{font-size:14px;color:var(--dim);line-height:1.65;margin:0 0 10px}
.study-col ul{list-style:none;margin:0;padding:0}
.study-col li{font-size:14px;line-height:1.6;color:var(--dim);padding:8px 0;border-bottom:1px solid #edf0ec}
.study-col li:last-child{border-bottom:none}
.study-col li b{color:var(--ink);font-weight:600;display:inline}
.study-rq{display:grid;gap:0;border-top:1px solid var(--line)}
.study-rq .rq{display:grid;grid-template-columns:42px minmax(0,1fr);gap:18px;padding:20px 0;border-bottom:1px solid var(--line);align-items:start}
.study-rq .rq .id{font-family:var(--mono);font-size:14px;font-weight:700;color:var(--green);padding-top:3px}
.study-rq .rq .q{font-size:16px;font-weight:650;color:var(--ink);line-height:1.4;margin-bottom:10px;max-width:46rem}
.study-rq .rq .a{font-size:14.5px;color:var(--dim);line-height:1.7;max-width:50rem}
.acc{border:1px solid var(--line);border-radius:10px;background:var(--panel);margin:0 0 10px;overflow:hidden}
.acc>summary{list-style:none;cursor:pointer;padding:14px 16px;font-size:14px;font-weight:650;color:var(--ink);display:flex;align-items:center;gap:10px;user-select:none}
.acc>summary::-webkit-details-marker{display:none}
.acc>summary::before{content:"";width:6px;height:6px;border-right:2px solid var(--faint);border-bottom:2px solid var(--faint);transform:rotate(-45deg);flex:0 0 auto;margin-top:-2px;transition:transform .15s cubic-bezier(.23,1,.32,1)}
.acc[open]>summary::before{transform:rotate(45deg);margin-top:2px}
.acc>summary .acc-tag{margin-left:auto;font-size:10px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--faint)}
.acc-body{padding:0 16px 16px;border-top:1px solid #edf0ec}
.acc-body p{font-size:14px;color:var(--dim);line-height:1.65;margin:12px 0 0;max-width:none}
.acc-body p strong{color:var(--ink)}
.acc-body .eq{margin:14px 0;padding:14px 16px;background:var(--panel2);border-radius:8px;overflow-x:auto;font-size:15px;line-height:1.8;text-align:center}
.acc-body .eq .katex-display{margin:0.4em 0}
.symkey{width:100%;border-collapse:collapse;margin:10px 0 4px;font-size:13px}
.symkey th{font-size:10px;letter-spacing:.1em;text-transform:uppercase;color:var(--faint);text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
.symkey td{padding:7px 8px;border-bottom:1px solid #edf0ec;vertical-align:top;color:var(--dim);line-height:1.45}
.symkey td:first-child{font-family:var(--mono);color:var(--ink);white-space:nowrap;width:1%;padding-right:14px}
.prompt-md{white-space:pre-wrap;font-family:var(--mono);font-size:12px;line-height:1.55;color:var(--ink);background:var(--panel2);border-radius:8px;padding:14px;margin-top:12px;max-height:420px;overflow:auto}
.study-note{font-size:14px;color:var(--dim);line-height:1.65;padding:12px 14px;background:var(--panel2);border-radius:8px;margin:14px 0 0}
.study-note b{color:var(--ink)}
@media(max-width:700px){.study-rq .rq{grid-template-columns:1fr;gap:6px}}
</style>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
</head>
<body>
<nav>
  <div class="brand">portstudy<small>live study</small></div>
  <a href="#overview" class="on" data-v="overview">Overview</a>
  <a href="#study" data-v="study">The study</a>
  <a href="#portfolios" data-v="portfolios">Portfolios</a>
  <a href="#models" data-v="models">Models &amp; API</a>
  <a href="#runs" data-v="runs">Runs &amp; jobs</a>
  <div class="foot" id="navfoot"></div>
</nav>
<main>
  <div class="topbar">
    <h1 id="vtitle">Overview</h1>
    <span class="sub" id="datadir"></span>
    <span class="right"><span class="statusline"><span class="dot" id="livedot"></span><span id="livestate"></span></span><br><span id="stamp"></span></span>
  </div>
  <div class="bookbar" id="books"></div>
  <div id="view"><div class="card" style="padding:22px"><div class="skel" style="height:15px;width:32%;margin-bottom:16px"></div><div class="skel" style="height:120px;margin-bottom:12px"></div><div class="skel" style="height:120px;width:70%"></div></div></div>
</main>
<div id="backdrop" onclick="closeDrawer()"></div>
<div id="drawer"><button class="close" onclick="closeDrawer()">&times;</button><div id="drawerbody"></div></div>

<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const JOBS=["J1","J2","J3","J4","J5","J6","J7","J8","J9"];
const JN={J1:"Snapshot",J2:"Baseline",J3:"Batch submit",J4:"Open weights",J5:"Batch collect",J6:"Fallback plan",J7:"Weights",J8:"Replay",J9:"Backup"};
const SL={mvo:"MVO",cvar:"Mean-CVaR",robust:"Robust MVO",resampled:"Resampled",topk:"Top-K",HRP:"HRP",EW:"Equal weight"};
const PL={bare:"bare",placebo:"placebo",skills_1:"Buffett",skills_2:"Munger",skills_3:"Duan",skills_4:"Li Lu",skills_5:"skills_5"};
const STUDY_PROMPT_BODIES=__STUDY_PROMPTS__;
let DATA=null, BOOK=null, VIEW="overview", LASTVIEW=null, PF_NAME=null;
{const hv=location.hash.slice(1);if(hv.startsWith("pf/")){VIEW="pf";PF_NAME=decodeURIComponent(hv.slice(3))}else if(["overview","study","portfolios","models","runs"].includes(hv))VIEW=hv}

function pill(st){
  const cls={done:"p-done",pending:"p-pending",running:"p-running",failed:"p-failed"}[st]||"p-skip";
  const lbl={done:"done",pending:"wait",running:"run",failed:"FAIL"}[st]||st||"-";
  return `<span class="pill ${cls}">${lbl}</span>`;
}
const usd=x=>x==null?"-":"$"+(+x).toFixed(x<1?4:2);
const pct=x=>x==null?"-":(100*x).toFixed(1)+"%";
const sgn=x=>(x>0?"+":"")+(x*100).toFixed(2)+"%";
const clsNum=x=>x>0?"good":x<0?"bad":"";

function parsePF(name){
  const p=name.split("__"); let strat=p[0],model=null,prompt=null,kind="steered",conf=false;
  if(strat==="HRP"||strat==="EW"){kind="control";}
  else if(p[1]==="Q0"){kind="q0";}
  else{model=p[1];prompt=p.slice(2).join("__");if(model==="CONF"){conf=true;model=p[2];prompt=p.slice(3).join("__");}}
  return {strat,model,prompt,kind,conf,name};
}
function pfLabel(name){
  const p=parsePF(name);
  const s=SL[p.strat]||p.strat;
  if(p.kind==="control")return s;
  if(p.kind==="q0")return s+" Q0";
  const m=p.model==="Q0"?"Q0":p.model;
  const pr=p.prompt?(PL[p.prompt]||p.prompt):"";
  return s+(p.conf?" (conf)":"")+(m?" · "+m:"")+(pr?" · "+pr:"");
}
function pfTag(name){
  const p=parsePF(name);
  if(p.kind==="q0")return '<span class="tag q0">Q0</span>';
  if(p.kind==="control")return '<span class="tag ctrl">control</span>';
  if(p.conf)return '<span class="tag fallback">conf-only</span>';
  return '<span class="tag steered">steered</span>';
}

async function api(path){const r=await fetch(path);return r.json()}

const WCUT={};
function wl(w){const c=WCUT[w];if(!c)return w;const[y,m,dd]=c.split("-").map(Number);return new Date(y,m-1,dd).toLocaleDateString("en-US",{month:"short",day:"numeric",year:"numeric"})}
async function load(){
  const books=await api("/api/books");
  if(!BOOK&&books.length)BOOK=books[books.length-1].name;
  const d=await api("/api/data?book="+encodeURIComponent(BOOK||""));
  DATA=d;
  Object.keys(WCUT).forEach(k=>delete WCUT[k]);
  (d.weeks||[]).forEach(w=>{if(w.cutoff)WCUT[w.week_id]=w.cutoff});
  renderBooks(books);
  $("datadir").textContent=d.book;
  $("stamp").textContent="updated "+d.generated;
  const act=d.active||[];
  const live=d.live||act.some(a=>a.state==="pending");
  $("livedot").className="dot"+(live?" live":"");
  $("livestate").textContent=act.length?(d.live?"running: ":"waiting: ")+act.map(a=>a.job.split(" ")[0]).join(", "):"idle";
  $("navfoot").textContent=d.data_dir;
  render();
}
function renderBooks(books){
  $("books").style.display=books.length>1?"flex":"none";
  $("books").innerHTML=`<span class="lbl">book</span>`+books.map(b=>
    `<span class="book${b.name===BOOK?" on":""}" onclick="setBook('${esc(b.name)}')">${esc(b.name)}</span>`).join("");
}
function setBook(n){BOOK=n;PF_DATA=null;ACCT=null;SEL=null;PF_NAME=null;load()}

function go(v){VIEW=v;PF_NAME=null;location.hash=v;render()}
function goPF(name){PF_NAME=name;VIEW="pf";location.hash="pf/"+encodeURIComponent(name);render()}
function goWeek(w){VIEW="runs";PF_NAME=null;location.hash="runs";render();openWeek(w)}
function render(){
  const changed=VIEW!==LASTVIEW;LASTVIEW=VIEW;
  $("view").classList.toggle("anim",changed);
  document.querySelector("main").classList.toggle("study-on",VIEW==="study");
  document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("on",a.dataset.v===VIEW));
  $("vtitle").textContent={overview:"Overview",study:"The study",portfolios:"Portfolios",models:"Models & API",runs:"Runs & jobs",pf:PF_NAME?pfLabel(PF_NAME):"Portfolio"}[VIEW]||"Overview";
  ({overview:vOverview,study:vStudy,portfolios:vPortfolios,models:vModels,runs:vRuns,pf:vPF}[VIEW]||vOverview)();
  if(VIEW==="study")setTimeout(renderStudyMath,30);
}
function renderStudyMath(){
  if(typeof renderMathInElement!=="function"){setTimeout(renderStudyMath,60);return}
  renderMathInElement($("view"),{delimiters:[{left:"$$",right:"$$",display:true},{left:"\\(",right:"\\)",display:false}],throwOnError:false});
}
function acc(title,body,open){
  return `<details class="acc"${open?" open":""}><summary>${title}</summary><div class="acc-body">${body}</div></details>`;
}
function symKey(rows){
  return `<table class="symkey"><thead><tr><th>symbol</th><th>meaning</th></tr></thead><tbody>${rows.map(([s,m])=>`<tr><td>\\(${s}\\)</td><td>${m}</td></tr>`).join("")}</tbody></table>`;
}
function eqBlock(tex){return `<div class="eq">$$${tex}$$</div>`}

/* ---------- The study (MS project brief) ---------- */
const STUDY_QS=[
 ["1","Do the LLM's stock ratings beat my quant baseline at ranking names?","I compare how well the model's ratings line up with next-week returns against how well my baseline score does, on the same stocks the same week. I also check a residual version that nets out momentum, size, volatility, beta, sector, and a few factor loadings, so I'm not just rediscovering the baseline."],
 ["2","When I feed those ratings into a strategy, does the portfolio actually do better?","For every strategy I run two books: one with the LLM views, and a Q0 twin that uses only the baseline. The gap between them (active return, tracking error, information ratio) is what I care about. I also look at whether the Black-Litterman tilt itself ranks stocks better than Q0's tilt."],
 ["3","Do the specialized skills prompts help more than a bare prompt or a placebo?","I run the same models with bare instructions, with a long placebo that looks like a skills file but says nothing useful, and with four real skills lenses. If skills only beat bare because they're longer, the placebo should look the same. If skills are real content, they should beat both."],
 ["4","Which strategies benefit from LLM views, and which ones don't?","I rank the five strategies by how much active return they pick up vs their Q0 twin, and I look at rough splits (up vs down weeks, high vs low vol, earnings weeks). This is exploratory: I'm trying to see the pattern, not claim a single winner yet."],
 ["5","How much of what I see is just market luck?","I check whether the active returns still look interesting after accounting for common market factors (Fama-French five plus momentum), and I keep the placebo in the mix so \"any long prompt helped\" doesn't get mistaken for skill."]
];
const STUDY_JOBS_DETAIL=[
 ["J1","Snapshot","I freeze everything the rest of the week is allowed to see.",
  "<p><strong>What it runs.</strong> I pull the 100-stock universe, about a year of daily prices, that week's news up to Friday 4pm ET, reference data (name, sector, market cap), the risk-free rate, and earnings dates. I run data checks for missing days, stale or bad prices, extreme moves, short history, and delistings.</p><p><strong>Why.</strong> Every later job has to work from the same frozen snapshot. If news or prices could keep changing after the cutoff, the ratings would be looking into the future.</p><p><strong>How.</strong> Only provider-originated price rows enter the append-only raw ledger. Checks either forward-fill for the models or drop the stock for the week, depending on the rule. The snapshot is what J2, the LLM calls, and J7 all read.</p>"],
 ["J2","Baseline","I build the non-LLM view of the week: scores, covariance, and the equilibrium prior.",
  "<p><strong>What it runs.</strong> Momentum features, Kronos forecasts (20 five-day price paths per stock on the GPU), the baseline score and forecast spread, Ledoit-Wolf covariance, and the market-cap prior.</p><p><strong>Why.</strong> This is the quant floor every LLM view gets compared against, and the risk model every strategy shares.</p><p><strong>How.</strong> Kronos runs in batches sized for the desktop GPU. If Kronos fails for the week, I fall back to momentum-only for that week and flag it. J4 does not wait on J2; J7 does.</p>"],
 ["J3","Batch submit","I send the hosted-model rating jobs.",
  "<p><strong>What it runs.</strong> One API call per stock per prompt type for Claude and GPT through their batch APIs.</p><p><strong>Why.</strong> Hosted models are cheaper and more reliable asynchronously; I don't block the weekend pipeline waiting on interactive responses.</p><p><strong>How.</strong> Prompts are assembled from the shared prefix (base instructions plus skills or placebo) plus the stock's ticker, name, sector, and news. Temperature is 0. I record request IDs so J5 can collect them.</p>"],
 ["J4","Open weights","I run the gateway / local open-weight models.",
  "<p><strong>What it runs.</strong> Gemma and MiniMax (and any other open-weight models in the book) through ARCTIC's LiteLLM gateway or the local GPU path.</p><p><strong>Why.</strong> Part of the project is comparing hosted APIs with open-weight models under the same prompts and portfolio stack.</p><p><strong>How.</strong> One worker pool per model with its own concurrency, response cache, retries, and a cost guard. J4 does not wait for J2 to finish.</p>"],
 ["J5","Batch collect","I wait until every hosted batch rating is back.",
  "<p><strong>What it runs.</strong> Polling of the batch APIs until each submitted job returns a JSON rating (or fails).</p><p><strong>Why.</strong> J6 and J7 need a complete source record before I can decide fallbacks or lock weights.</p><p><strong>How.</strong> I store validity, tokens, cost headers, and the low / likely / high fields. Incomplete sources are visible to J6's deadline rule.</p>"],
 ["J6","Fallback plan","I decide which sources are healthy enough to steer portfolios this week.",
  "<p><strong>What it runs.</strong> Schema validation on every source. Invalid rate above 15%, or unfinished 30 minutes before the Monday lock, marks that source failed for the week.</p><p><strong>Why.</strong> A half-broken source should not silently invent views. I'd rather that source trade its Q0 weights than pollute the week.</p><p><strong>How.</strong> The fallback plan is written to disk. J7 reads it and, for failed sources, uses baseline-only views for every strategy on that source.</p>"],
 ["J7","Weights","I turn views into locked portfolio weights for Monday.",
  "<p><strong>What it runs.</strong> Residualization of LLM scores, Black-Litterman, every enabled strategy for every healthy source, each strategy's Q0, Robust/Resampled conf-only controls, and HRP / equal weight. Then <code>locked.json</code>.</p><p><strong>Why.</strong> This is the decision step. After lock, the books are fixed; later prices only evaluate them.</p><p><strong>How.</strong> J7 waits for J2, for open-weight completion (or failure marks), and for J6. Weights are long-only, sum to 1, 5% cap. Lock deadline is Monday 9am ET.</p>"],
 ["J8","Replay","I evaluate last week's lock at real prices.",
  "<p><strong>What it runs.</strong> Monday-open fills from the ledger, daily marks through the week, trading costs, stops / take-profits, corporate actions, and rank IC for each source.</p><p><strong>Why.</strong> Decisions were made before these prices existed. Replay is how I get honest P&amp;L and ranking skill without lookahead.</p><p><strong>How.</strong> J8 runs the following weekend as catch-up, once the trading week is complete. It never uses this week's newly locked weights to fill \"this\" Monday; those wait for the next J8.</p>"],
 ["J9","Backup","I archive the week's artifacts.",
  "<p><strong>What it runs.</strong> A dated zip of the data directory and a hash check.</p><p><strong>Why.</strong> The live book has to be recoverable and auditable for the rest of the project.</p><p><strong>How.</strong> Backup runs after replay. Optional rsync to a second location can be configured.</p>"]
];
const STUDY_PROMPTS_META=[
 ["bare","Control","Plain rating task","The model only gets the shared rating instructions and that week's news. No skills lens on top. This is the no-skills floor I compare every skills file against."],
 ["placebo","Control","Length without content","A long harbor-city reading passage, length-matched to a skills file, with no investing advice. If a long prompt helps just because it's long, placebo should look like skills."],
 ["skills_1","Skills","Buffett / economic moat","Read the week's news as a business owner would: is the competitive position getting stronger or weaker? Demand, pricing power, moat threats, and whether the news is durable or one-off."],
 ["skills_2","Skills","Munger / inversion","Start from failure. List the ways this stock underperforms next week (guidance misses, event risk, second-order effects, incentives, crowded trades), then rate from that inverted view."],
 ["skills_3","Skills","Duan Yongping / customer value","Ask whether the news is real evidence about the product customers pay for: adoption, recurring revenue, word-of-mouth, pricing power, and whether you can still say in one sentence what the company sells."],
 ["skills_4","Skills","Li Lu / capital allocation","Focus on who is allocating capital and whether the trend looks durable: dividends, buybacks, debt actions, judgment under pressure, insider alignment, compounding shifts vs fads."]
];
const STUDY_STRATS_DETAIL=[
["MVO","Mean-variance optimization","<p><strong>What it is.</strong> Classic Markowitz on the Black-Litterman posterior: maximize expected return minus a variance penalty, long-only, 5% cap.</p>"+eqBlock("\\max_w\\; w^\\top \\mu_{BL} - \\tfrac{\\delta}{2} w^\\top \\Sigma w")+symKey([["\\mu_{BL}","posterior mean of expected returns"],["\\Sigma","asset covariance (weekly)"],["\\delta","risk aversion (2.5)"],["w","portfolio weights"]])+"<p><strong>How LLM views affect it.</strong> MVO only cares about the posterior mean tilt. Because I center the LLM view on the Q0 posterior, a rating of 0 leaves MVO identical to Q0. Directional ratings move weights; confidence alone does not. In practice the weekly tilts are small, so MVO moves, but not dramatically, unless the LLM ranks are strong.</p>"],
["Mean-CVaR","Mean / conditional value-at-risk","<p><strong>What it is.</strong> Rockafellar-Uryasev optimization on 10,000 return scenarios drawn from the posterior. It trades off expected return against expected loss in the worst 5% of scenarios (\\(\\beta = 0.95\\)). My calibrated risk weight is \\(\\lambda = 0.1\\).</p>"+eqBlock("r_s = \\mu_{BL} + \\mathrm{chol}(\\Sigma + M) z_s,\\quad s=1\\ldots 10000")+eqBlock("\\max_w\\; w^\\top \\mu_{BL} - \\lambda \\Big[\\zeta + \\tfrac{1}{(1-\\beta)S}\\sum_s u_s\\Big]\\quad u_s \\ge -r_s^\\top w - \\zeta,\\; u_s \\ge 0")+symKey([["M","posterior covariance of the mean"],["z_s","shared standard-normal draws"],["\\lambda","tail-risk weight (0.1)"],["\\zeta","VaR auxiliary variable"],["u_s","excess loss in scenario s"]])+"<p><strong>How LLM views affect it.</strong> CVaR feels both the mean tilt and the posterior uncertainty through the scenario cloud. The tail term can dominate the small weekly view tilts, so view_shift is often modest: the book sits closer to a risk-aware allocation and only edges when the LLM signal is clear. That muted response is a property of the objective, not a bug, and it's part of what I'm measuring across strategies.</p>"],
["Robust MVO","Worst-case mean-variance","<p><strong>What it is.</strong> MVO with an extra penalty on uncertainty in the posterior mean: the worst case inside a one-standard-deviation ellipsoid of \\(\\mu\\) (\\(\\kappa = 1\\)).</p>"+eqBlock("\\max_w\\; w^\\top \\mu_{BL} - \\kappa \\|\\mathrm{chol}(M)^\\top w\\|_2 - \\tfrac{\\delta}{2} w^\\top \\Sigma w")+symKey([["\\kappa","ellipsoid radius (1.0)"],["M","uncertainty of the posterior mean"],["\\mathrm{chol}(M)","Cholesky factor of M"]])+"<p><strong>How LLM views affect it.</strong> Robust MVO reacts to direction <em>and</em> confidence. A tight rating range shrinks \\(\\Omega_L\\), shrinks \\(M\\), and can change weights even when the rating is 0. That's why I run conf-only controls for Robust: same uncertainty, no directional tilt. Building this taught me that \\\"the LLM was sure\\\" and \\\"the LLM was bullish\\\" are different channels for this strategy.</p>"],
["Resampled MVO","Averaged MVO under mean uncertainty","<p><strong>What it is.</strong> Draw 200 noisy posterior means from \\(M\\), solve MVO on each, and average the successful weight vectors. It is Michaud-style resampling of estimation error in the mean.</p>"+eqBlock("\\mu_d = \\mu_{BL} + \\mathrm{chol}(M) z_d,\\quad d=1\\ldots 200\\qquad w = \\tfrac{1}{D}\\sum_d \\mathrm{MVO}(\\mu_d)")+symKey([["z_d","shared standard-normal draws"],["D","number of successful draws (target 200)"]])+"<p><strong>How LLM views affect it.</strong> Like Robust, Resampled feels confidence through \\(M\\). Narrower LLM ranges tighten the cloud of \\(\\mu_d\\) and change the average portfolio even without a directional rating. Conf-only exists here for the same reason. When views are wide and weak, Resampled stays closer to a diversified average; when views are sharp, the average concentrates more like steered MVO.</p>"],
["Top-K","Equal-weight the top posterior names","<p><strong>What it is.</strong> Rank stocks by \\(\\mu_{BL}\\), take the top 20 (ties broken by ticker), and hold them at equal weight.</p>"+eqBlock("\\mathcal{T} = \\operatorname{top}_{20}(\\mu_{BL}),\\qquad w_i = \\tfrac{1}{20}\\ \\text{for}\\ i\\in\\mathcal{T},\\ \\ 0\\ \\text{otherwise}")+symKey([["\\mathcal{T}","selected ticker set"],["\\mu_{BL}","posterior mean used for ranking"]])+"<p><strong>How LLM views affect it.</strong> Top-K only moves when a name crosses the top-20 boundary. Because \\(\\mu_{BL}\\) still includes the market-cap prior, high-prior names tend to sit in the book every week; the LLM shows up at the edge of the cut. Rating 0 again collapses to Q0 under my centering. Turnover can look jumpy even when active return is small.</p>"],
["HRP","Hierarchical risk parity (control)","<p><strong>What it is.</strong> A forecast-free risk budget: correlation distance, single linkage clustering, recursive bisection, then the 5% cap. It never reads \\(\\mu_{BL}\\) or LLM views.</p><p><strong>How LLM views affect it.</strong> They don't. HRP is a floor for \\\"do any views help at all?\\\" If steered books can't beat HRP after costs, the LLM path isn't earning its complexity that week.</p>"],
["Equal weight","1/N (control)","<p><strong>What it is.</strong> \\(w_i = 1/N\\) on the week's investable universe, then the same 5% cap cleanup if needed.</p><p><strong>How LLM views affect it.</strong> They don't. Equal weight is the simplest no-view benchmark beside HRP.</p>"]
];
function vStudy(){
  const jump=(id,label)=>`<a href="#${id}" onclick="event.preventDefault();document.getElementById('${id}').scrollIntoView({behavior:'smooth',block:'start'})">${label}</a>`;
  const promptAcc=STUDY_PROMPTS_META.map(([id,role,lens,sum])=>{
    const body=(STUDY_PROMPT_BODIES&&STUDY_PROMPT_BODIES[id])||"(prompt file not loaded)";
    return acc(`${esc(id)} <span style="color:var(--faint);font-weight:500">· ${esc(lens)}</span><span class="acc-tag">${esc(role)}</span>`,
      `<p>${esc(sum)}</p><div class="prompt-md">${esc(body)}</div><p style="font-size:12.5px;color:var(--faint)">This is the shared prefix the model sees. The stock block (ticker, name, sector, news, "respond with JSON") is appended at call time.</p>`,false);
  }).join("");
  const jobAcc=STUDY_JOBS_DETAIL.map(([j,n,one,html])=>acc(`<span style="font-family:var(--mono);color:var(--green);margin-right:8px">${j}</span>${esc(n)}<span class="acc-tag">job</span>`,`<p>${esc(one)}</p>${html}`,false)).join("");
  const stratAcc=STUDY_STRATS_DETAIL.map(([name,sub,html])=>acc(`${esc(name)} <span style="color:var(--faint);font-weight:500">· ${esc(sub)}</span>`,html,false)).join("");
  $("view").innerHTML=`
  <div class="study-jump">
    ${jump("s-rq","My questions")}${jump("s-design","What I keep fixed")}${jump("s-week","How a week runs")}${jump("s-method","How a rating becomes a trade")}${jump("s-prompts","What I ask the models")}${jump("s-strats","Strategies")}${jump("s-id","How I check myself")}${jump("s-eval","How I measure")}${jump("s-data","Data")}
  </div>

  <div class="study-hero">
    <div class="eyebrow">Georgia State University · MS Computer Science project · Carter Tierney · advisor Dr. Parag Tamhankar</div>
    <h3>I'm testing whether specialized LLM skills can improve fixed quant portfolio strategies, and which strategies they help or hurt.</h3>
    <p>This is my MS project. Each week I ask language models to rate 100 large US stocks from that week's news. Those ratings become Black-Litterman views that steer five portfolio methods I keep fixed. I run the same week two ways for each strategy: once with the LLM views, and once with only my quant baseline (the Q0 twin). The gap between those two books is the heart of the project.</p>
    <p>I built it as a live weekly system on my desktop (WSL2 and a local GPU), not as a historical backtest. Models may already have seen old news and prices, so I only evaluate them on weeks that unfold after the ratings are locked. Live trading in the simulator started the week of November 27, 2026. The only network calls are the LLM requests themselves.</p>
    <div class="study-meta"><span><b>Main comparison</b> LLM-steered book vs Q0 twin</span><span><b>Live start</b> week of Nov 27, 2026</span><span><b>Universe</b> 100 S&amp;P 500 names</span></div>
  </div>

  <div class="study-sec" id="s-rq">
    <h2>My questions</h2>
    <p class="study-lead">These are the questions I'm trying to answer. Under each one is how I'm looking at it.</p>
    <div class="study-rq">
      ${STUDY_QS.map(([id,q,a])=>`<div class="rq"><div class="id">${esc(id)}</div><div><div class="q">${esc(q)}</div><div class="a">${esc(a)}</div></div></div>`).join("")}
    </div>
  </div>

  <div class="study-sec" id="s-design">
    <h2>What I keep fixed vs what I let change</h2>
    <p class="study-lead">The point of the design is simple: when two books differ, I want to know why. So I freeze the market week, the risk model, the trading rules, and the random seeds, and I only change the views or the strategy objective.</p>
    <div class="study-split">
      <div class="study-col">
        <h4>Held the same every week</h4>
        <p>These pieces are the floor. They don't get to explain an LLM effect, because every book sees them.</p>
        <ul>
          <li><b>Universe and clock.</b> The same 100 sector-balanced S&amp;P 500 names. News and prices cut off Friday at 4pm ET. Weights lock by Monday 9am ET.</li>
          <li><b>Quant baseline.</b> Momentum plus Kronos forecasts, always combined the same way, with view strength fixed at 0.02 so a short noisy IC history can't silently turn a view off.</li>
          <li><b>Risk and Black-Litterman.</b> Ledoit-Wolf covariance, the same equilibrium prior, the same absolute-view stack. Strategies share one posterior per source; they don't get private LLM signals.</li>
          <li><b>Trading rules.</b> Long-only, weights sum to 1, 5% max position, 10 bp costs, stop at −8% and take-profit at +15% of average cost.</li>
          <li><b>Shared randomness.</b> CVaR scenarios and Resampled draws use the same seeds across sources inside a week, so books differ through views, not lucky Monte Carlo noise.</li>
        </ul>
      </div>
      <div class="study-col">
        <h4>Allowed to differ</h4>
        <p>These are the knobs I'm actually studying.</p>
        <ul>
          <li><b>Which model wrote the ratings</b> (hosted APIs and open-weight models in the book).</li>
          <li><b>Which prompt</b> the model saw: bare, placebo, or one of four skills lenses.</li>
          <li><b>Which strategy</b> consumed the posterior: MVO, Mean-CVaR, Robust, Resampled, or Top-K.</li>
          <li><b>Which view path</b> that strategy used: LLM-steered, Q0 (baseline only), or conf-only on Robust and Resampled.</li>
          <li><b>Forecast-free floors</b> HRP and equal weight, which never read views at all.</li>
        </ul>
      </div>
    </div>
    ${acc("Source vs portfolio (the distinction I keep straight)",
      `<p>A <strong>source</strong> is one model with one prompt for one week. Ranking skill (did the ratings order stocks well?) lives on the source.</p>
       <p>A <strong>portfolio</strong> is one strategy run on one source's views, or on Q0, or as a no-forecast control. Returns, turnover, and trading costs live on the portfolio.</p>
       <p>Question 1 is about sources. Question 2 is about portfolios. Mixing those two is how it's easy to talk past yourself.</p>`,false)}
  </div>

  <div class="study-sec" id="s-week">
    <h2>How a week runs</h2>
    <p class="study-prose">Friday at 4pm ET I freeze news and prices for the week. Over the weekend I build the baseline, collect LLM ratings, solve every portfolio, and lock weights before Monday's open. I don't fill those weights until the <em>following</em> weekend's replay, once that Monday-to-Monday stretch has real prices. Decisions are always made before the prices they get scored on.</p>
    <p class="study-lead">Open a job for what it runs, why it's there, and how it works.</p>
    ${jobAcc}
  </div>

  <div class="study-sec" id="s-method">
    <h2>How a rating becomes a trade</h2>
    <p class="study-lead">End-to-end path from an LLM JSON rating to fills in the simulated book. Strategy-specific behavior is in the Strategies section below.</p>
    ${acc("1 · Quant baseline score","<p>I turn prices into a non-LLM score per stock. Momentum features are rank-averaged into \\(m\\). Kronos samples 20 five-day paths; their mean return is \\(k\\) and their spread is \\(s\\).</p>"+eqBlock("M_{12\\text{-}1} = \\frac{P_{t-21}}{P_{t-252}} - 1,\\quad M_3 = \\frac{P_t}{P_{t-63}} - 1,\\quad R_1 = -\\Big(\\frac{P_t}{P_{t-21}} - 1\\Big)")+eqBlock("u(x) = \\frac{\\mathrm{rank}(x)}{N},\\quad b = 0.5\\,u(m) + 0.5\\,u(k),\\quad z_b = \\frac{b - \\overline{b}}{\\mathrm{sd}(b)}")+symKey([["P_t","price at the cutoff"],["m","combined momentum feature"],["k","Kronos mean 5-day return"],["s","Kronos path spread"],["b","baseline score"],["z_b","standardized baseline score"],["N","number of investable stocks that week"]]),false)+acc("2 · Risk model and equilibrium prior","<p>I estimate a Ledoit-Wolf covariance on about a year of daily returns and scale it to weekly. The Black-Litterman prior is the market-cap equilibrium portfolio.</p>"+eqBlock("\\Sigma_{\\mathrm{daily}} = (1-\\alpha)S + \\alpha \\tfrac{\\mathrm{tr}(S)}{N} I,\\qquad \\Sigma = 5\\,\\Sigma_{\\mathrm{daily}}")+eqBlock("\\pi = \\delta \\Sigma w_{\\mathrm{mkt}},\\qquad \\delta = 2.5")+symKey([["S","sample covariance of daily returns"],["\\alpha","Ledoit-Wolf shrinkage intensity"],["\\Sigma","weekly asset covariance"],["\\pi","equilibrium expected-return prior"],["w_{\\mathrm{mkt}}","market-cap weights"],["\\delta","risk aversion"]]),false)+acc("3 · LLM rating → residual signal and confidence","<p>The model returns integers \\(\\mathrm{low}, \\mathrm{likely}, \\mathrm{high} \\in [-5,5]\\) with \\(\\mathrm{low} \\le \\mathrm{likely} \\le \\mathrm{high}\\). I residualize \\(\\mathrm{likely}\\) on \\(z_b\\) so the LLM view is what the model adds beyond the baseline. The width sets confidence.</p>"+eqBlock("\\mathrm{likely} = a + c\\, z_b + e,\\qquad z_L = \\mathrm{standardize}(e)")+eqBlock("w_i = \\mathrm{high}_i - \\mathrm{low}_i,\\qquad c_i = \\mathrm{clip}\\big(1 - \\tfrac{w_i}{10},\\ 0.1,\\ 1\\big)")+symKey([["z_L","residual LLM signal"],["w_i","rating width (uncertainty)"],["c_i","confidence mapped from width"],["a, c","regression intercept and slope on z_b"],["e","residual"]]),false)+acc("4 · Build the Black-Litterman views","<p>Both views are absolute views on every name (\\(P = I\\)). The LLM view is centered on that week's Q0 posterior mean, so a rating of 0 does not invent a directional tilt. View strength is fixed at 0.02.</p>"+eqBlock("q_b = \\pi + \\mathrm{IC}_b\\, \\sigma \\odot z_b,\\qquad \\Omega_{b,ii} = \\tau \\Sigma_{ii}\\, \\mathrm{clip}\\big(\\tfrac{s_i}{\\mathrm{median}(s)}, 0.25, 4\\big)")+eqBlock("q_L = \\mu_{Q0} + \\mathrm{IC}_L\\, \\sigma \\odot z_L,\\qquad \\Omega_{L,ii} = \\tau \\Sigma_{ii} / c_i")+eqBlock("\\mathrm{IC}_b = \\mathrm{IC}_L = 0.02,\\qquad \\tau = 0.05")+symKey([["q_b","baseline view vector"],["q_L","LLM view vector"],["\\Omega_b","baseline view uncertainty"],["\\Omega_L","LLM view uncertainty"],["\\sigma","vector of asset volatilities (\\(\\sqrt{\\mathrm{diag}(\\Sigma)}\\))"],["\\mu_{Q0}","Q0 posterior mean for the week"],["\\tau","prior uncertainty scalar"]]),false)+acc("5 · Black-Litterman posterior (one solve per source)","<p>I stack the baseline and LLM views and solve once per source. Every strategy on that source reads the same \\(\\mu_{BL}\\) and \\(M\\).</p>"+eqBlock("P = \\begin{bmatrix} I \\\\ I \\end{bmatrix},\\quad \\Omega = \\mathrm{diag}(\\Omega_b, \\Omega_L),\\quad q = \\begin{bmatrix} q_b \\\\ q_L \\end{bmatrix}")+eqBlock("A = (\\tau \\Sigma)^{-1} + P^\\top \\Omega^{-1} P")+eqBlock("\\mu_{BL} = A^{-1}\\big[(\\tau \\Sigma)^{-1} \\pi + P^\\top \\Omega^{-1} q\\big],\\qquad M = A^{-1}")+"<p>Q0 uses only the baseline view: \\(P = I\\), \\(q = q_b\\), \\(\\Omega = \\Omega_b\\). If a source has no valid LLM view, I drop the LLM rows and that source's steered books become their Q0 weights.</p>"+symKey([["\\mu_{BL}","posterior mean of expected returns"],["M","posterior covariance of the mean"],["A","BL precision matrix"],["P","pick matrix (absolute views)"]]),false)+acc("6 · Strategy solve → locked weights","<p>Each strategy turns \\(\\mu_{BL}\\) (and, where relevant, \\(M\\) and \\(\\Sigma\\)) into a weight vector under the same constraints:</p>"+eqBlock("\\sum_i w_i = 1,\\qquad 0 \\le w_i \\le 0.05")+"<p>I record \\(\\mathrm{view\\_shift} = \\tfrac{1}{2}\\sum_i |w_i - w_{Q0,i}|\\) so I can see whether a strategy actually moved. Weights lock into <code>locked.json</code> before Monday 9am ET. The objective for each strategy is in the Strategies section.</p>",false)+acc("7 · Simulator: fills, marks, costs, stops","<p>The next weekend's replay fills the locked targets at Monday's open using the append-only price ledger, then marks the book daily through the week.</p>"+eqBlock("\\mathrm{cost} = 0.001 \\sum_i |\\mathrm{trade\\_value}_i|")+eqBlock("\\text{sell next open if } P^{\\mathrm{close}} \\le 0.92\\,\\overline{P}_{\\mathrm{cost}} \\ \\text{or}\\ P^{\\mathrm{close}} \\ge 1.15\\,\\overline{P}_{\\mathrm{cost}}")+"<p>Dividends and splits come from the corporate-actions feed. Rank IC for a source is the Spearman correlation between Friday's \\(\\mathrm{likely}\\) ratings and the Monday-open to next-Monday-open return.</p>"+symKey([["\\overline{P}_{\\mathrm{cost}}","average cost basis of the position"],["\\mathrm{trade\\_value}_i","signed notional traded in name i"]]),false)+acc("Full formula sheet","<p>Every equation the project uses, in one place.</p>"+eqBlock("b = 0.5\\,u(m)+0.5\\,u(k),\\quad z_b=\\mathrm{std}(b),\\quad z_L=\\mathrm{std}(e),\\quad e=\\mathrm{likely}-\\widehat{\\mathrm{likely}}(z_b)")+eqBlock("\\Sigma=5\\,\\Sigma_{\\mathrm{daily}}^{\\mathrm{LW}},\\quad \\pi=\\delta\\Sigma w_{\\mathrm{mkt}}")+eqBlock("q_b=\\pi+\\mathrm{IC}_b\\sigma\\odot z_b,\\quad q_L=\\mu_{Q0}+\\mathrm{IC}_L\\sigma\\odot z_L")+eqBlock("\\Omega_{b,ii}=\\tau\\Sigma_{ii}\\,\\mathrm{clip}(s_i/\\mathrm{median}(s),0.25,4),\\quad \\Omega_{L,ii}=\\tau\\Sigma_{ii}/c_i")+eqBlock("\\mu_{BL}=A^{-1}[(\\tau\\Sigma)^{-1}\\pi+P^\\top\\Omega^{-1}q],\\quad M=A^{-1}")+eqBlock("\\mathbf{MVO:}\\ \\max\\ w^\\top\\mu_{BL}-\\tfrac{\\delta}{2}w^\\top\\Sigma w")+eqBlock("\\mathbf{CVaR:}\\ \\max\\ w^\\top\\mu_{BL}-\\lambda\\big[\\zeta+\\tfrac{1}{(1-\\beta)S}\\sum u_s\\big]")+eqBlock("\\mathbf{Robust:}\\ \\max\\ w^\\top\\mu_{BL}-\\kappa\\|\\mathrm{chol}(M)^\\top w\\|_2-\\tfrac{\\delta}{2}w^\\top\\Sigma w")+eqBlock("\\mathbf{Resampled:}\\ w=\\mathrm{mean}_d\\,\\mathrm{MVO}(\\mu_{BL}+\\mathrm{chol}(M)z_d)")+eqBlock("\\mathbf{Top\\text{-}K:}\\ w_i=1/20\\ \\text{on top 20 by}\\ \\mu_{BL}")+eqBlock("\\mathrm{view\\_shift}=\\tfrac12\\sum_i|w_i-w_{Q0,i}|,\\quad \\mathrm{cost}=0.001\\sum_i|\\mathrm{trade\\_value}_i|"),false)}
  </div>

  <div class="study-sec" id="s-prompts">
    <h2>What I ask the models</h2>
    <p class="study-prose">Every call gets the same facts: ticker, name, sector, and that week's news up to the cutoff. Temperature is 0, one stock per call, JSON only with low / likely / high and a short rationale. Skills files are length-matched within 5%; the placebo is matched within 2%, so length alone shouldn't win.</p>
    <p class="study-lead">Open a prompt to read the full markdown the model sees as its shared prefix.</p>
    ${promptAcc}
  </div>

  <div class="study-sec" id="s-strats">
    <h2>Strategies</h2>
    <p class="study-prose">All five steered strategies read the same Black-Litterman posterior for a given source. What changes is the objective. Building the system made it obvious that LLM views do not hit every strategy the same way: some mostly feel direction, some also feel confidence, and some barely move because their risk term drowns a small weekly tilt.</p>
    ${stratAcc}
  </div>

  <div class="study-sec" id="s-id">
    <h2>How I check I'm not fooling myself</h2>
    <p class="study-lead">Controls I built in so a nice chart doesn't get a free pass. Open one for the detail.</p>
    ${acc("Q0 twin - same strategy, no LLM",
      `<p>For every steered book I keep a Q0 twin: identical strategy, baseline view only. Active return, tracking error, and information ratio are all measured against that twin. If the LLM views don't beat Q0 after costs, they didn't help that strategy that week.</p>`,false)}
    ${acc("Bare and placebo - content vs length",
      `<p>Bare is the rating task with no skills file. Placebo is a long filler document matched to skills length. Skills have to beat both before I treat them as specialized content. If skills only beat bare, length or verbosity might be doing the work.</p>`,false)}
    ${acc("Conf-only - confidence without direction",
      `<p>Robust and Resampled can change weights when view uncertainty changes, even if the rating is 0. Conf-only keeps the LLM's view uncertainty but sets the directional signal to zero. That splits "the model was sure" from "the model was bullish." MVO and Top-K don't need this under my centering rule; a zero rating already matches Q0 for them.</p>`,false)}
    ${acc("HRP and equal weight - no forecasts",
      `<p>These never read the Black-Litterman posterior mean. They're the floor for whether any views, LLM or baseline, are earning their keep after trading costs.</p>`,false)}
    ${acc("Residualization - don't double-count the baseline",
      `<p>I regress the LLM's likely rating on the baseline score and keep the residual. Without that step, a model that vaguely agrees with momentum would look skilled even if it added nothing.</p>`,false)}
    ${acc("Common random numbers - same draws inside a week",
      `<p>CVaR scenarios and Resampled draws share seeds across sources, Q0, and shuffles inside a week. Two books then differ because their views differ, not because one got a luckier Monte Carlo path.</p>`,false)}
    ${acc("No lookahead - lock before the scored prices exist",
      `<p>Ratings use news and prices only through Friday 4pm ET. Weights lock before Monday open. Replay fills with ledger prices that were not available when the decision was made. That's the whole point of running this live instead of backtesting LLMs on old headlines.</p>`,false)}
  </div>

  <div class="study-sec" id="s-eval">
    <h2>How I measure results</h2>
    <p class="study-prose">Evaluation only reads ratings, weights, and returns I already saved. It doesn't spend more on LLM calls.</p>
    ${acc("What I compare",
      `<p>The main contrasts are LLM vs baseline ranking skill, steered vs Q0 tilt and portfolio active return, skills vs bare, and skills vs placebo. I also compute strategy-by-strategy active returns and market / volatility / earnings-week splits. Flat results stay in the record; a null is still an answer for this project.</p>`,false)}
    ${acc("Portfolio and ranking stats",
      `<p>For books: returns, Sharpe net of the T-bill, drawdown, tracking error and information ratio vs Q0, turnover, trading costs, view shift, stop counts. For sources: weekly rank IC and residual IC. For the luck check: active returns against Fama-French five factors plus momentum.</p>`,false)}
  </div>

  <div class="study-sec" id="s-data">
    <h2>Data</h2>
    <div class="study-split">
      <div class="study-col">
        <h4>What I pull in</h4>
        <ul>
          <li><b>Prices and news</b> - Alpaca SIP feed; about a year of history; a week of news per name</li>
          <li><b>Names, sectors, market caps</b> - Yahoo Finance; last good value carried forward if a fetch fails</li>
          <li><b>Risk-free rate</b> - FRED, for Sharpe</li>
          <li><b>Earnings dates</b> - Finnhub, for earnings-week splits in question 4</li>
          <li><b>Price-path forecasts</b> - Kronos on my local GPU at a pinned commit</li>
        </ul>
      </div>
      <div class="study-col">
        <h4>If I need the longer writeup</h4>
        <ul>
          <li><b>docs/design.md</b> - stage-by-stage design</li>
          <li><b>archive/plans/PLAN2.md</b> - formula sheet</li>
          <li><b>config/study.yaml</b> - every frozen setting</li>
          <li><b>Models &amp; API</b> - live cost and validity on this dashboard</li>
        </ul>
      </div>
    </div>
  </div>`;
}

/* ---------- Overview ---------- */
const OPS_GROUPS=[
  {title:"Market data",keys:[
    ["universe_size","Universe size"],["n_removed","Removed tickers"],["n_large_move","Large moves"],
    ["n_market_cap_carried","Caps carried forward"],["price_provider","Price provider"],["price_feed","Price feed"],
    ["kronos_fallback","Kronos fallback"],["kronos_peak_gpu_mb","Kronos GPU peak"]
  ]},
  {title:"Week health",keys:[
    ["api_cost_usd","API cost"],["litellm_cost_usd","LiteLLM cost"],["n_fallback_rows","Fallback rows"],
    ["backup_verified","Backup"],["audit_ok","Audit"],["failed_job","Failed job"],["git_commit","Commit"],
    ["model_change","Model change"]
  ]}
];
function opsValue(k,v){
  if(v==null||v===""||v==="{}"||v==="[]")return null;
  if(k.endsWith("_usd")||k==="api_cost_usd"||k==="litellm_cost_usd")return usd(parseFloat(v));
  if(k==="kronos_peak_gpu_mb")return (v/1024).toFixed(1)+" GB";
  if(k==="backup_verified"||k==="kronos_fallback"||k==="model_change")return v==="True"?"yes":v==="False"?"no":String(v);
  if(k==="audit_ok")return v==="True"?'<span class="tag ok">ok</span>':v==="False"?'<span class="tag bad">fail</span>':String(v);
  if(k==="failed_job"&&!v)return null;
  const s=String(v);
  return s.length>72?s.slice(0,70)+"…":s;
}
function opsCard(ops){
  if(!ops.week_id)return "";
  const cols=OPS_GROUPS.map(g=>{
    const rows=g.keys.map(([k,label])=>{
      const val=opsValue(k,ops[k]);
      if(val==null)return "";
      return `<div class="drow"><span class="k">${esc(label)}</span><span class="v">${val}</span></div>`;
    }).join("");
    return rows?`<div class="opcard"><div class="seclbl" style="margin-top:8px">${esc(g.title)}</div>${rows}</div>`:"";
  }).join("");
  return `<h2>Latest week <span style="text-transform:none;letter-spacing:0;font-weight:400">· ${wl(ops.week_id)} (${ops.week_id})</span></h2><div class="ops">${cols||'<div class="card"><div class="empty">No ops logged for this week.</div></div>'}</div>`;
}
function vOverview(){
  const d=DATA,k=d.kpis,ac=d.accounts||{},ops=d.ops||{};
  $("view").innerHTML=`
  <div class="kpis">
    <div class="kpi"><div class="v">${k.weeks}</div><div class="l">weeks run</div><div class="d">${d.latest_week?wl(d.latest_week):"-"} latest</div></div>
    <div class="kpi"><div class="v">${k.llm_calls.toLocaleString()}</div><div class="l">LLM calls</div><div class="d">all time</div></div>
    <div class="kpi"><div class="v ${k.invalid_rate>0.02?"warn":"good"}">${pct(k.invalid_rate)}</div><div class="l">invalid rate</div><div class="d">target under 2%</div></div>
    <div class="kpi"><div class="v">${usd(k.cost_total)}</div><div class="l">API cost</div><div class="d">budget $50</div></div>
    <div class="kpi"><div class="v ${k.audit_fail?"bad":"good"}">${k.audit_fail} / ${k.weeks}</div><div class="l">audit failures</div><div class="d">replay checks</div></div>
    <div class="kpi"><div class="v">${k.fallback_rows}</div><div class="l">fallback rows</div><div class="d">ledgers, all weeks</div></div>
  </div>
  ${(()=>{const lw=d.weeks[d.weeks.length-1];return lw?`<div class="seclbl" style="margin:20px 0 8px">Pipeline · week of ${wl(lw.week_id)} <span style="text-transform:none;letter-spacing:0;font-weight:400;color:var(--faint)">(${lw.week_id}) · click for job detail</span></div><div class="pipe" title="open ${lw.week_id} in Runs &amp; jobs" onclick="goWeek('${lw.week_id}')">${lw.jobs.map((j,i)=>{const s=j||"skip";return `<div class="st ${s}"><div class="d2">${JOBS[i]}</div><div class="jn">${JOBS[i]}</div><div class="nm">${esc(JN[JOBS[i]])}</div></div>`}).join("")}</div>`:""})()}
  ${d.active&&d.active.length?`<h2>Running now</h2><div class="card" style="padding:8px 16px">${d.active.map(a=>`
    <div style="display:flex;align-items:center;gap:14px;padding:8px 0;border-bottom:1px solid #edf0ec;font-size:13px">
      <span class="dot ${a.state==="running"?"live":""}"></span><span class="num" style="font-weight:700">${wl(a.week)}</span><span style="color:var(--dim)">${a.job} ${JN[a.job.split(" ")[0]]||""}</span>
      ${a.stage?`<span style="color:var(--ink);font-size:12px">${esc(a.stage)}</span>`:`<span class="num" style="color:var(--dim)">${a.done!=null?a.done+"/"+a.total:""}</span>
      <span class="bar" style="flex:1;max-width:220px"><i style="width:${a.total?Math.round(a.done/a.total*100):0}%"></i></span>`}
      <span class="num" style="color:var(--faint);font-size:12px">${a.state==="pending"?"waiting":a.elapsed_s!=null?Math.round(a.elapsed_s)+"s elapsed":""}${a.projected_finish?" · ~"+a.projected_finish.slice(11,16):""}</span>
    </div>`).join("")}</div>`:""}
  <h2>Simulation <span style="text-transform:none;letter-spacing:0;font-weight:400">· replay ledger accounts</span></h2>
  ${ac.n?`<div class="kpis">
    <div class="kpi"><div class="v">${ac.n}</div><div class="l">accounts</div><div class="d">simulated portfolios</div></div>
    <div class="kpi"><div class="v">${usd(ac.avg_value)}</div><div class="l">avg value</div><div class="d">per account</div></div>
    <div class="kpi"><div class="v ${clsNum(ac.avg_return)}">${sgn(ac.avg_return)}</div><div class="l">avg return</div><div class="d">since inception</div></div>
    <div class="kpi"><div class="v ${clsNum(ac.best_return.ret)}">${sgn(ac.best_return.ret)}</div><div class="l">best</div><div class="d" title="${esc(ac.best_return.name)}">${esc(pfLabel(ac.best_return.name))}</div></div>
    <div class="kpi"><div class="v ${clsNum(ac.worst_return.ret)}">${sgn(ac.worst_return.ret)}</div><div class="l">worst</div><div class="d" title="${esc(ac.worst_return.name)}">${esc(pfLabel(ac.worst_return.name))}</div></div>
    <div class="kpi"><div class="v">${usd(ac.total_cost)}</div><div class="l">trading costs</div><div class="d">fees paid on fills</div></div>
  </div>`:`<div class="card"><div class="empty">No simulated accounts yet. They appear after the first J8 replay writes daily records.</div></div>`}
  <h2>Recent weeks</h2>
  <div class="card wrap"><table><thead><tr><th>week</th>${JOBS.map(j=>`<th title="${JN[j]}">${j}</th>`).join("")}<th>cost</th><th>attention</th></tr></thead><tbody>
  ${[...d.weeks].slice(-8).reverse().map(w=>`<tr class="click" onclick="go('runs')"><td class="num" style="font-weight:600}" title="${w.week_id}">${wl(w.week_id)}</td>${w.jobs.map(j=>`<td>${pill(j)}</td>`).join("")}<td class="num">${usd(w.cost)}</td><td class="${w.attention?"attn bad":"attn"}">${w.attention?w.attention+" item"+(w.attention>1?"s":""):"-"}</td></tr>`).join("")}
  </tbody></table></div>
  ${opsCard(ops)}
  <h2>Needs attention</h2>
  <div class="card" style="padding:6px 16px">${d.attention.length?d.attention.map(a=>`<div class="attn bad" style="padding:6px 0;border-bottom:1px solid #edf0ec">${esc(a)}</div>`).join(""):'<div class="empty">Nothing flagged.</div>'}</div>`;
}
function costChart(weeks){
  const w=weeks.slice(-16); if(!w.length)return '<div class="empty">No weeks yet.</div>';
  const vals=w.map(x=>x.cost), mx=Math.max(...vals,0.0001)*1.18;
  const W=680,H=210,pl=54,pr=12,pt=20,pb=30,iw=W-pl-pr,ih=H-pt-pb,nh=w.length;
  let gl="";
  for(let g=0;g<=4;g++){const y=pt+ih-(ih*g/4),v=mx*g/4;
    gl+=`<line x1="${pl}" y1="${y}" x2="${W-pr}" y2="${y}" stroke="var(--line)" stroke-width="1"/><text x="${pl-8}" y="${y+3.5}" text-anchor="end" font-size="10" fill="var(--faint)" font-family="var(--mono)">$${v<1?v.toFixed(2):v.toFixed(0)}</text>`}
  const bw=iw/nh; let bars="";
  w.forEach((x,i)=>{const h=Math.max(x.cost/mx*ih,1.5),bx=pl+i*bw+bw*0.16;
    bars+=`<rect x="${bx.toFixed(1)}" y="${(pt+ih-h).toFixed(1)}" width="${(bw*0.68).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${i===nh-1?"var(--green)":"#9dc7b0"}"><title>${x.week_id}: ${usd(x.cost)}</title></rect>`});
  let xl="";const step=Math.ceil(nh/9);
  const md=iso=>iso?new Date(iso+"T12:00").toLocaleDateString("en-US",{month:"short",day:"numeric"}):"";
  w.forEach((x,i)=>{if(i%step===0||i===nh-1)xl+=`<text x="${(pl+i*bw+bw/2).toFixed(1)}" y="${H-9}" text-anchor="middle" font-size="10" fill="var(--faint)">${md(x.cutoff)}</text>`});
  const avg=vals.reduce((a,b)=>a+b,0)/nh, ay=pt+ih-(avg/mx*ih);
  const tot=vals.reduce((a,b)=>a+b,0), pk=w.reduce((a,b)=>b.cost>a.cost?b:a);
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">${gl}
    <line x1="${pl}" y1="${ay.toFixed(1)}" x2="${W-pr}" y2="${ay.toFixed(1)}" stroke="var(--amber)" stroke-width="1.2" stroke-dasharray="5 4"/>
    <text x="${W-pr-4}" y="${(ay-6).toFixed(1)}" text-anchor="end" font-size="10.5" fill="var(--amber)" font-family="var(--mono)">avg ${usd(avg)}/wk</text>
    ${bars}${xl}</svg>
    <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--faint);margin-top:2px"><span>total ${usd(tot)} across ${nh} weeks</span><span>peak ${usd(Math.max(...vals))} · ${md(pk.cutoff)||pk.week_id}</span></div>`;
}

/* ---------- Portfolios ---------- */
let PF_DATA=null, SEL=null, ACCT=null, PF_FILT={strat:"",model:"",prompt:"",q:""};
const STRAT_ORDER=["mvo","cvar","robust","resampled","topk","HRP","EW"];
async function vPortfolios(){
  const d=DATA;
  if(!d.latest_week){$("view").innerHTML='<div class="card"><div class="empty">No weeks with weights yet.</div></div>';return}
  if(!PF_DATA){
    const week=d.default_portfolio_week||d.latest_week;
    if(!week){$("view").innerHTML='<div class="card"><div class="empty">No weeks with weights yet.</div></div>';return}
    PF_DATA=await api("/api/portfolios?book="+encodeURIComponent(BOOK)+"&week="+encodeURIComponent(week));
    SEL=null;
  }
  if(!ACCT||Date.now()-ACCT.ts>120000)ACCT={ts:Date.now(),data:await api("/api/accounts?book="+encodeURIComponent(BOOK))};
  const acctData=ACCT.data;
  const parsed=PF_DATA.portfolios.map(p=>({p,info:parsePF(p.name)}));
  const uniq=(fn)=>[...new Set(parsed.map(x=>fn(x.info)).filter(Boolean))].sort();
  const strats=uniq(i=>i.strat).sort((a,b)=>(STRAT_ORDER.indexOf(a)+99)-(STRAT_ORDER.indexOf(b)+99)||a.localeCompare(b));
  if(!PF_FILT.strat&&strats.length)PF_FILT.strat=strats[0];
  const f=PF_FILT;
  const acctByName={};(acctData.accounts||[]).forEach(a=>{acctByName[a.name]=a});
  const matchFilt=(name,info)=>{
    if(f.strat&&info.strat!==f.strat)return false;
    if(f.model&&info.model!==f.model)return false;
    if(f.prompt&&info.prompt!==f.prompt)return false;
    if(f.q&&!name.toLowerCase().includes(f.q.toLowerCase())&&!pfLabel(name).toLowerCase().includes(f.q.toLowerCase()))return false;
    return true;
  };
  // One row per portfolio name: this week's weights + ledger when present.
  const byName=new Map();
  parsed.forEach(({p,info})=>{
    if(!matchFilt(p.name,info))return;
    byName.set(p.name,{p,a:acctByName[p.name]||null,info});
  });
  (acctData.accounts||[]).forEach(a=>{
    if(byName.has(a.name))return;
    const info=parsePF(a.name);
    if(!matchFilt(a.name,info))return;
    byName.set(a.name,{p:null,a,info});
  });
  const retOf=it=>it.a&&typeof it.a.return==="number"?it.a.return:-Infinity;
  const items=[...byName.values()].sort((x,y)=>retOf(y)-retOf(x)||((x.p&&x.p.name)||(x.a&&x.a.name)||"").localeCompare((y.p&&y.p.name)||(y.a&&y.a.name)||""));
  const opt=(id,label,vals,cur)=>`<select id="${id}"><option value="">${label}: all</option>${vals.map(v=>`<option value="${esc(v)}" ${v===cur?"selected":""}>${esc(PL[v]||SL[v]||v)}</option>`).join("")}</select>`;
  const stratLabel=SL[f.strat]||f.strat||"all";
  $("view").innerHTML=`<div class="bookbar" style="margin-bottom:10px"><span class="lbl">week</span><select id="pweek">${d.weeks.map(w=>`<option value="${w.week_id}" ${w.week_id===PF_DATA.week?"selected":""}>${wl(w.week_id)}</option>`).join("")}</select>
    <span class="lbl" style="margin-left:14px">narrow</span>
    ${opt("fm","model",uniq(i=>i.model),f.model)}
    ${opt("fp","prompt",uniq(i=>i.prompt),f.prompt)}
    <input id="fq" placeholder="search name" value="${esc(f.q)}" style="background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 10px;font:inherit;font-size:13px;width:150px">
    <span style="color:var(--faint);font-size:12px">${items.length} portfolios · by return</span></div>
  <div class="seclbl" style="margin-top:4px">Strategy</div>
  <div class="stchips">${strats.map(s=>`<button type="button" class="stchip ${s===f.strat?"on":""}" data-strat="${esc(s)}">${esc(SL[s]||s)}</button>`).join("")}</div>
  ${items.length?`<h2>${esc(stratLabel)} <span style="color:var(--faint);font-weight:400">(${items.length} · highest return first)</span></h2><div class="pgrid">${items.map(pfCard).join("")}</div>`:`<div class="card"><div class="empty">${!PF_DATA.portfolios.length&&!(acctData.accounts||[]).length?"No portfolios yet.":"No portfolios match these filters."}</div></div>`}`;
  $("pweek").onchange=async e=>{PF_DATA=await api("/api/portfolios?book="+encodeURIComponent(BOOK)+"&week="+e.target.value);SEL=null;ACCT=null;vPortfolios()};
  document.querySelectorAll(".stchip").forEach(btn=>btn.onclick=()=>{PF_FILT.strat=btn.dataset.strat;vPortfolios()});
  const bind=(id,key)=>{$(id).onchange=e=>{PF_FILT[key]=e.target.value;vPortfolios()}};
  bind("fm","model");bind("fp","prompt");
  $("fq").oninput=e=>{PF_FILT.q=e.target.value;clearTimeout(window._fqt);window._fqt=setTimeout(vPortfolios,250)};
}
function pfCard({p,a}){
  const name=(p&&p.name)||(a&&a.name);
  const top=p?[...(p.holdings||[])].sort((x,y)=>y.weight-x.weight).slice(0,3):[];
  return `<div class="pcard" onclick="goPF('${esc(name)}')">
    <div class="nm">${pfLabel(name)} ${pfTag(name)}</div>
    ${a?`<div style="margin:8px 0">${a.spark}</div>
    <div class="row"><span>value</span><b class="num">$${a.value.toLocaleString(undefined,{maximumFractionDigits:0})}</b></div>
    <div class="row"><span>return</span><b class="num ${clsNum(a.return)}">${sgn(a.return)}</b></div>
    <div class="row"><span>1d / 1w</span><b class="num"><span class="${clsNum(a.ret_1d)}">${sgn(a.ret_1d)}</span> · <span class="${clsNum(a.ret_1w)}">${sgn(a.ret_1w)}</span></b></div>
    <div class="row"><span>cash</span><b class="num">$${a.cash.toLocaleString(undefined,{maximumFractionDigits:0})}</b></div>
    <div class="row"><span>fees</span><b class="num">$${a.cumulative_cost.toLocaleString(undefined,{maximumFractionDigits:2})}</b></div>`:
    `<div class="row" style="margin-top:8px"><span>ledger</span><b style="color:var(--faint);font-weight:500">not replayed yet</b></div>`}
    ${p?`<div class="row"><span>this week</span><b>${p.n_positions} pos · max ${(p.max_weight*100).toFixed(1)}%</b></div>
    <div class="pos">top: ${top.map(t=>`${esc(t.ticker)} ${(t.weight*100).toFixed(1)}%`).join(" · ")||"-"}</div>`:
    `<div class="pos">no locked weights for this week</div>`}
  </div>`;
}
async function openAcct(name){
  const d=await api("/api/account?book="+encodeURIComponent(BOOK)+"&name="+encodeURIComponent(name));
  const rows=(d.daily||[]).slice(-120);
  const tbl=rows.map(r=>`<tr><td class="num">${esc(r.date)}</td><td class="num">$${_f2(r.value)}</td><td class="num">$${_f2(r.cash)}</td><td class="num">${esc(r.n_positions)}</td><td class="num">$${_f2(r.cumulative_cost)}</td><td>${esc(r.week_status||"")}</td></tr>`).join("");
  const trades=(d.trades||[]).slice(-40).reverse().map(t=>`<tr><td class="num">${esc(t.date||"")}</td><td>${esc(t.ticker||"")}</td><td>${esc(t.side||"")}</td><td class="num">${esc(t.shares||"")}</td><td class="num">${_f2(t.fill_price)}</td><td class="num">${_f2(t.trade_value)}</td><td class="num" style="color:var(--faint)">${_f2(t.cost_usd)}</td></tr>`).join("");
  $("drawerbody").innerHTML=`
    <h3>${pfLabel(name)}</h3>
    <div style="margin:6px 0 10px">${pfTag(name)}</div>
    <div style="margin-bottom:10px">${d.spark}</div>
    <div class="seclbl">Daily ledger (last ${rows.length} of ${d.daily?d.daily.length:0})</div>
    <div style="max-height:34vh;overflow-y:auto"><table><thead><tr><th>date</th><th>value</th><th>cash</th><th>pos</th><th>cost</th><th>week</th></tr></thead><tbody>${tbl}</tbody></table></div>
    <div class="seclbl">Recent trades</div>
    <div style="max-height:26vh;overflow-y:auto"><table><thead><tr><th>date</th><th>ticker</th><th>side</th><th>shares</th><th>fill</th><th>value</th><th>cost</th></tr></thead><tbody>${trades||'<tr><td colspan="7" class="empty">no trades yet</td></tr>'}</tbody></table></div>`;
  $("drawer").classList.add("open");
  $("backdrop").classList.add("on");
}
function _f2(x){const v=parseFloat(x);return isNaN(v)?"-":v.toLocaleString(undefined,{maximumFractionDigits:2})}
async function openPF(name){
  SEL=name;
  const d=await api("/api/portfolio?book="+encodeURIComponent(BOOK)+"&week="+encodeURIComponent(PF_DATA?PF_DATA.week:"")+"&name="+encodeURIComponent(name));
  const p=d.portfolio;
  const secs={};p.holdings.forEach(h=>{(secs[h.sector||"?"]??=[]).push(h)});
  const secBars=Object.entries(secs).map(([s,arr])=>{
    const tot=arr.reduce((a,h)=>a+h.weight,0);
    return `<div class="holdbar" style="margin:2px 0"><span class="nm2" style="width:130px">${esc(s)}</span><span class="wv"><span class="bar" style="width:100%"><i style="width:${(tot*100).toFixed(1)}%;background:#8fb8a4"></i></span></span><span class="pct">${(tot*100).toFixed(1)}%</span></div>`;
  }).join("");
  const holds=[...p.holdings].sort((a,b)=>b.weight-a.weight).map(h=>`
    <div class="holdbar"><span class="tk">${esc(h.ticker)}</span><span class="nm2" title="${esc(h.name||"")}">${esc(h.name||"")}</span>
    <span class="wv"><span class="wbar" style="width:${Math.min(100,h.weight/p.max_weight*100)}%"><i style="width:${(h.weight/p.max_weight*100).toFixed(1)}%"></i></span></span>
    <span class="pct">${(h.weight*100).toFixed(2)}%</span></div>`).join("");
  $("drawerbody").innerHTML=`
    <h3>${pfLabel(p.name)}</h3>
    <div style="margin:6px 0 4px">${pfTag(p.name)} ${p.fallback?'<span class="tag fallback">fallback</span>':""} <span class="tag info">${esc(p.solver||"")}</span></div>
    <div class="grid2" style="margin-top:14px">
      <div>
        <div class="seclbl">Diagnostics</div>
        <table><tbody>
        ${[["positions",p.n_positions],["max weight",(p.max_weight*100).toFixed(1)+"%"],["TE vs Q0",p.te_vs_q0!=null?p.te_vs_q0.toExponential(3):"-"],["view shift",p.view_shift!=null?p.view_shift.toExponential(3):"-"],["IC used",p.ic_b],["solver",p.solver],["fallback",p.fallback?"yes":"no"]].map(([l,v])=>`<tr><td style="color:var(--dim);font-size:12px">${l}</td><td class="num" style="text-align:right">${v??"-"}</td></tr>`).join("")}
        </tbody></table>
        ${p.strategy_diag?`<div class="seclbl">Strategy</div><div class="md">${esc(Object.entries(p.strategy_diag).map(([k,v])=>k+": "+(typeof v==="number"?v.toExponential?v.toExponential(3):v:v)).join("\n"))}</div>`:""}
      </div>
      <div>
        <div class="seclbl">Sector mix</div>${secBars}
      </div>
    </div>
    <div class="seclbl">Holdings (${p.holdings.length})</div>
    <div style="max-height:46vh;overflow-y:auto">${holds}</div>`;
  $("drawer").classList.add("open");
  $("backdrop").classList.add("on");
  document.querySelectorAll(".pcard").forEach(c=>c.classList.toggle("sel",c.dataset.name===name));
}
function closeDrawer(){$("drawer").classList.remove("open");$("backdrop").classList.remove("on")}

/* ---------- Portfolio account page ---------- */
function eqChart(id,daily){
  const el=$(id);if(!el)return;
  const rows=(daily||[]).filter(r=>parseFloat(r.value)>0);
  if(rows.length<2){el.innerHTML='<div class="empty" style="padding:20px 0">not enough history for a chart yet</div>';return}
  const W=el.clientWidth||960,H=230,pad=10;
  const vals=rows.map(r=>parseFloat(r.value));
  const lo=Math.min(...vals),hi=Math.max(...vals),rng=(hi-lo)||1;
  const X=i=>pad+i*(W-2*pad)/(rows.length-1);
  const Y=v=>H-pad-((v-lo)/rng)*(H-2*pad-14);
  const pts=rows.map((r,i)=>[X(i),Y(vals[i])]);
  const line=pts.map((p,i)=>(i?"L":"M")+p[0].toFixed(1)+","+p[1].toFixed(1)).join(" ");
  const area=line+` L${pts[pts.length-1][0].toFixed(1)},${H-pad} L${pts[0][0].toFixed(1)},${H-pad} Z`;
  const grid=[0,.5,1].map(f=>{const y=Y(lo+rng*f);return `<line x1="${pad}" x2="${W-pad}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#e6ebe7" stroke-width="1"/>`}).join("");
  const [lx,ly]=pts[pts.length-1];
  el.innerHTML=`<svg viewBox="0 0 ${W} ${H}">${grid}
    <path d="${area}" fill="rgba(46,143,99,.10)"/>
    <path d="${line}" fill="none" stroke="#1a7a4c" stroke-width="2" stroke-linejoin="round"/>
    <circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="4" fill="#1a7a4c" stroke="#fff" stroke-width="1.5"/>
    <text x="${(lx-64).toFixed(1)}" y="${(ly-10).toFixed(1)}" font-size="11" font-family="ui-monospace,monospace" font-weight="600" fill="#1a7a4c">$${vals[vals.length-1].toLocaleString(undefined,{maximumFractionDigits:0})}</text>
  </svg><div class="eqlegend" style="margin-top:2px"></div>`;
  const lg=el.querySelector(".eqlegend");
  if(lg)lg.innerHTML=`<span>start <b>$${vals[0].toLocaleString(undefined,{maximumFractionDigits:0})}</b></span>
    <span>min <b style="color:${lo<vals[0]?"var(--red)":"var(--ink)"}">$${lo.toLocaleString(undefined,{maximumFractionDigits:0})}</b></span>
    <span>max <b>$${hi.toLocaleString(undefined,{maximumFractionDigits:0})}</b></span>
    <span>${esc(rows[0].date)} → ${esc(rows[rows.length-1].date)}</span>`;
}
function metrItem(l,v,cls,quiet){return `<div class="metr-item${quiet?" quiet":""}"><div class="ml">${esc(l)}</div><div class="mv${cls?" "+cls:""}">${v}</div></div>`}
async function vPF(){
  if(!PF_NAME){VIEW="portfolios";render();return}
  const wk=DATA&&DATA.latest_week;
  const [acct,pf]=await Promise.all([
    api("/api/account?book="+encodeURIComponent(BOOK)+"&name="+encodeURIComponent(PF_NAME)),
    wk?api("/api/portfolio?book="+encodeURIComponent(BOOK)+"&week="+encodeURIComponent(wk)+"&name="+encodeURIComponent(PF_NAME)).catch(()=>({portfolio:null})):Promise.resolve({portfolio:null})
  ]);
  const p=pf.portfolio, st=acct.stats||{}, hasAcct=(acct.daily||[]).length>0;
  const lastD=(acct.daily||[]).slice(-1)[0]||{};
  // pending rebalance: target weights vs last settled weights
  let pend=[];
  if(hasAcct&&p&&p.holdings){
    const cur={};(acct.holdings||[]).forEach(h=>cur[h.ticker]=h.weight||0);
    const tgt={};p.holdings.forEach(h=>tgt[h.ticker]=h.weight||0);
    const meta={};p.holdings.forEach(h=>meta[h.ticker]=h);
    (acct.holdings||[]).forEach(h=>{if(!meta[h.ticker])meta[h.ticker]={ticker:h.ticker,name:h.name,sector:h.sector}});
    const tks=new Set([...Object.keys(cur),...Object.keys(tgt)]);
    pend=[...tks].map(t=>({ticker:t,name:(meta[t]||{}).name||"",sector:(meta[t]||{}).sector||"",cur:cur[t]||0,tgt:tgt[t]||0}))
      .map(x=>({...x,d:x.tgt-x.cur})).filter(x=>Math.abs(x.d)>0.0005).sort((a,b)=>Math.abs(b.d)-Math.abs(a.d));
  }
  const trades=(acct.trades||[]).slice(-80).reverse();
  const drows=(acct.daily||[]).slice(-80).reverse();
  const holds=p?p.holdings:[];
  const maxW=p?p.max_weight||1:1;
  const secOf=h=>h.sector||"?";
  const secMix=(()=>{const m={};holds.forEach(h=>m[secOf(h)]=(m[secOf(h)]||0)+h.weight);return Object.entries(m).sort((a,b)=>b[1]-a[1])})().slice(0,8);
  $("view").innerHTML=`
  <button class="backbtn" onclick="go('portfolios')">&larr; all portfolios</button>
  <div class="card pfhead">
    <div class="pfh-top"><h2>${esc(pfLabel(PF_NAME))}</h2>${pfTag(PF_NAME)}
      ${p&&p.fallback?'<span class="tag fallback">fallback</span>':""}
      ${p?`<span class="tag info">${esc(p.solver||"")}</span>`:""}
      ${hasAcct?'<span class="tag ok">simulated</span>':'<span class="pendtag">targets locked · not yet traded</span>'}
      ${p?`<span style="color:var(--faint);font-size:12px">week of ${wl(pf.week)}</span>`:""}
    </div>
    ${hasAcct?`<div style="margin-top:12px;display:flex;align-items:baseline;gap:18px;flex-wrap:wrap">
      <span class="bigval ${clsNum(st.total_return)}">$${_f2(lastD.value)}</span>
      <span class="num ${clsNum(st.total_return)}" style="font-size:15px">${sgn(st.total_return||0)} all-time</span>
      <span class="num" style="font-size:12px;color:var(--dim)">cash $${_f2(lastD.cash)} · ${esc(lastD.n_positions||0)} positions · cost $${_f2(lastD.cumulative_cost)}</span>
    </div>`:`<div style="margin-top:10px;color:var(--dim);font-size:13px">Target weights locked Friday - J8 fills them at Monday's open on the next replay. This account goes live after the first settled week.</div>`}
    <div class="eqchart" id="eqc"><div class="eqlegend"></div></div>
    <div class="metr">
      <div class="metr-cap">Returns &amp; risk</div>
      <div class="metr-row">
        ${metrItem("total return",sgn(st.total_return||0),clsNum(st.total_return||0))}
        ${metrItem("1 day",sgn(st.ret_1d||0),clsNum(st.ret_1d||0))}
        ${metrItem("1 week",sgn(st.ret_1w||0),clsNum(st.ret_1w||0))}
        ${metrItem("best day",sgn(st.best_day||0),"good")}
        ${metrItem("worst day",sgn(st.worst_day||0),"bad")}
        ${metrItem("ann. vol",pct(st.vol||0))}
        ${metrItem("max drawdown",pct(st.max_dd||0),"bad")}
        ${metrItem("Sharpe",(st.sharpe||0).toFixed(2))}
      </div>
      ${p||hasAcct?`<div class="metr-cap">This week’s book</div>
      <div class="metr-row">
        ${hasAcct?metrItem("days marked",st.n_days||0,"",true):""}
        ${p?metrItem("positions",p.n_positions,"",true):""}
        ${p?metrItem("max weight",(p.max_weight*100).toFixed(1)+"%","",true):""}
        ${p?metrItem("TE vs Q0",p.te_vs_q0!=null?p.te_vs_q0.toExponential(2):"-","",true):""}
        ${p?metrItem("view shift",p.view_shift!=null?p.view_shift.toExponential(2):"-","",true):""}
      </div>`:""}
    </div>
  </div>
  ${pend.length?`<h2>Pending rebalance <span style="color:var(--faint);font-weight:400">- fills at next replay (Monday open)</span></h2>
  <div class="card wrap"><table><thead><tr><th>ticker</th><th>name</th><th>sector</th><th>current</th><th>target</th><th>trade &Delta;</th><th></th></tr></thead><tbody>
  ${pend.slice(0,30).map(x=>`<tr><td style="font-family:var(--mono);font-weight:600">${esc(x.ticker)}</td><td style="color:var(--dim)">${esc(x.name||"")}</td><td style="color:var(--dim);font-size:12px">${esc(x.sector||"")}</td>
    <td class="num">${pct(x.cur)}</td><td class="num">${pct(x.tgt)}</td>
    <td class="num ${clsNum(x.d)}" style="font-weight:600">${x.d>0?"+":""}${(x.d*100).toFixed(2)}%</td>
    <td>${x.d>0?'<span class="tag ok">buy</span>':'<span class="tag bad">sell</span>'}</td></tr>`).join("")}
  </tbody></table>${pend.length>30?`<div style="padding:8px 12px;color:var(--faint);font-size:12px">+ ${pend.length-30} smaller adjustments</div>`:""}</div>`:""}
  <div class="pfgrid">
    <div class="card" style="padding:16px">
      <div class="seclbl" style="margin-top:0">${hasAcct?"Settled holdings":"Target holdings"} (${holds.length})</div>
      <div style="max-height:420px;overflow-y:auto">
      ${holds.slice().sort((a,b)=>b.weight-a.weight).map(h=>`
        <div class="holdbar"><span class="tk">${esc(h.ticker)}</span><span class="nm2" title="${esc(h.name||"")}">${esc(h.name||"")}</span>
        <span class="wv"><span class="wbar" style="width:${Math.min(100,h.weight/maxW*100)}%"><i style="width:${(h.weight/maxW*100).toFixed(1)}%"></i></span></span>
        <span class="pct">${(h.weight*100).toFixed(2)}%</span></div>`).join("")||'<div class="empty">no positions</div>'}
      </div>
      ${secMix.length?`<div class="seclbl">Sector mix</div>${secMix.map(([s,w])=>`
        <div class="holdbar"><span class="nm2" style="width:110px">${esc(s)}</span><span class="wv"><span class="bar" style="width:100%"><i style="width:${(w*100).toFixed(1)}%;background:#8fb8a4"></i></span></span><span class="pct">${(w*100).toFixed(1)}%</span></div>`).join("")}`:""}
    </div>
    <div>
      ${p?`<div class="card" style="padding:16px"><div class="seclbl" style="margin-top:0">Diagnostics</div>
        <div class="drow"><span class="k">solver</span><span class="v">${esc(p.solver||"-")}</span></div>
        <div class="drow"><span class="k">IC used</span><span class="v">${p.ic_b??"-"}</span></div>
        <div class="drow"><span class="k">TE vs Q0</span><span class="v">${p.te_vs_q0!=null?p.te_vs_q0.toExponential(3):"-"}</span></div>
        <div class="drow"><span class="k">view shift</span><span class="v">${p.view_shift!=null?p.view_shift.toExponential(3):"-"}</span></div>
        <div class="drow"><span class="k">fallback</span><span class="v">${p.fallback?"yes":"no"}</span></div>
        ${p.strategy_diag?`<div class="seclbl">Strategy params</div><div class="md" style="max-height:200px">${esc(Object.entries(p.strategy_diag).map(([k,v])=>k+": "+(typeof v==="number"?(Math.abs(v)<0.01&&v!==0?v.toExponential(3):v):v)).join("\n"))}</div>`:""}
      </div>`:`<div class="card" style="padding:16px"><div class="empty">No weight file for ${esc(wl(wk||""))} yet.</div></div>`}
      ${hasAcct?`<div class="card" style="padding:16px;margin-top:16px"><div class="seclbl" style="margin-top:0">Account</div>
        <div class="drow"><span class="k">cash</span><span class="v">$${_f2(lastD.cash)}</span></div>
        <div class="drow"><span class="k">positions</span><span class="v">${esc(lastD.n_positions||0)}</span></div>
        <div class="drow"><span class="k">cumulative cost</span><span class="v">$${_f2(lastD.cumulative_cost)}</span></div>
        <div class="drow"><span class="k">days marked</span><span class="v">${st.n_days||0}</span></div>
        <div class="drow"><span class="k">week status</span><span class="v">${esc(lastD.week_status||"-")}</span></div>
      </div>`:""}
    </div>
  </div>
  ${trades.length?`<h2>Recent trades</h2><div class="card wrap"><table><thead><tr><th>date</th><th>ticker</th><th>side</th><th>shares</th><th>fill</th><th>value</th><th>cost</th><th>weight after</th></tr></thead><tbody>
  ${trades.map(t=>`<tr><td class="num">${esc(t.date||"")}</td><td style="font-family:var(--mono);font-weight:600">${esc(t.ticker||"")}</td><td>${t.side==="buy"?'<span class="tag ok">buy</span>':'<span class="tag bad">sell</span>'}</td><td class="num">${esc(t.shares||"")}</td><td class="num">${_f2(t.fill_price)}</td><td class="num">${_f2(t.trade_value)}</td><td class="num" style="color:var(--faint)">${_f2(t.cost_usd)}</td><td class="num" style="color:var(--dim)">${t.weight_after?pct(parseFloat(t.weight_after)):"-"}</td></tr>`).join("")}
  </tbody></table></div>`:""}
  ${drows.length?`<h2>Daily ledger</h2><div class="card wrap"><table><thead><tr><th>date</th><th>value</th><th>cash</th><th>positions</th><th>cost</th><th>week</th></tr></thead><tbody>
  ${drows.map(r=>`<tr><td class="num">${esc(r.date)}</td><td class="num">$${_f2(r.value)}</td><td class="num">$${_f2(r.cash)}</td><td class="num">${esc(r.n_positions)}</td><td class="num">$${_f2(r.cumulative_cost)}</td><td style="color:var(--dim)">${esc(r.week_status||"")}</td></tr>`).join("")}
  </tbody></table></div>`:""}`;
  requestAnimationFrame(()=>eqChart("eqc",acct.daily));
}

/* ---------- Models & API ---------- */
function vModels(){
  const d=DATA;
  const costByModel={};d.model_detail.forEach(m=>{costByModel[m.model]=(costByModel[m.model]||0)+m.cost});
  const cmTot=Object.values(costByModel).reduce((a,b)=>a+b,0)||1;
  $("view").innerHTML=`
  <div class="card" style="padding:18px 16px 10px"><div class="seclbl" style="margin-top:0">Weekly API cost</div>${costChart(d.weeks)}</div>
  <div class="grid2" style="margin-top:16px">
    <div class="card" style="padding:16px"><div class="seclbl">Valid rate per model</div>${(()=>{const agg={};d.model_detail.forEach(m=>{const a=agg[m.model]??={calls:0,valid:0};a.calls+=m.calls;a.valid+=m.valid});return Object.entries(agg).map(([m,a])=>{const vr=a.calls?a.valid/a.calls:0;return `
      <div style="display:flex;align-items:center;gap:10px;margin:7px 0;font-size:12px"><span style="width:130px">${esc(m)}</span><span class="bar" style="flex:1"><i class="${vr<0.95?"warn":""}" style="width:${(vr*100)}%"></i></span><span class="num" style="width:70px;text-align:right">${pct(vr)}</span></div>`}).join("")})()||'<div class="empty">no LLM data</div>'}</div>
    <div class="card" style="padding:16px"><div class="seclbl">Cost share per model</div>${Object.entries(costByModel).sort((a,b)=>b[1]-a[1]).map(([m,c])=>`
      <div style="display:flex;align-items:center;gap:10px;margin:7px 0;font-size:12px"><span style="width:130px">${esc(m)}</span><span class="bar" style="flex:1"><i style="width:${(c/cmTot*100).toFixed(1)}%"></i></span><span class="num" style="width:90px;text-align:right">${usd(c)} · ${(c/cmTot*100).toFixed(0)}%</span></div>`).join("")||'<div class="empty">no cost data</div>'}</div>
  </div>
  <h2>Model x prompt</h2>
  <div class="card wrap"><table><thead><tr><th>model</th><th>prompt</th><th>calls</th><th>valid</th><th>invalid</th><th>tokens in</th><th>tokens out</th><th>avg tok/call</th><th>cost</th><th>$/call</th></tr></thead><tbody>
  ${d.model_detail.map(m=>`<tr><td style="font-weight:600">${esc(m.model)}</td><td>${esc(PL[m.prompt]||m.prompt)}</td><td class="num">${m.calls}</td>
    <td><span class="bar" style="width:90px"><i class="${m.valid_rate<0.95?"warn":""}" style="width:${(m.valid_rate*100)}%"></i></span> <span class="num" style="font-size:11px;color:var(--dim)">${pct(m.valid_rate)}</span></td>
    <td class="num" style="color:${m.invalid?"var(--red)":"var(--faint)"}">${m.invalid}</td>
    <td class="num">${m.tok_in.toLocaleString()}</td><td class="num">${m.tok_out.toLocaleString()}</td>
    <td class="num">${m.avg_tok?(m.avg_tok/1000).toFixed(1)+"k":"-"}</td><td class="num">${usd(m.cost)}</td><td class="num" style="color:var(--faint)">${m.calls?usd(m.cost/m.calls):"-"}</td></tr>`).join("")}
  </tbody></table></div>
  <h2>Endpoints</h2>
  <div class="card wrap"><table><thead><tr><th>model</th><th>provider</th><th>endpoint</th><th>model version</th><th>prompt files</th></tr></thead><tbody>
  ${d.endpoints.map(e=>`<tr><td style="font-weight:600">${esc(e.model)}</td><td>${esc(e.provider)}</td><td class="num" style="font-size:12px">${esc(e.endpoint)}</td><td class="num" style="font-size:12px;color:var(--dim)">${esc(e.version)}</td><td class="num" style="font-size:11px;color:var(--faint)">${esc(e.prompts)}</td></tr>`).join("")}
  </tbody></table></div>`;
}

/* ---------- Runs & jobs ---------- */
function vRuns(){
  const d=DATA;
  $("view").innerHTML=`
  ${d.active&&d.active.length?`<div class="card" style="padding:8px 16px;margin-bottom:14px">${d.active.map(a=>`
    <div style="display:flex;align-items:center;gap:14px;padding:8px 0;border-bottom:1px solid #edf0ec;font-size:13px">
      <span class="dot ${a.state==="running"?"live":""}"></span><span class="num" style="font-weight:700">${wl(a.week)}</span><span style="color:var(--dim)">${a.job} ${JN[a.job.split(" ")[0]]||""}</span>
      ${a.stage?`<span style="color:var(--ink);font-size:12px">${esc(a.stage)}</span>`:`<span class="num" style="color:var(--dim)">${a.done!=null?a.done+"/"+a.total:""}</span>
      <span class="bar" style="flex:1;max-width:220px"><i style="width:${a.total?Math.round(a.done/a.total*100):0}%"></i></span>`}
      <span class="num" style="color:var(--faint);font-size:12px">${a.state==="pending"?"waiting":a.elapsed_s!=null?Math.round(a.elapsed_s)+"s elapsed":""}${a.projected_finish?" · ~"+a.projected_finish.slice(11,16):""}</span>
    </div>`).join("")}</div>`:""}
  <h2>All weeks</h2>
  <div class="card wrap"><table><thead><tr><th>week</th>${JOBS.map(j=>`<th title="${JN[j]}">${j}</th>`).join("")}<th>cost</th><th>audit</th><th>backup</th><th>fallbacks</th><th>LLM calls</th><th>attention</th></tr></thead><tbody>
  ${[...d.weeks].reverse().map(w=>`<tr class="click" onclick="openWeek('${w.week_id}')"><td class="num" style="font-weight:600}" title="${w.week_id}">${wl(w.week_id)}</td>${w.jobs.map(j=>`<td>${pill(j)}</td>`).join("")}
    <td class="num">${usd(w.cost)}</td>
    <td>${w.audit_ok==="True"?'<span class="tag ok">ok</span>':w.audit_ok==="False"?'<span class="tag bad">fail</span>':'<span style="color:var(--faint)">-</span>'}</td>
    <td>${w.backup==="True"?'<span class="tag ok">ok</span>':w.backup==="False"?'<span class="tag bad">fail</span>':'<span style="color:var(--faint)">-</span>'}</td>
    <td class="num">${w.fallback_rows||0}</td><td class="num">${w.llm_calls||0}</td>
    <td class="${w.attention?"attn bad":"attn"}">${w.attention||"-"}</td></tr>`).join("")}
  </tbody></table></div>
  <div id="weekdetail"></div>`;
}
async function openWeek(w){
  const info=await api("/api/week?book="+encodeURIComponent(BOOK)+"&week="+encodeURIComponent(w));
  const j8=info.jobs.find(j=>j.job==="J8");
  $("weekdetail").innerHTML=`<h2>Week of ${wl(w)} <span style="color:var(--faint);font-weight:400">(${w})</span> detail</h2><div class="card" style="padding:16px">
    <table><thead><tr><th>job</th><th>name</th><th>state</th><th>seconds</th><th>result</th><th>error</th></tr></thead><tbody>
    ${info.jobs.map(j=>`<tr><td class="num" style="font-weight:700">${j.job}</td><td style="color:var(--dim)">${JN[j.job]}</td><td>${pill(j.state)}</td><td class="num">${j.seconds!=null?j.seconds.toFixed(1):"-"}</td><td class="num" style="font-size:11.5px;color:var(--dim)">${j.result?Object.entries(j.result).map(([k,v])=>`${esc(k)}=${typeof v==="number"&&v%1? (v<0.01&&v>0?v.toExponential(2):v.toFixed(4)):esc(String(v))}`).join(" · "):""}</td><td style="color:var(--red);font-size:12px">${esc(j.error||"")}</td></tr>`).join("")}
    </tbody></table>
    ${j8&&j8.state==="pending"?`<div class="attn" style="margin-top:10px">J8 replay runs in the next weekend's catch-up, once the trading week's prices are final.</div>`:""}
    ${info.attention.length?`<div class="seclbl" style="color:var(--amber)">Needs attention</div>`+info.attention.map(a=>`<div class="attn bad">${esc(a)}</div>`).join(""):""}
    ${info.fallbacks.length?`<div class="seclbl">Fallbacks (${info.fallbacks.length})</div><div class="md">${esc(info.fallbacks.slice(0,80).join("\n"))}${info.fallbacks.length>80?"\n...":""}</div>`:""}
    ${info.summary?`<div class="seclbl">Run summary</div><div class="md">${esc(info.summary)}</div>`:""}
  </div>`;
  $("weekdetail").scrollIntoView({behavior:"smooth"});
}

document.querySelectorAll("nav a").forEach(a=>a.onclick=e=>{e.preventDefault();go(a.dataset.v)});
window.addEventListener("hashchange",()=>{const v=location.hash.slice(1);if(v.startsWith("pf/")){const n=decodeURIComponent(v.slice(3));if(n!==PF_NAME){PF_NAME=n;VIEW="pf";render()}}else if(["overview","study","portfolios","models","runs"].includes(v)&&v!==VIEW){VIEW=v;PF_NAME=null;render()}});
document.addEventListener("keydown",e=>{if(e.key==="Escape")closeDrawer()});
load(); setInterval(load,30000);
</script>
</body>
</html>"""

def page_html() -> str:
    """HTML page with prompt markdown bodies injected for the Study page."""
    repo = Path(__file__).resolve().parents[2]
    base = (repo / "prompts" / "base_instructions.md").read_text(encoding="utf-8").strip()
    files = {
        "bare": None,
        "placebo": repo / "prompts" / "placebo" / "placebo_v2.md",
        "skills_1": repo / "prompts" / "skills" / "skills_1_v1.md",
        "skills_2": repo / "prompts" / "skills" / "skills_2_v2.md",
        "skills_3": repo / "prompts" / "skills" / "skills_3_v1.md",
        "skills_4": repo / "prompts" / "skills" / "skills_4_v1.md",
    }
    bodies: dict[str, str] = {}
    for pid, path in files.items():
        if path is None:
            bodies[pid] = base + chr(10)
        else:
            extra = path.read_text(encoding="utf-8").strip()
            bodies[pid] = base + chr(10) + chr(10) + extra + chr(10)
    return PAGE.replace("__STUDY_PROMPTS__", json.dumps(bodies, ensure_ascii=False))


