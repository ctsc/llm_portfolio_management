"""Local dashboard for the study: python scripts/dashboard.py [--port 8000]

Serves a broker-style UI over the data folder(s). Stdlib only; no build step.
Open http://localhost:8000 in a browser. Pass --data-dir more than once to compare
books side by side (for example the live folder and a dry-run scratch folder).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import parse_qs, urlparse

from portstudy.dotenv import load_dotenv
from portstudy.paths import data_dir

JOBS = ["J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8", "J9"]
JOB_NAMES = {
    "J1": "Snapshot",
    "J2": "Baseline",
    "J3": "Batch submit",
    "J4": "Open weights",
    "J5": "Batch collect",
    "J6": "Fallback plan",
    "J7": "Weights",
    "J8": "Replay",
    "J9": "Backup",
}
STRATEGY_LABELS = {
    "mvo": "MVO",
    "cvar": "Mean-CVaR",
    "robust": "Robust MVO",
    "resampled": "Resampled",
    "topk": "Top-K",
    "HRP": "HRP",
    "EW": "Equal weight",
}
PROMPT_LABELS = {
    "bare": "bare",
    "placebo": "placebo",
    "skills_1": "Buffett",
    "skills_2": "Munger",
    "skills_3": "Duan",
    "skills_4": "Li Lu",
    "skills_5": "skills_5",
}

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
main{flex:1;padding:26px 32px 80px;max-width:1500px}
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
.ops{display:grid;grid-template-columns:repeat(auto-fill,minmax(128px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.op{background:var(--panel);padding:10px 12px;min-width:0}
.op .ol{font-size:10px;letter-spacing:.1em;text-transform:uppercase;color:var(--faint);font-weight:700}
.op .ov{font-family:var(--mono);font-size:12.5px;margin-top:3px;word-break:break-all;color:var(--ink)}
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
.statgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:10px;overflow:hidden;margin-top:14px}
.statgrid .op{background:var(--panel)}
.drow{display:flex;justify-content:space-between;font-size:12.5px;padding:6px 0;border-bottom:1px solid #edf0ec}
.drow:last-child{border-bottom:none}
.drow .k{color:var(--dim)}
.drow .v{font-family:var(--mono);font-variant-numeric:tabular-nums}
.drow .v.good{color:var(--green)} .drow .v.bad{color:var(--red)}
.pendtag{display:inline-block;font-size:10px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;padding:2px 8px;border-radius:20px;background:var(--blue-bg);color:var(--blue)}
</style>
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
let DATA=null, BOOK=null, VIEW="overview", LASTVIEW=null, PF_NAME=null;
{const hv=location.hash.slice(1);if(hv.startsWith("pf/")){VIEW="pf";PF_NAME=decodeURIComponent(hv.slice(3))}else if(["overview","study","portfolios","models","runs"].includes(hv))VIEW=hv}

function pill(st){
  const cls={done:"p-done",pending:"p-skip",running:"p-running",failed:"p-failed"}[st]||"p-skip";
  const lbl={done:"done",pending:"-",running:"run",failed:"FAIL"}[st]||st||"-";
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
  document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("on",a.dataset.v===VIEW));
  $("vtitle").textContent={overview:"Overview",study:"The study",portfolios:"Portfolios",models:"Models & API",runs:"Runs & jobs",pf:PF_NAME?pfLabel(PF_NAME):"Portfolio"}[VIEW]||"Overview";
  ({overview:vOverview,study:vStudy,portfolios:vPortfolios,models:vModels,runs:vRuns,pf:vPF}[VIEW]||vOverview)();
}

/* ---------- The study ---------- */
const STUDY_JOBS=[
 ["J1","Snapshot","Freeze the week: 100-stock universe, prices through Friday's 4pm ET close, that week's news, earnings dates, rates."],
 ["J2","Baseline","Quant baseline: momentum features + Kronos forecasts (20 five-day price paths per stock on the GPU) → baseline score and forecast spread."],
 ["J3","Batch submit","Submit one LLM call per stock per prompt type to the batch APIs (or queue local models)."],
 ["J4","Open weights","Run any locally-hosted open-weight models on the desktop GPU."],
 ["J5","Batch collect","Poll the batch APIs until every rating comes back."],
 ["J6","Fallback plan","Validate outputs; decide which sources fall back to baseline-only views (threshold: >15% invalid)."],
 ["J7","Weights","Blend forecasts + LLM ratings into Black-Litterman views, solve all ~91 portfolios, lock Friday target weights."],
 ["J8","Replay","Next weekend's catch-up: fill orders at Monday's real open, mark the book daily through Friday, charge costs, write the ledger."],
 ["J9","Backup","Zip the whole data dir and verify the archive by hash."]
];
const STUDY_PROMPTS=[
 ["bare","Control","No skills file - just the rating task and the stock's news. The baseline prompt every skills file is compared against."],
 ["placebo","Control","Harbor-city filler text, length-matched to a skills file. Tests whether *any* long prompt helps, or only real skills."],
 ["skills_1","Buffett lens","Rates news through the question a business owner asks: is the competitive position (moat) getting stronger or weaker? Looks for demand evidence, moat evidence/threats, durability."],
 ["skills_2","Munger lens","Inversion first: enumerate every way the stock underperforms next week - guidance misses, event risk, second-order effects, incentive checks."],
 ["skills_3","Duan Yongping lens","Is the news real evidence about the product customers pay for? Customer value, recurring revenue, word-of-mouth, the one-sentence-business test."],
 ["skills_4","Li Lu lens","Capital allocation quality and trend durability: dividends/buybacks/debt actions, judgment under pressure, insider signals, compounding shifts vs fads."],
 ["skills_5","-","Placeholder, disabled. Reserved for a future skills file."]
];
const STUDY_STRATS=[
 ["MVO","Max w·μ − (δ/2) w·Σ - classic mean-variance on the posterior."],
 ["Mean-CVaR","Rockafellar-Uryasev on 10,000 scenarios; maximizes return minus expected tail loss beyond β=0.95."],
 ["Robust MVO","MVO penalized by the uncertainty of the posterior mean itself (worst case over a 1σ ellipsoid)."],
 ["Resampled MVO","Mean of 200 MVO solves at resampled posterior means - averages over estimation error."],
 ["Top-K","Equal-weight the 20 highest posterior-mean names."],
 ["HRP","Hierarchical risk parity on Σ only - a forecast-free control."],
 ["Equal weight","w = 1/N - the simplest control."]
];
function vStudy(){
  const d=DATA||{};
  const ep=(d.endpoints||[]).map(e=>`<tr><td style="font-weight:600">${esc(e.model)}</td><td>${esc(e.provider)}</td><td class="num" style="font-size:12px">${esc(e.endpoint)}</td><td class="num" style="font-size:12px;color:var(--dim)">${esc(e.version)}</td></tr>`).join("");
  $("view").innerHTML=`
  <div class="card" style="padding:22px 24px">
    <div class="seclbl" style="margin-top:0">Georgia State University · MS Computer Science research project</div>
    <h2 style="font-size:19px;margin:4px 0 8px">Do LLM "skills" make quant portfolio strategies better - and which strategies do they help or hurt?</h2>
    <p style="color:var(--dim);font-size:13.5px;max-width:900px;line-height:1.55;margin:0">
      A controlled live study: every week, an LLM rates all 100 universe stocks from that week's news - once per prompt type -
      and those ratings become Black-Litterman views that steer five fixed portfolio strategies. The quant baseline,
      risk model, universe, and guardrails never change, so the only thing that varies is <i>what the model is asked</i> and
      <i>which strategy consumes the views</i>. Everything runs locally on a desktop (WSL2 + GPU); only the LLM calls leave the machine.
    </p>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:14px">
      ${["RQ1 ratings vs baseline","RQ2 steered vs Q0","RQ3 skills vs bare/placebo","RQ4 which strategies benefit","RQ5 luck vs skill"].map(r=>`<span class="tag info">${r}</span>`).join("")}
    </div>
  </div>

  <h2>How a week runs</h2>
  <div class="card" style="padding:8px 16px 12px">
    ${STUDY_JOBS.map(([j,n,ds],i)=>`
      <div style="display:flex;gap:14px;padding:11px 0;${i<STUDY_JOBS.length-1?"border-bottom:1px solid #edf0ec":""}">
        <span class="num" style="font-weight:700;color:var(--green);min-width:34px">${j}</span>
        <div style="min-width:130px;font-weight:600;font-size:13px">${n}</div>
        <div style="color:var(--dim);font-size:12.5px;line-height:1.5">${ds}</div>
      </div>`).join("")}
    <div class="attn" style="margin-top:10px">Friday ~4pm ET cutoff → pipeline runs over the weekend → target weights locked → next weekend's J8 replays the week at real prices → repeat. Decisions are always made before any price they could be evaluated against exists (no lookahead).</div>
  </div>

  <h2>What the LLMs are asked</h2>
  <div class="card wrap"><table><thead><tr><th>prompt</th><th>type</th><th>what it does</th></tr></thead><tbody>
  ${STUDY_PROMPTS.map(([id,k,d])=>`<tr><td style="font-family:var(--mono);font-weight:600">${id}</td><td><span class="tag ${k==="Control"?"ctrl":"steered"}">${k}</span></td><td style="color:var(--dim);font-size:12.5px;max-width:640px">${d}</td></tr>`).join("")}
  </tbody></table></div>
  <div class="card" style="padding:14px 18px;margin-top:12px;font-size:12.5px;color:var(--dim);line-height:1.6">
    Every prompt is built from the same fields - ticker, name, sector, that week's news up to the cutoff - at temperature 0, one stock per call, JSON only.
    The model returns integer ratings <b style="color:var(--ink)">low / likely / high ∈ [−5, 5]</b> plus a short rationale; anything else is invalid (one retry, then the fallback plan decides).
    All skills files are length-matched within 5% and the placebo within 2%, so prompt length can't explain a difference. The <b style="color:var(--ink)">likely</b> rating becomes the view signal; the <b style="color:var(--ink)">width</b> (high−low) sets how much the view is trusted.
  </div>

  <h2>Portfolio methods</h2>
  <div class="grid2">
    <div class="card wrap"><table><thead><tr><th>strategy</th><th>objective</th></tr></thead><tbody>
    ${STUDY_STRATS.map(([s,d])=>`<tr><td style="font-weight:600;white-space:nowrap">${s}</td><td style="color:var(--dim);font-size:12px">${d}</td></tr>`).join("")}
    </tbody></table></div>
    <div class="card" style="padding:16px;font-size:12.5px;color:var(--dim);line-height:1.65">
      <div class="seclbl" style="margin-top:0">How views steer portfolios</div>
      Ratings become Black-Litterman views on top of a quant baseline (momentum + Kronos). Each strategy reads the same posterior mean and covariance - so a portfolio's edge comes only from the views it was given.
      Every steered portfolio has a <b style="color:var(--ink)">Q0 twin</b>: the same strategy on the baseline view alone. Active return vs Q0 is the study's core measurement.
      Controls: HRP + equal weight (no forecasts), placebo + bare prompts (no real skills), confidence-only variants (view uncertainty without direction), and common random numbers so portfolios differ only through their views.
      All portfolios are long-only, 5% max position, weights sum to 1, ~$100k simulated cash each.
    </div>
  </div>

  <h2>Data sources</h2>
  <div class="card wrap"><table><thead><tr><th>what</th><th>source</th><th>notes</th></tr></thead><tbody>
    <tr><td style="font-weight:600">Prices &amp; news</td><td>Alpaca (SIP feed)</td><td style="color:var(--dim);font-size:12px">100 S&P 500 stocks, sector-balanced; ~1yr daily history, 7 days of news per stock</td></tr>
    <tr><td style="font-weight:600">Reference data</td><td>Yahoo Finance</td><td style="color:var(--dim);font-size:12px">names, sectors, market caps (carried forward when a fetch fails)</td></tr>
    <tr><td style="font-weight:600">Rates</td><td>FRED</td><td style="color:var(--dim);font-size:12px">risk-free rate for evaluation</td></tr>
    <tr><td style="font-weight:600">Earnings dates</td><td>Finnhub</td><td style="color:var(--dim);font-size:12px">earnings-week splits for RQ4 analysis</td></tr>
    <tr><td style="font-weight:600">Price forecasts</td><td>Kronos (local GPU)</td><td style="color:var(--dim);font-size:12px">pretrained candlestick foundation model; 20 samples × 5-day paths per stock</td></tr>
    <tr><td style="font-weight:600">LLM ratings</td><td>see Models &amp; API</td><td style="color:var(--dim);font-size:12px">batch APIs for hosted models; local GPU for open weights</td></tr>
  </tbody></table></div>

  <h2>Models in this book</h2>
  <div class="card wrap"><table><thead><tr><th>model</th><th>provider</th><th>endpoint</th><th>version pin</th></tr></thead><tbody>
  ${ep||'<tr><td colspan="4" class="empty">no model data yet</td></tr>'}
  </tbody></table></div>
  <div class="card" style="padding:14px 18px;margin-top:12px;font-size:12.5px;color:var(--dim);line-height:1.6">
    The full methodology - every formula, every guardrail, every deferred decision - lives in <code>docs/design.md</code>, <code>plans/PLAN2.md</code> (formula sheet) and <code>manualwork.md</code> (freeze checklist).
    The study is preregistered: hypotheses H1–H5, the four pooled main comparisons, and the multiple-testing corrections are frozen in <code>config/preregistration.yaml</code> before the live run.
  </div>`;
}

/* ---------- Overview ---------- */
const OPS_LABELS={
  universe_size:"universe",n_removed:"removed",removed:"tickers",n_large_move:"large moves",
  n_market_cap_carried:"cap carried",price_provider:"price src",price_feed:"feed",
  kronos_fallback:"kronos fb",kronos_peak_gpu_mb:"gpu peak MB",sources:"sources",
  n_fallback_rows:"fallback rows",api_cost_usd:"api cost",litellm_cost_usd:"litellm",
  canary_matches:"canary",model_versions:"versions",model_change:"model chg",
  backup_verified:"backup",arctic_gpu_hours_est:"arctic est h",arctic_gpu_hours_total:"arctic tot h",
  arctic_gpu_hours_projected:"arctic proj h",git_commit:"commit",failed_job:"failed job",
  audit_ok:"audit"
};
function opsCell(k,v){
  if(v==null||v===""||v==="{}"||v==="[]")return "";
  let s=String(v);
  if(k.endsWith("_usd")||k==="api_cost_usd"||k==="litellm_cost_usd")s=usd(parseFloat(v));
  else if(k==="kronos_peak_gpu_mb")s=(v/1024).toFixed(1)+" GB";
  else if(k==="backup_verified"||k==="kronos_fallback"||k==="model_change")s=v==="True"?"yes":v==="False"?"no":v;
  else if(k==="audit_ok")s=v==="True"?'<span class="tag ok">ok</span>':v==="False"?'<span class="tag bad">fail</span>':v;
  else if(s.length>48)s=s.slice(0,46)+"…";
  return `<div class="op"><div class="ol">${OPS_LABELS[k]||k}</div><div class="ov">${s}</div></div>`;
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
    <div class="kpi"><div class="v">${usd(ac.avg_value)}</div><div class="l">avg value</div><div class="d">${usd(ac.total_value)} total</div></div>
    <div class="kpi"><div class="v ${clsNum(ac.avg_return)}">${sgn(ac.avg_return)}</div><div class="l">avg return</div><div class="d">since inception</div></div>
    <div class="kpi"><div class="v ${clsNum(ac.best_return.ret)}">${sgn(ac.best_return.ret)}</div><div class="l">best</div><div class="d" title="${esc(ac.best_return.name)}">${esc(pfLabel(ac.best_return.name))}</div></div>
    <div class="kpi"><div class="v ${clsNum(ac.worst_return.ret)}">${sgn(ac.worst_return.ret)}</div><div class="l">worst</div><div class="d" title="${esc(ac.worst_return.name)}">${esc(pfLabel(ac.worst_return.name))}</div></div>
    <div class="kpi"><div class="v">${usd(ac.total_cost)}</div><div class="l">cost drag</div><div class="d">all accounts, cumulative</div></div>
  </div>`:`<div class="card"><div class="empty">No simulated accounts yet. They appear after the first J8 replay writes daily records.</div></div>`}
  <h2>Recent weeks</h2>
  <div class="card wrap"><table><thead><tr><th>week</th>${JOBS.map(j=>`<th title="${JN[j]}">${j}</th>`).join("")}<th>cost</th><th>attention</th></tr></thead><tbody>
  ${[...d.weeks].slice(-8).reverse().map(w=>`<tr class="click" onclick="go('runs')"><td class="num" style="font-weight:600}" title="${w.week_id}">${wl(w.week_id)}</td>${w.jobs.map(j=>`<td>${pill(j)}</td>`).join("")}<td class="num">${usd(w.cost)}</td><td class="${w.attention?"attn bad":"attn"}">${w.attention?w.attention+" item"+(w.attention>1?"s":""):"-"}</td></tr>`).join("")}
  </tbody></table></div>
  ${ops.week_id?`<h2>Latest week ops <span style="text-transform:none;letter-spacing:0;font-weight:400">· week of ${wl(ops.week_id)} (${ops.week_id})</span></h2><div class="ops">${Object.keys(OPS_LABELS).map(k2=>opsCell(k2,ops[k2])).join("")}</div>`:""}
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
  const bw=iw/nh, bars="";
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
let PF_DATA=null, SEL=null, ACCT=null, PF_FILT={kind:"",strat:"",model:"",prompt:"",q:""};
async function vPortfolios(){
  const d=DATA;
  if(!d.latest_week){$("view").innerHTML='<div class="card"><div class="empty">No weeks with weights yet.</div></div>';return}
  if(!PF_DATA||PF_DATA.week!==d.latest_week){
    PF_DATA=await api("/api/portfolios?book="+encodeURIComponent(BOOK)+"&week="+d.latest_week);
    SEL=null;
  }
  if(!ACCT||Date.now()-ACCT.ts>120000)ACCT={ts:Date.now(),data:await api("/api/accounts?book="+encodeURIComponent(BOOK))};
  const acctData=ACCT.data;
  const parsed=PF_DATA.portfolios.map(p=>({p,info:parsePF(p.name)}));
  const uniq=(fn)=>[...new Set(parsed.map(x=>fn(x.info)).filter(Boolean))].sort();
  const f=PF_FILT;
  const shown=parsed.filter(({p,info})=>{
    const gk=info.kind==="q0"?"q0":info.conf?"conf":info.kind==="control"?"control":"steered";
    if(f.kind&&gk!==f.kind)return false;
    if(f.strat&&info.strat!==f.strat)return false;
    if(f.model&&info.model!==f.model)return false;
    if(f.prompt&&info.prompt!==f.prompt)return false;
    if(f.q&&!p.name.toLowerCase().includes(f.q.toLowerCase())&&!pfLabel(p.name).toLowerCase().includes(f.q.toLowerCase()))return false;
    return true;
  });
  const groups={q0:[],steered:[],conf:[],control:[]};
  shown.forEach(({p,info})=>{const k=info.kind==="q0"?"q0":info.conf?"conf":info.kind==="control"?"control":"steered";groups[k].push(p)});
  const sec=(t,arr)=>arr.length?`<h2>${t} <span style="color:var(--faint);font-weight:400">(${arr.length})</span></h2><div class="pgrid">${arr.map(card).join("")}</div>`:"";
  const accts=acctData.accounts||[];
  const opt=(id,label,vals,cur)=>`<select id="${id}"><option value="">${label}: all</option>${vals.map(v=>`<option value="${esc(v)}" ${v===cur?"selected":""}>${esc(v)}</option>`).join("")}</select>`;
  $("view").innerHTML=`<div class="bookbar" style="margin-bottom:14px"><span class="lbl">week</span><select id="pweek">${d.weeks.map(w=>`<option value="${w.week_id}" ${w.week_id===d.latest_week?"selected":""}>${wl(w.week_id)}</option>`).join("")}</select>
    <span class="lbl" style="margin-left:14px">filters</span>
    ${opt("fk","kind",["steered","conf","q0","control"],f.kind)}
    ${opt("fs","strategy",uniq(i=>i.strat),f.strat)}
    ${opt("fm","model",uniq(i=>i.model),f.model)}
    ${opt("fp","prompt",uniq(i=>i.prompt),f.prompt)}
    <input id="fq" placeholder="search name" value="${esc(f.q)}" style="background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 10px;font:inherit;font-size:13px;width:150px">
    <span style="color:var(--faint);font-size:12px">${shown.length} of ${PF_DATA.portfolios.length}</span></div>
  ${accts.length?`<h2>Simulation accounts <span style="color:var(--faint);font-weight:400">(${accts.length} · replay ledger)</span></h2><div class="pgrid">${accts.map(acctCard).join("")}</div>`:`<div class="card"><div class="empty">No simulated trading yet - accounts appear after the first replayed week (J8).</div></div>`}
  ${sec("Steered portfolios (LLM views)",groups.steered)}${sec("Confidence-only controls",groups.conf)}${sec("Q0 baselines",groups.q0)}${sec("Benchmark controls",groups.control)}
  ${!shown.length?'<div class="card"><div class="empty">No portfolios match these filters.</div></div>':""}`;
  $("pweek").onchange=async e=>{PF_DATA=await api("/api/portfolios?book="+encodeURIComponent(BOOK)+"&week="+e.target.value);SEL=null;vPortfolios()};
  const bind=(id,key)=>{$(id).onchange=e=>{PF_FILT[key]=e.target.value;vPortfolios()}};
  bind("fk","kind");bind("fs","strat");bind("fm","model");bind("fp","prompt");
  $("fq").oninput=e=>{PF_FILT.q=e.target.value;clearTimeout(window._fqt);window._fqt=setTimeout(vPortfolios,250)};
}
function acctCard(a){
  return `<div class="pcard" onclick="goPF('${esc(a.name)}')">
    <div class="nm">${pfLabel(a.name)} ${pfTag(a.name)}</div>
    <div style="margin:8px 0">${a.spark}</div>
    <div class="row"><span>value</span><b class="num">$${a.value.toLocaleString(undefined,{maximumFractionDigits:0})}</b></div>
    <div class="row"><span>return</span><b class="num ${clsNum(a.return)}">${sgn(a.return)}</b></div>
    <div class="row"><span>1d / 1w</span><b class="num"><span class="${clsNum(a.ret_1d)}">${sgn(a.ret_1d)}</span> · <span class="${clsNum(a.ret_1w)}">${sgn(a.ret_1w)}</span></b></div>
    <div class="row"><span>cash</span><b class="num">$${a.cash.toLocaleString(undefined,{maximumFractionDigits:0})}</b></div>
    <div class="row"><span>positions</span><b>${a.n_positions}</b></div>
    <div class="row"><span>cost</span><b class="num">$${a.cumulative_cost.toLocaleString(undefined,{maximumFractionDigits:2})}</b></div>
    <div class="pos">${a.first_date} → ${a.last_date} · ${a.n_trades} trades</div>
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
function card(p){
  const w=p.holdings||[];
  const top=[...w].sort((a,b)=>b.weight-a.weight).slice(0,3);
  return `<div class="pcard" data-name="${esc(p.name)}" onclick="goPF('${esc(p.name)}')">
    <div class="nm">${pfLabel(p.name)} ${pfTag(p.name)}</div>
    <div class="row"><span>positions</span><b>${p.n_positions}</b></div>
    <div class="row"><span>max weight</span><b>${(p.max_weight*100).toFixed(1)}%</b></div>
    <div class="row"><span>TE vs Q0</span><b>${p.te_vs_q0?p.te_vs_q0.toExponential(2):"-"}</b></div>
    <div class="row"><span>view shift</span><b>${p.view_shift!=null?p.view_shift.toExponential(2):"-"}</b></div>
    <div class="pos">top: ${top.map(t=>`${esc(t.ticker)} ${(t.weight*100).toFixed(1)}%`).join(" · ")||"-"}</div>
  </div>`;
}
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
function statCell(l,v,cls){return `<div class="op"><div class="ol">${l}</div><div class="ov" ${cls?`style="color:var(--${cls})"`:""}>${v}</div></div>`}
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
    <div class="statgrid">
      ${statCell("total return",sgn(st.total_return||0),clsNum(st.total_return||0))}
      ${statCell("1 day",sgn(st.ret_1d||0),clsNum(st.ret_1d||0))}
      ${statCell("1 week",sgn(st.ret_1w||0),clsNum(st.ret_1w||0))}
      ${statCell("best day",sgn(st.best_day||0),"good")}
      ${statCell("worst day",sgn(st.worst_day||0),"bad")}
      ${statCell("ann. vol",pct(st.vol||0))}
      ${statCell("max drawdown",pct(st.max_dd||0),"bad")}
      ${statCell("Sharpe",(st.sharpe||0).toFixed(2))}
      ${statCell("days marked",st.n_days||0)}
      ${p?statCell("positions",p.n_positions):""}
      ${p?statCell("max weight",(p.max_weight*100).toFixed(1)+"%"):""}
      ${p?statCell("TE vs Q0",p.te_vs_q0!=null?p.te_vs_q0.toExponential(2):"-"):""}
      ${p?statCell("view shift",p.view_shift!=null?p.view_shift.toExponential(2):"-"):""}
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


class PFInfo(TypedDict):
    strat: str
    model: str | None
    prompt: str | None
    kind: str
    conf: bool


class ModelStats(TypedDict):
    calls: int
    valid: int
    invalid: int
    tok_in: float
    tok_out: float
    cost: float
    tok_total: float


class WeekSummary(TypedDict):
    week_id: str
    cutoff: str
    jobs: list[str]
    cost: float
    audit_ok: str | None
    backup: str | None
    attention: int
    failed_job: str
    fallback_rows: int
    llm_calls: int


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(x: str | None) -> float:
    try:
        return float(x) if x not in (None, "") else 0.0
    except (ValueError, TypeError):
        return 0.0


def _truth(x: str | None) -> str | None:
    return x if x in ("True", "False") else None


def _parse_pf(name: str) -> PFInfo:
    p = name.split("__")
    strat = p[0] if p else name
    out: PFInfo = {
        "strat": strat,
        "model": None,
        "prompt": None,
        "kind": "steered",
        "conf": False,
    }
    if strat in ("HRP", "EW"):
        out["kind"] = "control"
    elif len(p) > 1 and p[1] == "Q0":
        out["kind"] = "q0"
    else:
        if len(p) > 1:
            out["model"] = p[1]
        if len(p) > 2:
            out["prompt"] = "__".join(p[2:])
        if out["model"] == "CONF" and len(p) > 3:
            out["conf"] = True
            out["model"] = p[2]
            out["prompt"] = "__".join(p[3:])
    return out


def _week_cutoff(week_id: str) -> str:
    """Friday of the ISO week (the data cutoff), e.g. 2026-W48 -> 2026-11-27."""
    try:
        y, w = week_id.split("-W")
        return date.fromisocalendar(int(y), int(w), 5).isoformat()
    except (ValueError, AttributeError):
        return ""


def _week_jobs(row: dict[str, str]) -> list[str]:
    return [row.get(f"{j}_state") or "" for j in JOBS]


def _attention_count(summary_path: Path) -> int:
    if not summary_path.exists():
        return 0
    text = summary_path.read_text(encoding="utf-8", errors="replace")
    if "## Needs attention" not in text:
        return 0
    return sum(
        1
        for line in text.split("## Needs attention", 1)[1].splitlines()
        if line.strip().startswith("-")
        and line.strip().lstrip("- ").strip().lower() not in ("nothing", "none", "n/a", "-")
    )


def _fallback_rows(week_dir: Path) -> int:
    return len(_read_csv(week_dir / "fallbacks.csv"))


def _week_llm_counts(week_dir: Path) -> tuple[int, int]:
    rows = _read_csv(week_dir / "llm_scores.csv")
    calls = len(rows)
    invalid = sum(1 for r in rows if r.get("valid") != "True")
    return calls, invalid


def _accounts_summary(root: Path) -> dict[str, Any]:
    """Aggregate stats across simulation accounts for the overview strip."""
    pdir = root / "portfolios"
    items: list[dict[str, Any]] = []
    if pdir.exists():
        for d in sorted(pdir.iterdir()):
            rows = _read_csv(d / "daily.csv")
            if not rows:
                continue
            vals = [_f(r.get("value")) for r in rows]
            first, last = vals[0], vals[-1]
            items.append(
                {
                    "name": d.name,
                    "value": last,
                    "ret": (last / first - 1.0) if first else 0.0,
                    "cost": _f(rows[-1].get("cumulative_cost")),
                }
            )
    if not items:
        return {"n": 0}
    best_v = max(items, key=lambda x: x["value"])
    worst_v = min(items, key=lambda x: x["value"])
    best_r = max(items, key=lambda x: x["ret"])
    worst_r = min(items, key=lambda x: x["ret"])
    return {
        "n": len(items),
        "avg_value": sum(i["value"] for i in items) / len(items),
        "avg_return": sum(i["ret"] for i in items) / len(items),
        "total_value": sum(i["value"] for i in items),
        "total_cost": sum(i["cost"] for i in items),
        "best_value": best_v,
        "worst_value": worst_v,
        "best_return": best_r,
        "worst_return": worst_r,
    }


_OPS_FIELDS = [
    "universe_size", "n_removed", "removed", "n_large_move", "n_market_cap_carried",
    "price_provider", "price_feed", "kronos_fallback", "kronos_peak_gpu_mb",
    "sources", "n_fallback_rows", "api_cost_usd", "litellm_cost_usd",
    "canary_matches", "model_versions", "model_change", "backup_verified",
    "arctic_gpu_hours_est", "arctic_gpu_hours_total", "arctic_gpu_hours_projected",
]


def book_payload(root: Path) -> dict[str, Any]:
    out_dir = root / "outputs"
    rows = _read_csv(out_dir / "study_log.csv")
    weeks: list[WeekSummary] = []
    model_stats: dict[tuple[str, str], ModelStats] = {}
    endpoints: dict[str, dict[str, Any]] = {}
    kpis: dict[str, float] = {
        "failed_jobs": 0,
        "llm_calls": 0,
        "invalid": 0,
        "cost_total": 0.0,
        "audit_fail": 0,
        "fallback_rows": 0,
        "portfolios": 0,
    }
    attention_all: list[str] = []
    for r in rows:
        week = r.get("week_id", "")
        week_dir = out_dir / week
        jobs = _week_jobs(r)
        kpis["failed_jobs"] += sum(1 for j in jobs if j == "failed")
        audit_ok = _truth(r.get("audit_ok"))
        if audit_ok == "False":
            kpis["audit_fail"] += 1
        cost = _f(r.get("api_cost_usd")) or _f(r.get("litellm_cost_usd"))
        kpis["cost_total"] += cost
        calls, invalid = _week_llm_counts(week_dir)
        kpis["llm_calls"] += calls
        kpis["invalid"] += invalid
        fb = _fallback_rows(week_dir)
        kpis["fallback_rows"] += fb
        att = _attention_count(week_dir / "run_summary.md")
        # attention lines for the overview feed
        sp = week_dir / "run_summary.md"
        if sp.exists():
            text = sp.read_text(encoding="utf-8", errors="replace")
            if "## Needs attention" in text:
                for ln in text.split("## Needs attention", 1)[1].splitlines():
                    ln = ln.strip()
                    if ln.startswith("-"):
                        attention_all.append(f"{week}: {ln.lstrip('- ').strip()}")
        # model health from llm_scores.csv
        for s in _read_csv(week_dir / "llm_scores.csv"):
            key = (s.get("model", "?"), s.get("config_id", "?"))
            st = model_stats.setdefault(
                key, {"calls": 0, "valid": 0, "invalid": 0, "tok_in": 0.0,
                      "tok_out": 0.0, "cost": 0.0, "tok_total": 0.0}
            )
            st["calls"] += 1
            ok = s.get("valid") == "True"
            st["valid" if ok else "invalid"] += 1
            ti, to = _f(s.get("tokens_in")), _f(s.get("tokens_out"))
            st["tok_in"] += ti
            st["tok_out"] += to
            st["tok_total"] += ti + to
            st["cost"] += _f(s.get("cost_usd"))
            ep = endpoints.setdefault(
                s.get("model", "?"),
                {
                    "model": s.get("model", "?"),
                    "provider": s.get("endpoint", "?"),
                    "endpoint": s.get("endpoint", "?"),
                    "version": s.get("model_version") or "",
                    "prompts": set(),
                },
            )
            if s.get("config_id"):
                ep["prompts"].add(s["config_id"])
        # portfolio count from the latest weights folder seen so far
        wdir = week_dir / "weights"
        n_pf = (
            len([p for p in wdir.glob("*.csv")]) if wdir.exists() else 0
        )
        if n_pf:
            kpis["portfolios"] = n_pf
        weeks.append(
            {
                "week_id": week,
                "cutoff": _week_cutoff(week),
                "jobs": jobs,
                "cost": cost,
                "audit_ok": audit_ok,
                "backup": _truth(r.get("backup_verified")),
                "attention": att,
                "failed_job": r.get("failed_job") or "",
                "fallback_rows": fb,
                "llm_calls": calls,
            }
        )
    weeks.sort(key=lambda w: w["week_id"])
    kpis["invalid_rate"] = kpis["invalid"] / kpis["llm_calls"] if kpis["llm_calls"] else 0.0
    model_detail = [
        {
            "model": m,
            "prompt": p,
            "calls": st["calls"],
            "valid": st["valid"],
            "invalid": st["invalid"],
            "valid_rate": st["valid"] / st["calls"] if st["calls"] else 0.0,
            "tok_in": int(st["tok_in"]),
            "tok_out": int(st["tok_out"]),
            "avg_tok": st["tok_total"] / st["calls"] if st["calls"] else 0,
            "cost": st["cost"],
        }
        for (m, p), st in sorted(model_stats.items())
    ]
    ep_list: list[dict[str, Any]] = []
    for e in endpoints.values():
        e["prompts"] = ", ".join(sorted(e["prompts"]))
        ep_list.append(e)
    # Live activity = jobs whose status file says "running" or "pending" on the newest
    # active week, merged with whatever progress.json last recorded. "pending" covers
    # J5 waiting on provider batches and jobs queued behind it. Stale progress entries
    # from finished jobs are ignored so the panel never shows ghosts.
    active: list[dict[str, Any]] = []
    live = False
    candidates: list[tuple[str, str, str, dict[str, Any]]] = []
    for w in weeks:
        jdir = out_dir / w["week_id"] / "jobs"
        if not jdir.exists():
            continue
        prog_path = out_dir / w["week_id"] / "progress.json"
        prog = (
            json.loads(prog_path.read_text(encoding="utf-8"))
            if prog_path.exists()
            else {}
        )
        for p in jdir.glob("*.status.json"):
            try:
                st = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            state = st.get("state")
            if state not in ("running", "pending"):
                continue
            if state == "running":
                live = True
            job = st.get("job") or p.name.split(".")[0]
            # progress keys may be per-model ("J4 claude-...") - match exact or prefixed
            matches = {
                k: v for k, v in prog.items() if k == job or k.startswith(f"{job} ")
            }
            if matches:
                for pk, pv in sorted(matches.items()):
                    candidates.append((w["week_id"], pk, state, pv))
            else:
                candidates.append((w["week_id"], job, state, {}))
    if candidates:
        newest = max(c[0] for c in candidates)
        active = [
            {
                "week": wk,
                "job": job,
                "state": state,
                "done": pr.get("done"),
                "total": pr.get("total"),
                "elapsed_s": pr.get("elapsed_s"),
                "projected_finish": pr.get("projected_finish"),
                "stage": pr.get("stage"),
            }
            for wk, job, state, pr in candidates
            if wk == newest
        ]
    ops: dict[str, Any] = {}
    if rows:
        r = rows[-1]
        ops = {k: r.get(k) for k in _OPS_FIELDS}
        ops["week_id"] = r.get("week_id")
        ops["git_commit"] = (r.get("git_commit") or "")[:10]
        ops["audit_ok"] = r.get("audit_ok")
        ops["failed_job"] = r.get("failed_job") or ""
    return {
        "book": root.name,
        "data_dir": str(root),
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "latest_week": weeks[-1]["week_id"] if weeks else None,
        "live": live,
        "active": active,
        "kpis": kpis,
        "weeks": weeks,
        "models": model_detail,
        "model_detail": model_detail,
        "endpoints": ep_list,
        "attention": attention_all[-30:],
        "accounts": _accounts_summary(root),
        "ops": ops,
    }


def portfolios_payload(root: Path, week: str) -> dict[str, Any]:
    week_dir = root / "outputs" / week
    wdir = week_dir / "weights"
    # ticker -> name/sector from the week's snapshot reference or universe
    info: dict[str, dict[str, str]] = {}
    ref = _read_csv(root / "snapshots" / week / "reference.csv")
    for r in ref:
        info[r.get("ticker", "")] = {"name": r.get("name", ""), "sector": r.get("sector", "")}
    if not info:
        uni = _read_csv(root / "snapshots" / week / "universe.csv")
        for r in uni:
            info[r.get("ticker", "")] = {
                "name": r.get("name", ""),
                "sector": r.get("sector", ""),
            }
    portfolios: list[dict[str, Any]] = []
    if wdir.exists():
        for csv_path in sorted(wdir.glob("*.csv")):
            name = csv_path.stem
            meta: dict[str, Any] = {}
            mp = wdir / f"{name}.meta.json"
            if mp.exists():
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    pass
            rows = _read_csv(csv_path)
            holdings: list[dict[str, Any]] = [
                {
                    "ticker": r.get("ticker", ""),
                    "weight": _f(r.get("weight")),
                    "name": info.get(r.get("ticker", ""), {}).get("name", ""),
                    "sector": info.get(r.get("ticker", ""), {}).get("sector", ""),
                    "mu_bl": _f(r.get("mu_bl")) or None,
                    "tilt": _f(r.get("tilt")) or None,
                    "pi": _f(r.get("pi")) or None,
                    "z_b": _f(r.get("z_b")) or None,
                    "z_L": _f(r.get("z_L")) or None,
                }
                for r in rows
                if _f(r.get("weight")) > 0
            ]
            holdings.sort(key=lambda h: -h["weight"])
            pf = _parse_pf(name)
            portfolios.append(
                {
                    "name": name,
                    "kind": pf["kind"],
                    "conf": pf["conf"],
                    "n_positions": len(holdings),
                    "max_weight": max((h["weight"] for h in holdings), default=0.0),
                    "te_vs_q0": meta.get("expected_te_vs_q0"),
                    "view_shift": meta.get("view_shift"),
                    "ic_b": meta.get("ic_b"),
                    "solver": meta.get("solver"),
                    "fallback": bool(meta.get("fallback")),
                    "strategy_diag": meta.get("strategy_diagnostics") or {},
                    "holdings": holdings,
                }
            )
    return {"week": week, "portfolios": portfolios}


def portfolio_detail(root: Path, name: str, week: str | None = None) -> dict[str, Any]:
    # use the requested week, else the newest week containing this portfolio
    candidates = (
        [root / "outputs" / week]
        if week
        else sorted((root / "outputs").iterdir(), reverse=True)
    )
    for week_dir in candidates:
        if not week_dir.is_dir():
            continue
        p = week_dir / "weights" / f"{name}.csv"
        if not p.exists():
            continue
        payload = portfolios_payload(root, week_dir.name)
        for pf in payload["portfolios"]:
            if pf["name"] == name:
                return {"week": week_dir.name, "portfolio": pf}
    return {"week": None, "portfolio": None}


def _daily_rows(portfolio_id: str, root: Path) -> list[dict[str, str]]:
    return _read_csv(root / "portfolios" / portfolio_id / "daily.csv")


def _spark(values: list[float], w: int = 120, h: int = 36) -> str:
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    rng = (hi - lo) or 1.0
    step = max(1, len(values) // w)
    pts = values[::step]
    if pts[-1] != values[-1]:
        pts.append(values[-1])
    xy = " ".join(
        f"{i * (100 / max(len(pts) - 1, 1)):.1f},{h - (v - lo) / rng * (h - 4) - 2:.1f}"
        for i, v in enumerate(pts)
    )
    return (
        f'<svg viewBox="0 0 100 {h}" preserveAspectRatio="none" style="width:100%;height:{h}px">'
        f'<polyline points="{xy}" fill="none" stroke="var(--green)" stroke-width="1.5"/></svg>'
    )


def accounts_payload(root: Path) -> dict[str, Any]:
    pdir = root / "portfolios"
    out: list[dict[str, Any]] = []
    if pdir.exists():
        for d in sorted(pdir.iterdir()):
            daily_path = d / "daily.csv"
            if not daily_path.exists():
                continue
            rows = _read_csv(daily_path)
            if not rows:
                continue
            vals = [_f(r.get("value")) for r in rows]
            first, last = vals[0], vals[-1]
            ret = (last / first - 1.0) if first else 0.0
            ret_1d = (vals[-1] / vals[-2] - 1.0) if len(vals) > 1 and vals[-2] else 0.0
            ret_1w = (vals[-1] / vals[-6] - 1.0) if len(vals) > 6 and vals[-6] else 0.0
            trades = _read_csv(d / "trades.csv")
            out.append(
                {
                    "name": d.name,
                    "value": last,
                    "cash": _f(rows[-1].get("cash")),
                    "n_positions": _f(rows[-1].get("n_positions")),
                    "cumulative_cost": _f(rows[-1].get("cumulative_cost")),
                    "return": ret,
                    "ret_1d": ret_1d,
                    "ret_1w": ret_1w,
                    "first_date": rows[0].get("date", ""),
                    "last_date": rows[-1].get("date", ""),
                    "n_days": len(rows),
                    "n_trades": len(trades),
                    "spark": _spark(vals),
                }
            )
    out.sort(key=lambda a: -a["return"])
    return {"accounts": out}


def account_detail(root: Path, name: str) -> dict[str, Any]:
    if "/" in name or ".." in name:
        return {"error": "bad name"}
    import math
    import statistics

    d = root / "portfolios" / name
    daily = _read_csv(d / "daily.csv")
    trades = _read_csv(d / "trades.csv")
    # current holdings: net shares and cost basis from the full trade ledger,
    # last observed target weight from weight_after
    holds: dict[str, dict[str, float]] = {}
    for t in trades:
        tk = t.get("ticker", "")
        if not tk:
            continue
        h = holds.setdefault(tk, {"shares": 0.0, "cost": 0.0, "weight": 0.0})
        sh, val = _f(t.get("shares")), _f(t.get("trade_value"))
        sign = 1.0 if t.get("side") == "buy" else -1.0
        h["shares"] += sign * sh
        h["cost"] += sign * val
        w = _f(t.get("weight_after"))
        if w:
            h["weight"] = w
    # ticker names/sectors from the newest snapshot reference
    meta: dict[str, dict[str, str]] = {}
    snaps = root / "snapshots"
    if snaps.exists():
        refs = sorted(p for p in snaps.iterdir() if (p / "reference.csv").exists())
        if refs:
            for r in _read_csv(refs[-1] / "reference.csv"):
                meta[r.get("ticker", "")] = {
                    "name": r.get("name", ""),
                    "sector": r.get("sector", ""),
                }
    holdings: list[dict[str, Any]] = [
        {
            "ticker": tk,
            "name": meta.get(tk, {}).get("name", ""),
            "sector": meta.get(tk, {}).get("sector", ""),
            "shares": h["shares"],
            "cost": h["cost"],
            "weight": h["weight"],
        }
        for tk, h in holds.items()
        if abs(h["shares"]) > 1e-9
    ]
    holdings.sort(key=lambda x: -abs(x["weight"]))
    # performance stats from the daily ledger
    vals = [_f(r.get("value")) for r in daily if _f(r.get("value"))]
    stats: dict[str, Any] = {}
    if len(vals) > 1:
        rets = [vals[i] / vals[i - 1] - 1.0 for i in range(1, len(vals)) if vals[i - 1]]
        peak, mdd = vals[0], 0.0
        for v in vals:
            peak = max(peak, v)
            mdd = min(mdd, v / peak - 1.0)
        sd = statistics.stdev(rets) if len(rets) > 1 else 0.0
        stats = {
            "total_return": vals[-1] / vals[0] - 1.0 if vals[0] else 0.0,
            "ret_1d": rets[-1] if rets else 0.0,
            "ret_1w": (vals[-1] / vals[-6] - 1.0) if len(vals) > 6 and vals[-6] else 0.0,
            "best_day": max(rets) if rets else 0.0,
            "worst_day": min(rets) if rets else 0.0,
            "vol": sd * math.sqrt(252),
            "max_dd": mdd,
            "sharpe": (statistics.mean(rets) / sd * math.sqrt(252)) if sd else 0.0,
            "n_days": len(vals),
        }
    return {
        "name": name,
        "daily": daily[-400:],
        "trades": trades[-120:],
        "holdings": holdings,
        "stats": stats,
        "spark": _spark([_f(r.get("value")) for r in daily]),
    }


def week_detail(root: Path, week: str) -> dict[str, Any]:
    out_dir = root / "outputs" / week
    jobs: list[dict[str, Any]] = []
    for j in JOBS:
        p = out_dir / "jobs" / f"{j}.status.json"
        state = ""
        seconds: float | int | None = None
        error = ""
        result: dict[str, Any] = {}
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                state = d.get("state", "")
                seconds = d.get("duration_s")
                error = d.get("error") or ""
                res = d.get("result") or {}
                result = {
                    k: (f"[{len(v)}]" if isinstance(v, list) else v)
                    for k, v in res.items()
                    if k != "traceback"
                    and isinstance(v, str | int | float | bool | list)
                    and not (isinstance(v, str) and len(v) > 120)
                }
            except Exception:
                pass
        jobs.append(
            {
                "job": j,
                "state": state or "pending",
                "seconds": seconds,
                "error": error,
                "result": result,
            }
        )
    attention: list[str] = []
    summary = ""
    sp = out_dir / "run_summary.md"
    if sp.exists():
        summary = sp.read_text(encoding="utf-8", errors="replace")
        if "## Needs attention" in summary:
            attention = [
                ln.strip().lstrip("- ").strip()
                for ln in summary.split("## Needs attention", 1)[1].splitlines()
                if ln.strip().startswith("-")
            ]
    fallbacks = [
        ", ".join(f"{k}={v}" for k, v in row.items() if v)
        for row in _read_csv(out_dir / "fallbacks.csv")
    ]
    return {"week": week, "jobs": jobs, "attention": attention, "summary": summary, "fallbacks": fallbacks}


class Handler(BaseHTTPRequestHandler):
    roots: list[Path]

    def _root(self, qs: dict[str, list[str]]) -> Path:
        name = (qs.get("book") or [""])[0]
        for r in self.roots:
            if r.name == name or str(r) == name:
                return r
        return self.roots[-1] if self.roots else data_dir()

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if u.path == "/" or u.path.startswith("/?"):
            self._send(PAGE.encode(), "text/html; charset=utf-8")
        elif u.path == "/api/books":
            self._send(
                json.dumps([{"name": r.name, "dir": str(r)} for r in self.roots]).encode(),
                "application/json",
            )
        elif u.path == "/api/data":
            self._send(
                json.dumps(book_payload(self._root(qs))).encode(), "application/json"
            )
        elif u.path == "/api/portfolios":
            week = (qs.get("week") or [""])[0]
            self._send(
                json.dumps(portfolios_payload(self._root(qs), week)).encode(),
                "application/json",
            )
        elif u.path == "/api/portfolio":
            name = (qs.get("name") or [""])[0]
            week_values = qs.get("week")
            portfolio_week = week_values[0] if week_values else None
            if not name or "/" in name or ".." in name:
                self._send(b'{"error":"bad name"}', "application/json")
                return
            self._send(
                json.dumps(
                    portfolio_detail(self._root(qs), name, portfolio_week)
                ).encode(),
                "application/json",
            )
        elif u.path == "/api/accounts":
            self._send(json.dumps(accounts_payload(self._root(qs))).encode(), "application/json")
        elif u.path == "/api/account":
            name = (qs.get("name") or [""])[0]
            self._send(
                json.dumps(account_detail(self._root(qs), name)).encode(), "application/json"
            )
        elif u.path == "/api/week":
            week = (qs.get("week") or [""])[0]
            if not week or "/" in week or ".." in week:
                self._send(b'{"error":"bad week"}', "application/json")
                return
            self._send(
                json.dumps(week_detail(self._root(qs), week)).encode(), "application/json"
            )
        else:
            self.send_error(404)

    def log_message(self, *args: object) -> None:
        pass


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--data-dir",
        action="append",
        default=None,
        help="data folder; repeat to compare books (default: PORTSTUDY_DATA_DIR or ./data)",
    )
    args = parser.parse_args(argv)
    roots = (
        [Path(p).resolve() for p in args.data_dir]
        if args.data_dir
        else [data_dir()]
    )
    Handler.roots = roots
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(
        f"dashboard: http://localhost:{args.port}  (books: {', '.join(str(r) for r in roots)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
