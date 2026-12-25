#!/usr/bin/env python3
"""
build_demo.py - builds ONE self-contained web page (demo.html) from your real results.

    python build_demo.py --tests tests.jsonl --base base2b_guided_v2.jsonl --tuned tuned2b_run2_bare.jsonl

The page replays the recorded answers of two models side by side for every test: it draws
each circuit with clickable input switches, shows a PASS or FAIL banner with the reason, and
shows the expected vs. produced truth table with wrong cells highlighted. It is a REPLAY of
real evaluation output, not a live model, and the page says so.

Inputs are the same files you already have:
  --tests   tests.jsonl                       (your 50 hand-written tests)
  --base    predictions .jsonl of the base model   (from eval_model.py)
  --tuned   predictions .jsonl of the tuned model  (from eval_model.py)

Everything is embedded in demo.html: no server, no internet, no external files. You can
open it by double-clicking, or host it for free with GitHub Pages.

Needs verifier.py and filter_rows.py (not used here) in the same folder; only verifier.py is needed.
"""

import argparse
import itertools
import json
import sys
from math import sqrt
from pathlib import Path

from verifier import (load_jsonl, parse_model_output, reference_table, simulate, validate_netlist, verify)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (centre - half)), round(100 * (centre + half))


def normalise(nl):
    return {"inputs": list(nl["inputs"]),
            "gates": [{"id": g["id"], "type": str(g["type"]).upper(), "inputs": list(g["inputs"])}
                      for g in nl["gates"]],
            "outputs": dict(nl["outputs"])}


def classify(spec, pred):
    """Return what the page needs to know about one model's answer to one test."""
    empty = {"status": "invalid", "reason": "", "netlist": None, "got": None}
    if pred is None:
        return {**empty, "reason": "no answer was recorded"}
    try:
        nl = pred["netlist"] if "netlist" in pred else parse_model_output(pred.get("output", ""))
    except ValueError as exc:
        return {**empty, "reason": str(exc)}
    order, err = validate_netlist(nl)
    if err:
        return {**empty, "reason": err}

    result = verify(nl, spec)
    names_ok = set(nl["inputs"]) == set(spec["inputs"]) and set(nl["outputs"]) == set(spec["outputs"])
    got = None
    if names_ok:
        got = {o: [] for o in spec["outputs"]}
        for bits in itertools.product((0, 1), repeat=len(spec["inputs"])):
            out = simulate(nl, order, dict(zip(spec["inputs"], bits)))
            for o in got:
                got[o].append(out[o])
    status = "pass" if result["equivalent"] else ("wrong" if names_ok else "names")
    return {"status": status, "reason": result["reason"], "netlist": normalise(nl), "got": got}


def summarise(results):
    n = len(results)
    correct = sum(r["status"] == "pass" for r in results)
    valid = sum(r["status"] in ("pass", "wrong", "names") for r in results)
    lo, hi = wilson(correct, n)
    return {"n": n, "correct": correct, "valid": valid, "low": lo, "high": hi}


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Logic Circuit LLM · __TITLE__</title>
<style>
:root{color-scheme:dark;
--bg:#0a1122;--surface:#0e172c;--raise:#15213d;--canvas:#070d1c;--grid:#121c34;--grid2:#1a2745;
--line:#1f2c4a;--line2:#33456d;--fg:#e6ebf7;--muted:#97a5c4;
--accent:#a594ff;--ok:#4fd18b;--bad:#ff7f7f;--warn:#efc062;--hi:#5fd0ff;--lo:#56688f;
--sans:"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,sans-serif;
--head:Bahnschrift,"DIN Alternate","Segoe UI",system-ui,sans-serif;
--mono:"Cascadia Mono",Consolas,"SF Mono",Menlo,monospace;--r:3px}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 var(--sans)}
h1,h2,h3{font-family:var(--head);font-weight:600;margin:0}
h2{font-size:16px;letter-spacing:.01em}
h3{font-size:13px;color:var(--muted)}
button,select{font:inherit;color:inherit}
button{cursor:pointer}
button,select{background:var(--surface);border:1px solid var(--line2);border-radius:var(--r);min-height:32px}
button{padding:4px 11px}
select{padding:4px 8px}
button:hover,select:hover{background:var(--raise)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
a{color:inherit}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
.muted{color:var(--muted)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}

header{display:flex;flex-wrap:wrap;align-items:center;gap:8px 24px;padding:6px 20px;border-bottom:1px solid var(--line)}
h1{font-size:19px;letter-spacing:.015em;white-space:nowrap}
header p{margin:0;color:var(--muted);border-left:1px solid var(--line2);padding-left:24px}
nav{margin-left:auto;display:flex;flex-wrap:wrap;gap:4px}
nav a{padding:6px 10px;text-decoration:none;color:var(--muted);border-bottom:2px solid transparent}
nav a:hover{color:var(--fg);border-bottom-color:var(--accent)}

.controls{padding:8px 20px;border-bottom:1px solid var(--line);background:var(--surface)}
.crow{display:flex;flex-wrap:wrap;align-items:flex-end;gap:10px 16px}
.field{display:grid;gap:3px}
.field label,.flabel{font-size:12px;color:var(--muted)}
.field select{background:var(--bg)}
#test{min-width:250px;font-family:var(--mono);font-size:13px}
.step{display:flex;gap:4px}
.presets{margin-left:auto;display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.presets button[aria-pressed=true]{border-color:var(--accent);background:var(--raise)}
.prompt{display:flex;gap:14px;align-items:baseline;margin:8px 0 0;padding:6px 0 0;border-top:1px solid var(--line)}
.prompt span{font-size:12px;color:var(--muted);white-space:nowrap}
.prompt q{font:18px/1.35 var(--head);quotes:none}

.config{display:flex;flex-wrap:wrap;align-items:center;gap:8px 24px;padding:7px 20px;border-bottom:1px solid var(--line)}
.testno{font:600 17px var(--head)}
.testno small{font:13px var(--mono);color:var(--muted);margin-left:10px}
.switches{display:flex;flex-wrap:wrap;gap:6px}
.sw{display:flex;align-items:center;gap:9px;font:13px var(--mono);padding:3px 4px 3px 10px;background:var(--bg)}
.sw b{display:inline-block;width:24px;line-height:22px;text-align:center;background:var(--raise);border-radius:2px;color:var(--muted)}
.sw[aria-pressed=true]{border-color:var(--hi)}
.sw[aria-pressed=true] b{background:var(--hi);color:#04121c}
.sw.extra{border-style:dashed}

.summary{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);border-bottom:1px solid var(--line);background:var(--surface);scroll-margin-top:0}
.side{display:grid;grid-template-columns:auto minmax(0,auto) 1fr;align-items:center;gap:0 16px;padding:8px 20px;border-top:3px solid #7f90b8}
.side.tuned{border-top-color:var(--accent)}
.side .pct{font:600 32px/1.1 var(--head);font-variant-numeric:tabular-nums}
.side h2{font-size:14px}
.side .count{font-size:13px;color:var(--muted)}
.side .count b{color:var(--fg);font-weight:600}
.side .now{justify-self:end;text-align:right;font-size:13px;color:var(--muted)}
.side .now .verdict{display:block;font-size:14px}
.diff{display:grid;align-content:center;justify-items:center;padding:6px 22px;border-inline:1px solid var(--line2)}
.diff b{font:600 22px/1.2 var(--head)}
.diff span{font-size:12px;color:var(--muted)}
.work{display:block;min-width:0;padding:10px 20px 14px}
.toolbar{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between;margin-bottom:10px}
.seg{display:inline-flex;border:1px solid var(--line2);border-radius:var(--r);overflow:hidden}
.seg button{border:0;border-radius:0;background:transparent;min-height:30px;padding:4px 16px;color:var(--muted)}
.seg button+button{border-left:1px solid var(--line2)}
.seg button[aria-pressed=true]{background:var(--raise);color:var(--fg);box-shadow:inset 0 -2px 0 var(--accent)}
.legend{display:flex;gap:16px;font-size:12px;color:var(--muted)}
.legend i{display:inline-block;width:18px;border-top:2px solid var(--lo);vertical-align:middle;margin-right:6px}
.legend i.on{border-top:3px solid var(--hi)}
#panes{display:grid;grid-template-columns:minmax(0,1fr);gap:12px}
#panes.side-by-side{grid-template-columns:repeat(2,minmax(0,1fr))}
.pane{display:flex;flex-direction:column;border:1px solid var(--line2);border-radius:var(--r);min-width:0;background:var(--canvas)}
.phead{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;padding:6px 8px 6px 12px;border-bottom:1px solid var(--line);background:var(--surface)}
.phead h2{font-size:14px}
.zoom{margin-left:auto;display:flex;gap:4px;align-items:center}
.zoom button{min-height:28px;min-width:30px;padding:2px 8px;font-size:13px}
.zoom output{width:46px;text-align:right;font:12px var(--mono);color:var(--muted)}
.canvas{display:flex;overflow:auto;height:clamp(420px,calc(100vh - 355px),820px);cursor:grab;
background-color:var(--canvas);background-attachment:local;
background-image:linear-gradient(var(--grid2) 1px,transparent 1px),linear-gradient(90deg,var(--grid2) 1px,transparent 1px),
linear-gradient(var(--grid) 1px,transparent 1px),linear-gradient(90deg,var(--grid) 1px,transparent 1px);
background-size:80px 80px,80px 80px,16px 16px,16px 16px}
.canvas.drag{cursor:grabbing;user-select:none}
#panes.stacked .canvas{height:clamp(360px,56vh,620px)}
.canvas svg{margin:auto;flex:none;display:block}
 #panes:not(.side-by-side) .canvas.none{height:140px;cursor:default}
.empty{margin:auto;max-width:420px;padding:20px;text-align:center;color:var(--muted)}
.empty strong{display:block;color:var(--bad);font:600 16px var(--head);margin-bottom:4px}

svg text{font:12px var(--mono);fill:var(--fg)}
svg .lbl{font-size:10.5px;fill:var(--muted)}
svg .halo{fill:none;stroke:var(--canvas);stroke-width:7}
svg .w{fill:none;stroke:var(--lo);stroke-width:1.6}
svg .dotj{fill:var(--lo)}
svg .on .w{stroke:var(--hi);stroke-width:2.4}
svg .on .dotj{fill:var(--hi)}
svg.trace .net:not(.lit){opacity:.18}
svg .body{fill:var(--raise);stroke:#8fa2cc;stroke-width:1.6}
svg .g.on .body{stroke:var(--hi)}
svg .back{fill:none;stroke:#8fa2cc;stroke-width:1.6}
svg .g.on .back{stroke:var(--hi)}
svg .lead{stroke:var(--lo);stroke-width:1.6}
svg .g.on .lead{stroke:var(--hi);stroke-width:2.4}
svg .g.on .val{fill:var(--hi)}
svg [data-in]{cursor:pointer}
svg [data-in] rect{fill:var(--surface);stroke:#8fa2cc;stroke-width:1.6}
svg [data-in].on rect{fill:var(--hi);stroke:var(--hi)}
svg [data-in] .bit{font-weight:700;font-size:14px}
svg [data-in].on .bit{fill:#04121c}
svg [data-in]:focus-visible rect{stroke:var(--accent);stroke-width:3}
svg .o rect{fill:var(--surface);stroke:#8fa2cc;stroke-width:1.6}
svg .o.match rect{stroke:var(--ok);stroke-width:2}
svg .o.miss rect{stroke:var(--bad);stroke-width:2;stroke-dasharray:5 3}
svg .o.match .mk{fill:var(--ok)}
svg .o.miss .mk{fill:var(--bad)}

.eval{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:1px;background:var(--line);border-block:1px solid var(--line)}
.eval>section{min-width:0;padding:16px 20px;background:var(--surface)}
.eval h2{margin-bottom:4px}
details{margin-top:10px;font-size:13px;color:var(--muted)}
summary{cursor:pointer;color:var(--fg)}
details p{margin:6px 0 0;max-width:60ch}
.acc{display:grid;grid-template-columns:1fr auto;gap:0 12px;align-items:end;margin-top:8px}
.acc .name{font-size:14px;font-weight:600}
.acc .pct{font:600 28px/1 var(--head);font-variant-numeric:tabular-nums}
.meter{grid-column:1/-1;position:relative;height:8px;background:var(--raise);margin:7px 0 5px}
.meter i{position:absolute;inset:0 auto 0 0;background:#7f90b8}
.meter.tuned i{background:var(--accent)}
.meter s{position:absolute;top:-3px;height:14px;border:solid var(--fg);border-width:0 2px}
.meter s::after{content:"";position:absolute;left:0;right:0;top:6px;border-top:1px solid var(--fg)}
.acc .fine{grid-column:1/-1;display:flex;justify-content:space-between;flex-wrap:wrap;gap:0 10px;font-size:13px;color:var(--muted)}
.acc .fine b{font-weight:600;color:var(--fg);font-variant-numeric:tabular-nums}
.delta{display:flex;justify-content:space-between;align-items:baseline;margin-top:10px;padding-top:8px;border-top:1px solid var(--line)}
.delta b{font:600 20px var(--head)}
.paired{margin:2px 0 0;font-size:13px;color:var(--muted)}
.cur{margin-top:8px;padding-top:8px;border-top:1px solid var(--line)}
.cur:first-of-type{border-top:0;padding-top:0}
.cur .top{display:flex;justify-content:space-between;gap:8px;align-items:baseline}
.verdict{font-weight:600;white-space:nowrap}
.pass{color:var(--ok)}.wrong,.invalid{color:var(--bad)}.names{color:var(--warn)}
.cur .top span:first-child{font-weight:600}
.cur p{margin:2px 0 0;font-size:13px;color:var(--muted);overflow-wrap:anywhere}
.cur .live{font-family:var(--mono);color:var(--fg)}
.map{display:grid;grid-template-columns:repeat(10,1fr);gap:3px;margin-top:8px}
.map button{min-height:28px;padding:3px;display:grid;gap:2px;background:var(--bg);border-color:var(--line)}
.map button i{display:block;height:5px;background:currentColor}
.map button i.invalid{background:transparent;border:1px solid currentColor}
.map button[aria-pressed=true]{border-color:var(--fg);background:var(--raise)}
.map button.off{opacity:.25}
.key{margin:8px 0 0;font-size:13px;color:var(--muted)}

.verify{padding:18px 20px 22px}
.vhead{display:flex;flex-wrap:wrap;gap:8px 24px;align-items:center;margin-bottom:10px}
.vhead p{margin:0}
.vhead label{margin-left:auto;display:flex;gap:7px;align-items:center;cursor:pointer}
.vhead input{accent-color:var(--accent);width:16px;height:16px}
.ttwrap.long{max-height:70vh}
.ttwrap{overflow:auto;border:1px solid var(--line2);border-radius:var(--r)}
table{width:100%;table-layout:fixed;border-collapse:separate;border-spacing:0;font:13px/20px var(--mono);text-align:center}
th,td{height:31px;padding:5px 8px;vertical-align:middle;border-bottom:1px solid var(--line);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
col.in{width:var(--in)}
col.res{width:128px}
@media (max-width:640px){col.res{width:84px}th,td{padding:5px 3px}}
thead th{position:sticky;top:0;z-index:1;background:var(--raise);font-weight:600}
thead tr+tr th{top:31px;color:var(--muted);font-weight:400}
.sep{border-left:1px solid var(--line2)}
tbody tr{cursor:pointer}
tbody tr:hover{background:var(--surface)}
tbody tr.now{background:#1d2b4f}
tbody tr.now td:first-child{box-shadow:inset 3px 0 0 var(--accent)}
tbody td.bad{background:#3a1823;color:var(--bad);font-weight:700}
tbody td.good{color:var(--ok)}
tbody tr:last-child td{border-bottom:0}
tbody td button{display:block;width:100%;min-height:0;height:20px;border:0;background:none;padding:0;color:var(--muted);line-height:20px}

footer{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px 40px;padding:20px 20px 32px;border-top:1px solid var(--line);color:var(--muted)}
footer h2{color:var(--fg);margin-bottom:6px}
footer p{margin:0;max-width:68ch}

.map{max-width:520px}
@media (max-width:900px){.side{grid-template-columns:auto minmax(0,1fr)}.side .now{grid-column:1/-1;justify-self:start;text-align:left}.side .now .verdict{display:inline;margin-right:6px}}
@media (max-width:1080px){.canvas,#panes.stacked .canvas{height:clamp(360px,52vh,560px)}}
@media (max-width:640px){.summary{grid-template-columns:repeat(2,minmax(0,1fr))}.side{display:block;padding:6px 12px}.side .pct{font-size:26px}.side h2{font-size:13px;line-height:1.3}.side .now{display:block;text-align:left;margin-top:2px}.side .now .verdict{display:block;white-space:normal}.side.base{border-left:1px solid var(--line2)}
.diff{grid-column:1/-1;order:3;grid-auto-flow:column;gap:8px;justify-content:center;align-items:baseline;padding:4px 12px;border-inline:0;border-top:1px solid var(--line2)}.diff b{font-size:17px}}
@media (max-width:640px){header p{border-left:0;padding-left:0}nav{margin-left:0}.presets{margin-left:0}
.controls,.config,.verify{padding-left:12px;padding-right:12px}.work{padding:10px 12px}.legend{display:none}
#test{min-width:0;width:100%}.prompt{display:block}.prompt span{display:block}.canvas{height:360px}.seg button{padding:4px 10px}}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
</style>
</head>
<body>
<header>
<h1>Logic Circuit LLM</h1>
<p>__TITLE__</p>
<nav aria-label="Sections"><a href="#summary">Workspace</a><a href="#evaluation">Evaluation</a><a href="#verification">Truth table</a><a href="#method">Method</a></nav>
</header>

<div class="controls">
<div class="crow">
<div class="field"><label for="filter">Show</label>
<select id="filter">
<option value="all">All tests</option>
<option value="fix">Tuned correct, base wrong</option>
<option value="tuned_pass">Tuned correct</option>
<option value="tuned_fail">Tuned still wrong</option>
</select></div>
<div class="field"><label for="test">Test</label><select id="test"></select></div>
<div class="step"><button type="button" id="prev">&larr; Previous</button><button type="button" id="next">Next &rarr;</button></div>
<div class="presets" id="presets"></div>
</div>
<p class="prompt"><span>Request given to the models</span><q id="prompt"></q></p>
</div>

<div class="config">
<div class="testno" id="testno" aria-live="polite"></div>
<div class="switches" id="switches" role="group" aria-label="Input values"></div>
<button type="button" id="clear">Set all inputs to 0</button>
</div>

<section class="summary" id="summary" aria-label="Model comparison" aria-live="polite">
<div class="side tuned" id="sum-tuned"></div>
<div class="diff" id="sum-diff"></div>
<div class="side base" id="sum-base"></div>
</section>

<main class="work" id="workspace">
<div class="toolbar">
<div class="seg" id="view" role="group" aria-label="Circuit shown">
<button type="button" data-v="tuned">Fine-Tuned Model</button><button type="button" data-v="base">Base Model</button><button type="button" data-v="split">Split View</button>
</div>
<div class="legend"><span><i class="on"></i>Signal 1</span><span><i></i>Signal 0</span><span>Click an input to flip it</span></div>
</div>
<div id="panes"></div>
</main>

<div class="eval" id="evaluation">
<section><h2>Accuracy and confidence intervals</h2><div id="score"></div>
<details><summary>How to read the interval</summary><p>Each bar shows accuracy; the bracket on it is the 95% Wilson score interval. With only 50 tests the intervals are wide, so read them alongside the percentages.</p></details></section>
<section aria-live="polite"><h2 id="curhead">This test</h2><div id="current"></div></section>
<section><h2 id="maphead">All tests</h2><div class="map" id="map"></div>
<p class="key">Top bar: base. Bottom bar: fine-tuned. Select a test to open it in the workspace.<br><span class="pass">Green</span> correct, <span class="wrong">red</span> wrong (hollow: invalid circuit), <span class="names">amber</span> wrong names.</p></section>
</div>

<section class="verify" id="verification">
<div class="vhead">
<h2>Truth-table verification</h2>
<p id="vsum"></p>
<label><input type="checkbox" id="onlybad"> Show only mismatching rows</label>
</div>
<div class="ttwrap" id="table"></div>
</section>

<footer id="method">
<div><h2>Method</h2><p>__SUBTITLE__ A circuit counts as correct only if its outputs match on all 2<sup>n</sup> input rows, with the requested signal names.</p></div>
<div><h2>What you are looking at</h2><p id="foot"></p></div>
</footer>

<script id="data" type="application/json">__DATA__</script>
<script>
// PURE-START
const FN={NOT:a=>1-a[0],AND:a=>a[0]&a[1],OR:a=>a[0]|a[1],NAND:a=>1-(a[0]&a[1]),NOR:a=>1-(a[0]|a[1]),
XOR:a=>a[0]^a[1],XNOR:a=>1-(a[0]^a[1])};
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
function levels(nl){
  const lvl={};nl.inputs.forEach(n=>{lvl[n]=0;});
  const gates={};nl.gates.forEach(g=>{gates[g.id]=g;});
  function L(id){
    if(lvl[id]!==undefined)return lvl[id];
    const v=1+Math.max(...gates[id].inputs.map(L));lvl[id]=v;return v;
  }
  nl.gates.forEach(g=>L(g.id));
  return lvl;
}
function sim(nl,vals){
  const v=Object.assign({},vals),lvl=levels(nl);
  nl.gates.slice().sort((a,b)=>lvl[a.id]-lvl[b.id]).forEach(g=>{v[g.id]=FN[g.type](g.inputs.map(x=>v[x]));});
  return v;
}

// Layered layout with right-angle wires. A wire that skips columns gets a reserved lane
// in each column it passes, so it never runs through a gate.
const GW=60,OUTW=128,HGT={in:46,gate:64,out:46,lane:16};
function layout(nl){
  const lvl=levels(nl);
  const last=(nl.gates.length?Math.max(...nl.gates.map(g=>lvl[g.id])):0)+1;
  const cols=[];for(let i=0;i<=last;i++)cols.push([]);
  const src={},nets={},sinks=[];
  const add=(c,n)=>{n.col=c;n.up=[];n.down=[];cols[c].push(n);return n;};
  nl.inputs.forEach(id=>{src[id]=add(0,{kind:'in',id:id});});
  nl.gates.forEach(g=>{src[g.id]=add(lvl[g.id],{kind:'gate',id:g.id,g:g});});
  nl.gates.forEach(g=>g.inputs.forEach((s,i)=>sinks.push({s:s,node:src[g.id],dy:g.inputs.length===1?0:(i?9:-9),type:g.type})));
  Object.keys(nl.outputs).forEach(o=>{
    const n=add(last,{kind:'out',id:'out:'+o,name:o,src:nl.outputs[o]});
    sinks.push({s:n.src,node:n,dy:0});
  });
  const link=(a,b)=>{if(a.down.indexOf(b)<0){a.down.push(b);b.up.push(a);}};
  sinks.forEach(k=>{
    const net=nets[k.s]||(nets[k.s]={id:k.s,chain:[src[k.s]],sinks:[]});
    net.sinks.push(k);
    const a=src[k.s].col;
    while(a+net.chain.length<k.node.col){
      const d=add(a+net.chain.length,{kind:'lane',id:k.s});
      link(net.chain[net.chain.length-1],d);net.chain.push(d);
    }
    link(net.chain[k.node.col-a-1],k.node);
  });

  // Order each column to reduce crossings, then pull connected nodes level with each other.
  const mean=(a,f)=>a.reduce((t,x)=>t+f(x),0)/a.length;
  const index=c=>c.forEach((n,i)=>{n.i=i;});
  cols.forEach(index);
  for(let pass=0;pass<4;pass++){
    for(let c=1;c<=last;c++){cols[c].sort((a,b)=>(a.up.length?mean(a.up,n=>n.i):a.i)-(b.up.length?mean(b.up,n=>n.i):b.i));index(cols[c]);}
    for(let c=last-1;c>0;c--){cols[c].sort((a,b)=>(a.down.length?mean(a.down,n=>n.i):a.i)-(b.down.length?mean(b.down,n=>n.i):b.i));index(cols[c]);}
  }
  const sep=(a,b)=>(HGT[a.kind]+HGT[b.kind])/2;
  cols.forEach(col=>{let y=0;col.forEach((n,i)=>{if(i)y+=sep(col[i-1],n);n.y=y;});const m=y/2;col.forEach(n=>{n.y-=m;});});
  const place=(col,side)=>{
    if(!col.length)return;
    const want=col.map(n=>n[side].length?mean(n[side],m=>m.y):n.y);
    col.forEach((n,i)=>{n.y=i?Math.max(want[i],col[i-1].y+sep(col[i-1],n)):want[i];});
    const shift=mean(col.map((n,i)=>want[i]-n.y),x=>x);
    col.forEach(n=>{n.y+=shift;});
  };
  for(let pass=0;pass<6;pass++){
    for(let c=1;c<=last;c++)place(cols[c],'up');
    for(let c=last-1;c>=0;c--)place(cols[c],'down');
  }
  for(let c=1;c<=last;c++)place(cols[c],'up');
  const all=[].concat(...cols);
  all.forEach(n=>{n.y=Math.round(n.y);});
  const top=Math.min(...all.map(n=>n.y-HGT[n.kind]/2)),bottom=Math.max(...all.map(n=>n.y+HGT[n.kind]/2));
  all.forEach(n=>{n.y+=24-top;});

  // Each net gets its own vertical track in every channel it uses.
  const channels=[];
  for(let c=0;c<last;c++){
    const list=[];
    Object.values(nets).forEach(net=>{
      const node=net.chain[c-net.chain[0].col];
      if(!node)return;
      const exits=net.sinks.filter(k=>k.node.col===c+1).map(k=>({y:k.node.y+k.dy,sink:k}));
      const lane=net.chain[c+1-net.chain[0].col];
      if(lane)exits.push({y:lane.y,lane:true});
      list.push({net:net,c:c,y:node.y,exits:exits});
    });
    // Track A must sit left of track B when A's incoming level equals one of B's outgoing levels.
    const before=(a,b)=>a!==b&&b.exits.some(e=>Math.abs(e.y-a.y)<6);
    const todo=list.sort((a,b)=>a.y-b.y),order=[];
    while(todo.length){
      let i=todo.findIndex(t=>!todo.some(o=>before(o,t)));
      if(i<0)i=0;
      order.push(todo.splice(i,1)[0]);
    }
    channels.push(order);
  }
  const inW=Math.max(34,...nl.inputs.map(s=>s.length*7.3))+44;
  const outW=Math.max(OUTW,...Object.keys(nl.outputs).map(s=>s.length*7.3+62));
  const colX=[],colW=[];let x=20;
  for(let c=0;c<=last;c++){
    colX[c]=x;colW[c]=c===0?inW:c===last?outW:GW;x+=colW[c];
    if(c<last){
      const n=channels[c].length,w=Math.max(52,28+n*10);
      channels[c].forEach((t,i)=>{t.x=Math.round(x+w/2+(i-(n-1)/2)*10);});
      x+=w;
    }
  }
  all.forEach(n=>{n.x=colX[n.col];});

  const inset={OR:4.5,NOR:4.5,XOR:4,XNOR:4};
  const wires=Object.values(nets).map(net=>({id:net.id,segs:[],dots:[]}));
  const byId={};wires.forEach(w=>{byId[w.id]=w;});
  channels.forEach(list=>list.forEach(t=>{
    const w=byId[t.net.id],c=t.c;
    w.segs.push([colX[c]+colW[c],t.y,t.x,t.y]);
    const ys=t.exits.map(e=>e.y).concat(t.y),lo=Math.min(...ys),hi=Math.max(...ys);
    if(lo!==hi)w.segs.push([t.x,lo,t.x,hi]);
    t.exits.forEach(e=>{
      const end=e.lane?colX[c+1]+(c+1<last?colW[c+1]:0):colX[c+1]+(inset[e.sink.type]||0);
      w.segs.push([t.x,e.y,end,e.y]);
    });
    Array.from(new Set(ys)).forEach(y=>{
      const degree=(y>lo)+(y<hi)+(y===t.y)+t.exits.some(e=>e.y===y);
      if(degree>2)w.dots.push([t.x,y]);
    });
  }));
  return {nodes:all.filter(n=>n.kind!=='lane'),wires:wires,width:x+20,height:bottom-top+48,inW:inW,outW:outW};
}

function gateSVG(type){
  const bubble=/^(NAND|NOR|XNOR|NOT)$/.test(type);
  let s='',tip=50;
  if(type==='NOT'){tip=43;s='<path class="lead" d="M0 0H8"/><path class="body" d="M8 -15L43 0L8 15Z"/>';}
  else if(type==='AND'||type==='NAND')s='<path class="body" d="M0 -18H28A22 18 0 0 1 28 18H0Z"/>';
  else if(type==='OR'||type==='NOR')s='<path class="body" d="M0 -18Q32 -18 50 0Q32 18 0 18Q12 0 0 -18Z"/>';
  else s='<path class="back" d="M-1 -18Q11 0 -1 18"/><path class="body" d="M6 -18Q35 -18 50 0Q35 18 6 18Q18 0 6 -18Z"/>';
  if(bubble){s+='<circle class="body" cx="'+(tip+4)+'" cy="0" r="4"/>';tip+=8;}
  return s+'<path class="lead" d="M'+tip+' 0H'+GW+'"/>';
}

// expected maps output name to the required bit for the current inputs, or is null.
function circuitSVG(nl,v,expected){
  const L=layout(nl);
  let s='';
  L.wires.slice().sort((a,b)=>v[a.id]-v[b.id]).forEach(w=>{
    const d=w.segs.map(g=>'M'+g[0]+' '+g[1]+'L'+g[2]+' '+g[3]).join('');
    s+='<g class="net'+(v[w.id]?' on':'')+'" data-net="'+esc(w.id)+'"><path class="halo" d="'+d+'"/><path class="w" d="'+d+'"/>'+
      w.dots.map(p=>'<circle class="dotj" cx="'+p[0]+'" cy="'+p[1]+'" r="3.6"/>').join('')+'</g>';
  });
  L.nodes.forEach(n=>{
    if(n.kind==='in'){
      const on=v[n.id],x=n.x+L.inW-30;
      s+='<g data-in="'+esc(n.id)+'" data-hover="'+esc(n.id)+'"'+(on?' class="on"':'')+' role="button" tabindex="0" aria-pressed="'+!!on+
        '" aria-label="Input '+esc(n.id)+', value '+on+'. Toggle">'+
        '<text x="'+(x-8)+'" y="'+(n.y+4)+'" text-anchor="end">'+esc(n.id)+'</text>'+
        '<rect x="'+x+'" y="'+(n.y-13)+'" width="26" height="26" rx="2"/>'+
        '<text class="bit" x="'+(x+13)+'" y="'+(n.y+5)+'" text-anchor="middle">'+on+'</text>'+
        '<path class="w" style="stroke:'+(on?'var(--hi)':'var(--lo)')+'" d="M'+(x+26)+' '+n.y+'h4"/></g>';
    }else if(n.kind==='gate'){
      const on=v[n.id];
      s+='<g class="g'+(on?' on':'')+'" data-hover="'+esc(n.id)+'" transform="translate('+n.x+' '+n.y+')">'+
        '<title>'+esc(n.g.type)+' gate '+esc(n.id)+' ('+esc(n.g.inputs.join(', '))+'), output '+on+'</title>'+gateSVG(n.g.type)+
        '<text class="val" x="'+(GW-1)+'" y="-6" text-anchor="end">'+on+'</text>'+
        '<text class="lbl" x="24" y="30" text-anchor="middle">'+esc(n.g.type)+'</text></g>';
    }else{
      const on=v[n.src],known=expected&&expected[n.name]!==undefined,ok=known&&expected[n.name]===on;
      s+='<g class="o'+(known?(ok?' match':' miss'):'')+'" data-hover="'+esc(n.src)+'">'+
        '<title>Output '+esc(n.name)+' = '+on+(known?', expected '+expected[n.name]:'')+'</title>'+
        '<rect x="'+n.x+'" y="'+(n.y-15)+'" width="'+L.outW+'" height="30" rx="2"/>'+
        '<text x="'+(n.x+10)+'" y="'+(n.y+4)+'">'+esc(n.name)+' = '+on+'</text>'+
        (known?'<text class="mk" x="'+(n.x+L.outW-10)+'" y="'+(n.y+5)+'" text-anchor="end">'+(ok?'\u2713':'\u2717')+'</text>':'')+'</g>';
    }
  });
  return {svg:'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+L.width+' '+L.height+'" role="group" aria-label="Logic circuit">'+s+'</svg>',
    width:L.width,height:L.height};
}

function matchedRows(t,m){
  if(!m.got)return null;
  let n=0;
  for(let r=0;r<(1<<t.inputs.length);r++)if(t.outs.every(o=>m.got[o][r]===t.expected[o][r]))n++;
  return n;
}
function tableHTML(t,labels,row,onlyBad,narrow){
  const n=t.inputs.length,keys=['tuned','base'],ms=keys.map(k=>t.models[k]);
  const span=t.outs.length;
  // Equal result columns, wide enough for the longest signal name.
  // Phones get tighter columns and short headings so the fine-tuned result is on screen.
  const cell=narrow?Math.max(80,...t.outs.map(o=>o.length*8+12)):Math.max(88,Math.ceil(140/span),...t.outs.map(o=>o.length*8+20));
  const ROW=narrow?84:128;
  const inW=Math.max(n===1?66:narrow?34:56,...t.inputs.map(i=>i.length*8+(narrow?10:18)));
  let h='<table style="--in:'+inW+'px;min-width:'+
    (n*inW+span*3*cell+2*ROW)+'px"><caption class="sr">Expected and produced outputs for every input combination</caption>'+
    '<colgroup>'+'<col class="in">'.repeat(n)+'<col>'.repeat(span)+('<col>'.repeat(span)+'<col class="res">').repeat(2)+'</colgroup><thead><tr>'+
    '<th colspan="'+n+'" scope="colgroup">Inputs</th><th class="sep" colspan="'+span+'" scope="colgroup">Expected</th>'+
    keys.map(k=>'<th class="sep" colspan="'+(span+1)+'" scope="colgroup">'+esc(narrow?(k==='tuned'?'Fine-tuned':'Base'):labels[k])+'</th>').join('')+'</tr><tr>'+
    t.inputs.map(i=>'<th scope="col">'+esc(i)+'</th>').join('')+
    t.outs.map((o,i)=>'<th scope="col"'+(i?'':' class="sep"')+'>'+esc(o)+'</th>').join('')+
    keys.map(()=>t.outs.map((o,i)=>'<th scope="col"'+(i?'':' class="sep"')+'>'+esc(o)+'</th>').join('')+'<th scope="col">Row</th>').join('')+
    '</tr></thead><tbody>';
  let shown=0;
  for(let r=0;r<(1<<n);r++){
    const good=ms.map(m=>!!m.got&&t.outs.every(o=>m.got[o][r]===t.expected[o][r]));
    if(onlyBad&&good.every(Boolean))continue;
    shown++;
    const bits=r.toString(2).padStart(n,'0').split('');
    h+='<tr data-row="'+r+'"'+(r===row?' class="now" aria-current="true"':'')+'>'+
      bits.map((b,i)=>'<td>'+(i?b:'<button type="button" aria-label="Apply inputs '+bits.join('')+'">'+b+'</button>')+'</td>').join('')+
      t.outs.map((o,i)=>'<td'+(i?'':' class="sep"')+'>'+t.expected[o][r]+'</td>').join('')+
      ms.map((m,j)=>t.outs.map((o,i)=>{
        const g=m.got?m.got[o][r]:'\u2013';
        const c=[i?'':'sep',m.got&&g!==t.expected[o][r]?'bad':''].join(' ').trim();
        return '<td class="'+c+'">'+g+'</td>';
      }).join('')+(m.got?(good[j]?'<td class="good">\u2713 match</td>':'<td class="bad">\u2717 differs</td>'):'<td class="muted">'+(narrow?'n/a':'not comparable')+'</td>')).join('')+'</tr>';
  }
  if(!shown)h+='<tr><td colspan="'+(n+span*3+2)+'">Both models match on every row.</td></tr>';
  return h+'</tbody></table>';
}
// PURE-END

const D=JSON.parse(document.getElementById('data').textContent);
const LABEL={pass:'Correct',wrong:'Wrong truth table',names:'Wrong signal names',invalid:'Invalid circuit'};
const KEYS=['base','tuned'];
const PRESETS=[['majority_3bit','3-bit majority vote'],['priority_enc_4to2','4-to-2 priority encoder'],['invert_status','Active-low status flag']];
const state={sel:0,filter:'all',view:'tuned',vals:{},onlyBad:false};
const zoom={base:{z:1,user:false},tuned:{z:1,user:false}};
const $=id=>document.getElementById(id);
const narrow=window.matchMedia('(max-width:640px)');
const test=()=>D.tests[state.sel];
const pad=i=>String(i+1).padStart(2,'0');

function passes(t){
  const b=t.models.base.status,u=t.models.tuned.status;
  if(state.filter==='fix')return u==='pass'&&b!=='pass';
  if(state.filter==='tuned_pass')return u==='pass';
  if(state.filter==='tuned_fail')return u!=='pass';
  return true;
}
function visible(){return D.tests.map((t,i)=>({t,i})).filter(x=>passes(x.t));}
function inputNames(){
  const names=test().inputs.slice();
  KEYS.forEach(k=>{const nl=test().models[k].netlist;if(nl)nl.inputs.forEach(n=>{if(names.indexOf(n)<0)names.push(n);});});
  return names;
}
function rowIndex(){return test().inputs.reduce((r,n)=>r*2+(state.vals[n]||0),0);}
function simulated(k){
  const m=test().models[k];
  return m.netlist?sim(m.netlist,state.vals):null;
}
function expectedNow(k){
  const t=test(),m=t.models[k];
  if(!m.got)return null;
  const r=rowIndex(),e={};t.outs.forEach(o=>{e[o]=t.expected[o][r];});
  return e;
}

function renderScore(){
  const pct=s=>Math.round(100*s.correct/s.n);
  const paired=(a,b)=>D.tests.filter(t=>t.models[a].status==='pass'&&t.models[b].status!=='pass').length;
  const diff=pct(D.summary.tuned)-pct(D.summary.base);
  $('score').innerHTML=['tuned','base'].map(k=>{
    const s=D.summary[k];
    return '<div class="acc"><span class="name">'+esc(D.labels[k])+'</span><span class="pct">'+pct(s)+'%</span>'+
      '<div class="meter '+k+'" role="img" aria-label="'+pct(s)+' percent, 95 percent interval '+s.low+' to '+s.high+'">'+
      '<i style="width:'+pct(s)+'%"></i><s style="left:'+s.low+'%;width:'+(s.high-s.low)+'%"></s></div>'+
      '<span class="fine"><span><b>'+s.correct+' of '+s.n+'</b> correct</span><span><b>'+s.valid+'</b> valid circuits</span></span>'+
      '<span class="fine"><span>95% confidence interval</span><b>'+s.low+'\u2013'+s.high+'%</b></span></div>';
  }).join('')+
  '<p class="paired">Only fine-tuned correct on '+paired('tuned','base')+' tests; only base correct on '+paired('base','tuned')+'.</p>';
  ['tuned','base'].forEach(k=>{
    const x=D.summary[k];
    $('sum-'+k).innerHTML='<span class="pct">'+pct(x)+'%</span><div><h2>'+esc(D.labels[k])+'</h2><span class="count"><b>'+x.correct+' of '+x.n+'</b> correct</span></div><div class="now"></div>';
  });
  $('sum-diff').innerHTML='<b>'+(diff>0?'+':'')+diff+' points</b><span>tuned minus base</span>';
  $('maphead').textContent='All '+D.tests.length+' tests';
}
function renderCurrent(){
  const t=test(),rows=1<<t.inputs.length,r=rowIndex();
  $('curhead').textContent='Test '+pad(state.sel)+' verification';
  KEYS.forEach(k=>{
    const m=t.models[k],n=matchedRows(t,m);
    $('sum-'+k).querySelector('.now').innerHTML='<span class="verdict '+m.status+'">'+(m.status==='pass'?'\u2713 ':'\u2717 ')+LABEL[m.status]+'</span>'+
      'Test '+pad(state.sel)+(n===null?'':': '+n+' of '+rows+' rows match');
  });
  $('current').innerHTML=['tuned','base'].map(k=>{
    const m=t.models[k],v=simulated(k),n=matchedRows(t,m);
    let live='';
    if(v){
      const e=expectedNow(k);
      live='<p class="live">Now: '+Object.keys(m.netlist.outputs).map(o=>{
        const got=v[m.netlist.outputs[o]];
        return esc(o)+' = '+got+(e&&e[o]!==undefined?(e[o]===got?' <span class="pass">\u2713</span>':' <span class="wrong">\u2717 expected '+e[o]+'</span>'):'');
      }).join(', ')+'</p>';
    }
    return '<div class="cur"><div class="top"><span>'+esc(D.labels[k])+'</span><span class="verdict '+m.status+'">'+
      (m.status==='pass'?'\u2713 ':'\u2717 ')+LABEL[m.status]+'</span></div>'+
      '<p>'+(n===null?'':n+' of '+rows+' rows match. ')+(m.status==='pass'?'':esc(m.reason.charAt(0).toUpperCase()+m.reason.slice(1))+'.')+'</p>'+live+'</div>';
  }).join('');
}
function renderSelectors(){
  const t=test();
  const items=visible();
  $('test').innerHTML=items.map(({t,i})=>'<option value="'+i+'"'+(i===state.sel?' selected':'')+'>'+pad(i)+'  '+esc(t.id)+'</option>').join('');
  $('test').disabled=!items.length;
  $('testno').innerHTML='Test '+pad(state.sel)+' of '+D.tests.length+'<small>'+esc(t.id)+'</small>';
  $('prompt').textContent=t.prompt;
  $('presets').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.id===t.id));
  $('map').innerHTML=D.tests.map((x,i)=>{
    const title=pad(i)+' '+x.id+': base '+LABEL[x.models.base.status].toLowerCase()+', tuned '+LABEL[x.models.tuned.status].toLowerCase();
    return '<button type="button" data-i="'+i+'" aria-pressed="'+(i===state.sel)+'"'+(passes(x)?'':' class="off"')+
      ' title="'+esc(title)+'" aria-label="'+esc(title)+'">'+
      KEYS.map(k=>'<i class="'+x.models[k].status+'"></i>').join('')+'</button>';
  }).join('');
}
function renderSwitches(){
  const spec=test().inputs;
  $('switches').innerHTML=inputNames().map(n=>{
    const v=state.vals[n]||0,extra=spec.indexOf(n)<0;
    return '<button type="button" class="sw'+(extra?' extra':'')+'" data-n="'+esc(n)+'" aria-pressed="'+!!v+'"'+
      (extra?' title="Declared as an input by a model; not part of the request"':'')+'>'+esc(n)+(extra?' (not requested)':'')+'<b>'+v+'</b></button>';
  }).join('');
}
function renderTable(){
  const t=test(),rows=1<<t.inputs.length;
  const wrap=$('table'),top=wrap.scrollTop;
  wrap.classList.toggle('long',rows>16);
  wrap.innerHTML=tableHTML(t,D.labels,rowIndex(),state.onlyBad,narrow.matches);
  wrap.scrollTop=top;
  $('vsum').innerHTML=['tuned','base'].map(k=>{
    const m=t.models[k],name=k==='tuned'?'Fine-tuned':'Base';
    const text=m.status==='pass'?'equivalent on all '+rows+' rows':m.got?'not equivalent, '+matchedRows(t,m)+' of '+rows+' rows match':
      'not equivalent ('+LABEL[m.status].toLowerCase()+')';
    return '<span class="'+m.status+'">'+name+': '+text+'</span>';
  }).join(' &nbsp;\u00b7&nbsp; ');
}

function shownKeys(){return state.view==='split'?['tuned','base']:[state.view];}
// Split view puts the circuits side by side only when both stay readable in half the width.
function paneLayout(){
  if(state.view!=='split')return '';
  const half=($('panes').clientWidth-12)/2-10;
  const fits=KEYS.every(k=>{const nl=test().models[k].netlist;return !nl||half/layout(nl).width>=.6;});
  return window.innerWidth>=1100&&fits?'side-by-side':'stacked';
}
function renderPanes(){
  $('view').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.v===state.view));
  $('panes').className=paneLayout();
  $('panes').innerHTML=shownKeys().map(k=>{
    const m=test().models[k];
    return '<section class="pane" data-k="'+k+'"><div class="phead"><h2>'+esc(D.labels[k])+'</h2>'+
      '<span class="verdict '+m.status+'">'+LABEL[m.status]+'</span>'+
      (m.netlist?'<span class="muted mono">'+m.netlist.gates.length+(m.netlist.gates.length===1?' gate':' gates')+'</span>'+
      '<div class="zoom" role="group" aria-label="Zoom"><button type="button" data-z="out" aria-label="Zoom out">\u2212</button><output></output>'+
      '<button type="button" data-z="in" aria-label="Zoom in">+</button><button type="button" data-z="fit">Fit</button>'+
      '<button type="button" data-z="reset">Reset</button></div>':'')+
      '</div><div class="canvas" tabindex="0" aria-label="'+esc(D.labels[k])+' circuit canvas"></div></section>';
  }).join('');
  shownKeys().forEach(k=>{bindPan(k);drawCircuit(k);if(!zoom[k].user)autoFit(k);else applyZoom(k,zoom[k].z);});
}
const paneEl=(k,sel)=>document.querySelector('.pane[data-k="'+k+'"] '+sel);
function drawCircuit(k){
  const m=test().models[k],box=paneEl(k,'.canvas');
  if(!box)return;
  box.classList.toggle('none',!m.netlist);
  if(!m.netlist){box.innerHTML='<p class="empty"><strong>No valid circuit to draw</strong>'+esc(m.reason)+'</p>';return;}
  const left=box.scrollLeft,top=box.scrollTop;
  const c=circuitSVG(m.netlist,simulated(k),expectedNow(k));
  box.innerHTML=c.svg;
  zoom[k].w=c.width;zoom[k].h=c.height;
  applyZoom(k,zoom[k].z);
  box.scrollLeft=left;box.scrollTop=top;
}
function applyZoom(k,z){
  const s=zoom[k],svg=paneEl(k,'.canvas svg');
  if(!svg)return;
  s.z=Math.min(3,Math.max(.25,z));
  svg.setAttribute('width',Math.floor(s.w*s.z));svg.setAttribute('height',Math.floor(s.h*s.z));
  paneEl(k,'.zoom output').textContent=Math.round(s.z*100)+'%';
}
function fitScale(k){
  const box=paneEl(k,'.canvas');
  return Math.min((box.clientWidth-8)/zoom[k].w,(box.clientHeight-8)/zoom[k].h);
}
// On a new circuit, fit it, but keep labels readable and never blow a tiny circuit up too far.
function autoFit(k){if(paneEl(k,'.canvas svg'))applyZoom(k,Math.min(1.6,Math.max(.55,fitScale(k))));}
function bindPan(k){
  const box=paneEl(k,'.canvas');
  let from=null;
  box.addEventListener('pointerdown',e=>{
    if(e.button!==0||e.pointerType!=='mouse'||e.target.closest('[data-in]'))return;
    from={x:e.clientX,y:e.clientY,l:box.scrollLeft,t:box.scrollTop};
    box.setPointerCapture(e.pointerId);box.classList.add('drag');
  });
  box.addEventListener('pointermove',e=>{if(from){box.scrollLeft=from.l-e.clientX+from.x;box.scrollTop=from.t-e.clientY+from.y;}});
  ['pointerup','pointercancel'].forEach(n=>box.addEventListener(n,()=>{from=null;box.classList.remove('drag');}));
  box.addEventListener('wheel',e=>{
    if(!(e.ctrlKey||e.metaKey))return;
    e.preventDefault();zoom[k].user=true;applyZoom(k,zoom[k].z*(e.deltaY<0?1.1:1/1.1));
  },{passive:false});
  const trace=id=>{
    const svg=box.querySelector('svg');if(!svg)return;
    svg.classList.toggle('trace',id!==null&&!!Array.from(svg.querySelectorAll('[data-net]')).find(n=>n.dataset.net===id));
    svg.querySelectorAll('[data-net]').forEach(n=>n.classList.toggle('lit',n.dataset.net===id));
  };
  box.addEventListener('pointerover',e=>{const el=e.target.closest('[data-hover],[data-net]');trace(el?(el.dataset.hover||el.dataset.net):null);});
  box.addEventListener('pointerleave',()=>trace(null));
}

// Inputs changed: redraw signals only; zoom and scroll stay where they are.
function refresh(){
  renderSwitches();renderCurrent();renderTable();
  shownKeys().forEach(drawCircuit);
}
function toggle(name){state.vals[name]=1-(state.vals[name]||0);refresh();}
function select(i){
  state.sel=i;state.vals={};
  inputNames().forEach(n=>{state.vals[n]=0;});
  zoom.base.user=zoom.tuned.user=false;
  renderSelectors();renderSwitches();renderCurrent();renderTable();renderPanes();
  $('table').scrollTop=0;
}
function setFilter(f){
  state.filter=f;$('filter').value=f;
  const items=visible();
  select(items.length&&!items.some(x=>x.i===state.sel)?items[0].i:state.sel);
}
function step(d){
  const items=visible();if(!items.length)return;
  const at=items.findIndex(x=>x.i===state.sel);
  select(items[(at+d+items.length)%items.length].i);
}
function jump(i){if(!passes(D.tests[i])){state.filter='all';$('filter').value='all';}select(i);}

$('filter').addEventListener('change',e=>setFilter(e.target.value));
$('test').addEventListener('change',e=>select(+e.target.value));
$('prev').addEventListener('click',()=>step(-1));
$('next').addEventListener('click',()=>step(1));
$('clear').addEventListener('click',()=>{inputNames().forEach(n=>{state.vals[n]=0;});refresh();});
$('switches').addEventListener('click',e=>{
  const b=e.target.closest('[data-n]');if(!b)return;
  const n=b.dataset.n;toggle(n);
  Array.from($('switches').children).find(x=>x.dataset.n===n).focus();
});
$('map').addEventListener('click',e=>{
  const b=e.target.closest('[data-i]');if(!b)return;
  const i=+b.dataset.i;jump(i);$('map').children[i].focus({preventScroll:true});
  $('summary').scrollIntoView({block:'start'});
});
$('view').addEventListener('click',e=>{const b=e.target.closest('[data-v]');if(b){state.view=b.dataset.v;renderPanes();}});
$('panes').addEventListener('click',e=>{
  const pane=e.target.closest('.pane');if(!pane)return;
  const k=pane.dataset.k,input=e.target.closest('[data-in]'),z=e.target.closest('[data-z]');
  if(input)toggle(input.getAttribute('data-in'));
  else if(z){
    const a=z.dataset.z;
    zoom[k].user=a!=='reset';
    if(a==='in')applyZoom(k,zoom[k].z*1.2);
    if(a==='out')applyZoom(k,zoom[k].z/1.2);
    if(a==='fit')applyZoom(k,fitScale(k));
    if(a==='reset'){autoFit(k);const box=paneEl(k,'.canvas');box.scrollLeft=box.scrollTop=0;}
  }
});
$('panes').addEventListener('keydown',e=>{
  const el=e.target.closest('[data-in]');
  if(!el||(e.key!=='Enter'&&e.key!==' '))return;
  e.preventDefault();
  const n=el.getAttribute('data-in'),k=el.closest('.pane').dataset.k;
  toggle(n);
  const again=Array.from(paneEl(k,'.canvas').querySelectorAll('[data-in]')).find(x=>x.getAttribute('data-in')===n);
  if(again)again.focus({preventScroll:true});
});
$('table').addEventListener('click',e=>{
  const tr=e.target.closest('tr[data-row]');if(!tr)return;
  const names=test().inputs,r=+tr.dataset.row,keyboard=e.target.closest('button');
  names.forEach((n,i)=>{state.vals[n]=(r>>(names.length-1-i))&1;});
  refresh();
  if(keyboard){const b=$('table').querySelector('tr[data-row="'+r+'"] button');if(b)b.focus({preventScroll:true});}
});
$('onlybad').addEventListener('change',e=>{state.onlyBad=e.target.checked;renderTable();});
narrow.addEventListener('change',renderTable);
window.addEventListener('resize',()=>{if($('panes').className!==paneLayout())renderPanes();});
window.addEventListener('resize',()=>shownKeys().forEach(k=>{if(!zoom[k].user)autoFit(k);}));

(function init(){
  const found=PRESETS.map(([id,name])=>({id,name,i:D.tests.findIndex(t=>t.id===id)})).filter(p=>p.i>=0);
  $('presets').innerHTML=(found.length?'<span class="flabel">Examples</span>':'')+
    found.map(p=>'<button type="button" data-id="'+esc(p.id)+'" data-i="'+p.i+'" aria-pressed="false">'+esc(p.name)+'</button>').join('');
  $('presets').addEventListener('click',e=>{const b=e.target.closest('[data-i]');if(b)jump(+b.dataset.i);});
  $('foot').textContent=D.footer;
  renderScore();
  select(found.length?found[0].i:0);
})();
</script>
</body>
</html>
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests", default="tests.jsonl")
    parser.add_argument("--base", required=True, help="predictions .jsonl of the base model")
    parser.add_argument("--tuned", required=True, help="predictions .jsonl of the tuned model")
    parser.add_argument("--base-label", default="Base model (guided prompt)")
    parser.add_argument("--tuned-label", default="Fine-tuned model (request only)")
    parser.add_argument("--title", default="Text to logic circuit: what does fine-tuning change?")
    parser.add_argument("--subtitle", default=("A 2-billion-parameter model is asked to design a logic circuit from a short "
                                               "request. Every answer is checked on every input combination."))
    parser.add_argument("--note", default=("This page replays recorded outputs from a real evaluation; no model runs here. "
                                           "Tests were written by hand and no test function appears in the training data. "
                                           "Small test set: read the intervals, not just the percentages."))
    parser.add_argument("--out", default="demo.html")
    args = parser.parse_args()

    tests = load_jsonl(args.tests)
    preds = {key: {p["id"]: p for p in load_jsonl(path)} for key, path in (("base", args.base), ("tuned", args.tuned))}

    data_tests, per_model = [], {"base": [], "tuned": []}
    for spec in tests:
        rows = reference_table(spec)
        outs = list(spec["outputs"])
        entry = {"id": spec["id"], "prompt": spec.get("prompt", ""), "inputs": spec["inputs"], "outs": outs,
                 "expected": {o: [r[1][o] for r in rows] for o in outs}, "models": {}}
        for key in ("base", "tuned"):
            result = classify(spec, preds[key].get(spec["id"]))
            entry["models"][key] = result
            per_model[key].append(result)
        data_tests.append(entry)

    data = {"labels": {"base": args.base_label, "tuned": args.tuned_label},
            "summary": {k: summarise(v) for k, v in per_model.items()},
            "tests": data_tests, "footer": args.note}
    blob = json.dumps(data).replace("</", "<\\/")
    page = (PAGE.replace("__TITLE__", args.title).replace("__SUBTITLE__", args.subtitle).replace("__DATA__", blob))
    Path(args.out).write_text(page, encoding="utf-8")

    for key in ("base", "tuned"):
        s = data["summary"][key]
        print(f"{args.base_label if key == 'base' else args.tuned_label}: {s['correct']}/{s['n']} correct, "
              f"{s['valid']} valid (95% interval {s['low']}-{s['high']}%)")
    print(f"\nWrote {args.out} ({Path(args.out).stat().st_size / 1e3:.0f} KB). Open it in a browser.")


if __name__ == "__main__":
    main()
