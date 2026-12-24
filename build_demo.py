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
<title>__TITLE__</title>
<style>
:root{color-scheme:light dark;--bg:#ffffff;--fg:#1d2330;--muted:#667085;--card:#f5f6f8;--line:#d9dde4;
--ok:#1a7f4b;--okbg:#e3f4ea;--bad:#b42318;--badbg:#fdeceb;--warn:#8a5a00;--warnbg:#fff3d1;--accent:#2563eb;
--wire0:#b3bac8;--wire1:#1a7f4b}
@media (prefers-color-scheme: dark){:root{--bg:#0f131a;--fg:#e6e9ef;--muted:#9aa4b5;--card:#171c25;--line:#2b3340;
--ok:#4cc38a;--okbg:#10261c;--bad:#ff8a80;--badbg:#2a1412;--warn:#f5c451;--warnbg:#2b2410;--accent:#6ea0ff;
--wire0:#46506a;--wire1:#4cc38a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:20px 24px 12px;border-bottom:1px solid var(--line)}
h1{margin:0 0 4px;font-size:22px}
.sub{margin:0 0 14px;color:var(--muted);max-width:900px}
.score{display:grid;gap:8px;max-width:760px}
.srow{display:grid;grid-template-columns:230px 1fr 270px;gap:10px;align-items:center}
.bar{height:14px;background:var(--card);border:1px solid var(--line);border-radius:7px;overflow:hidden}
.fill{height:100%;background:var(--accent)}
.fill.base{background:var(--muted)}
.layout{display:grid;grid-template-columns:270px 1fr;min-height:60vh}
aside{border-right:1px solid var(--line);padding:14px;max-height:calc(100vh - 20px);overflow:auto}
select{width:100%;padding:6px;margin:4px 0 10px;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px}
.item{display:flex;gap:8px;align-items:center;width:100%;text-align:left;padding:6px 8px;margin:2px 0;border:1px solid transparent;
background:none;color:var(--fg);border-radius:6px;cursor:pointer;font:inherit}
.item:hover{background:var(--card)}
.item.active{background:var(--card);border-color:var(--accent)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;flex:none}
.dot.pass{background:var(--ok)}.dot.wrong,.dot.invalid{background:var(--bad)}.dot.names{background:var(--warn)}
main{padding:18px 24px;min-width:0}
h2{margin:0 0 4px;font-size:18px}
.prompt{margin:0 0 16px;padding:10px 12px;background:var(--card);border-left:3px solid var(--accent);border-radius:4px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.panel{border:1px solid var(--line);border-radius:10px;padding:12px;min-width:0}
.panel h3{margin:0 0 6px;font-size:15px}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-weight:600;font-size:13px}
.badge.pass{background:var(--okbg);color:var(--ok)}
.badge.wrong,.badge.invalid{background:var(--badbg);color:var(--bad)}
.badge.names{background:var(--warnbg);color:var(--warn)}
.reason{margin:6px 0;color:var(--muted);font-size:13px}
.circ{overflow-x:auto;margin:8px 0;border:1px dashed var(--line);border-radius:8px;padding:4px}
.muted{color:var(--muted)}
details{margin-top:6px}
.ttwrap{max-height:240px;overflow:auto;margin-top:6px}
table.tt{border-collapse:collapse;font:12px ui-monospace,Menlo,Consolas,monospace}
table.tt th,table.tt td{border:1px solid var(--line);padding:2px 6px;text-align:center}
table.tt th{background:var(--card);position:sticky;top:0}
table.tt .sep{border-left:2px solid var(--fg)}
table.tt td.bad{background:var(--badbg);color:var(--bad);font-weight:700}
.hint{color:var(--muted);font-size:13px;margin-top:14px}
footer{padding:16px 24px 30px;border-top:1px solid var(--line);color:var(--muted);font-size:13px;max-width:980px}
svg text{font:12px system-ui,sans-serif;fill:var(--fg)}
svg .small{font-size:10px;fill:var(--muted)}
@media (max-width:860px){.layout{grid-template-columns:1fr}aside{border-right:none;border-bottom:1px solid var(--line);max-height:240px}
.cols{grid-template-columns:1fr}.srow{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
<h1>__TITLE__</h1>
<p class="sub">__SUBTITLE__</p>
<div class="score" id="score"></div>
</header>
<div class="layout">
<aside>
<label for="filter" class="muted">Show</label>
<select id="filter">
<option value="all">All tests</option>
<option value="fix">Tuned correct, base wrong</option>
<option value="tuned_pass">Tuned correct</option>
<option value="tuned_fail">Tuned still wrong</option>
</select>
<div id="list"></div>
</aside>
<main id="main"></main>
</div>
<footer id="foot"></footer>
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
function circuitSVG(nl,v){
  const lvl=levels(nl);
  const maxL=nl.gates.length?Math.max(...nl.gates.map(g=>lvl[g.id])):0;
  const cols=[];for(let i=0;i<=maxL+1;i++)cols.push([]);
  nl.inputs.forEach(n=>cols[0].push({id:n,kind:'in'}));
  nl.gates.forEach(g=>cols[lvl[g.id]].push({id:g.id,kind:'gate',g:g}));
  Object.keys(nl.outputs).forEach(o=>cols[maxL+1].push({id:'out:'+o,kind:'out',name:o,src:nl.outputs[o]}));
  const COLW=150,ROWH=46,PADX=28,PADY=26,GW=70,GH=30,OW=104;
  const maxRows=Math.max(...cols.map(c=>c.length));
  const H=PADY*2+maxRows*ROWH,W=PADX*2+(maxL+1)*COLW+OW;
  const pos={};
  cols.forEach((col,li)=>{
    const off=(maxRows-col.length)*ROWH/2;
    col.forEach((n,i)=>{n.x=PADX+li*COLW;n.y=PADY+off+i*ROWH+ROWH/2;pos[n.id]=n;});
  });
  const right=id=>pos[id].kind==='in'?pos[id].x+24:pos[id].x+GW;
  let wires='',nodes='';
  function wire(src,dstX,dstY){
    const x1=right(src),y1=pos[src].y;
    const c=v[src]?'var(--wire1)':'var(--wire0)';
    wires+='<path d="M'+x1+' '+y1+' C'+(x1+45)+' '+y1+' '+(dstX-45)+' '+dstY+' '+dstX+' '+dstY+
      '" fill="none" stroke="'+c+'" stroke-width="2"/>';
  }
  cols.forEach(col=>col.forEach(n=>{
    if(n.kind==='gate'){
      n.g.inputs.forEach((s,i)=>wire(s,n.x,n.y+(n.g.inputs.length===1?0:(i===0?-8:8))));
    }else if(n.kind==='out'){wire(n.src,n.x,n.y);}
  }));
  cols.forEach(col=>col.forEach(n=>{
    if(n.kind==='in'){
      const on=v[n.id];
      nodes+='<g data-in="'+esc(n.id)+'" style="cursor:pointer" role="button" tabindex="0" aria-label="Toggle input '+esc(n.id)+'">'+
        '<circle cx="'+(n.x+12)+'" cy="'+n.y+'" r="12" fill="'+(on?'var(--okbg)':'var(--card)')+'" stroke="'+(on?'var(--ok)':'var(--line)')+'" stroke-width="2"/>'+
        '<text x="'+(n.x+12)+'" y="'+(n.y+4)+'" text-anchor="middle">'+(on?1:0)+'</text>'+
        '<text class="small" x="'+(n.x+12)+'" y="'+(n.y-17)+'" text-anchor="middle">'+esc(n.id)+'</text></g>';
    }else if(n.kind==='gate'){
      const on=v[n.id];
      nodes+='<rect x="'+n.x+'" y="'+(n.y-GH/2)+'" width="'+GW+'" height="'+GH+'" rx="6" fill="'+(on?'var(--okbg)':'var(--card)')+'" stroke="'+(on?'var(--ok)':'var(--line)')+'" stroke-width="2"/>'+
        '<text x="'+(n.x+GW/2-6)+'" y="'+(n.y+4)+'" text-anchor="middle">'+esc(n.g.type)+'</text>'+
        '<text class="small" x="'+(n.x+GW-8)+'" y="'+(n.y+4)+'" text-anchor="middle">'+v[n.id]+'</text>';
    }else{
      const on=v[n.src];
      nodes+='<rect x="'+n.x+'" y="'+(n.y-13)+'" width="'+OW+'" height="26" rx="13" fill="'+(on?'var(--okbg)':'var(--card)')+'" stroke="'+(on?'var(--ok)':'var(--line)')+'" stroke-width="2"/>'+
        '<circle cx="'+(n.x+14)+'" cy="'+n.y+'" r="5" fill="'+(on?'var(--ok)':'var(--wire0)')+'"/>'+
        '<text x="'+(n.x+24)+'" y="'+(n.y+4)+'">'+esc(n.name)+' = '+on+'</text>';
    }
  }));
  return '<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'">'+wires+nodes+'</svg>';
}
function tableHTML(t,m){
  const n=t.inputs.length,rows=1<<n;
  let h='<table class="tt"><thead><tr>'+t.inputs.map(i=>'<th>'+esc(i)+'</th>').join('');
  h+=t.outs.map(o=>'<th class="sep">'+esc(o)+'<br><small>expected</small></th>'+(m.got?'<th>'+esc(o)+'<br><small>produced</small></th>':'')).join('')+'</tr></thead><tbody>';
  for(let r=0;r<rows;r++){
    h+='<tr>'+r.toString(2).padStart(n,'0').split('').map(b=>'<td>'+b+'</td>').join('');
    t.outs.forEach(o=>{
      const e=t.expected[o][r];
      h+='<td class="sep">'+e+'</td>';
      if(m.got){const g=m.got[o][r];h+='<td class="'+(g===e?'':'bad')+'">'+g+'</td>';}
    });
    h+='</tr>';
  }
  return h+'</tbody></table>';
}
// PURE-END

const D=JSON.parse(document.getElementById('data').textContent);
const LABEL={pass:'Correct',wrong:'Wrong truth table',names:'Wrong signal names',invalid:'Invalid circuit'};
const state={sel:0,filter:'all',vals:{}};
const KEYS=['base','tuned'];

function visible(){
  return D.tests.map((t,i)=>({t,i})).filter(({t})=>{
    const b=t.models.base.status,u=t.models.tuned.status;
    if(state.filter==='fix')return u==='pass'&&b!=='pass';
    if(state.filter==='tuned_pass')return u==='pass';
    if(state.filter==='tuned_fail')return u!=='pass';
    return true;
  });
}
function renderScore(){
  document.getElementById('score').innerHTML=KEYS.map(k=>{
    const s=D.summary[k];
    return '<div class="srow"><strong>'+esc(D.labels[k])+'</strong>'+
      '<div class="bar"><div class="fill '+k+'" style="width:'+(100*s.correct/s.n)+'%"></div></div>'+
      '<span>'+s.correct+' of '+s.n+' correct ('+Math.round(100*s.correct/s.n)+'%, 95% interval '+s.low+'-'+s.high+'%) &middot; '+s.valid+' valid circuits</span></div>';
  }).join('');
}
function renderList(){
  const items=visible();
  document.getElementById('list').innerHTML=items.map(({t,i})=>
    '<button class="item'+(i===state.sel?' active':'')+'" data-i="'+i+'">'+
    '<span class="dot '+t.models.base.status+'" title="base: '+LABEL[t.models.base.status]+'"></span>'+
    '<span class="dot '+t.models.tuned.status+'" title="tuned: '+LABEL[t.models.tuned.status]+'"></span>'+
    '<span>'+esc(t.id)+'</span></button>').join('')||'<p class="muted">No tests match this filter.</p>';
  document.querySelectorAll('#list .item').forEach(b=>b.addEventListener('click',()=>select(+b.dataset.i)));
}
function zeros(nl){const o={};nl.inputs.forEach(n=>{o[n]=0;});return o;}
function select(i){
  state.sel=i;const t=D.tests[i];
  KEYS.forEach(k=>{state.vals[k]=t.models[k].netlist?zeros(t.models[k].netlist):{};});
  renderList();renderMain();
}
function renderCircuit(k){
  const t=D.tests[state.sel],m=t.models[k],box=document.getElementById('circ-'+k);
  if(!m.netlist){box.innerHTML='<p class="muted" style="padding:8px">No valid circuit to draw.</p>';return;}
  box.innerHTML=circuitSVG(m.netlist,sim(m.netlist,state.vals[k]));
  box.querySelectorAll('[data-in]').forEach(el=>{
    const flip=()=>{const n=el.getAttribute('data-in');state.vals[k][n]=1-state.vals[k][n];renderCircuit(k);};
    el.addEventListener('click',flip);
    el.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();flip();}});
  });
}
function renderMain(){
  const t=D.tests[state.sel];
  document.getElementById('main').innerHTML='<h2>'+esc(t.id)+'</h2><p class="prompt">'+esc(t.prompt)+'</p><div class="cols">'+
    KEYS.map(k=>{
      const m=t.models[k];
      return '<section class="panel"><h3>'+esc(D.labels[k])+'</h3><span class="badge '+m.status+'">'+LABEL[m.status]+'</span>'+
        '<div class="reason">'+esc(m.reason)+'</div><div class="circ" id="circ-'+k+'"></div>'+
        '<details><summary>Expected vs. produced truth table</summary><div class="ttwrap">'+tableHTML(t,m)+'</div></details></section>';
    }).join('')+'</div><p class="hint">Click a round input switch to flip it and watch the signals propagate. '+
    'Green means 1. The verdict comes from checking every input combination, not from these clicks.</p>';
  KEYS.forEach(renderCircuit);
}
document.getElementById('filter').addEventListener('change',e=>{
  state.filter=e.target.value;
  const items=visible();
  if(items.length&&!items.some(x=>x.i===state.sel))state.sel=items[0].i;
  renderList();select(state.sel);
});
document.getElementById('foot').innerHTML=esc(D.footer);
renderScore();select(0);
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
