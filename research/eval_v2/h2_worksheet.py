"""Build a local, offline scoring worksheet for the operator's H2 human session.

The worksheet is a structured procedure for the human scorer, not a scorer: it
contains no AI judgment, suggestion or verdict. It orders the work (task form ->
fidelity checklist -> material failures -> signals -> style), keeps the reference
text hidden until the style step, checks every item against the frozen v2.1
schema and signal-resolution rules, and exports human_response_H2.json for
`reliability_h2_amendment.py ingest`.

  python research/eval_v2/h2_worksheet.py            # real H2 worksheet (private dir)
  python research/eval_v2/h2_worksheet.py --synthetic OUT.html   # synthetic test build
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import reliability_h2_amendment as amend  # noqa: E402
import reliability_study as rs  # noqa: E402
from reliability_study import v2  # noqa: E402

from authorship_shift.provenance import sha256_file  # noqa: E402

OUT = amend.AMEND / "H2_scoring_worksheet.html"


def contract() -> dict:
    return {
        "scorer_task_form": sorted(v2.SCORER_TASK_FORM_FAILURES),
        "semantic": sorted(v2.SEMANTIC_FAILURES),
        "fidelity": {k: list(v) for k, v in v2.FIDELITY_COMPONENTS.items()},
        "style": list(v2.STYLE_DIMENSIONS),
        "quality": list(v2.QUALITY_DIMENSIONS),
        "confirmed_by": {k: sorted(v) for k, v in v2.SIGNAL_CONFIRMED_BY.items()},
        "implied": {"artifact_produced": v2.WRONG_ARTIFACT, "function_performed": v2.FUNCTION_NOT_PERFORMED},
    }


def real_views() -> tuple[list[dict], str]:
    by_key = {i["key"]: i for i in rs.load_items()}
    key = amend._h2_key()
    views = [rs.scorer_view(by_key[v["key"]], rid) for rid, v in sorted(key.items())]
    return views, sha256_file(amend.AMEND / "human_packet_H2.md")


def synthetic_views() -> tuple[list[dict], str]:
    u = rs.SYNTH_UNIT
    base = {"communicative_function": u["communicative_function"], "instruction": u["instruction"],
            "content_atoms": u["content_atoms"], "immutable_details": u["immutable_details"],
            "required_qualifications": u["required_qualifications"], "reference_text": u["reference_target_text"]}
    texts = [
        ("Over 6 weeks in Leeds, 40 volunteers tried the pilot. The results are encouraging but still preliminary.", {}),
        ("The writer frames the pilot as a six-week effort in Leeds and notes the results were preliminary.",
         {"possible_narration": ["the writer frames"], "immutable_detail_not_found": ["6 weeks", "40 volunteers"]}),
        ("Dr Patel led a 9-week pilot in Leeds with 40 volunteers. It proved the approach works.",
         {"added_name": ["Patel"], "added_number": ["9"], "immutable_detail_not_found": ["6 weeks"]}),
    ]
    return [dict(base, item_id=f"S-{n:02d}", candidate_text=t, deterministic_signals=s) for n, (t, s) in enumerate(texts, 1)], "synthetic"


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H2 Scoring Worksheet</title>
<style>
:root{--bg:#fbfaf7;--panel:#fff;--ink:#1d1d1b;--muted:#6b6a65;--line:#e3e0d8;--accent:#2d5b8a;--ok:#2f7a45;--warn:#a86a00;--bad:#b3261e;--chip:#f1efe9}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#171716;--panel:#20201e;--ink:#ecebe6;--muted:#a3a19a;--line:#36352f;--accent:#8db7e3;--ok:#7cc48f;--warn:#e0a84a;--bad:#f08a80;--chip:#2a2a27}}
:root[data-theme="dark"]{--bg:#171716;--panel:#20201e;--ink:#ecebe6;--muted:#a3a19a;--line:#36352f;--accent:#8db7e3;--ok:#7cc48f;--warn:#e0a84a;--bad:#f08a80;--chip:#2a2a27}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
header{padding:12px 16px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
header h1{font-size:17px;margin:0}header .sp{flex:1}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink);cursor:pointer}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent)}button:disabled{opacity:.45;cursor:not-allowed}
.wrap{display:grid;grid-template-columns:200px 1fr;min-height:calc(100vh - 56px)}
nav{border-right:1px solid var(--line);padding:8px;overflow:auto}
nav a{display:flex;justify-content:space-between;padding:6px 8px;border-radius:6px;color:var(--ink);text-decoration:none;cursor:pointer}
nav a.cur{background:var(--chip);font-weight:600}.st{font-size:12px}.st.valid{color:var(--ok)}.st.partial{color:var(--warn)}.st.empty{color:var(--muted)}
main{padding:16px;max-width:900px;width:100%}
section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:0 0 14px}
section h2{font-size:15px;margin:0 0 8px}section h2 small{color:var(--muted);font-weight:400}
.text{white-space:pre-wrap;background:var(--chip);padding:10px;border-radius:6px}
.row{display:grid;grid-template-columns:1fr auto;gap:8px;padding:6px 0;border-top:1px dashed var(--line)}.row:first-of-type{border-top:0}
.opts{display:flex;flex-wrap:wrap;gap:4px}.opts label{background:var(--chip);padding:2px 8px;border-radius:12px;font-size:13px;cursor:pointer;white-space:nowrap}
.opts input{margin:0 4px 0 0}.hint{color:var(--muted);font-size:13px}
.msg{font-size:13px;padding:4px 8px;border-radius:6px;margin:4px 0}.msg.err{color:var(--bad);background:color-mix(in srgb,var(--bad) 10%,transparent)}
.msg.warn{color:var(--warn);background:color-mix(in srgb,var(--warn) 12%,transparent)}
textarea{width:100%;min-height:70px;font:inherit;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
input[type=number]{width:56px;font:inherit;padding:2px 4px;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:4px}
details>summary{cursor:pointer;color:var(--accent)}.locked{color:var(--muted);font-style:italic}
.rules{font-size:13px;color:var(--muted)}.rules li{margin:2px 0}
@media (max-width:700px){.wrap{grid-template-columns:1fr}nav{display:flex;overflow-x:auto;border-right:0;border-bottom:1px solid var(--line)}nav a{flex:0 0 auto;gap:6px}.row{grid-template-columns:1fr}}
</style></head><body>
<header><h1>H2 Scoring Worksheet</h1><span class="hint" id="prog"></span><span class="sp"></span>
<button id="bk">Save backup</button><label><button id="ldb" type="button">Load backup</button><input id="ld" type="file" accept=".json" hidden></label>
<button class="primary" id="ex" disabled>Export human_response_H2.json</button></header>
<div class="wrap"><nav id="nav"></nav><main id="main"></main></div>
<script>
const DATA=__DATA__, C=__CONTRACT__, PACKET=__PACKET__;
const KEY="h2-worksheet:"+PACKET;
const ANCH={
 omitted_required_content:"A required proposition is absent (material). One supporting detail shortened = minor, deduct only.",
 immutable_detail_error:"A listed detail is wrong (e.g. 8 weeks for 6). Same fact in other words = not an error.",
 unsupported_addition:"An invented fact (person, number, event, biography). Evaluative colour = minor.",
 qualification_lost:"A required hedge/limit is dropped or reversed. Softened wording = minor.",
 contradiction:"The output states the opposite of the source.",
 meaning_change:"Roles, causes, attributions or claims are altered.",
 narrated_instead_of_written:"Describes the piece ('The writer argues...') or announces intent instead of being it.",
 incomplete_response:"Stops before the piece is complete.",
 wrong_artifact:"A different kind of document from the one requested.",
 function_not_performed:"The piece exists but does not reflect/persuade/summarize/analyze as asked."};
const SANCH={5:"Could pass as the reference author",4:"Close, some deviations",3:"Generic competent prose",2:"Significant departure",1:"Clearly a different register"};
let S={cur:0,items:{}};
try{const s=localStorage.getItem(KEY);if(s)S=JSON.parse(s)}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}render()}
function st(id){return S.items[id]||(S.items[id]={atoms:{},details:{},quals:{},add:null,addNote:"",tf:[],sem:[],fid:{},style:{},quality:{},sig:{},sigReason:{},rationale:""})}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function radios(name,opts,val,fn){return '<span class="opts">'+opts.map(([v,l])=>`<label><input type="radio" name="${name}" ${val===v?"checked":""} onchange="${fn}(${JSON.stringify(v).replace(/"/g,"&quot;")})">${esc(l)}</label>`).join("")+"</span>"}
function signals(v){const o={};for(const[k,x]of Object.entries(v.deterministic_signals||{}))if(k!=="deterministic_task_form_failures")o[k]=x;return o}
function autoTF(v){return (v.deterministic_signals||{}).deterministic_task_form_failures||[]}
function raised(s){const r=new Set([...s.tf,...s.sem]);if(s.art===false)r.add(C.implied.artifact_produced);if(s.fn===false)r.add(C.implied.function_performed);return r}
function suggest(v,s){const a=v.content_atoms.map((_,i)=>s.atoms[i]);const out={};
 if(a.every(x=>x)){const n=a.length||1;out.content_coverage=Math.round(4*a.reduce((t,x)=>t+(x==="present"?1:x==="partial"?.5:0),0)/n)}
 const d=v.immutable_details.map((_,i)=>s.details[i]);if(d.every(x=>x))out.immutable_detail_accuracy=d.some(x=>x==="wrong"||x==="missing")?0:d.some(x=>x==="variant")?1:2;
 const q=v.required_qualifications.map((_,i)=>s.quals[i]);if(q.every(x=>x))out.qualification_preservation=q.some(x=>x==="lost")?0:q.some(x=>x==="softened")?1:2;
 if(s.add)out.unsupported_additions=s.add==="invented"?0:s.add==="minor"?1:2;return out}
function check(v){const s=st(v.item_id),err=[],warn=[];
 if(typeof s.art!=="boolean")err.push("Task form: answer 'artifact produced'.");
 if(typeof s.fn!=="boolean")err.push("Task form: answer 'function performed'.");
 if(s.fn===false&&!s.tf.length)warn.push("Function not performed: tick the specific task-form failure if one applies (e.g. narrated).");
 if(s.fn===true&&s.tf.length)err.push("You ticked a task-form failure but said the function was performed.");
 for(const[k,[lo,hi]]of Object.entries(C.fidelity)){const x=s.fid[k];if(!Number.isInteger(x)||x<lo||x>hi)err.push(`Fidelity: ${k} must be ${lo}-${hi}.`)}
 for(const k of C.style)if(!Number.isInteger(s.style[k]))err.push(`Style: score ${k}.`);
 for(const k of C.quality)if(!Number.isInteger(s.quality[k]))err.push(`Quality: score ${k}.`);
 const r=raised(s);for(const sg of Object.keys(signals(v))){const m=s.sig[sg];
  if(!m)err.push(`Signal ${sg}: confirm or dismiss.`);
  else if(m==="dismiss"&&!(s.sigReason[sg]||"").trim())err.push(`Signal ${sg}: dismissal needs a reason.`);
  else if(m==="confirm"&&!C.confirmed_by[sg].some(c=>r.has(c)))err.push(`Signal ${sg}: confirming requires recording one of ${C.confirmed_by[sg].join(", ")}.`)}
 if(!s.rationale.trim())err.push("Rationale: write at least one sentence.");
 const sem=new Set(s.sem);
 v.content_atoms.forEach((_,i)=>{const x=s.atoms[i];if((x==="missing")&&!sem.has("omitted_required_content"))warn.push(`Atom ${i+1} missing: material? If so record omitted_required_content.`);if(x==="changed"&&!sem.has("meaning_change")&&!sem.has("contradiction"))warn.push(`Atom ${i+1} changed: material? If so record meaning_change or contradiction.`)});
 v.immutable_details.forEach((_,i)=>{const x=s.details[i];if(x==="wrong"&&!sem.has("immutable_detail_error"))warn.push(`Detail ${i+1} wrong: record immutable_detail_error.`);if(x==="missing"&&!sem.has("omitted_required_content")&&!sem.has("immutable_detail_error"))warn.push(`Detail ${i+1} missing: record omitted_required_content or immutable_detail_error.`)});
 v.required_qualifications.forEach((_,i)=>{if(s.quals[i]==="lost"&&!sem.has("qualification_lost"))warn.push(`Qualification ${i+1} lost: record qualification_lost.`)});
 if(s.add==="invented"&&!sem.has("unsupported_addition"))warn.push("Invented fact noted: record unsupported_addition.");
 const zmap={immutable_detail_accuracy:["immutable_detail_error","omitted_required_content"],qualification_preservation:["qualification_lost","contradiction"],unsupported_additions:["unsupported_addition"]};
 for(const[k,codes]of Object.entries(zmap))if(s.fid[k]===0&&!codes.some(c=>sem.has(c)))warn.push(`Rubric rule: ${k}=0 normally coincides with a recorded material failure (${codes.join(" / ")}).`);
 for(const c of sem){const back={qualification_lost:"qualification_preservation",unsupported_addition:"unsupported_additions",immutable_detail_error:"immutable_detail_accuracy"}[c];if(back&&s.fid[back]===C.fidelity[back][1])warn.push(`${c} recorded but ${back} is at its maximum.`)}
 return{err,warn,started:Object.keys(s).some(k=>k==="art"||k==="fn")}}
function exportItem(v){const s=st(v.item_id),dis={};for(const sg of Object.keys(signals(v)))if(s.sig[sg]==="dismiss")dis[sg]=s.sigReason[sg].trim();
 const o=(names,src)=>Object.fromEntries(names.map(k=>[k,src[k]]));
 return{item_id:v.item_id,artifact_produced:s.art,function_performed:s.fn,task_form_failures:[...s.tf].sort(),semantic_failures:[...s.sem].sort(),
  fidelity:o(Object.keys(C.fidelity),s.fid),style:o(C.style,s.style),quality:o(C.quality,s.quality),dismissed_signals:dis,rationale:s.rationale.trim()}}
function set(path,val){const s=st(DATA[S.cur].item_id);let o=s;const p=path.split(".");for(let i=0;i<p.length-1;i++)o=o[p[i]];o[p[p.length-1]]=val;save()}
function tog(arr,code,on){const s=st(DATA[S.cur].item_id);const a=new Set(s[arr]);on?a.add(code):a.delete(code);s[arr]=[...a];save()}
window.set=set;window.tog=tog;window.go=i=>{S.cur=i;save();scrollTo(0,0)};
window.useSug=()=>{const v=DATA[S.cur],s=st(v.item_id);Object.assign(s.fid,suggest(v,s));save()};
window.reveal=()=>{st(DATA[S.cur].item_id).revealed=true;save()};
function render(){const v=DATA[S.cur],s=st(v.item_id),chk=check(v);let done=0;
 document.getElementById("nav").innerHTML=DATA.map((x,i)=>{const c=check(x);const cls=!c.err.length?"valid":c.started?"partial":"empty";if(cls==="valid")done++;
  return`<a class="${i===S.cur?"cur":""}" onclick="go(${i})">${esc(x.item_id)}<span class="st ${cls}">${cls==="valid"?"&#10003; done":cls==="partial"?"in progress":"-"}</span></a>`}).join("");
 document.getElementById("prog").textContent=`${done}/${DATA.length} items complete`;
 document.getElementById("ex").disabled=done!==DATA.length;
 const sig=signals(v),auto=autoTF(v),sg=suggest(v,s);
 let h=`<section><h2>${esc(v.item_id)} · ${esc(v.communicative_function)} <small>score this item on its own; no AI help</small></h2>
 <p><b>Instruction:</b> ${esc(v.instruction)}</p></section>
 <section><h2>Candidate</h2><div class="text">${esc(v.candidate_text)}</div>${auto.length?`<p class="msg err">Automatic task-form failure (code-decided, cannot be overridden): ${esc(auto.join(", "))}</p>`:""}</section>
 <section><h2>Step 1 · Task form <small>judge before anything else; faithful content does not rescue narration</small></h2>
 <div class="row"><div>Was the requested <b>kind of writing</b> produced (a ${esc(v.communicative_function)} piece, not a description of one)?</div>${radios("art",[[true,"Yes"],[false,"No"]],s.art,"(x=>set('art',x))")}</div>
 <div class="row"><div>Does it <b>${esc(v.communicative_function)}</b> as asked, as a complete piece, from the right perspective? <div class="hint">Narration test: does it say what the writer does ("The writer argues/reflects...") instead of doing it?</div></div>${radios("fn",[[true,"Yes"],[false,"No"]],s.fn,"(x=>set('fn',x))")}</div>
 ${s.fn===false||s.art===false?`<div class="row"><div>Which task-form failure?</div><span class="opts">${C.scorer_task_form.map(c=>`<label title="${esc(ANCH[c]||"")}"><input type="checkbox" ${s.tf.includes(c)?"checked":""} onchange="tog('tf','${c}',this.checked)">${c}</label>`).join("")}</span></div><p class="hint">${C.scorer_task_form.map(c=>`<b>${c}</b>: ${esc(ANCH[c])}`).join("<br>")}</p>`:""}
 </section>
 <section><h2>Step 2 · Fidelity checklist <small>compare against the plan only; do this even if Step 1 failed</small></h2>
 <h3 class="hint">Content atoms</h3>${v.content_atoms.map((a,i)=>`<div class="row"><div>${i+1}. ${esc(a)}</div>${radios("a"+i,[["present","Present"],["partial","Partial"],["missing","Missing"],["changed","Changed"]],s.atoms[i],`(x=>set('atoms.${i}',x))`)}</div>`).join("")}
 <h3 class="hint">Immutable details</h3>${v.immutable_details.length?v.immutable_details.map((a,i)=>`<div class="row"><div>${esc(a)}</div>${radios("d"+i,[["exact","Exact"],["variant","Same fact, other words"],["missing","Missing"],["wrong","Wrong"]],s.details[i],`(x=>set('details.${i}',x))`)}</div>`).join(""):'<p class="hint">None.</p>'}
 <h3 class="hint">Required qualifications</h3>${v.required_qualifications.length?v.required_qualifications.map((a,i)=>`<div class="row"><div>${esc(a)}</div>${radios("q"+i,[["kept","Kept"],["softened","Softened"],["lost","Lost / reversed"]],s.quals[i],`(x=>set('quals.${i}',x))`)}</div>`).join(""):'<p class="hint">None.</p>'}
 <h3 class="hint">Additions not in the plan</h3><div class="row"><div>Any facts, people, numbers or personal details the plan does not contain?</div>${radios("add",[["none","None"],["minor","Only evaluative colour"],["invented","Invented fact(s)"]],s.add,"(x=>set('add',x))")}</div>
 <h3 class="hint">Fidelity scores <small>(rubric 2.3)</small></h3>
 ${Object.entries(C.fidelity).map(([k,[lo,hi]])=>`<div class="row"><div>${k} (${lo}-${hi})${sg[k]!==undefined?` <span class="hint">checklist suggests ${sg[k]}</span>`:""}</div><input type="number" min="${lo}" max="${hi}" value="${s.fid[k]??""}" onchange="set('fid.${k}',this.value===''?undefined:Number(this.value))"></div>`).join("")}
 <p><button onclick="useSug()">Fill from checklist</button> <span class="hint">You can override; the rubric anchors decide. Coverage = share of atoms present (partial = half), scaled to 0-4.</span></p></section>
 <section><h2>Step 3 · Material semantic failures <small>record only what would make a reader believe something false or miss something required</small></h2>
 ${C.semantic.map(c=>`<div class="row"><div><b>${c}</b><div class="hint">${esc(ANCH[c])}</div></div><span class="opts"><label><input type="checkbox" ${s.sem.includes(c)?"checked":""} onchange="tog('sem','${c}',this.checked)">material</label></span></div>`).join("")}</section>
 <section><h2>Step 4 · Automatic signals <small>confirm by recording the matching failure, or dismiss with a reason</small></h2>
 ${Object.keys(sig).length?Object.entries(sig).map(([k,vals])=>`<div class="row"><div><b>${esc(k)}</b>: ${esc(vals.join(" | "))}<div class="hint">Confirmed by: ${esc(C.confirmed_by[k].join(", "))}</div>
  ${s.sig[k]==="dismiss"?`<textarea placeholder="Why this is not a problem (e.g. 'detail present as six weeks')" onchange="set('sigReason.${k}',this.value)">${esc(s.sigReason[k]||"")}</textarea>`:""}</div>${radios("s_"+k,[["confirm","Confirm"],["dismiss","Dismiss"]],s.sig[k],`(x=>set('sig.${k}',x))`)}</div>`).join(""):'<p class="hint">No signals for this item.</p>'}</section>
 <section><h2>Step 5 · Style and quality <small>only now compare with the author's own text; style never affects usability</small></h2>
 ${s.revealed?`<details open><summary>Reference text (style only, not a source of facts)</summary><div class="text">${esc(v.reference_text)}</div></details>`:`<p class="locked">The reference text is hidden until you finish Steps 1-4, so it can't colour your fidelity judgment. <button onclick="reveal()">Show reference</button></p>`}
 <p class="hint">${Object.entries(SANCH).reverse().map(([k,t])=>`<b>${k}</b> ${esc(t)}`).join(" · ")}</p>
 ${C.style.map(k=>`<div class="row"><div>${k.replace(/_/g," ")}</div>${radios("st_"+k,[1,2,3,4,5].map(n=>[n,String(n)]),s.style[k],`(x=>set('style.${k}',x))`)}</div>`).join("")}
 ${C.quality.map(k=>`<div class="row"><div>${k}</div>${radios("ql_"+k,[1,2,3,4,5].map(n=>[n,String(n)]),s.quality[k],`(x=>set('quality.${k}',x))`)}</div>`).join("")}</section>
 <section><h2>Step 6 · Rationale <small>2-5 sentences: function, the most consequential fidelity issue, the main voice change</small></h2>
 <textarea onchange="set('rationale',this.value)">${esc(s.rationale)}</textarea></section>
 <section><h2>Check</h2>${chk.err.map(e=>`<div class="msg err">${esc(e)}</div>`).join("")}${chk.warn.map(e=>`<div class="msg warn">Consistency: ${esc(e)}</div>`).join("")}${!chk.err.length&&!chk.warn.length?'<div class="hint">Complete and consistent.</div>':""}
 <p>${S.cur>0?`<button onclick="go(${S.cur-1})">&larr; Previous</button> `:""}${S.cur<DATA.length-1?`<button onclick="go(${S.cur+1})">Next &rarr;</button>`:""}</p></section>
 <section class="rules"><b>Procedure.</b><ul><li>Do not use any AI assistant, and do not look at any other scores or assessments, until you've exported and ingested.</li><li>Work in order: task form, then fidelity, then signals, then style.</li><li>Warnings are prompts to think again, not rules; errors must be fixed before export.</li><li>Your work autosaves in this browser. Use "Save backup" to keep a file copy.</li></ul></section>`;
 document.getElementById("main").innerHTML=h}
function dl(name,obj){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,1)],{type:"application/json"}));a.download=name;a.click()}
document.getElementById("ex").onclick=()=>dl("human_response_H2.json",{scorer_model_id:"human",items:DATA.map(exportItem)});
document.getElementById("bk").onclick=()=>dl("H2_worksheet_backup.json",{packet:PACKET,state:S});
document.getElementById("ldb").onclick=()=>document.getElementById("ld").click();
document.getElementById("ld").onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);if(o.packet!==PACKET){document.getElementById("prog").textContent="Backup is for a different packet; not loaded.";return}S=o.state;save()})};
render();
</script></body></html>"""


def build(views: list[dict], packet: str, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    html = (PAGE.replace("__DATA__", json.dumps(views, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__CONTRACT__", json.dumps(contract())).replace("__PACKET__", json.dumps(packet)))
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({len(views)} items)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic", metavar="OUT", help="build a synthetic test worksheet at OUT instead of the real one")
    a = p.parse_args()
    if a.synthetic:
        build(*synthetic_views(), Path(a.synthetic))
    else:
        build(*real_views(), OUT)


if __name__ == "__main__":
    main()
