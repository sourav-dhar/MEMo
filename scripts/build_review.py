"""Build review/index.html: a local, self-contained corpus review tool.

Usage:  python scripts/build_review.py && open review/index.html

Shows each FreshCorpus doc beside its source article, with automatic checks:
  - numbers in the doc that appear in NO collected article for the topic (likely invented)
  - real-person / allegation language (needs a careful attribution read)
  - attribution density, length
  - eval questions whose wording leaks into a doc
Decisions (approve / edit / reject + notes) persist in the browser (localStorage)
and export as JSON. Nothing leaves your machine. review/ is gitignored because it
embeds third-party article text.
"""

import html
import json
import re
import sys
from pathlib import Path

from memo.corpus import load_corpus

ROOT = Path("data/freshcorpus")
EVAL = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "eval"  # e.g. data/freshcorpus/eval_v2
SENSITIVE = re.compile(
    r"\b(affair|spy|spies|espionage|intelligence|smuggl\w*|unfaithful|crimes?|criminal|fraud|"
    r"lawsuit|sued|antitrust|resign\w*|sack\w*|testif\w*|alleg\w*|scandal|misconduct)\b",
    re.I,
)
ATTRIB = re.compile(
    r"\b(per |according to|reported|said|told|wrote|announced|confirmed|stated|noted|"
    r"described|according)\b",
    re.I,
)
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def norm_num(s: str) -> str:
    return s.replace(",", "").rstrip(".")


def significant(num: str) -> bool:
    n = norm_num(num)
    return len(n.replace(".", "")) >= 2  # ignore bare single digits


def front_matter(path: Path) -> dict:
    meta = {}
    m = re.match(r"\A---\n(.*?)\n---\n", path.read_text(), re.S)
    for line in (m.group(1) if m else "").splitlines():
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    return meta


def mark_numbers(body: str, haystack: str) -> tuple[str, list[str]]:
    missing: list[str] = []

    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if significant(tok) and norm_num(tok) not in haystack:
            missing.append(norm_num(tok))
            return f'<mark class="num">{html.escape(tok)}</mark>'
        return html.escape(tok)

    out, last = [], 0
    for m in NUM.finditer(body):
        out.append(html.escape(body[last : m.start()]))
        out.append(repl(m))
        last = m.end()
    out.append(html.escape(body[last:]))
    return "".join(out), missing


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def leak(question: str, doc_text: str) -> bool:
    """True when 6+ consecutive question words appear verbatim in a doc."""
    qw = words(question)
    dw = " " + " ".join(words(doc_text)) + " "
    return any(" " + " ".join(qw[i : i + 6]) + " " in dw for i in range(max(0, len(qw) - 5)))


def main() -> None:
    docs = load_corpus(ROOT)
    metas = {p.stem: front_matter(p) for p in ROOT.glob("*.md")}
    raw: dict[str, list[dict]] = {}
    hay: dict[str, str] = {}
    for p in (ROOT / "raw").glob("*.json"):
        arts = json.loads(p.read_text())
        raw[p.stem] = arts
        hay[p.stem] = " ".join(a["content"] + " " + a["title"] for a in arts).replace(",", "")

    items = []
    for d in docs:
        topic = d.id.split("-")[0]
        meta = metas[d.id]
        body_html, missing = mark_numbers(d.text, hay.get(topic, ""))
        nwords = len(d.text.split())
        flags = []
        if missing:
            flags.append(
                f"{len(set(missing))} unverified number(s): {', '.join(sorted(set(missing))[:6])}"
            )
        if SENSITIVE.search(d.text):
            flags.append("real-person / allegation language: check attribution")
        if len(ATTRIB.findall(d.text)) < 2:
            flags.append("few attributions (<2)")
        if not 200 <= nwords <= 520:
            flags.append(f"length {nwords} words")
        arts = raw.get(topic, [])
        primary = next((i for i, a in enumerate(arts) if a["url"] == meta.get("source")), -1)
        items.append(
            {
                "id": d.id,
                "topic": topic,
                "title": d.title,
                "tags": d.topics,
                "date": meta.get("date", ""),
                "source": meta.get("source", ""),
                "body_html": body_html,
                "words": nwords,
                "flags": flags,
                "primary": primary,
            }
        )

    all_text = {d.id: d.text for d in docs}
    evals = []
    for p in sorted(EVAL.glob("*.json")):
        data = json.loads(p.read_text())
        for q in data.get("answerable", []):
            leaked = [i for i, t in all_text.items() if leak(q["question"], t)]
            missing_docs = [
                s for s in q.get("docs", []) if not any(i.endswith(s) or s in i for i in all_text)
            ]
            evals.append(
                {
                    "topic": p.stem,
                    "kind": "answerable",
                    **q,
                    "leaks": leaked,
                    "bad_docs": missing_docs,
                }
            )
        for q in data.get("unanswerable", []):
            evals.append(
                {"topic": p.stem, "kind": "unanswerable", **q, "leaks": [], "bad_docs": []}
            )

    sources = {
        t: [
            {
                "title": a["title"],
                "url": a["url"],
                "source": a["source"],
                "published": a["published"][:16],
                "content": a["content"],
            }
            for a in arts
        ]
        for t, arts in raw.items()
    }
    payload = json.dumps({"items": items, "evals": evals, "sources": sources}).replace("</", "<\\/")
    out = Path("review")
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(TEMPLATE.replace("/*DATA*/", payload))
    flagged = sum(1 for i in items if i["flags"])
    leaks = sum(1 for e in evals if e["leaks"])
    print(
        f"review/index.html: {len(items)} docs ({flagged} flagged), {len(evals)} eval items ({leaks} leaking)"
    )


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FreshCorpus review</title>
<style>
:root{--paper:#f6f1e7;--panel:#fbf8f1;--ink:#1c1a17;--mute:#5c5446;--rule:#d9d0bd;--acc:#a83415;--ok:#2f6b3a;--warn:#8a5a00;--bad:#a83415;
--serif:Georgia,'Iowan Old Style','Palatino Linotype',serif;--sans:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif}
*{box-sizing:border-box}html,body{height:100%}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 var(--sans);display:grid;grid-template-columns:300px 1fr;grid-template-rows:auto 1fr;grid-template-areas:"top top" "nav main"}
::selection{background:#e9c9bd}
header{grid-area:top;display:flex;gap:16px;align-items:center;padding:10px 18px;border-bottom:1px solid var(--rule);background:var(--panel)}
header h1{font:700 18px var(--serif);margin:0;letter-spacing:.2px}
header .sp{flex:1}
.tabs button,.act button,.btn{font:600 13px var(--sans);border:1px solid var(--ink);background:transparent;color:var(--ink);padding:6px 12px;border-radius:3px;cursor:pointer}
.tabs button[aria-pressed=true]{background:var(--ink);color:var(--paper)}
button:focus-visible,select:focus-visible,textarea:focus-visible,a:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.btn:hover,.act button:hover{background:#ece4d2}
nav{grid-area:nav;overflow:auto;border-right:1px solid var(--rule);background:var(--panel);padding:8px 0}
nav h3{margin:14px 16px 4px;font:700 11px var(--sans);letter-spacing:1.4px;text-transform:uppercase;color:var(--mute)}
nav a{display:flex;gap:8px;align-items:flex-start;padding:7px 16px;color:var(--ink);text-decoration:none;border-left:3px solid transparent;font-size:13px;line-height:1.35;cursor:pointer}
nav a:hover{background:#efe8d6}nav a[aria-current=true]{background:#efe8d6;border-left-color:var(--acc)}
.dot{flex:none;width:9px;height:9px;border-radius:50%;margin-top:5px;border:1.5px solid var(--mute)}
.dot.approve{background:var(--ok);border-color:var(--ok)}.dot.edit{background:var(--warn);border-color:var(--warn)}.dot.reject{background:var(--bad);border-color:var(--bad)}
.fl{margin-left:auto;color:var(--warn);font-weight:700}
main{grid-area:main;overflow:auto;padding:20px 28px 110px}
.split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:28px}
@media(max-width:1100px){.act{left:0}body{grid-template-columns:1fr;grid-template-areas:"top" "nav" "main"}nav{max-height:30vh}.split{grid-template-columns:1fr}}
h2{font:700 24px/1.2 var(--serif);margin:0 0 6px;text-wrap:balance}
.meta{color:var(--mute);font-size:13px;margin-bottom:10px}
.tag{display:inline-block;border:1px solid var(--rule);padding:1px 7px;border-radius:10px;font-size:12px;margin:0 4px 4px 0;color:var(--mute)}
.flags{margin:10px 0;display:flex;flex-direction:column;gap:6px}
.flag{border:1px solid #d9b46a;background:#f7ecd2;color:#5e3f00;padding:6px 10px;border-radius:3px;font-size:13px}
.flag.clean{border-color:#9cc3a3;background:#e3f0e5;color:#1f4a28}
.body{font:17px/1.65 var(--serif);max-width:68ch;white-space:pre-wrap}
mark.num{background:#f3b9a6;color:#4a1100;border-radius:2px;padding:0 2px;border-bottom:2px solid var(--bad)}
.pane h4{font:700 11px var(--sans);letter-spacing:1.4px;text-transform:uppercase;color:var(--mute);margin:0 0 8px}
select{width:100%;font:13px var(--sans);padding:6px;border:1px solid var(--ink);background:var(--paper);margin-bottom:8px}
.src{font:14px/1.6 var(--serif);white-space:pre-wrap;max-height:62vh;overflow:auto;padding:12px 14px;border:1px solid var(--rule);background:var(--panel);max-width:68ch}
.act{position:fixed;left:300px;right:0;bottom:0;z-index:5;background:var(--panel);border-top:1px solid var(--rule);padding:12px 28px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.act .ok[aria-pressed=true]{background:var(--ok);color:#fff;border-color:var(--ok)}
.act .ed[aria-pressed=true]{background:var(--warn);color:#fff;border-color:var(--warn)}
.act .rj[aria-pressed=true]{background:var(--bad);color:#fff;border-color:var(--bad)}
textarea{flex:1;min-width:220px;font:14px var(--sans);padding:6px 8px;border:1px solid var(--ink);background:var(--paper);height:36px;resize:vertical}
kbd{font:600 11px var(--sans);border:1px solid var(--rule);padding:0 5px;border-radius:3px;color:var(--mute)}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
td.ctx{color:var(--mute);font-size:13px;max-width:32ch}
th{font:700 11px var(--sans);letter-spacing:1.2px;text-transform:uppercase;color:var(--mute)}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:700}
.pill.leak{background:#f3b9a6;color:#4a1100}.pill.okp{background:#cfe6d3;color:#1f4a28}.pill.un{background:#e7dfc9;color:#5c5446}
.progress{font-size:13px;color:var(--mute)}
</style></head><body>
<header><h1>FreshCorpus review</h1>
<div class="tabs"><button id="tDocs" aria-pressed="true">Documents</button> <button id="tEval" aria-pressed="false">Eval sets</button></div>
<span class="sp"></span><span class="progress" id="prog"></span>
<button class="btn" id="exp">Export decisions</button></header>
<nav id="nav" aria-label="Documents"></nav>
<main id="main" tabindex="-1"></main>
<script>
const D=/*DATA*/;
const KEY='freshcorpus-review-v1';
let dec=JSON.parse(localStorage.getItem(KEY)||'{}');let cur=0,view='docs',srcIdx={};
const $=s=>document.querySelector(s);
const save=()=>{localStorage.setItem(KEY,JSON.stringify(dec));renderNav();prog()};
function prog(){const n=D.items.length,a=D.items.filter(i=>(dec[i.id]||{}).s==='approve').length,e=D.items.filter(i=>(dec[i.id]||{}).s==='edit').length,r=D.items.filter(i=>(dec[i.id]||{}).s==='reject').length;
$('#prog').textContent=`${a} approved · ${e} to edit · ${r} rejected · ${n-a-e-r} pending of ${n}`}
function renderNav(){const nav=$('#nav');let h='',last='';
D.items.forEach((it,i)=>{if(it.topic!==last){h+=`<h3>${it.topic}</h3>`;last=it.topic}
const s=(dec[it.id]||{}).s||'';
h+=`<a role="button" tabindex="0" data-i="${i}" ${i===cur&&view==='docs'?'aria-current="true"':''}><span class="dot ${s}" title="${s||'pending'}"></span><span>${esc(it.title)}</span>${it.flags.length?`<span class="fl" title="${it.flags.length} flag(s)">${it.flags.length}!</span>`:''}</a>`});
nav.innerHTML=h;nav.querySelectorAll('a').forEach(a=>{a.onclick=()=>go(+a.dataset.i);a.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go(+a.dataset.i)}}})}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function go(i){cur=Math.max(0,Math.min(D.items.length-1,i));view='docs';tabs();renderDoc();renderNav();$('#main').scrollTop=0}
function renderDoc(){const it=D.items[cur],d=dec[it.id]||{},arts=D.sources[it.topic]||[];
const si=srcIdx[it.id]!==undefined?srcIdx[it.id]:(it.primary>=0?it.primary:0);const a=arts[si];
const opts=arts.map((x,i)=>`<option value="${i}" ${i===si?'selected':''}>${esc((x.published||'').slice(5,16))} · ${esc(x.source)} · ${esc(x.title.slice(0,70))}${i===it.primary?'  [cited source]':''}</option>`).join('');
const flags=it.flags.length?it.flags.map(f=>`<div class="flag">${esc(f)}</div>`).join(''):'<div class="flag clean">No automatic flags</div>';
$('#main').innerHTML=`<div class="split"><section><h2>${esc(it.title)}</h2>
<div class="meta">${esc(it.date)} · ${it.words} words · ${it.tags.map(t=>`<span class="tag">${esc(t)}</span>`).join('')}</div>
<div class="flags">${flags}</div><div class="body">${it.body_html}</div></section>
<section class="pane"><h4>Source articles (${arts.length}) - highlighted numbers were not found in any of them</h4>
<select id="sel" aria-label="Source article">${opts}</select>
${a?`<div class="meta"><a href="${esc(a.url)}" target="_blank" rel="noopener">${esc(a.url)}</a></div><div class="src">${esc(a.content)}</div>`:'<div class="meta">no source text</div>'}</section></div>
<div class="act"><button class="ok" aria-pressed="${d.s==='approve'}" id="bA">Approve <kbd>a</kbd></button>
<button class="ed" aria-pressed="${d.s==='edit'}" id="bE">Needs edit <kbd>e</kbd></button>
<button class="rj" aria-pressed="${d.s==='reject'}" id="bR">Reject <kbd>r</kbd></button>
<textarea id="note" aria-label="Note" placeholder="Note (what to fix)…">${esc(d.n||'')}</textarea>
<span class="meta"><kbd>j</kbd> next · <kbd>k</kbd> previous</span></div>`;
$('#sel').onchange=e=>{srcIdx[it.id]=+e.target.value;renderDoc()};
const set=s=>{dec[it.id]={...(dec[it.id]||{}),s:(dec[it.id]||{}).s===s?'':s};save();renderDoc()};
$('#bA').onclick=()=>set('approve');$('#bE').onclick=()=>set('edit');$('#bR').onclick=()=>set('reject');
$('#note').oninput=e=>{dec[it.id]={...(dec[it.id]||{}),n:e.target.value};localStorage.setItem(KEY,JSON.stringify(dec))}}
function renderEval(){const rows=D.evals.map(e=>`<tr><td>${esc(e.topic)}</td><td><span class="pill ${e.kind==='answerable'?'okp':'un'}">${e.kind}</span></td>
<td>${esc(e.question)}</td><td>${esc(e.answer||e.why_unanswerable||'')}</td><td class="ctx">${esc(e.context||'')}</td><td>${e.hops||''}</td>
<td>${e.leaks.length?`<span class="pill leak">leaks into ${e.leaks.map(esc).join(', ')}</span>`:(e.bad_docs.length?`<span class="pill leak">unknown doc ${esc(e.bad_docs.join(','))}</span>`:'<span class="pill okp">clean</span>')}</td></tr>`).join('');
$('#main').innerHTML=`<h2>Eval sets</h2><div class="meta">Leak = six consecutive question words appear verbatim in a corpus doc. Check each answer is derivable from the named docs.</div>
<table><thead><tr><th>Topic</th><th>Kind</th><th>Question</th><th>Answer / why unanswerable</th><th>Supporting context</th><th>Hops</th><th>Check</th></tr></thead><tbody>${rows}</tbody></table>`}
function tabs(){$('#tDocs').setAttribute('aria-pressed',view==='docs');$('#tEval').setAttribute('aria-pressed',view==='eval');$('#nav').style.display=view==='docs'?'':'none'}
$('#tDocs').onclick=()=>go(cur);$('#tEval').onclick=()=>{view='eval';tabs();renderEval();renderNav()};
$('#exp').onclick=()=>{const out=D.items.map(i=>({id:i.id,status:(dec[i.id]||{}).s||'pending',note:(dec[i.id]||{}).n||'',flags:i.flags}));
const b=new Blob([JSON.stringify(out,null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='review-decisions.json';a.click()};
document.addEventListener('keydown',e=>{if(view!=='docs'||['TEXTAREA','SELECT'].includes(e.target.tagName))return;
if(e.key==='j')go(cur+1);else if(e.key==='k')go(cur-1);else if(e.key==='a')$('#bA').click();else if(e.key==='e')$('#bE').click();else if(e.key==='r')$('#bR').click()});
renderNav();prog();go(0);
</script></body></html>"""

if __name__ == "__main__":
    main()
