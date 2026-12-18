"""
06_label_viewer.py — build label_viewer.html: a one-file, offline viewer for the hand-labelled conversations.

Open label_viewer.html in any browser (no server, no internet). For each of the 40 labelled calls it shows
  - the PII-masked transcript with the same turn ids the LLM sees ([U2] customer, [B3] staff)
  - the reference labels with their reasons; cited turn ids are clickable and highlight the turn
  - optionally the final model's labels (qwen3:8b + v4) next to them, with agreement marks

Sources
  data/eval_labeled.jsonl   human labels (eval, 20 calls)
  data/dev_labeled.jsonl    labels drafted with an AI assistant, reviewed call by call and corrected by the author (dev, 20 calls; REPORT.md §4.2)
  data/conv_masked.parquet  transcripts (PII-masked)
  outputs/labels/eval__zero__v4__qwen3-8b.jsonl, outputs/labels/all__zero__v4__qwen3-8b.jsonl   model labels

Usage
  python 06_label_viewer.py            # writes label_viewer.html
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA, LABELS, OUT = Path("data"), Path("outputs/labels"), Path("label_viewer.html")
SETS = {
    "eval": (DATA / "eval_labeled.jsonl", LABELS / "eval__zero__v4__qwen3-8b.jsonl",
             "Human labels, written by hand from the REPORT.md definitions. Used as ground truth for E1–E4."),
    "dev": (DATA / "dev_labeled.jsonl", LABELS / "all__zero__v4__qwen3-8b.jsonl",
            "Reviewed labels. Drafted with an AI assistant, then reviewed call by call and corrected by the author (5 labels in 2 calls changed). Used only for prompt tuning."),
}


def read_jsonl(p: Path) -> dict[int, dict]:
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return {int(r["conversation_id"]): r for r in rows}


def main() -> None:
    conv = pd.read_parquet(DATA / "conv_masked.parquet")
    items = []
    for split, (gold_p, model_p, _) in SETS.items():
        gold, model = read_jsonl(gold_p), read_jsonl(model_p) if model_p.exists() else {}
        for cid, g in sorted(gold.items()):
            turns = []
            for i, (spk, txt) in enumerate(conv.loc[cid, "_turns"], 1):
                tid = ("U" if str(spk).strip().lower() == "customer" else "B") + str(i)
                turns.append([tid, str(spk), " ".join(str(txt).split())])
            m = {k: v for k, v in model.get(cid, {}).items()
                 if k not in ("attempts", "prompt_tokens", "latency_s", "bad_evidence")}
            items.append({"id": cid, "split": split, "turns": turns, "gold": g, "model": m})
    notes = {k: v[2] for k, v in SETS.items()}
    html = TEMPLATE.replace("__DATA__", json.dumps({"items": items, "notes": notes}, ensure_ascii=False)
                            .replace("</", "<\\/"))
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({len(items)} conversations, {OUT.stat().st_size / 1024:.0f} KB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label viewer — BrownBox support calls</title>
<style>
  :root {
    --bg: #f7f7f5; --surface: #ffffff; --ink: #191919; --ink2: #5f5f5f; --ink3: #8a8a8a; --line: #e4e4e0;
    --accent: #257de0; --accent-soft: #e8f1fc; --cust: #fff6e8; --cust-line: #f2c27a;
    --ok: #0a8a1f; --ok-soft: #e6f5e8; --bad: #c93334; --bad-soft: #fbe9e9; --hl: #fff1a8;
    --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; }
  body { font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--ink); background: var(--bg);
         display: grid; grid-template-rows: auto 1fr; }
  header { display: flex; align-items: center; gap: 16px; padding: 10px 18px; background: var(--surface);
           border-bottom: 1px solid var(--line); flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0; font-weight: 650; }
  header .sub { color: var(--ink2); font-size: 12.5px; }
  header .spacer { flex: 1; }
  .seg { display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
  .seg button { border: 0; background: var(--surface); padding: 5px 12px; font: inherit; font-size: 13px; color: var(--ink2); cursor: pointer; }
  .seg button + button { border-left: 1px solid var(--line); }
  .seg button[aria-pressed="true"] { background: var(--accent); color: #fff; }
  label.toggle { display: inline-flex; gap: 6px; align-items: center; font-size: 13px; color: var(--ink2); cursor: pointer; }
  main { display: grid; grid-template-columns: 270px minmax(0, 1fr) minmax(0, 1.05fr); min-height: 0; }
  /* list */
  #list { border-right: 1px solid var(--line); overflow: auto; background: var(--surface); }
  #list .tools { position: sticky; top: 0; background: var(--surface); padding: 10px; border-bottom: 1px solid var(--line); display: grid; gap: 8px; }
  #list input[type=search], #list select { width: 100%; padding: 6px 8px; border: 1px solid var(--line); border-radius: 6px; font: inherit; font-size: 13px; background: var(--surface); }
  #list .count { font-size: 12px; color: var(--ink3); }
  .row { padding: 9px 12px; border-bottom: 1px solid var(--line); cursor: pointer; display: grid; gap: 3px; }
  .row:hover { background: var(--bg); }
  .row.active { background: var(--accent-soft); box-shadow: inset 3px 0 0 var(--accent); }
  .row .top { display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }
  .row .cid { font-weight: 600; font-variant-numeric: tabular-nums; }
  .row .meta { font-size: 12px; color: var(--ink2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pill { display: inline-block; font-size: 11px; padding: 1px 7px; border-radius: 999px; background: var(--bg); color: var(--ink2); border: 1px solid var(--line); }
  .pill.neg { background: var(--bad-soft); color: var(--bad); border-color: #f1c6c6; }
  .pill.pos { background: var(--accent-soft); color: var(--accent); border-color: #c9ddf6; }
  .agree { font-size: 11px; color: var(--ink3); font-variant-numeric: tabular-nums; }
  /* transcript */
  #chat { overflow: auto; padding: 18px 22px 60px; }
  #chat h2, #labels h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: var(--ink3); margin: 0 0 12px; font-weight: 600; }
  .turn { display: grid; grid-template-columns: 46px 1fr; gap: 10px; margin-bottom: 8px; scroll-margin: 80px; }
  .turn .tid { font: 12px var(--mono); color: var(--ink3); padding-top: 9px; text-align: right; }
  .bubble { padding: 8px 12px; border-radius: 10px; background: var(--surface); border: 1px solid var(--line); transition: background .3s, box-shadow .3s; }
  .turn.cust .bubble { background: var(--cust); border-color: var(--cust-line); }
  .bubble .spk { font-size: 11.5px; font-weight: 600; color: var(--ink2); margin-bottom: 2px; }
  .turn.staff-other .bubble .spk { color: var(--accent); }
  .turn.hl .bubble { background: var(--hl); box-shadow: 0 0 0 2px #e6c84a; }
  .turn.cited .tid { color: var(--ink); font-weight: 700; }
  .mask { font: 11.5px var(--mono); background: #ececea; padding: 0 3px; border-radius: 3px; color: var(--ink2); }
  /* labels */
  #labels { overflow: auto; padding: 18px 22px 60px; border-left: 1px solid var(--line); background: var(--surface); }
  .note { font-size: 12.5px; color: var(--ink2); background: var(--bg); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; margin-bottom: 14px; }
  .note b { color: var(--ink); }
  .card { border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; margin-bottom: 10px; }
  .card .head { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
  .card .field { font-size: 12px; color: var(--ink3); min-width: 120px; }
  .card .val { font-weight: 650; font-size: 14.5px; }
  .card .reason { margin-top: 5px; color: var(--ink2); font-size: 13px; }
  .card .model { margin-top: 8px; padding-top: 7px; border-top: 1px dashed var(--line); font-size: 12.5px; color: var(--ink2); }
  .card .model .mv { font-weight: 600; color: var(--ink); }
  .mark { font-size: 11px; font-weight: 600; padding: 1px 7px; border-radius: 999px; margin-left: auto; }
  .mark.ok { background: var(--ok-soft); color: var(--ok); }
  .mark.no { background: var(--bad-soft); color: var(--bad); }
  .cite { font: 11.5px var(--mono); background: var(--accent-soft); color: var(--accent); border: 0; border-radius: 4px; padding: 0 4px; cursor: pointer; }
  .cite:hover { background: var(--accent); color: #fff; }
  .group { font-size: 12px; font-weight: 600; color: var(--ink); margin: 16px 0 8px; }
  .kbd { font: 11px var(--mono); border: 1px solid var(--line); border-bottom-width: 2px; border-radius: 4px; padding: 0 4px; background: var(--surface); }
  .empty { color: var(--ink3); padding: 30px; text-align: center; }
  @media (max-width: 1000px) { main { grid-template-columns: 1fr; } #list { max-height: 35vh; } #labels { border-left: 0; } }
</style>
</head>
<body>
<header>
  <h1>Label viewer</h1>
  <span class="sub">BrownBox support calls · PII-masked · 40 reference-labelled conversations</span>
  <span class="spacer"></span>
  <div class="seg" role="group" aria-label="Set">
    <button data-set="eval" aria-pressed="true">Eval · human (20)</button>
    <button data-set="dev" aria-pressed="false">Dev · reviewed (20)</button>
  </div>
  <label class="toggle"><input type="checkbox" id="cmp"> Compare with model (qwen3:8b + v4)</label>
  <span class="sub"><span class="kbd">↑</span> <span class="kbd">↓</span> next call</span>
</header>
<main>
  <nav id="list">
    <div class="tools">
      <input type="search" id="q" placeholder="Search text, topic, label…" aria-label="Search">
      <select id="filter" aria-label="Filter">
        <option value="">All calls</option>
        <option value="sentiment_overall:negative">Sentiment: negative</option>
        <option value="sentiment_overall:neutral">Sentiment: neutral</option>
        <option value="sentiment_overall:positive">Sentiment: positive</option>
        <option value="resolution:resolved">Resolution: resolved</option>
        <option value="resolution:partial">Resolution: partial</option>
        <option value="resolution:unresolved">Resolution: unresolved</option>
        <option value="__disagree">Model disagrees somewhere</option>
      </select>
      <span class="count" id="count"></span>
    </div>
    <div id="rows"></div>
  </nav>
  <section id="chat" aria-label="Transcript"></section>
  <section id="labels" aria-label="Labels"></section>
</main>
<script>
const DATA = __DATA__;
const FIELDS = [
  ["Intent", [["user_intent", "intent_reason"]]],
  ["Topic", [["main_topic", "topic_reason"], ["sub_topic", null]]],
  ["Customer emotion & sentiment", [["dominant_emotion", "emotion_reason"], ["sentiment_opening", null], ["sentiment_closing", null],
                                    ["sentiment_overall", "sentiment_reason"]]],
  ["Outcome", [["resolution", "resolution_reason"], ["failure_reason", null]]],
  ["Agent", [["agent_kpi", "agent_kpi_reason"]]],
];
const SCORED = ["user_intent", "main_topic", "sub_topic", "dominant_emotion", "sentiment_overall", "resolution", "agent_kpi"];
const NICE = { user_intent: "intent", main_topic: "main topic", sub_topic: "sub-topic", dominant_emotion: "dominant emotion",
  sentiment_opening: "sentiment at opening", sentiment_closing: "sentiment at closing", sentiment_overall: "overall sentiment",
  resolution: "resolution", failure_reason: "failure reason", agent_kpi: "agent relevance (1–5)" };
let state = { set: "eval", cmp: false, id: null, q: "", filter: "" };

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const withCites = s => esc(s).replace(/\[?\b([UB]\d{1,2})\b\]?/g, '<button class="cite" data-t="$1">$1</button>');
const masks = s => esc(s).replace(/&lt;(EMAIL|PHONE|ID)&gt;/g, '<span class="mask">&lt;$1&gt;</span>');
const agreeCount = it => SCORED.filter(f => it.model[f] !== undefined && String(it.model[f]) === String(it.gold[f])).length;
const pillCls = v => v === "negative" ? "neg" : v === "positive" ? "pos" : "";

function visible() {
  const q = state.q.toLowerCase();
  return DATA.items.filter(it => it.split === state.set).filter(it => {
    if (state.filter === "__disagree") { if (agreeCount(it) === SCORED.length) return false; }
    else if (state.filter) { const [f, v] = state.filter.split(":"); if (String(it.gold[f]) !== v) return false; }
    if (!q) return true;
    return (String(it.id) === q) || JSON.stringify(it.gold).toLowerCase().includes(q) ||
           it.turns.some(t => t[2].toLowerCase().includes(q));
  });
}

function renderList() {
  const v = visible();
  if (!v.find(it => it.id === state.id)) state.id = v.length ? v[0].id : null;
  document.getElementById("count").textContent = `${v.length} call${v.length === 1 ? "" : "s"}`;
  document.getElementById("rows").innerHTML = v.map(it => {
    const g = it.gold;
    return `<div class="row${it.id === state.id ? " active" : ""}" data-id="${it.id}" tabindex="0">
      <div class="top"><span class="cid">Call ${it.id}</span>
        ${state.cmp && Object.keys(it.model).length ? `<span class="agree" title="model agrees on ${agreeCount(it)} of ${SCORED.length} labels">${agreeCount(it)}/${SCORED.length}</span>` : ""}</div>
      <div class="meta">${esc(g.main_topic)} / ${esc(g.sub_topic)}</div>
      <div><span class="pill ${pillCls(g.sentiment_overall)}">${esc(g.sentiment_overall)}</span>
           <span class="pill">${esc(g.resolution)}</span> <span class="pill">${esc(g.user_intent)}</span></div></div>`;
  }).join("") || `<div class="empty">No calls match.</div>`;
}

function renderCall() {
  const it = DATA.items.find(x => x.id === state.id && x.split === state.set);
  const chat = document.getElementById("chat"), lab = document.getElementById("labels");
  if (!it) { chat.innerHTML = lab.innerHTML = `<div class="empty">Pick a call.</div>`; return; }
  const cited = new Set((JSON.stringify(it.gold).match(/[UB]\d+/g) || []));
  chat.innerHTML = `<h2>Call ${it.id} · transcript (${it.turns.length} turns)</h2>` + it.turns.map(([tid, spk, txt]) => {
    const cls = tid[0] === "U" ? "cust" : (spk === "Agent" ? "staff" : "staff-other");
    return `<div class="turn ${cls}${cited.has(tid) ? " cited" : ""}" id="t-${tid}"><div class="tid">${tid}</div>
      <div class="bubble"><div class="spk">${esc(spk)}</div>${masks(txt)}</div></div>`;
  }).join("");
  const hasModel = state.cmp && Object.keys(it.model).length;
  let html = `<h2>Labels</h2><div class="note"><b>${it.split === "eval" ? "Human labels." : "Reviewed labels."}</b> ${esc(DATA.notes[it.split].replace(/^[^.]+\.\s*/, ""))}
    Turn ids in the reasons are clickable.${hasModel ? " Model rows show what qwen3:8b + v4 predicted." : ""}</div>`;
  for (const [group, fields] of FIELDS) {
    const present = fields.filter(([f]) => it.gold[f] !== undefined);
    if (!present.length) continue;
    html += `<div class="group">${group}</div>`;
    for (const [f, r] of present) {
      const gv = it.gold[f], mv = it.model[f];
      const scored = SCORED.includes(f) && hasModel && mv !== undefined;
      const same = scored && String(mv) === String(gv);
      html += `<div class="card"><div class="head"><span class="field">${NICE[f] || f}</span><span class="val">${esc(gv)}</span>
        ${scored ? `<span class="mark ${same ? "ok" : "no"}">${same ? "model agrees" : "model differs"}</span>` : ""}</div>
        ${r && it.gold[r] ? `<div class="reason">${withCites(it.gold[r])}</div>` : ""}
        ${hasModel && mv !== undefined ? `<div class="model">Model: <span class="mv">${esc(mv)}</span>${r && it.model[r] ? ` — ${withCites(it.model[r])}` : ""}</div>` : ""}
      </div>`;
    }
  }
  lab.innerHTML = html;
}

function render() { renderList(); renderCall(); }
function go(id) { state.id = id; render(); document.querySelector(".row.active")?.scrollIntoView({ block: "nearest" }); }

document.querySelectorAll(".seg button").forEach(b => b.onclick = () => {
  state.set = b.dataset.set; state.id = null;
  document.querySelectorAll(".seg button").forEach(x => x.setAttribute("aria-pressed", x === b));
  render();
});
document.getElementById("cmp").onchange = e => { state.cmp = e.target.checked; render(); };
document.getElementById("q").oninput = e => { state.q = e.target.value.trim(); render(); };
document.getElementById("filter").onchange = e => { state.filter = e.target.value; render(); };
document.getElementById("rows").onclick = e => { const r = e.target.closest(".row"); if (r) go(+r.dataset.id); };
document.addEventListener("click", e => {
  const c = e.target.closest(".cite"); if (!c) return;
  const t = document.getElementById("t-" + c.dataset.t); if (!t) return;
  t.scrollIntoView({ behavior: "smooth", block: "center" });
  t.classList.add("hl"); setTimeout(() => t.classList.remove("hl"), 1600);
});
document.addEventListener("keydown", e => {
  if (e.target.matches("input, select")) return;
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp" && e.key !== "j" && e.key !== "k") return;
  const v = visible(), i = v.findIndex(it => it.id === state.id);
  const n = v[Math.min(v.length - 1, Math.max(0, i + (e.key === "ArrowDown" || e.key === "j" ? 1 : -1)))];
  if (n) { e.preventDefault(); go(n.id); }
});
if (location.hash.includes("compare")) { state.cmp = true; document.getElementById("cmp").checked = true; }
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
