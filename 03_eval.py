"""
03_eval.py — score LLM label runs against the human gold labels (REPORT.md §4.4).

Inputs
  data/eval_labeled.jsonl               gold labels, one conversation per line (same fields as the model output)
  data/splits.csv                       only rows whose conversation_id is split == 'eval' are scored
  outputs/labels/eval__*.jsonl          model runs (02_label.py)

Outputs
  outputs/eval/summary.csv              one row per run, one column per metric
  outputs/eval/ci_vs_<base>.csv         paired bootstrap 95% CI of (run - base) for the main metrics
  outputs/eval/confusion/<run>__<field>.csv
  outputs/eval/disagreements.csv        every (run, conversation, field) where model != gold, with both reasons

Usage
  python 03_eval.py                                  # all eval__*.jsonl runs, baseline = the v0 run
  python 03_eval.py --split dev --runs dev__zero__v3__qwen3-8b --out outputs/eval/dev   # prompt tuning on dev
  python 03_eval.py --runs eval__zero__v1__qwen3-8b eval__zero__v2__qwen3-8b --base eval__zero__v1__qwen3-8b
  python 03_eval.py --runs eval__zero__v2__qwen3-8b eval__few1__v2__qwen3-8b eval__few3__v2__qwen3-8b \
                    --base eval__zero__v2__qwen3-8b --out outputs/eval/e2      # E2, keeps E1 files intact
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

DATA, LABELS, OUT = Path("data"), Path("outputs/labels"), Path("outputs/eval")

CLASS_FIELDS = ["user_intent", "main_topic", "sub_topic", "dominant_emotion",
                "sentiment_overall", "resolution"]      # sentiment: overall only (no opening/closing)
REASON_FIELDS = ["intent_reason", "topic_reason", "emotion_reason", "sentiment_reason",
                 "resolution_reason", "agent_kpi_reason"]
# primary metric (REPORT.md §4.4): mean macro-F1 of these three, a summary used to rank runs
PRIMARY = ["sentiment_overall", "resolution", "dominant_emotion"]
# GoEmotions grouping (REPORT.md §2.3.3): overall sentiment derived from the predicted emotion, scored against gold
EMOTION_TO_SENTIMENT = {"anger": "negative", "annoyance": "negative", "nervousness": "negative",
                        "confusion": "neutral", "neutral": "neutral", "relief": "positive", "gratitude": "positive"}


def load_gold(path: Path) -> pd.DataFrame:
    g = pd.read_json(path, lines=True)
    g["conversation_id"] = g["conversation_id"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    return g.set_index("conversation_id")


def load_run(name: str, ids: pd.Index) -> pd.DataFrame:
    r = pd.read_json(LABELS / f"{name}.jsonl", lines=True).set_index("conversation_id")
    r = r[~r.index.duplicated(keep="last")]
    return r.reindex(ids)                      # missing / stale rows dropped; missing ids become NaN rows


def macro_f1(y, p) -> float:
    labels = sorted(set(y) | set(p))           # classes present in gold or prediction
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def qwk(y, p) -> float:
    return cohen_kappa_score(y, p, weights="quadratic", labels=[1, 2, 3, 4, 5])


def score(g: pd.DataFrame, r: pd.DataFrame) -> dict:
    ok = r["agent_kpi"].notna() if "agent_kpi" in r else pd.Series(False, index=r.index)
    out = {"n": int(ok.sum()), "errors": int((~ok).sum())}
    gg, rr = g[ok], r[ok]
    for f in CLASS_FIELDS:
        out[f"{f}__f1"] = macro_f1(gg[f], rr[f])
        out[f"{f}__acc"] = accuracy_score(gg[f], rr[f])
    same_main = gg["main_topic"] == rr["main_topic"]
    out["sub_topic__acc_given_main"] = accuracy_score(gg.loc[same_main, "sub_topic"], rr.loc[same_main, "sub_topic"]) \
        if same_main.any() else np.nan
    y, p = gg["agent_kpi"].astype(int), rr["agent_kpi"].astype(int)
    out["agent_kpi__exact"] = float(np.mean(y == p))
    out["agent_kpi__within1"] = float(np.mean(abs(y - p) <= 1))
    out["agent_kpi__qwk"] = qwk(y, p)
    out["primary"] = float(np.mean([out[f"{f}__f1"] for f in PRIMARY]))
    derived = rr["dominant_emotion"].map(EMOTION_TO_SENTIMENT)
    out["sentiment_derived__f1"] = macro_f1(gg["sentiment_overall"], derived)
    out["sentiment_derived__acc"] = accuracy_score(gg["sentiment_overall"], derived)
    # same rule applied to gold too (the label definition changes, so 4 gold rows change: REPORT.md §2.3.3)
    out["sentiment_derived_both__f1"] = macro_f1(gg["dominant_emotion"].map(EMOTION_TO_SENTIMENT), derived)
    # reliability (no gold needed)
    out["flags_pct"] = float(rr["flags"].map(len).gt(0).mean()) if "flags" in rr else np.nan
    out["bad_evidence_pct"] = float(rr["bad_evidence"].map(len).gt(0).mean()) if "bad_evidence" in rr else np.nan
    present = [c for c in REASON_FIELDS if c in rr]
    no_cite = rr[present].apply(lambda s: s.map(lambda t: not re.search(r"\b[UB]\d+\b", str(t)))).to_numpy()
    out["reasons_no_cite_pct"] = float(no_cite.mean()) if present else np.nan
    out["sec_per_conv"] = float(rr["latency_s"].median()) if "latency_s" in rr else np.nan
    return out


def bootstrap_diff(g, r, base, metric_fn, n_boot=2000, seed=0):
    """Paired bootstrap of metric(run) - metric(base) over conversations. Returns (diff, lo, hi)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(g))
    d0 = metric_fn(g, r) - metric_fn(g, base)
    ds = []
    for _ in range(n_boot):
        s = rng.choice(idx, len(idx), replace=True)
        ds.append(metric_fn(g.iloc[s], r.iloc[s]) - metric_fn(g.iloc[s], base.iloc[s]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d0, lo, hi


def mcnemar_p(g, r, base, field) -> float:
    a = (r[field] == g[field]).to_numpy()
    b = (base[field] == g[field]).to_numpy()
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    return 1.0 if n01 + n10 == 0 else binomtest(n10, n01 + n10, 0.5).pvalue   # exact McNemar


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="eval", choices=["eval", "dev"],
                    help="which split to score; dev uses data/dev_labeled.jsonl (AI-drafted, author-reviewed labels) for prompt tuning")
    ap.add_argument("--gold", help="gold file (default: data/<split>_labeled.jsonl)")
    ap.add_argument("--runs", nargs="*", help="run names (default: every outputs/labels/<split>__*.jsonl)")
    ap.add_argument("--base", help="baseline run for CIs (default: the v0 run, else the first)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="outputs/eval", help="output folder (use a subfolder per experiment)")
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)

    gold = load_gold(Path(args.gold or DATA / f"{args.split}_labeled.jsonl"))
    splits = pd.read_csv(DATA / "splits.csv").set_index("conversation_id")["split"]
    eval_ids = splits[splits == args.split].index
    missing = set(eval_ids) - set(gold.index)
    if missing:
        print(f"warning: {len(missing)} {args.split} ids have no gold label: {sorted(missing)}")
    ids = pd.Index(sorted(set(eval_ids) & set(gold.index)), name="conversation_id")
    gold = gold.loc[ids]

    runs = args.runs or sorted(p.stem for p in LABELS.glob(f"{args.split}__*.jsonl"))
    base_name = args.base or next((r for r in runs if "__v0__" in r), runs[0])
    data = {name: load_run(name, ids) for name in runs}
    (OUT / "confusion").mkdir(parents=True, exist_ok=True)

    # ---- summary
    rows = []
    for name, r in data.items():
        rows.append({"run": name, **score(gold, r)})
        ok = r["agent_kpi"].notna()
        for f in CLASS_FIELDS + ["agent_kpi"]:
            labs = sorted(set(gold.loc[ok, f]) | set(r.loc[ok, f]))
            cm = pd.DataFrame(confusion_matrix(gold.loc[ok, f], r.loc[ok, f], labels=labs),
                              index=[f"gold:{l}" for l in labs], columns=[f"pred:{l}" for l in labs])
            cm.to_csv(OUT / "confusion" / f"{name}__{f}.csv")
    summary = pd.DataFrame(rows).set_index("run")
    summary.to_csv(OUT / "summary.csv")

    show = ["n", "errors", "primary", "sentiment_overall__f1", "sentiment_derived__f1", "sentiment_derived_both__f1",
            "resolution__f1", "dominant_emotion__f1",
            "user_intent__f1", "main_topic__acc", "sub_topic__acc", "agent_kpi__exact", "agent_kpi__qwk",
            "flags_pct", "reasons_no_cite_pct", "sec_per_conv"]
    print(f"gold: {len(ids)} {args.split} conversations\n")
    print(summary[show].T.round(2).to_string(), "\n")

    # ---- paired comparison vs baseline
    base = data[base_name]
    ci_rows = []
    for name, r in data.items():
        if name == base_name:
            continue
        ok = r["agent_kpi"].notna() & base["agent_kpi"].notna()
        g, rr, bb = gold[ok], r[ok], base[ok]
        for f in PRIMARY + ["user_intent", "main_topic"]:
            d, lo, hi = bootstrap_diff(g, rr, bb, lambda G, R, f=f: macro_f1(G[f], R[f]), args.n_boot)
            ci_rows.append({"run": name, "vs": base_name, "metric": f"{f}__f1", "diff": d, "ci_lo": lo,
                            "ci_hi": hi, "mcnemar_p_acc": mcnemar_p(g, rr, bb, f)})
        d, lo, hi = bootstrap_diff(g, rr, bb, lambda G, R: np.mean([macro_f1(G[f], R[f]) for f in PRIMARY]),
                                   args.n_boot)
        ci_rows.append({"run": name, "vs": base_name, "metric": "primary", "diff": d, "ci_lo": lo, "ci_hi": hi,
                        "mcnemar_p_acc": np.nan})
    if ci_rows:
        ci = pd.DataFrame(ci_rows)
        ci.to_csv(OUT / f"ci_vs_{base_name}.csv", index=False)
        print(f"paired bootstrap 95% CI vs {base_name} (significant if the interval excludes 0):")
        print(ci.drop(columns="vs").round(3).to_string(index=False), "\n")

    # ---- disagreements for error analysis
    dis = []
    reason_of = {"user_intent": "intent_reason", "main_topic": "topic_reason", "sub_topic": "topic_reason",
                 "dominant_emotion": "emotion_reason", "sentiment_overall": "sentiment_reason",
                 "resolution": "resolution_reason", "agent_kpi": "agent_kpi_reason"}
    for name, r in data.items():
        for cid in ids:
            if pd.isna(r.at[cid, "agent_kpi"]):
                continue
            for f, rf in reason_of.items():
                if r.at[cid, f] != gold.at[cid, f]:
                    dis.append({"run": name, "conversation_id": cid, "field": f, "gold": gold.at[cid, f],
                                "pred": r.at[cid, f], "gold_reason": gold.at[cid, rf],
                                "pred_reason": r.at[cid, rf]})
    pd.DataFrame(dis).to_csv(OUT / "disagreements.csv", index=False)
    print(f"saved {OUT}/summary.csv, ci_vs_{base_name}.csv, confusion/, disagreements.csv ({len(dis)} rows)")


if __name__ == "__main__":
    main()
