"""
05_analyze.py — turn the per-conversation LLM labels into the deliverables (REPORT.md §4.5–4.8, §7).

Inputs
  outputs/labels/all__zero__v4__qwen3-8b.jsonl   labels for all 997 calls (02_label.py --split all --prompt v4)
  data/conv_masked.parquet                       turns (PII-masked) for agent names, escalation, holds, script checks

Outputs (outputs/analysis/)
  ../final_delivery.csv    FINAL DELIVERY: per conversation sentiment, main/sub-topic and scoring (flat)
  ../final_delivery.jsonl  the same, one JSON object per conversation, grouped: sentiment / topic / scoring
  conversations.csv        one row per call: labels + CQS + compliance + agent + escalation + duration
  sentiment.csv, topics.csv, topic_outcomes.csv, failure_reasons.csv, intent_emotion.csv
  topic_discovery.csv      unsupervised clusters of the first customer message vs. LLM main_topic
  agents.csv               agent KPI cards (>= 20 calls full, 10–19 low confidence)
  compliance_steps.csv     miss rate per script step, team and per agent
  summary.json             headline numbers used in the README
  figures/*.png

Usage
  python 05_analyze.py
  python 05_analyze.py --labels outputs/labels/all__zero__v4__qwen3-8b.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("outputs/analysis")
FIG = OUT / "figures"

# ----------------------------------------------------------------------------- palette (dataviz reference, light)
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE = "#257de0"                      # sequential / single series
SENT = {"negative": "#dc3c3d", "neutral": "#9c9c9c", "positive": "#257de0"}        # diverging poles + gray mid
RES = {"resolved": "#0aac23", "partial": "#fbb315", "unresolved": "#dc3c3d"}       # status: good / warning / critical
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 150, "savefig.bbox": "tight",
})

# ----------------------------------------------------------------------------- staff groups (01_eda section on handoffs)
ESCALATION = {"Supervisor", "Senior Agent", "Manager", "Senior Executive", "Senior Team Member", "Specialist",
              "Senior Agent John", "Senior Technical Support"}
FRONTLINE = {"Agent", "Junior Agent", "Experienced Agent", "Customer Support", "Tom"}
NAME_RE = re.compile(r"\b(?:[Mm]y name is|[Tt]his is)\s+([A-Z][a-z]+)")
NOT_NAMES = {"Brown", "Brownbox", "The", "Your", "A", "An"}


def staff_group(spk: str) -> str | None:
    if spk == "Customer":
        return None
    if spk in ESCALATION or "senior" in spk.lower():
        return "escalation"
    if spk in FRONTLINE:
        return "frontline"
    return "department"


def agent_name(turns) -> str | None:
    staff = [u for s, u in turns if s != "Customer"][:4]
    for u in staff:
        m = NAME_RE.search(u)
        if m and m.group(1) not in NOT_NAMES:
            return m.group(1)
    return None


# ----------------------------------------------------------------------------- script compliance (REPORT.md §4.7)
R = lambda p: re.compile(p, re.I)
GREET_BRAND = R(r"brownbox")
GREET_NAME = R(r"\b(my name is|this is)\s+\w+")
GREET_OFFER = R(r"how (may|can|could) i (help|assist)|what can i do for you|how can i be of (help|assistance)")
HOLD = R(r"\bhold\b|bear with me|one moment|a moment|a few moments|few minutes")
HOLD_THANKS = R(r"thank(s| you) for (waiting|holding|your patience|being patient)|sorry (to keep|for keeping) you waiting|appreciate your patience")
CLOSE_MORE = R(r"anything else")
CLOSE_INVITE = R(r"further (questions|concerns|assistance)|don'?t hesitate|feel free to|reach out|contact us (again|anytime)")
CLOSE_BYE = R(r"have a (great|nice|good|wonderful|lovely) (day|evening|weekend)|take care|goodbye")
STEPS = ["greet_brand", "greet_name", "greet_offer", "hold_thanked", "close_more", "close_invite", "close_bye"]
DEDUCT = {"greet_brand": 5, "greet_name": 5, "greet_offer": 5, "close_more": 5, "close_invite": 5, "close_bye": 5}


def compliance(turns) -> dict:
    staff_idx = [i for i, (s, _) in enumerate(turns) if s != "Customer"]
    out = {k: np.nan for k in STEPS}
    out["holds"] = out["holds_unthanked"] = 0
    if not staff_idx:
        out["compliance"] = np.nan
        return out
    if turns[0][0] != "Customer":                         # greeting only judged when staff speaks first
        g = turns[0][1]
        out["greet_brand"], out["greet_name"], out["greet_offer"] = (
            bool(GREET_BRAND.search(g)), bool(GREET_NAME.search(g)), bool(GREET_OFFER.search(g)))
    holds = unthanked = 0
    for k, i in enumerate(staff_idx):
        u = turns[i][1]
        if HOLD.search(u) and not HOLD_THANKS.search(u):
            holds += 1
            nxt = turns[staff_idx[k + 1]][1] if k + 1 < len(staff_idx) else ""
            between = [s for s, _ in turns[i + 1: staff_idx[k + 1]]] if k + 1 < len(staff_idx) else []
            if not HOLD_THANKS.search(nxt):
                unthanked += 1
    out["holds"], out["holds_unthanked"] = holds, unthanked
    out["hold_thanked"] = (unthanked == 0) if holds else np.nan
    tail = " ".join(turns[i][1] for i in staff_idx[-3:])  # whoever ended the call
    out["close_more"], out["close_invite"], out["close_bye"] = (
        bool(CLOSE_MORE.search(tail)), bool(CLOSE_INVITE.search(tail)), bool(CLOSE_BYE.search(tail)))
    ded = sum(v for k, v in DEDUCT.items() if out[k] is False) + 10 * unthanked
    out["compliance"] = max(0, 100 - min(ded, 100))
    return out


# ----------------------------------------------------------------------------- helpers
def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def hbar(series: pd.Series, title: str, fname: str, xlabel: str, pct: bool = False, color: str = BLUE,
         note: str | None = None) -> None:
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(s) + 1.2))
    ax.barh(s.index, s.values, color=color, height=0.62)
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v:.0%}" if pct else f" {v:,.0f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    if pct:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.tick_params(axis="y", length=0)
    if note:
        fig.text(0.01, -0.08, note, fontsize=8, color=TEXT2)
    fig.savefig(FIG / fname)
    plt.close(fig)


def stacked_share(df: pd.DataFrame, cols: list[str], colors: dict, title: str, fname: str, n: pd.Series) -> None:
    """100% horizontal stacked bars, sorted by the first column; n shown at the right."""
    d = df[cols].div(df[cols].sum(axis=1), axis=0).sort_values(cols[0])
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(d) + 1.4))
    left = np.zeros(len(d))
    for c in cols:
        ax.barh(d.index, d[c], left=left, color=colors[c], height=0.62, label=c, edgecolor=SURF, linewidth=1.5)
        for y, (l, v) in enumerate(zip(left, d[c])):
            if v >= 0.08:
                ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if c != "partial" and c != "neutral" else TEXT)
        left += d[c].values
    for y, idx in enumerate(d.index):
        ax.text(1.01, y, f"n={n[idx]}", va="center", fontsize=8, color=TEXT2)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=12, pad=26)
    ax.legend(ncol=len(cols), loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9)
    fig.savefig(FIG / fname)
    plt.close(fig)


# ----------------------------------------------------------------------------- topic discovery (no LLM)
def topic_discovery(df: pd.DataFrame, k: int = 12, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Unsupervised check of the fixed taxonomy: cluster the customer's first message (where the need is stated,
    REPORT.md §3.4) with TF-IDF + k-means, then compare clusters with the LLM's main_topic."""
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    def first_need(turns) -> str:                       # first customer turn with some content (skip "Hi")
        cust = [u for s, u in turns if s == "Customer"]
        long = [u for u in cust if len(u.split()) >= 6]
        return (long or cust or [""])[0]

    text = df["_turns"].map(first_need).str.replace(r"<(EMAIL|PHONE|ID)>", " ", regex=True)
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, max_df=0.5, sublinear_tf=True)
    X = vec.fit_transform(text)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    terms = np.array(vec.get_feature_names_out())
    rows = []
    for c in range(k):
        m = km.labels_ == c
        top = df.loc[m, "main_topic"].value_counts()
        sub = (df.loc[m, "main_topic"] + "/" + df.loc[m, "sub_topic"]).value_counts()
        rows.append(dict(cluster=c, calls=int(m.sum()),
                         top_terms=", ".join(terms[np.argsort(km.cluster_centers_[c])[::-1][:6]]),
                         llm_main_topic=top.index[0], purity=round(top.iloc[0] / m.sum(), 3),
                         llm_top_subtopic=sub.index[0], negative=round((df.loc[m, "sentiment_overall"] == "negative").mean(), 3)))
    tab = pd.DataFrame(rows).sort_values("calls", ascending=False)
    stats = dict(k=k, nmi=round(normalized_mutual_info_score(df["main_topic"], km.labels_), 3),
                 ari=round(adjusted_rand_score(df["main_topic"], km.labels_), 3),
                 weighted_purity=round(float((tab["purity"] * tab["calls"]).sum() / tab["calls"].sum()), 3),
                 llm_other_share=round(float((df["main_topic"] == "other").mean()), 3))
    return tab, stats


# ----------------------------------------------------------------------------- final delivery (brief §4.1)
FINAL = {   # group -> (output column, source column)
    "sentiment": [("sentiment_overall", "sentiment_overall"), ("dominant_emotion", "dominant_emotion"),
                  ("sentiment_reason", "sentiment_reason"), ("emotion_reason", "emotion_reason")],
    "topic": [("main_topic", "main_topic"), ("sub_topic", "sub_topic"), ("user_intent", "user_intent"),
              ("topic_reason", "topic_reason")],
    "scoring": [("cqs", "cqs"), ("resolution", "resolution"), ("failure_reason", "failure_reason"),
                ("agent_kpi", "agent_kpi"), ("compliance", "compliance"), ("fcr", "fcr"), ("handoff", "handoff"),
                ("escalated", "escalated"), ("transferred", "transferred"), ("holds", "holds"),
                ("holds_unthanked", "holds_unthanked"), ("resolution_reason", "resolution_reason"),
                ("agent_kpi_reason", "agent_kpi_reason")],
    "conversation": [("agent", "agent"), ("turns", "turns"), ("customer_turns", "customer_turns"),
                     ("agent_turns", "agent_turns"), ("words", "words"), ("est_duration_min", "est_duration_min")],
}


def write_final_delivery(df: pd.DataFrame) -> None:
    """outputs/final_delivery.{csv,jsonl}: one record per conversation with the three per-conversation deliverables
    of the brief: sentiment, main topic + sub-topic, conversation scoring (plus size/agent context)."""
    def py(v):
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating, float)):
            return None if pd.isna(v) else round(float(v), 2)
        return v
    flat = pd.DataFrame({"conversation_id": df.index})
    with open(OUT.parent / "final_delivery.jsonl", "w", encoding="utf-8") as f:
        for cid, r in df.iterrows():
            rec = {"conversation_id": int(cid)}
            rec.update({g: {out: py(r[src]) for out, src in cols} for g, cols in FINAL.items()})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    for g, cols in FINAL.items():
        for out, src in cols:
            flat[out] = df[src].values
    flat.to_csv(OUT.parent / "final_delivery.csv", index=False)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="outputs/labels/all__zero__v4__qwen3-8b.jsonl")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    lab = pd.read_json(args.labels, lines=True)
    lab = lab[lab["agent_kpi"].notna()].drop_duplicates("conversation_id", keep="last").set_index("conversation_id")
    conv = pd.read_parquet("data/conv_masked.parquet")
    df = conv.drop(columns=["conversation"]).join(lab, how="inner")
    print(f"{len(df)} labelled calls (of {len(conv)})")

    # --- derived per-call fields
    df["agent"] = df["_turns"].map(agent_name).fillna("Unidentified")
    groups = df["_turns"].map(lambda t: {staff_group(s) for s, _ in t} - {None})
    df["escalated"] = groups.map(lambda g: "escalation" in g)
    df["transferred"] = groups.map(lambda g: "department" in g)
    # handoff = another staff role speaks in the call OR the LLM says the outcome was a promised transfer/escalation
    df["handoff"] = df["escalated"] | df["transferred"] | df["failure_reason"].eq("escalated_transferred")
    df["est_duration_min"] = (df["customer_words"] / 190 + df["agent_words"] / 160 + 0.5 * df["turns"] / 60).round(2)
    comp = pd.DataFrame([compliance(t) for t in df["_turns"]], index=df.index)
    df = df.join(comp)
    R_ = df["resolution"].map({"resolved": 1, "partial": 0.5, "unresolved": 0})
    S_ = df["sentiment_overall"].map({"positive": 1, "neutral": 0.5, "negative": 0})
    df["cqs"] = (40 * R_ + 40 * S_ + 20 * (df["agent_kpi"] - 1) / 4).round(1)
    df["fcr"] = (df["resolution"] == "resolved") & ~df["handoff"]
    df["flagged"] = df["flags"].map(len).gt(0)

    keep = ["agent", "user_intent", "main_topic", "sub_topic", "dominant_emotion", "sentiment_overall", "resolution",
            "failure_reason", "agent_kpi", "cqs", "compliance", "holds", "holds_unthanked", *STEPS, "escalated",
            "transferred", "handoff", "fcr", "est_duration_min", "turns", "words", "flagged", "intent_reason", "topic_reason",
            "emotion_reason", "sentiment_reason", "resolution_reason", "agent_kpi_reason"]
    df[keep].rename_axis("conversation_id").to_csv(OUT / "conversations.csv")
    write_final_delivery(df)
    N = len(df)

    # --- 1. sentiment
    sent = df["sentiment_overall"].value_counts().reindex(["negative", "neutral", "positive"]).fillna(0).astype(int)
    emo = df["dominant_emotion"].value_counts()
    pd.DataFrame({"n": sent, "share": (sent / N).round(3)}).to_csv(OUT / "sentiment.csv")
    fig, ax = plt.subplots(figsize=(7.5, 1.9))
    left = 0
    for k, v in sent.items():
        ax.barh([0], [v / N], left=left, color=SENT[k], height=0.5, edgecolor=SURF, linewidth=2)
        ax.text(left + v / N / 2, 0, f"{k}\n{v / N:.0%} ({v})", ha="center", va="center", fontsize=9,
                color="#ffffff" if k != "neutral" else TEXT)
        left += v / N
    ax.set_xlim(0, 1); ax.set_yticks([]); ax.grid(False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"Customer sentiment over the whole call (n = {N})", loc="left", fontsize=12)
    fig.savefig(FIG / "01_sentiment.png"); plt.close(fig)
    hbar(emo, f"Dominant customer emotion (n = {N})", "02_emotion.png", "calls")

    # --- 2. topics
    topics = df.groupby(["main_topic", "sub_topic"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    topics["share"] = (topics["n"] / N).round(3)
    topics.to_csv(OUT / "topics.csv", index=False)
    hbar(df["main_topic"].value_counts(), f"Main topic (department) of each call (n = {N})", "03_main_topic.png", "calls")
    top_sub = df["main_topic"] + " / " + df["sub_topic"]
    hbar(top_sub.value_counts().head(15), "Top 15 sub-topics", "04_sub_topic_top15.png", "calls")

    # --- 3. outcomes by topic (customer problems)
    by_t = df.groupby("main_topic")
    t_out = pd.DataFrame({
        "n": by_t.size(),
        "resolved": by_t["resolution"].apply(lambda s: (s == "resolved").mean()),
        "partial": by_t["resolution"].apply(lambda s: (s == "partial").mean()),
        "unresolved": by_t["resolution"].apply(lambda s: (s == "unresolved").mean()),
        "negative": by_t["sentiment_overall"].apply(lambda s: (s == "negative").mean()),
        "complaint": by_t["user_intent"].apply(lambda s: (s == "complaint").mean()),
        "handoff": by_t["handoff"].mean(),
        "cqs": by_t["cqs"].mean(),
        "agent_kpi": by_t["agent_kpi"].mean(),
    }).round(3).sort_values("n", ascending=False)
    t_out.to_csv(OUT / "topic_outcomes.csv")
    big = t_out[t_out["n"] >= 15]
    stacked_share(big, ["resolved", "partial", "unresolved"], RES,
                  "Outcome by main topic (topics with ≥ 15 calls)", "05_resolution_by_topic.png", big["n"])
    hbar(big["negative"], "Share of calls with negative customer sentiment, by main topic", "06_negative_by_topic.png",
         "share of calls", pct=True, color=SENT["negative"])
    sub_out = df.groupby(top_sub).agg(n=("cqs", "size"), cqs=("cqs", "mean"),
                                      unresolved_or_partial=("resolution", lambda s: (s != "resolved").mean()),
                                      negative=("sentiment_overall", lambda s: (s == "negative").mean())).round(3)
    sub_out[sub_out["n"] >= 10].sort_values("cqs").to_csv(OUT / "subtopic_outcomes.csv")

    fail = df.loc[df["resolution"] != "resolved", "failure_reason"].value_counts()
    fail.rename("n").to_frame().assign(share=lambda d: (d["n"] / d["n"].sum()).round(3)).to_csv(OUT / "failure_reasons.csv")
    hbar(fail, f"Why calls were not fully resolved (n = {fail.sum()})", "07_failure_reasons.png", "calls")

    ie = pd.crosstab(df["user_intent"], df["sentiment_overall"], margins=True)
    ie.to_csv(OUT / "intent_emotion.csv")

    # --- 4. scoring
    hbar(pd.cut(df["cqs"], [0, 20, 40, 60, 80, 100], include_lowest=True).value_counts().sort_index(ascending=False)
         .rename(lambda iv: f"{iv.left:.0f}–{iv.right:.0f}"),
         f"Conversation quality score (CQS) distribution, mean {df['cqs'].mean():.0f}", "08_cqs_distribution.png",
         "calls")

    # --- 5. agents (REPORT.md §4.6)
    team_res = df.groupby("main_topic")["resolution"].apply(lambda s: (s == "resolved").mean())
    team_fcr = df.groupby("main_topic")["fcr"].mean()
    rows = []
    for a, g in df.groupby("agent"):
        n = len(g)
        k_res, k_fcr = (g["resolution"] == "resolved").sum(), g["fcr"].sum()
        exp_res, exp_fcr = g["main_topic"].map(team_res).mean(), g["main_topic"].map(team_fcr).mean()
        lo_r, hi_r = wilson(k_res, n)
        lo_f, hi_f = wilson(k_fcr, n)
        rows.append(dict(agent=a, calls=n, card="full" if n >= 20 else ("low confidence" if n >= 10 else "pooled"),
                         resolution=k_res / n, resolution_expected=exp_res, resolution_ci_hi=hi_r,
                         fcr=k_fcr / n, fcr_expected=exp_fcr, fcr_ci_hi=hi_f,
                         handoff=g["handoff"].mean(),
                         negative=(g["sentiment_overall"] == "negative").mean(), agent_kpi=g["agent_kpi"].mean(),
                         cqs=g["cqs"].mean(), compliance=g["compliance"].mean(),
                         hold_unthanked=g["holds_unthanked"].sum() / max(g["holds"].sum(), 1),
                         no_close_invite=1 - g["close_invite"].mean(), no_close_more=1 - g["close_more"].mean(),
                         median_duration_min=g["est_duration_min"].median()))
    ag = pd.DataFrame(rows).set_index("agent")
    team = dict(resolution=(df["resolution"] == "resolved").mean(), fcr=df["fcr"].mean(),
                negative=(df["sentiment_overall"] == "negative").mean(), agent_kpi=df["agent_kpi"].mean(),
                cqs=df["cqs"].mean(), compliance=df["compliance"].mean(),
                hold_unthanked=df["holds_unthanked"].sum() / max(df["holds"].sum(), 1),
                no_close_invite=1 - df["close_invite"].mean(), no_close_more=1 - df["close_more"].mean())
    # outcome (0-100) = mean of resolution score, FCR, 1 - negative, relevance; behaviour checks not labelled -> excluded
    ag["outcome"] = 100 * (ag["resolution"] + ag["fcr"] + (1 - ag["negative"]) + (ag["agent_kpi"] - 1) / 4) / 4
    ag["agent_score"] = (0.55 * ag["outcome"] + 0.20 * ag["compliance"]) / 0.75
    team_outcome = 100 * (team["resolution"] + team["fcr"] + (1 - team["negative"]) + (team["agent_kpi"] - 1) / 4) / 4
    team["agent_score"] = (0.55 * team_outcome + 0.20 * team["compliance"]) / 0.75

    def weak_spot(r) -> str:
        gaps = {
            "FCR (topic-adjusted)": (r["fcr"] - r["fcr_expected"]) * 100,
            "resolution (topic-adjusted)": (r["resolution"] - r["resolution_expected"]) * 100,
            "negative-sentiment rate": -(r["negative"] - team["negative"]) * 100,
            "hold not thanked": -(r["hold_unthanked"] - team["hold_unthanked"]) * 100,
            "no 'contact us again' closing": -(r["no_close_invite"] - team["no_close_invite"]) * 100,
            "no 'anything else?'": -(r["no_close_more"] - team["no_close_more"]) * 100,
        }
        k = min(gaps, key=gaps.get)
        return f"{k} ({gaps[k]:+.0f} pts)" if gaps[k] < -3 else "none (all within 3 pts of team)"

    ag["weak_spot"] = ag.apply(weak_spot, axis=1)
    ag["flag_fcr_ci_below"] = ag["fcr_ci_hi"] < ag["fcr_expected"]
    ag["flag_resolution_ci_below"] = ag["resolution_ci_hi"] < ag["resolution_expected"]
    ag = ag.sort_values("calls", ascending=False)
    ag.round(3).to_csv(OUT / "agents.csv")

    full = ag[(ag["card"] == "full") & (ag.index != "Unidentified")]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(full) + 1.3))
    s = full["agent_score"].sort_values()
    ax.barh(s.index, s.values, color=BLUE, height=0.6)
    for y, (a, v) in enumerate(s.items()):
        ax.text(v, y, f" {v:.0f}  (n={full.loc[a, 'calls']})", va="center", fontsize=9)
    ax.axvline(team["agent_score"], color=TEXT2, lw=1, ls="--")
    ax.text(team["agent_score"], len(s) - 0.4, f" team {team['agent_score']:.0f}", fontsize=8, color=TEXT2)
    ax.set_xlim(0, 100); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("AgentScore (0–100) = 0.55·outcome + 0.20·compliance, rescaled")
    ax.set_title("Agent score, agents with ≥ 20 calls", loc="left", fontsize=12)
    fig.savefig(FIG / "09_agent_score.png"); plt.close(fig)

    steps = pd.Series({
        "greeting: brand": 1 - df["greet_brand"].mean(), "greeting: own name": 1 - df["greet_name"].mean(),
        "greeting: offer to help": 1 - df["greet_offer"].mean(), "hold not thanked (per hold)": team["hold_unthanked"],
        "closing: 'anything else?'": team["no_close_more"], "closing: 'contact us again'": team["no_close_invite"],
        "closing: farewell": 1 - df["close_bye"].mean()})
    per_agent = full[["hold_unthanked", "no_close_invite", "no_close_more"]].round(3)
    pd.concat({"team": steps.round(3)}, axis=1).to_csv(OUT / "compliance_steps.csv")
    per_agent.to_csv(OUT / "compliance_steps_by_agent.csv")
    hbar(steps, "Script steps missed (share of calls where the step applies)", "10_script_misses.png",
         "miss rate", pct=True, color=BLUE, note="Regex rules, REPORT.md §4.7; greeting judged only when staff speaks first.")

    disc, disc_stats = topic_discovery(df)
    disc.to_csv(OUT / "topic_discovery.csv", index=False)

    summary = dict(
        n_calls=N, sentiment=(sent / N).round(3).to_dict(), emotion=(emo / N).round(3).to_dict(),
        resolution=df["resolution"].value_counts(normalize=True).round(3).to_dict(),
        intent=df["user_intent"].value_counts(normalize=True).round(3).to_dict(),
        main_topic=df["main_topic"].value_counts(normalize=True).round(3).to_dict(),
        top_subtopics=top_sub.value_counts().head(10).to_dict(),
        failure_reasons=fail.to_dict(), cqs_mean=round(df["cqs"].mean(), 1), cqs_median=float(df["cqs"].median()),
        compliance_mean=round(df["compliance"].mean(), 1), fcr=round(df["fcr"].mean(), 3),
        handoff=round(df["handoff"].mean(), 3), staff_handoff_in_call=round((df["escalated"] | df["transferred"]).mean(), 3),
        agent_kpi_mean=round(df["agent_kpi"].mean(), 2), flagged_rows=round(df["flagged"].mean(), 3),
        identified_agent=round((df["agent"] != "Unidentified").mean(), 3), team=pd.Series(team).round(3).to_dict(),
        topic_discovery=disc_stats,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    print(f"saved {OUT}/ (csv, summary.json) and {FIG}/ ({len(list(FIG.glob('*.png')))} figures)")


if __name__ == "__main__":
    main()
