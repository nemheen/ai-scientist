"""
04_plots.py — paper-style figures for the E1 prompt comparison (REPORT.md §6.3).

Reads what 03_eval.py wrote (outputs/eval/) plus the gold file and run outputs, and saves PNGs to
outputs/eval/figures/. Run 03_eval.py first.

  python 04_plots.py --dir outputs/eval/e1 --best eval__zero__v1__qwen3-8b   # E1: Figures 1-5 (<= 3 runs)
  python 04_plots.py --dir outputs/eval/e2                                     # E2: heat table (any number of runs)
Figures are saved to <dir>/figures/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("outputs/eval")
FIG = OUT / "figures"
LABELS = Path("outputs/labels")
GOLD = Path("data/eval_labeled.jsonl")

# validated palette (dataviz reference instance): categorical slots 1-3 pass all-pairs CVD checks
SERIES = ["#257de0", "#f47230", "#00b894"]           # blue, orange, aqua -> v0, v1, v2 (fixed order)
GOLD_INK = "#191919"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = {"negative": "#ec4647", "neutral": "#cfcfcf", "positive": "#257de0"}   # red <-> gray <-> blue
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelsize": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def short(run: str) -> str:
    return run.split("__")[2]                               # eval__zero__v2__qwen3-8b -> v2


def config(run: str) -> str:
    """eval__few3__v1__qwen3-8b -> 'v1 + 3 real'; eval__zero__v3__qwen3-8b -> 'v3'."""
    mode, prompt = run.split("__")[1:3]
    return prompt if mode == "zero" else f"{prompt} + {mode[3:]} real"


def load():
    summary = pd.read_csv(OUT / "summary.csv", index_col=0)
    runs = list(summary.index)
    gold = pd.read_json(GOLD, lines=True).set_index("conversation_id")
    preds = {r: pd.read_json(LABELS / f"{r}.jsonl", lines=True).set_index("conversation_id")
                 .loc[lambda d: ~d.index.duplicated(keep="last")].reindex(gold.index) for r in runs}
    ci_files = sorted(OUT.glob("ci_vs_*.csv"))
    ci = pd.read_csv(ci_files[0]) if ci_files else None
    return summary, runs, gold, preds, ci


# ----------------------------------------------------------------------------- Fig 1: metric dot plot
def fig_metrics(summary, runs):
    metrics = [  # (column, label) top to bottom
        ("primary", "Primary (mean of 3 F1)"),
        ("sentiment_overall__f1", "Sentiment overall (F1)"),
        ("resolution__f1", "Resolution (F1)"),
        ("dominant_emotion__f1", "Dominant emotion (F1)"),
        ("user_intent__f1", "User intent (F1)"),
        ("main_topic__acc", "Main topic (acc.)"),
        ("sub_topic__acc", "Sub-topic (acc.)"),
        ("agent_kpi__qwk", "Agent KPI (quadratic κ)"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    y = np.arange(len(metrics))[::-1]
    for yi in y:
        ax.axhline(yi, color=GRID, lw=0.8, zorder=0)
    offs = np.linspace(-0.22, 0.22, len(runs))
    for k, run in enumerate(runs):
        vals = [summary.loc[run, c] for c, _ in metrics]
        ax.scatter(vals, y + offs[k], s=46, color=SERIES[k], edgecolor="white", linewidth=1.5,
                   zorder=3, label=short(run))
    # range line per metric so the spread between prompts is visible
    for yi, (c, _) in zip(y, metrics):
        v = summary[c].to_numpy()
        ax.plot([v.min(), v.max()], [yi, yi], color=TEXT2, lw=1, zorder=2, alpha=0.5)
        best = summary[c].idxmax()
        ax.text(1.02, yi, f"{summary.loc[best, c]:.2f} ({short(best)})", va="center", fontsize=7.5,
                color=TEXT2, transform=ax.get_yaxis_transform())
    ax.axhline(y[0] - 0.5, color=TEXT2, lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(y, [l for _, l in metrics])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score against human gold (higher is better)")
    ax.set_title("Figure 1. Label quality by prompt version (no real example calls, n = 20)", loc="left", pad=14)
    ax.legend(title="prompt", loc="lower left", ncols=len(runs), fontsize=8, title_fontsize=8,
              bbox_to_anchor=(0, -0.24))
    ax.text(1.02, y[0] + 0.75, "best", fontsize=7.5, color=TEXT2, transform=ax.get_yaxis_transform())
    fig.savefig(FIG / "fig1_metrics_by_prompt.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig 2: bootstrap forest plot
def fig_forest(ci, runs):
    if ci is None:
        return
    names = {"primary": "Primary", "sentiment_overall__f1": "Sentiment overall",
             "resolution__f1": "Resolution", "dominant_emotion__f1": "Dominant emotion",
             "user_intent__f1": "User intent", "main_topic__f1": "Main topic"}
    order = list(names)
    others = [r for r in runs if r in set(ci["run"])]
    base = ci["vs"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(order))[::-1]
    offs = np.linspace(-0.15, 0.15, len(others)) if len(others) > 1 else [0]
    for yi in y:
        ax.axhline(yi, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=TEXT, lw=1, zorder=1)
    for k, run in enumerate(others):
        col = SERIES[runs.index(run)]
        d = ci[ci["run"] == run].set_index("metric").loc[order]
        ax.hlines(y + offs[k], d["ci_lo"], d["ci_hi"], color=col, lw=2, zorder=2)
        ax.scatter(d["diff"], y + offs[k], s=40, color=col, edgecolor="white", linewidth=1.5, zorder=3,
                   label=f"{short(run)} − {short(base)}")
    ax.set_yticks(y, [names[m] for m in order])
    ax.set_xlabel(f"Difference in macro-F1 vs {short(base)} (95% paired bootstrap CI)")
    lim = max(abs(ci["ci_lo"]).max(), abs(ci["ci_hi"]).max()) * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(y[-1] - 0.9, y[0] + 0.5)
    ax.text(-lim * 0.97, y[-1] - 0.65, f"← worse than {short(base)}", fontsize=7.5, color=TEXT2, va="center")
    ax.text(lim * 0.97, y[-1] - 0.65, f"better than {short(base)} →", fontsize=7.5, color=TEXT2, ha="right",
            va="center")
    ax.set_title(f"Figure 2. Difference from {short(base)} (95% paired bootstrap CI, n = 20)", loc="left")
    ax.legend(loc="lower left", ncols=2, fontsize=8, bbox_to_anchor=(0, -0.32))
    fig.savefig(FIG / "fig2_bootstrap_ci.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig 3: label distribution
def fig_distribution(gold, preds, runs):
    fields = [("sentiment_overall", "Overall sentiment")]
    cats = ["negative", "neutral", "positive"]
    rows = ["gold"] + [short(r) for r in runs]
    fig, axes = plt.subplots(1, len(fields), figsize=(5.6, 2.6), squeeze=False)
    for ax, (f, title) in zip(axes.ravel(), fields):
        data = [gold[f]] + [preds[r][f] for r in runs]
        yy = np.arange(len(rows))[::-1]
        for yi, s in zip(yy, data):
            left = 0
            n = s.notna().sum()
            for c in cats:
                w = (s == c).sum() / n
                if w == 0:
                    continue
                ax.barh(yi, w, left=left, color=DIVERGING[c], height=0.62, edgecolor="white", linewidth=2)
                if w >= 0.1:
                    ax.text(left + w / 2, yi, f"{int(round(w * n))}", ha="center", va="center", fontsize=8,
                            color="white" if c != "neutral" else TEXT)
                left += w
        ax.set_yticks(yy, rows)
        for t in ax.get_yticklabels():
            if t.get_text() == "gold":
                t.set_fontweight("bold")
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_title(title, loc="left", fontsize=9)
    handles = [matplotlib.patches.Patch(color=DIVERGING[c], label=c) for c in cats]
    fig.legend(handles=handles, loc="lower center", ncols=3, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Figure 4. Overall customer sentiment: gold vs model",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_sentiment_distribution.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig 4: confusion matrices
def fig_confusion(gold, preds, run):
    fields = [("sentiment_overall", "Sentiment overall"), ("user_intent", "User intent"),
              ("resolution", "Resolution"), ("dominant_emotion", "Dominant emotion")]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.6))
    p = preds[run]
    for ax, (f, title) in zip(axes.ravel(), fields):
        labs = sorted(set(gold[f]) | set(p[f].dropna()))
        cm = pd.crosstab(gold[f], p[f]).reindex(index=labs, columns=labs, fill_value=0)
        rown = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        ax.imshow(rown.to_numpy(), cmap=SEQ, vmin=0, vmax=1)
        for i in range(len(labs)):
            for j in range(len(labs)):
                v = cm.iat[i, j]
                if v:
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                            color="white" if rown.iat[i, j] > 0.55 else TEXT,
                            fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(len(labs)), labs, rotation=35, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(labs)), labs, fontsize=7.5)
        ax.set_xlabel("model", fontsize=8)
        ax.set_ylabel("gold", fontsize=8)
        ax.set_title(title, loc="left", fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(len(labs) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(labs) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
    fig.suptitle(f"Figure 5. Confusion matrices, prompt {short(run)} (counts; shade = share of the gold row)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / f"fig5_confusion_{short(run)}.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig 5: reliability
def fig_reliability(summary, runs):
    metrics = [("flags_pct", "Rows breaking a\nconsistency rule"), ("reasons_no_cite_pct", "Reasons citing\nno turn id"),
               ("bad_evidence_pct", "Rows citing a\nnon-existent turn")]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    x = np.arange(len(metrics))
    w = 0.24
    for k, run in enumerate(runs):
        vals = [summary.loc[run, c] for c, _ in metrics]
        bars = ax.bar(x + (k - (len(runs) - 1) / 2) * w, vals, width=w - 0.03, color=SERIES[k],
                      label=short(run), zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, [l for _, l in metrics])
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_ylabel("share (lower is better)")
    ax.set_title("Figure 3. Output reliability (no gold labels needed)", loc="left")
    ax.legend(title="prompt", ncols=len(runs), fontsize=8, title_fontsize=8, loc="upper right")
    fig.savefig(FIG / "fig3_reliability.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- E2: heat table
def fig_heat(summary, runs, ci):
    """Configs x metrics, value printed in every cell; shade = score (reliability rows reversed). One figure
    for any number of runs, so no categorical colour is needed. Bold = significantly different from base."""
    metrics = [("primary", "Primary"), ("sentiment_overall__f1", "Sentiment overall F1"),
               ("resolution__f1", "Resolution F1"), ("dominant_emotion__f1", "Emotion F1"),
               ("user_intent__f1", "Intent F1"), ("main_topic__acc", "Main topic acc."),
               ("sub_topic__acc", "Sub-topic acc."), ("agent_kpi__qwk", "Agent KPI QWK"),
               ("flags_pct", "Flags ↓"), ("reasons_no_cite_pct", "Uncited reasons ↓")]
    vals = summary.loc[runs, [m for m, _ in metrics]]
    shade = vals.copy()
    for m in ("flags_pct", "reasons_no_cite_pct"):
        shade[m] = 1 - shade[m]
    sig = set()
    if ci is not None:
        key = {"sentiment_overall__f1": "sentiment_overall__f1", "resolution__f1": "resolution__f1",
               "dominant_emotion__f1": "dominant_emotion__f1", "user_intent__f1": "user_intent__f1",
               "primary": "primary"}
        for _, r in ci.iterrows():
            if (r["ci_lo"] > 0 or r["ci_hi"] < 0) and r["metric"] in key:
                sig.add((r["run"], key[r["metric"]]))
    fig, ax = plt.subplots(figsize=(1.0 + 0.78 * len(metrics), 0.9 + 0.42 * len(runs)))
    ax.imshow(shade.to_numpy(dtype=float), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i, run in enumerate(runs):
        for j, (m, _) in enumerate(metrics):
            v = vals.iat[i, j]
            txt = f"{v:.0%}" if m in ("flags_pct", "reasons_no_cite_pct") else f"{v:.2f}"
            bold = (run, m) in sig
            ax.text(j, i, txt + ("*" if bold else ""), ha="center", va="center", fontsize=8,
                    color="white" if shade.iat[i, j] > 0.6 else TEXT, fontweight="bold" if bold else "normal")
    ax.set_xticks(range(len(metrics)), [l for _, l in metrics], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(runs)), [config(r) for r in runs], fontsize=8.5)
    ax.set_xticks(np.arange(len(metrics) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(runs) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Figure 6. E2: label quality by example setting (darker = better; * = 95% CI vs base excludes 0)",
                 loc="left", fontsize=9.5)
    fig.savefig(FIG / "fig6_e2_heat.png")
    plt.close(fig)


def main():
    global OUT, FIG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(OUT), help="folder written by 03_eval.py --out")
    ap.add_argument("--best", help="run shown in the confusion-matrix figure (default: fewest flags)")
    args = ap.parse_args()
    OUT = Path(args.dir)
    FIG = OUT / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    summary, runs, gold, preds, ci = load()
    if len(runs) > len(SERIES):                             # too many runs to colour: one heat table instead
        fig_heat(summary, runs, ci)
        print("saved", FIG / "fig6_e2_heat.png")
        return
    fig_metrics(summary, runs)
    fig_forest(ci, runs)
    fig_distribution(gold, preds, runs)
    best = args.best or summary["flags_pct"].idxmin()
    fig_confusion(gold, preds, best)
    fig_reliability(summary, runs)
    for p in sorted(FIG.glob("*.png")):
        print("saved", p)


if __name__ == "__main__":
    main()
