"""
make_delivery.py — zip the project for delivery. Nothing in the project folder is changed or deleted.

  python make_delivery.py            # reviewer package: analysis, documents, presentation (no code, no raw data)
                                     #   -> dist/chatbot-conversation-analysis_review.zip
  python make_delivery.py --full     # everything needed to rerun the pipeline (code + data + outputs)
                                     #   -> dist/chatbot-conversation-analysis.zip
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "chatbot-conversation-analysis"

# ---------------------------------------------------------------- reviewer package: an explicit include list
REVIEW_INCLUDE = [
    "README.md",                       # overview, method, results, insights (Reproduce section replaced, see below)
    "REPORT.md",                       # full technical report
    "presentation_Nomin.pptx",         # slide deck
    "label_viewer.html",               # hand-labelled calls next to the model's labels (open in a browser)
    "outputs/final_delivery.csv",      # per conversation: sentiment, main/sub-topic, scoring
    "outputs/final_delivery.jsonl",
    "outputs/analysis/**/*",             # tables, summary.json, figures for REPORT §7
    "outputs/eda/*.png", "outputs/eda/*.csv",   # EDA figures and tables (REPORT §3)
    *[f"outputs/eval/{e}/{f}" for e in ("e1", "e2", "e3", "e4", "dev") for f in ("summary.csv", "ci_vs_*.csv")],  # REPORT §6
    "outputs/eval/e1/figures/*.png",
    "prompts/system_v4.txt",           # the prompt used for the final labels
]
REVIEW_REPRODUCE = """## Reproduce

This package contains the analysis results, the documents and the presentation. The code (`01_eda.ipynb`, `02_label.py` … `06_label_viewer.py`), the input data and the raw LLM runs are not included; they are available on request.
"""

# ---------------------------------------------------------------- full package: everything minus an exclude list
EXCLUDE_DIRS = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints", ".vscode", "node_modules", "dist"}
EXCLUDE_FILES = [
    ".~lock.*", "*.pyc", ".DS_Store",
    "converted_chat.xlsx",              # top-level copy; the notebook reads archive.zip → data/converted_chat.xlsx
    "data/conv.csv",                    # stale CSV export, superseded by data/conv.parquet
    "data/converted_chat.parquet",      # stale intermediate, not used by any step
    "AI scientist homework.docx",       # the assignment brief itself
    "data/dev_labeled_template.jsonl",  # blank labelling template, not used by any step
]


def review_files() -> list[Path]:
    out = set()
    for pat in REVIEW_INCLUDE:
        hits = [p for p in ROOT.glob(pat) if p.is_file()]
        if not hits:
            raise SystemExit(f"missing: {pat}")
        out.update(hits)
    return sorted(out)


def full_files() -> list[Path]:
    def excluded(rel: Path) -> bool:
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            return True
        return any(fnmatch.fnmatch(rel.as_posix(), p) or fnmatch.fnmatch(rel.name, p) for p in EXCLUDE_FILES)
    return sorted(p for p in ROOT.rglob("*") if p.is_file() and not excluded(p.relative_to(ROOT)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="include code and data (rerunnable package)")
    args = ap.parse_args()
    files = full_files() if args.full else review_files()
    out = ROOT / "dist" / (f"{NAME}.zip" if args.full else f"{NAME}_review.zip")
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            arc = f"{NAME}/{p.relative_to(ROOT).as_posix()}"
            if not args.full and p.name == "README.md":
                text = p.read_text(encoding="utf-8")
                text = re.sub(r"## Reproduce\n.*\Z", REVIEW_REPRODUCE, text, flags=re.S)
                z.writestr(arc, text)
            else:
                z.write(p, arc)
    raw = sum(p.stat().st_size for p in files)
    print(f"wrote {out.relative_to(ROOT)}: {len(files)} files, {raw / 1e6:.1f} MB → {out.stat().st_size / 1e6:.1f} MB zipped")


if __name__ == "__main__":
    main()
