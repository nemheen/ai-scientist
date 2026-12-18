"""
02_label.py — label conversations with a local LLM (Ollama), zero-shot or few-shot, versioned prompts.

Inputs
  data/conv_masked.parquet index = conversation_id, column `_turns`, PII masked (01_eda section 9); numbered into
                           `[B1] Agent: ...` / `[U2] Customer: ...` lines by number_turns()
  data/splits.csv          conversation_id,split   (split = dev | eval | rest)   -> create with --make-splits
                           (also writes data/dev.jsonl, data/eval.jsonl, data/rest.jsonl; redo with --export-splits)
  prompts/system_<v>.txt   system prompt; {taxonomy} is replaced by the TAXONOMY dict below
  data/fewshot.jsonl       few-shot only: {"conversation_id": "...", "label": {...all Label fields...}} per line

Outputs
  outputs/labels/<split>__<mode>__<prompt>__<model>.jsonl   one line per conversation (resumable)
  outputs/labels/<same>.config.json                          model, prompt hash, settings

Examples
  python 02_label.py --make-splits
  python3 02_label.py --split dev  --mode zero --prompt v0
  python 02_label.py --split eval --mode few  --prompt v2 --shots 3
  python 02_label.py --split eval --mode zero --prompt v2 --model llama3.1:8b
  python 02_label.py --split all  --mode zero --prompt v2 --workers 2
  python 02_label.py --split dev  --mode zero --prompt v0 --dry-run      # no model, tests the plumbing
  python 02_label.py --split dev  --mode zero --prompt v0 --fresh        # wipe this run's outputs, relabel
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

DATA = Path("data")
PROMPTS = Path("prompts")
OUT_DIR = Path("outputs/labels")

# ----------------------------------------------------------------------------- label definitions (REPORT.md §2.3)
# Single source of truth for the topic list: rendered into the prompt at {taxonomy} and used as the
# JSON-schema enum, so prompt and schema can never drift apart.
TAXONOMY: dict[str, dict[str, str]] = {
    "orders": {
        "order_status": "where is my order, tracking, confirmation email",
        "order_cancel": "cancel an order before or after shipping",
        "order_modify": "change item, quantity or address on an open order",
        "wrong_or_missing_item": "wrong item/size/colour, missing part, unexpected extra item",
    },
    "delivery": {
        "delivery_delay": "not received, late, stuck in transit",
        "failed_delivery": "missed delivery attempt, rescheduling",
        "delivery_options_cost": "expedited / standard / international shipping, delivery charges",
        "damaged_package": "damaged or tampered on arrival",
    },
    "returns_exchanges": {
        "return_request": "start a return",
        "exchange_replacement": "swap for the same or another item",
        "return_pickup": "return pickup scheduling, change of pickup address",
        "return_policy": "return eligibility, window, conditions",
    },
    "refunds": {
        "refund_status": "refund not received or delayed",
        "refund_amount": "partial or incorrect refund amount",
        "refund_method": "COD refunds, bank or wallet credit",
    },
    "billing_pricing": {
        "price_discrepancy": "price differs between pages, app, listings",
        "coupons_offers": "coupon or discount not applied, cashback",
        "extra_charge": "charged twice, unexpected fee",
        "invoice": "invoice, GST bill, receipt",
    },
    "loyalty_rewards": {
        "points_balance": "how many points, how they are earned",
        "points_redemption": "cannot redeem, how to redeem, expiry",
    },
    "account_access": {
        "login_verification": "login, OTP, email or phone verification",
        "sign_up": "sign-up problems, e.g. corporate email, international number",
        "password_lockout": "password reset, locked out, lost phone",
        "account_status": "deactivate, reactivate, delete account",
        "update_details": "change email, phone or name",
    },
    "product_support": {
        "defect_not_working": "product fault, stopped working (customer wants it fixed)",
        "installation_setup": "install, demo, setup help",
        "warranty_claim": "warranty coverage or claim",
        "service_center_repair": "repair status, repair denied",
    },
    "pre_sales": {
        "availability_restock": "out of stock, restock alerts",
        "product_information": "specs, compatibility, size, what is in the box",
        "how_to_purchase": "buying flow, international purchase",
        "seller_query": "third-party seller questions or issues",
    },
    "website_app": {
        "site_app_error": "page or app error, feature not working (not login)",
        "site_feedback": "suggestion about the site or app",
    },
    "other": {
        "service_complaint": "complaint about an agent or earlier service only",
        "other": "none of the above (last resort)",
    },
}
MAIN_TOPICS = tuple(TAXONOMY)
SUB_TOPICS = tuple(s for subs in TAXONOMY.values() for s in subs)
SUB_TO_MAIN = {s: m for m, subs in TAXONOMY.items() for s in subs}

INTENTS = ("information", "action_request", "troubleshooting", "complaint", "feedback")
EMOTIONS = ("anger", "annoyance", "nervousness", "confusion", "neutral", "relief", "gratitude")  # GoEmotions subset
FAILURES = ("none", "pending_process", "escalated_transferred", "policy_limit", "info_unavailable",
            "technical_issue", "agent_error", "customer_side")
# emotion -> sentiment_overall values allowed (REPORT.md §2.3.3, Russell 1980 valence)
EMOTION_SENTIMENT = {
    "anger": {"negative"}, "annoyance": {"negative"}, "nervousness": {"negative", "neutral"},
    "confusion": {"neutral", "negative"}, "neutral": {"neutral"},
    "relief": {"positive"}, "gratitude": {"positive"},
}

Sentiment = Literal["negative", "neutral", "positive"]


def render_taxonomy() -> str:
    lines = ["Topic list (main_topic: sub_topic = what it covers):"]
    for m, subs in TAXONOMY.items():
        lines.append(f"{m}:")
        lines += [f"  - {s} = {d}" for s, d in subs.items()]
    return "\n".join(lines)


class Label(BaseModel):
    """Output schema (REPORT.md §2.3). Each *_reason comes BEFORE its labels so the model writes evidence first.
    Field order here is the order the model generates them in."""
    intent_reason: str = Field(description="One sentence citing turn ids, e.g. U2")
    user_intent: Literal[INTENTS]
    topic_reason: str = Field(description="One sentence citing turn ids")
    main_topic: Literal[MAIN_TOPICS]
    sub_topic: Literal[SUB_TOPICS]
    emotion_reason: str = Field(description="One or two sentences citing customer turn ids")
    dominant_emotion: Literal[EMOTIONS]
    sentiment_reason: str = Field(description="One or two sentences citing customer turn ids")
    sentiment_overall: Sentiment
    resolution_reason: str = Field(description="One or two sentences citing turn ids")
    resolution: Literal["resolved", "partial", "unresolved"]
    failure_reason: Literal[FAILURES]
    agent_kpi_reason: str = Field(description="One or two sentences citing staff turn ids, e.g. B4")
    agent_kpi: int = Field(ge=1, le=5)


REASON_FIELDS = [f for f in Label.model_fields if f.endswith("_reason") and f != "failure_reason"]


def consistency_flags(lab: Label) -> list[str]:
    """Rule violations the schema cannot express. Flagged for review, never silently corrected."""
    flags = []
    if SUB_TO_MAIN[lab.sub_topic] != lab.main_topic:
        flags.append("sub_topic_not_in_main_topic")
    allowed = EMOTION_SENTIMENT[lab.dominant_emotion]
    recovered = lab.dominant_emotion in {"anger", "annoyance"} and lab.sentiment_overall == "positive"  # rule 4 exception
    if lab.sentiment_overall not in allowed and not recovered:
        flags.append("emotion_sentiment_inconsistent")
    if (lab.resolution == "resolved") != (lab.failure_reason == "none"):
        flags.append("resolution_failure_inconsistent")
    return flags


# ----------------------------------------------------------------------------- transcript format
def number_turns(turns) -> str:
    """_turns [[speaker, text], ...] -> '[B1] Agent: ...\\n[U2] Customer: ...'.
    One running counter over all turns; U = customer, B = any staff (Agent, Supervisor, Returns team...)."""
    lines = []
    for i, (speaker, text) in enumerate(turns, 1):
        prefix = "U" if str(speaker).strip().lower() == "customer" else "B"
        lines.append(f"[{prefix}{i}] {speaker}: {' '.join(str(text).split())}")
    return "\n".join(lines)


CONV = DATA / "conv_masked.parquet"     # PII-masked LLM input (REPORT.md §3.1); data/conv.parquet stays unmasked for EDA


def load_conv() -> pd.DataFrame:
    conv = pd.read_parquet(CONV)
    conv["transcript"] = conv["_turns"].map(number_turns)
    return conv


# ----------------------------------------------------------------------------- splits
def make_splits(n_dev: int, n_eval: int, seed: int, eval_ids_path: str | None = None) -> None:
    conv = pd.read_parquet(CONV)
    ids = list(conv.index)
    rng = random.Random(seed)
    # stratify on length tercile so dev/eval are not all short calls
    terc = pd.qcut(conv["n_words"], 3, labels=False) if "n_words" in conv else pd.Series(0, index=conv.index)
    split = pd.Series("rest", index=conv.index)
    plan = [(n_dev, "dev")]
    if eval_ids_path:                                   # reuse an eval set you already labelled
        given = pd.read_csv(eval_ids_path).iloc[:, 0].astype(str)
        missing = set(given) - set(conv.index)
        if missing:
            sys.exit(f"{len(missing)} eval ids not in {CONV.name}, e.g. {sorted(missing)[:3]}")
        split[given] = "eval"
    else:
        plan.insert(0, (n_eval, "eval"))
    groups = sorted(terc.unique())
    for need, name in plan:
        per = [need // len(groups) + (g < need % len(groups)) for g in range(len(groups))]
        for t, k in zip(groups, per):
            pool = [i for i in ids if terc[i] == t and split[i] == "rest"]
            rng.shuffle(pool)
            split[pool[:k]] = name
    out = split.rename("split").rename_axis("conversation_id").reset_index()
    path = DATA / "splits.csv"
    if path.exists():
        sys.exit(f"{path} exists — delete it first if you really want new splits (labels depend on it).")
    out.to_csv(path, index=False)
    print(out["split"].value_counts().to_string())
    print(f"saved {path}. Pick few-shot examples from split == 'rest' only.")
    export_splits()


EXPORT_COLS = ["words", "turns", "customer_turns", "ends_abruptly"]


def export_splits() -> None:
    """Write data/<split>.jsonl (dev, eval, rest) from data/splits.csv: one conversation per line with the
    numbered transcript the model sees, the raw text, and a few size columns. Derived files, safe to regenerate."""
    splits = pd.read_csv(DATA / "splits.csv").set_index("conversation_id")["split"]
    conv = load_conv()
    conv["split"] = splits.reindex(conv.index)
    if conv["split"].isna().any():
        sys.exit(f"{conv['split'].isna().sum()} conversations missing from splits.csv")
    cols = ["split", "transcript", "conversation"] + [c for c in EXPORT_COLS if c in conv]
    for name, part in conv.groupby("split"):
        path = DATA / f"{name}.jsonl"
        part[cols].rename_axis("conversation_id").reset_index().to_json(
            path, orient="records", lines=True, force_ascii=False)
        print(f"saved {path}  ({len(part)} conversations)")


# ----------------------------------------------------------------------------- prompt building
def load_system_prompt(version: str) -> tuple[str, str]:
    text = (PROMPTS / f"system_{version}.txt").read_text(encoding="utf-8")
    text = text.replace("{taxonomy}", render_taxonomy())
    return text, hashlib.sha256(text.encode()).hexdigest()[:10]


def user_message(transcript: str) -> str:
    return f"TRANSCRIPT:\n{transcript}\n\nReturn the JSON object."


def load_fewshot(conv: pd.DataFrame, splits: pd.Series, k: int) -> list[dict]:
    path = DATA / "fewshot.jsonl"
    if not path.exists():
        sys.exit(f"--mode few needs {path}")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    msgs = []
    for r in rows[:k]:
        cid = r["conversation_id"]
        if splits.get(cid, "rest") != "rest":
            sys.exit(f"few-shot example {cid} is in split '{splits[cid]}' — leakage. Use 'rest' only.")
        lab = Label.model_validate(r["label"])          # fails loudly if an example is incomplete
        msgs += [{"role": "user", "content": user_message(conv.loc[cid, "transcript"])},
                 {"role": "assistant", "content": lab.model_dump_json()}]
    if len(msgs) // 2 < k:
        print(f"warning: asked for {k} shots, found {len(msgs) // 2}")
    return msgs


def check_context(args, system: str, shots: list[dict], conv: pd.DataFrame) -> None:
    """Refuse to run if the longest prompt might not fit: Ollama silently cuts the START of an over-long
    prompt, i.e. the system prompt. 4.05 chars/token measured on qwen3 (v2 + call 353 = 3441 tokens),
    rounded to 4.0, plus 500 tokens for the JSON answer (longest seen: ~430)."""
    if conv.empty:
        return
    longest = max(len(user_message(t)) for t in conv["transcript"])
    est = int((len(system) + sum(len(m["content"]) for m in shots) + longest) / 4.0) + 500
    print(f"context: ~{est} tokens needed for the longest call, num_ctx {args.num_ctx}")
    if est > args.num_ctx:
        sys.exit(f"may not fit: raise --num-ctx (e.g. {8192 if est <= 8192 else 16384})")


# ----------------------------------------------------------------------------- model call
def check_evidence(lab: Label, transcript: str) -> list[str]:
    """Turn ids the model cites (U3, B4) in any *_reason field that do not exist in the transcript."""
    text = " ".join(getattr(lab, f) for f in REASON_FIELDS)
    cited = set(re.findall(r"\b[UB]\d+\b", text))
    present = set(re.findall(r"\[([UB]\d+)\]", transcript))
    return sorted(cited - present)


def make_caller(args, system: str, shots: list[dict]):
    schema = Label.model_json_schema()
    if args.dry_run:
        def call(transcript: str) -> tuple[Label, int]:
            time.sleep(0.01)
            return Label(intent_reason="B1 dry run", user_intent="information",
                         topic_reason="dry run", main_topic="other", sub_topic="other",
                         emotion_reason="dry run", dominant_emotion="neutral",
                         sentiment_reason="dry run", sentiment_overall="neutral",
                         resolution_reason="dry run", resolution="resolved", failure_reason="none",
                         agent_kpi_reason="dry run", agent_kpi=3), 0
        return call

    import ollama
    client = ollama.Client(host=args.host)

    def call(transcript: str) -> tuple[Label, int]:
        messages = [{"role": "system", "content": system}, *shots,
                    {"role": "user", "content": user_message(transcript)}]
        kwargs = dict(model=args.model, messages=messages, format=schema,
                      options={"temperature": 0, "seed": args.seed, "num_ctx": args.num_ctx})
        try:
            r = client.chat(**kwargs, think=args.think)
        except TypeError:                     # older ollama-python without `think`
            r = client.chat(**kwargs)
        n_in = r.prompt_eval_count or 0       # may exclude a cached prefix; logged for info only
        return Label.model_validate_json(r.message.content), n_in
    return call


# ----------------------------------------------------------------------------- main run
def run(args) -> None:
    conv = load_conv()
    splits = (pd.read_csv(DATA / "splits.csv").set_index("conversation_id")["split"]
              if (DATA / "splits.csv").exists() else pd.Series(dtype=str))
    if args.split != "all":
        if splits.empty:
            sys.exit("no data/splits.csv — run with --make-splits first")
        conv = conv[conv.index.isin(splits[splits == args.split].index)]
    if args.limit:
        conv = conv.head(args.limit)

    system, prompt_hash = load_system_prompt(args.prompt)
    shots = load_fewshot(load_conv(), splits, args.shots) if args.mode == "few" else []
    check_context(args, system, shots, conv)

    model_slug = re.sub(r"[^A-Za-z0-9.]+", "-", args.model) + ("-think" if args.think else "")
    run_name = f"{args.split}__{args.mode}{args.shots if args.mode == 'few' else ''}__{args.prompt}__{model_slug}"
    if args.dry_run:
        run_name += "__dryrun"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{run_name}.jsonl"
    cfg_path = OUT_DIR / f"{run_name}.config.json"

    cfg = dict(run_name=run_name, model=args.model, mode=args.mode, shots=len(shots) // 2,
               prompt_version=args.prompt, prompt_hash=prompt_hash, think=args.think,
               temperature=0, seed=args.seed, num_ctx=args.num_ctx, split=args.split,
               fewshot_ids=[json.loads(l)["conversation_id"] for l in
                            (DATA / "fewshot.jsonl").read_text(encoding="utf-8").splitlines()[:args.shots]
                            if l.strip()] if args.mode == "few" else [])
    if args.fresh:                         # discard previous labels + config for this run name
        for p in (out_path, cfg_path):
            if p.exists():
                p.unlink()
                print(f"--fresh: deleted {p}")
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old.get("prompt_hash") != prompt_hash:
            sys.exit(f"prompt {args.prompt} changed since this run started (hash {old['prompt_hash']} -> "
                     f"{prompt_hash}). Save it as a new version instead of editing it.")
    else:
        cfg["started"] = datetime.now().isoformat(timespec="seconds")
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if "error" not in rec or not args.retry_errors:
                done.add(rec["conversation_id"])
        if args.retry_errors:              # drop old error lines; they will be redone
            keep = [l for l in out_path.read_text(encoding="utf-8").splitlines() if "error" not in json.loads(l)]
            out_path.write_text("".join(l + "\n" for l in keep), encoding="utf-8")
    stale = done - set(conv.index)         # rows from an older split definition; kept in the file, not counted
    done &= set(conv.index)
    todo = [(cid, tx) for cid, tx in conv["transcript"].items() if cid not in done]
    print(f"{run_name}: {len(done)} done, {len(todo)} to label  (prompt hash {prompt_hash})"
          + (f"  [{len(stale)} rows in the file are no longer in split '{args.split}'; filter by splits.csv]"
             if stale else ""))
    if not todo:
        return

    call = make_caller(args, system, shots)

    def work(item):
        cid, tx = item
        t0 = time.time()
        for attempt in (1, 2):                       # one retry on invalid JSON / transient error
            try:
                lab, n_in = call(tx)
                rec = {"conversation_id": cid, **lab.model_dump(),
                       "bad_evidence": check_evidence(lab, tx), "flags": consistency_flags(lab),
                       "attempts": attempt, "prompt_tokens": n_in}
                break
            except (ValidationError, Exception) as e:   # noqa: BLE001 — logged, run continues
                rec = {"conversation_id": cid, "error": f"{type(e).__name__}: {str(e)[:300]}", "attempts": attempt}
        rec["latency_s"] = round(time.time() - t0, 2)
        return rec

    t_start, n_err = time.time(), 0
    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, rec in enumerate(ex.map(work, todo), 1):
            n_err += "error" in rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t_start
                print(f"  {i}/{len(todo)}  {el / i:.1f}s/conv  eta {el / i * (len(todo) - i) / 60:.0f} min  errors {n_err}")
    print(f"saved {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--make-splits", action="store_true", help="create data/splits.csv and exit")
    p.add_argument("--export-splits", action="store_true",
                   help="write data/{dev,eval,rest}.jsonl from the existing splits.csv and exit")
    p.add_argument("--n-dev", type=int, default=20)
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--eval-ids", help="CSV whose first column lists the conversation_ids you already labelled")
    p.add_argument("--split", default="dev", choices=["dev", "eval", "rest", "all"])
    p.add_argument("--mode", default="zero", choices=["zero", "few"])
    p.add_argument("--shots", type=int, default=3)
    p.add_argument("--prompt", default="v0", help="uses prompts/system_<prompt>.txt")
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--think", action="store_true", help="Qwen3 reasoning mode (slower)")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--workers", type=int, default=1, help="match OLLAMA_NUM_PARALLEL (2 on 8 GB)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="label only the first N (timing tests)")
    p.add_argument("--retry-errors", action="store_true", help="redo conversations that failed before")
    p.add_argument("--fresh", action="store_true",
                   help="delete this run's existing .jsonl and .config.json and start over")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--dry-run", action="store_true", help="no model call; checks files and plumbing")
    args = p.parse_args()
    if args.make_splits:
        make_splits(args.n_dev, args.n_eval, args.seed, args.eval_ids)
    elif args.export_splits:
        export_splits()
    else:
        run(args)


if __name__ == "__main__":
    main()
