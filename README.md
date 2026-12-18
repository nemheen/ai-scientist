# Customer-Support Conversation Analysis with a Local LLM

This project labels 997 BrownBox support calls with a **local LLM** (qwen3:8b through Ollama) and turns the labels into per-call scores, agent performance and business recommendations. The labels cover sentiment, emotion, main topic and sub-topic, resolution and agent quality. No cloud API was used for the analysis. The full method and results are in **[REPORT.md](REPORT.md)**.

## Start here

| to see | open |
|---|---|
| The presentation (15 slides, following the 8 stages of the brief) | `presentation_Nomin.pptx` |
| **Final results per conversation**: sentiment, main topic + sub-topic, scores | [`outputs/final_delivery.csv`](outputs/final_delivery.csv) / `.jsonl` (see [below](#final-conversation-results)) |
| Findings, experiment results and recommendations | [Insights](#insights-all-997-calls) and [Experiment results](#experiment-results) below; full detail in REPORT.md §6–7 |
| The hand-labelled calls next to the model's labels | `label_viewer.html` (open in a browser, works offline) |

## Deliverables in the brief → where

| brief | where |
|---|---|
| Sentiment analysis results | `final_delivery.*` · REPORT §7.1 · `outputs/analysis/figures/01–02` |
| Main topic and sub-topic per conversation | `final_delivery.*` · REPORT §7.2 (incl. topic discovery) |
| Conversation scoring | `final_delivery.*` (`cqs`, `resolution`, `agent_kpi`, `compliance`, `fcr`, `handoff`) · REPORT §4.5–4.8, §7.3 |
| Common customer problems and behaviour | REPORT §7.4 · `outputs/analysis/topic_outcomes.csv`, `failure_reasons.csv` |
| Chatbot (agent) performance | REPORT §7.5 · `outputs/analysis/agents.csv` |
| Business insights and recommendations | REPORT §7.6 · slides 2 and 15 |
| Slide deck: results, LLM and model, method, prompt, workflow | `presentation_Nomin.pptx` (models: slides 5 and 9; prompt: 7; plan: 8; results: 10–14) |

## Machine and software

| | |
|---|---|
| CPU | Intel Core i7-12700F (12 cores, 20 threads) |
| RAM | 96 GB |
| GPU | NVIDIA GeForce RTX 3090, 24 GB VRAM (driver 580) |
| OS | Ubuntu 22.04.5 LTS |
| LLM runtime | Ollama 0.40.3, local (`localhost:11434`) |
| Models | **qwen3:8b** (chosen); llama3.1:8b and mistral:7b (compared) |
| Software | Python 3.10 (`requirements.txt`) |
| Speed | about 2.3 s per call; all 997 calls in about 40 min |

An 8B model needs about 6 GB of VRAM, so a GPU with 8 GB is enough, just slower.

## Pipeline

| step | script | what it does |
|---|---|---|
| 1 | `01_eda.ipynb` | cleaning (duplicates, a call with no customer turn), turn parsing, EDA, PII masking (`<EMAIL>`, `<PHONE>`, `<ID>`) |
| 2 | `02_label.py --export-splits` | dev 20 (prompt tuning) · eval 20 (hand-labelled by the author) · rest 957 |
| 3 | `02_label.py`, `03_eval.py`, `04_plots.py` | label with a prompt and model through Ollama, then score against the hand labels (E1–E4) |
| 4 | `02_label.py --split all` | label all 997 calls with the chosen setup |
| 5 | `05_analyze.py` | quality score, script compliance, agent cards, topic discovery, insights → `outputs/final_delivery.*`, `outputs/analysis/` |
| 6 | `06_label_viewer.py` | label viewer for reviewers |

## Method

The whole pipeline runs on the local machine. The LLM is used for one job only: reading each call and filling in a fixed set of labels with reasons. Everything after that (scores, agent cards, insights) is deterministic Python computed from those labels, so every number can be traced back to a label and every label back to the turns it cites.

### 1. Data cleaning and preprocessing (`01_eda.ipynb`)

| step | what was done | result |
|---|---|---|
| Load | Kaggle `noysaa507/chatbot-conversation`, one text column per call | 1,000 calls |
| Duplicates | exact duplicate conversations dropped | 998 |
| Turn parsing | a regex splits each call into turns at line-start speaker labels (`Agent:`, `Customer:`, `Supervisor:` …); false labels such as `Tom:` are removed by hand | 28 speaker labels; everyone except `Customer` counts as staff |
| Invalid call | call 196 has no customer turn (a single agent line) and is dropped | **997** |
| Checks | no empty texts, no near-duplicates (TF-IDF cosine < 0.85), no IVR or bot speech; 8 calls without final punctuation were checked by hand and kept (stage directions such as `*hangs up*`) | — |
| Metrics per call | turns, customer / staff turns, words, agent word share, words per turn, first and last speaker | median 17 turns, 340 words; the agent says 71% of the words |
| Missing fields | the data has no user ID, timestamp or response time. `conversation_id` = row number; call duration is **estimated** as customer words / 190 wpm + agent words / 160 wpm + 0.5 s per turn | — |
| PII masking | emails → `<EMAIL>` (328 calls), phone numbers → `<PHONE>` (143), order and other IDs (≥ 6 characters including a digit) → `<ID>` (736). Names are kept because agents use them as context | `data/conv_masked.parquet`, the only file the LLM reads |
| Turn numbering | each turn gets an id: `U<n>` for the customer, `B<n>` for any staff member, one running counter | `[B1] Agent: …` `[U2] Customer: …` |

EDA findings that shaped the method (REPORT §3.4):
- **The calls follow a heavy script.** "Have a great day!" appears in 65% of calls and "Thank you for your help" in 32%. So routine politeness must not count as positive sentiment.
- **The customer states the need in the first turn.** The topic list was built from these first turns.
- **Escalation is rare** (about 7% of calls).
- **The data is synthetic:** clean, polite, with reused agent names.

### 2. Local LLM setup (`02_label.py`)

- **Runtime:** Ollama on `localhost`, called through the `ollama` Python client. Nothing is sent outside the machine.
- **Model:** qwen3:8b, with `think` off. llama3.1:8b and mistral:7b were compared in E4.
- **Structured output:** the answer must match a Pydantic JSON schema passed as Ollama's `format`. This makes every response valid JSON with allowed values only, and fixes the field order so each reason is written before its label.
- **Decoding:** temperature 0, seed 42; context 10,240 tokens, enough for the longest call plus the prompt.
- **Robustness:** one retry on invalid output; failures are logged as error rows. Runs are resumable, and a run refuses to continue if its prompt file changed.
- **Checks after each answer:**
  - every cited turn id must exist in the transcript (`bad_evidence`);
  - three consistency rules are checked (`flags`): the sub-topic must belong to the main topic; emotion and sentiment must agree; `failure_reason` must be `none` only when the call is resolved.

### 3. What is labelled per call

| field | values | key rules (full definitions: REPORT §2.3, §5.2) |
|---|---|---|
| `user_intent` | information · action_request · troubleshooting · complaint · feedback | the type of request, not the subject. Precedence: complaint > action_request > troubleshooting > information. A calm complaint is still `complaint` |
| `main_topic` / `sub_topic` | 11 departments / 38 issues (e.g. `delivery / delivery_delay`) | one pair per call, from the customer's primary need. A return, exchange or refund request goes to the remedy department, even if the cause is a defect |
| `dominant_emotion` | anger · annoyance · nervousness · confusion · neutral · relief · gratitude (GoEmotions subset) | customer only. Routine thanks is `neutral`; gratitude needs thanks tied to something specific |
| `sentiment_overall` | negative · neutral · positive | customer only. Describing a fault is neutral; showing a feeling about it is negative. Negative at any point and not clearly satisfied by the end → negative. Must agree with the emotion (anger/annoyance → negative, relief/gratitude → positive) |
| `resolution` | resolved · partial · unresolved | resolved only if the need was met **in this call**. A promise, ticket, callback or transfer is not resolved |
| `failure_reason` | none · pending_process · escalated_transferred · policy_limit · info_unavailable · technical_issue · agent_error · customer_side | `none` only when resolved |
| `agent_kpi` | 1–5 | rates the staff's handling, not the outcome. 5 = correct and complete and takes the next step unasked; 3 = the customer had to push; 1 = wrong, rude or ignored |

Each label group is preceded by a `*_reason` field: one or two sentences citing turn ids, e.g. *"Only a ticket was opened (B4); the refund is still outstanding at the end (U5)."* The reasons are the audit trail; `label_viewer.html` shows them next to the transcript.

### 4. Prompt design (`prompts/`)

- **System message** (`system_v4.txt`, about 12,500 characters):
  1. role and evidence rule ("use only what the transcript says; reason first, then label; cite turn ids");
  2. one section per field with definitions and boundary cases;
  3. decision rules;
  4. four synthetic worked examples (transcript → full JSON answer).
- **User message:** the numbered, masked transcript followed by "Return the JSON object."

| version | content | used in |
|---|---|---|
| v0 | field list and tag names only | E1 baseline |
| v1 | v0 + the full label definitions and decision rules | E1; base for v3 and v4 |
| v2 | v1 condensed to about half the length | E1 |
| v3 | v1 + rules for the five error patterns v1 showed on dev | E2 |
| **v4** | v1 + 4 synthetic worked examples (recovered complaint; partial + escalated; refusal by policy; calm complaint) | E3, E4, **final** |
| few-shot | v4 + 3 real labelled calls from `rest` as extra user/assistant turns | E3 |

The worked examples are invented, not real calls, so no evaluation call leaks into the prompt.

### 5. Evaluation design (`03_eval.py`)

- **Splits** (`data/splits.csv`, random with seed 42; eval has 4 short, 9 medium and 7 long calls):
  - **dev 20:** read to find the model's error patterns and tune the prompt;
  - **eval 20:** hand-labelled by the author with the definitions above, never used for tuning;
  - **rest 957.**
- **Metrics against the eval labels:**
  - macro-F1 for sentiment, resolution, emotion and intent (macro, so rare classes like `negative` or `unresolved` count as much as common ones);
  - accuracy for main and sub-topic;
  - exact match and quadratic-weighted κ for `agent_kpi`;
  - the share of rows breaking a consistency rule, the share of reasons citing no turn, and seconds per call.
- **Primary** = the mean macro-F1 of sentiment, resolution and emotion. It is a single number to rank runs; the per-field scores are always shown next to it.
- **Uncertainty:** paired bootstrap 95% CIs (2,000 resamples) for every difference against the baseline, plus McNemar tests on accuracies. With n = 20, only large differences are significant, so decisions lean on the label that matters most (resolution) and on reliability.

### 6. Experiment plan

Each experiment adds one change, so a gain can be attributed to it. Tuning decisions are made on dev; each prompt is then run once on eval.

| exp | compares | question |
|---|---|---|
| E1 | v0 vs v1 vs v2 | How sensitive is the task to prompt wording? |
| E2 | v1 vs v3 (rules from dev errors) | Do rules written from observed errors help on unseen calls? |
| E3 | v1 vs v4 (+ 4 synthetic examples) vs v4 + 3 real calls | Do worked examples help, and do real ones add more? |
| E4 | qwen3:8b vs llama3.1:8b vs mistral:7b, all on v4 | Does the model matter? |

The winner, qwen3:8b + v4 with no real calls, labelled all 997 calls: 0 errors, 7.4% of rows flagged by a consistency rule.

### 7. Conversation scoring (`05_analyze.py`)

**Conversation quality score (CQS, 0–100):**

```
CQS = 40·R + 40·S + 20·(agent_kpi − 1)/4
R = 1 resolved | 0.5 partial | 0 unresolved      S = 1 positive | 0.5 neutral | 0 negative
```

Resolution and sentiment carry most of the weight because a retail support line exists to solve the problem and leave the customer satisfied.

**Script compliance (0–100).** Regex rules check the BrownBox script, not the LLM: deterministic and auditable.

| step | required | deduction if missing |
|---|---|---|
| Greeting (first staff turn) | brand "BrownBox" · own name · offer to help | −5 each (skipped when the customer speaks first) |
| Hold | thanks after each hold ("thank you for waiting / your patience") | −10 per hold |
| Closing (last staff turns) | "anything else?" · invitation to contact again · farewell | −5 each |

`compliance = max(0, 100 − deductions)`.

**Other per-call fields:**
- `handoff`: another staff role speaks in the call (supervisor, senior agent, manager, specialist, or a department team), or the model's `failure_reason` is `escalated_transferred`;
- `fcr` (first-call resolution): resolved and no handoff;
- `holds` and `holds_unthanked`;
- `est_duration_min` (see step 1).

### 8. Agent performance

- **Agent identity:** the data has no agent ID. The name comes from the self-introduction ("My name is …", "This is …") in the first four staff turns, which identifies 91.5% of calls. Names are personas in synthetic data.
- **KPI card per agent:** resolution rate, FCR, handoff rate, negative-sentiment rate, mean agent_kpi, CQS, compliance, the miss rate of each script step, and median duration.
- **Fair comparison:**
  1. **Topic mix:** each agent's expected resolution and FCR come from the team rate per main topic, weighted by that agent's own topics. An agent who takes more delivery calls is not penalised for it.
  2. **Uncertainty:** Wilson 95% intervals. An agent is flagged only if the whole interval lies below the expected rate.
  3. **Sample size:** a full card needs at least 20 calls; 10–19 calls gives a low-confidence card.
- **Weak spot:** the KPI with the largest gap to the team or expected rate, shown only if the gap is more than 3 points.
- **AgentScore (0–100)** = (0.55 · Outcome + 0.20 · Compliance) / 0.75, where Outcome is the mean of resolution rate, FCR, 1 − negative rate and rescaled agent_kpi. The planned 0.25 Behaviour part (empathy, ownership, clear next steps… judged by the LLM) is not labelled yet, so it is left out and the weights are rescaled.

### 9. Topic discovery and insight analysis

- **Topic discovery without the LLM:** checks that the fixed topic list does not hide topics.
  1. Cluster each customer's first substantive message (≥ 6 words, masks removed): TF-IDF over 1–2-grams, k-means with k = 12, seed 42.
  2. Compare the clusters with the LLM's main topics by purity and NMI.
- **Insight tables:** outcomes by topic and sub-topic, reasons for non-resolution, intent × sentiment, and handoff effect. Each finding in [Insights](#insights-all-997-calls) comes from these tables.

## Final conversation results

**File:** [`outputs/final_delivery.csv`](outputs/final_delivery.csv). It has one row per conversation (997) with the brief's three per-conversation deliverables. The same data is in `outputs/final_delivery.jsonl`, grouped as `sentiment` / `topic` / `scoring` / `conversation`.

| group | columns |
|---|---|
| Sentiment analysis | `sentiment_overall` (negative / neutral / positive), `dominant_emotion` (7 classes), `sentiment_reason`, `emotion_reason` |
| Main topic and sub-topic | `main_topic` (11), `sub_topic` (38), `user_intent`, `topic_reason` |
| Conversation scoring | see below |
| Conversation | `agent`, `turns`, `customer_turns`, `agent_turns`, `words`, `est_duration_min` |

The conversation scoring columns:
- `cqs`: quality score, 0–100;
- `resolution`, `failure_reason`;
- `agent_kpi`: 1–5;
- `compliance`: script compliance, 0–100;
- `fcr`: first-call resolution;
- `handoff`, `escalated`, `transferred`;
- `holds`, `holds_unthanked`;
- `resolution_reason`, `agent_kpi_reason`.

Example, call 0:

| conversation_id | sentiment_overall | dominant_emotion | main_topic | sub_topic | cqs | resolution | agent_kpi | compliance | fcr | agent |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | neutral | neutral | account_access | login_verification | 80 | resolved | 5 | 85 | true | Tom |

Each label comes with a reason that cites turns, for example `resolution_reason`: *"The verification code was sent and successfully entered by the customer (U7, U10), allowing the login to proceed."*

## Experiment results

All runs were scored on the **20 eval calls hand-labelled by the author**, with macro-F1. Each experiment changes one thing. "Primary" is the mean of the sentiment, resolution and emotion F1 scores. ✱ marks a difference whose bootstrap 95% CI excludes 0.

| exp | setup | primary | sentiment F1 | resolution F1 | emotion F1 | rule breaks | s/call |
|---|---|---|---|---|---|---|---|
| E1 wording | v0 bare prompt | 0.55 | 0.46 | 0.82 | **0.38** | 30% | 2.2 |
| | v1 full definitions | 0.52 | 0.56 | 0.82 | 0.17 | 20% | 2.6 |
| | v2 condensed | **0.59** | **0.80** | 0.71 | 0.27 | 0% | 1.2 |
| E2 tuning | v3 = v1 + rules from dev errors (revised) | 0.48 | 0.52 | 0.75 | 0.18 | 15% | 2.7 |
| E3 examples | **v4 = v1 + 4 synthetic examples** | 0.58 | 0.58 | **0.93** | 0.23 | **0%** | 5.5 |
| | v4 + 3 real calls | 0.59 ✱ | 0.58 | 0.89 | 0.31 | 10% | 5.4 |
| E4 models (v4) | llama3.1:8b | 0.38 ✱↓ | 0.36 | 0.63 | 0.16 | 25% | 2.3 |
| | mistral:7b | 0.58 | 0.58 | 0.82 | 0.34 | 20% | 2.0 |

- **E1:** wording changes individual labels but no prompt wins overall. v1 is kept as the base because it is best on intent, topics and agent quality.
- **E2:** rules written from dev errors helped on dev (primary 0.44 → 0.50) but not on eval. The original version was significantly worse (−0.06), because two rules went beyond the label definitions.
- **E3:** worked examples are the change that helped. Resolution F1 rose to 0.93, agent-quality κ from 0.22 to 0.60, and the model began citing turns (72% of reasons).
- **E4:** Llama is significantly worse. Mistral ties Qwen on primary, is faster and better on emotion, but breaks the consistency rules in 20% of calls.
- **Decision: qwen3:8b + v4** (no real calls). It has the best resolution F1, the label every score depends on, and 0% rule breaks.
- **Caveats:** n = 20, one run per setup. Emotion stays weak everywhere. Full tables: REPORT §6.

## Insights (all 997 calls)

**Sentiment.**
- 31.1% negative, 62.9% neutral, 6.0% positive.
- Negative calls are almost all **annoyance** (277 of 310); anger appears in 2.9% of calls.
- Complaints are 41% of calls but **84% of the negative ones**. Information requests are almost never negative (4 of 263).

**Topics.**
- Main topics: returns 20.7%, delivery 18.4%, account access 14.1%, product support 11.2%, orders 9.8%.
- Top sub-topics: return_request 113, delivery_delay 88, login_verification 70, delivery_options_cost 63.
- A clustering check without the LLM agrees with these topics where the customer's wording is specific, and finds no topic outside the fixed list.

**Scoring.**
- CQS mean 64, median 80. 24% of calls score 40 or less.
- Resolved / partial / unresolved: 64 / 29 / 7%. First-call resolution: 61.5%.
- Script compliance averages 95.8 out of 100.
- **A handoff halves the score:** CQS 39 with a handoff against 72 without. Only 11% of handed-off calls end resolved.

**Customer problems.**

| topic | calls | resolved | negative | handoff | CQS |
|---|---|---|---|---|---|
| delivery | 183 | **42%** | **68%** | **47%** | **50** |
| refunds | 54 | **28%** | **56%** | **46%** | **51** |
| returns_exchanges | 206 | 61% | 37% | 26% | 62 |
| account_access | 141 | 84% | 11% | 11% | 75 |
| website_app | 66 | 77% | 6% | 14% | 76 |

- Delivery, refunds and returns cause **74.5% of all negative calls**.
- Three sub-topics cause 44% of them: delivery_delay (90% negative), return_policy (78%) and refund_status (61%).
- **Why 358 calls were not fully resolved:** escalated or transferred 197, pending process 69, policy limit 44, information unavailable 35, agent error 1. The problem is process and access, not agent conduct.

**Agent performance** (agents with ≥ 20 calls). AgentScore = outcome + script compliance, 0–100; behaviour checks are not labelled.

| agent | calls | resolved (expected for topic mix) | negative | AgentScore |
|---|---|---|---|---|
| Sarah | 364 | 62% (64%) | 31% | 76.9 |
| John | 146 | 66% (66%) | 31% | 78.7 |
| Alex | 123 | 65% (64%) | 33% | 77.3 |
| Rachel | 81 | 70% (68%) | 27% | 81.5 |
| Jane | 50 | 60% (61%) | 44% | 73.3 |
| Emily | 41 | 49% (60%) | 44% | 69.3 |
| Jack | 27 | 74% (68%) | 26% | 82.6 |

- **Agents perform alike.** No agent's 95% interval falls below the expected rate. Emily is the closest case, but 41 calls are too few to judge.
- **The script gaps are team-wide:**
  - no "contact us again" at the close in 31% of calls;
  - hold not thanked in 19% of holds;
  - no "anything else?" in 11% of calls.

## Recommendations

| # | action | why | track |
|---|---|---|---|
| 1 | Proactive delay and refund-status messages; self-service tracking | delivery and refund calls cause 3 of 4 negative calls | negative share in delivery and refunds |
| 2 | Let frontline agents re-ship, credit fees and confirm refund dates up to a limit | handed-off calls score 39 vs. 72 | delivery handoff rate: 47% → below 30% |
| 3 | Publish return rules on the order page and confirmation email | return_policy calls are 78% negative | return_policy negative share |
| 4 | Give pending cases a ticket, a date and an automatic follow-up | 69 calls end on a pending process | share of partial resolutions |
| 5 | Put hold thanks, "anything else?" and "contact us again" into agent macros | team-wide script gaps | contact-again gap: 31% → below 10% |

**Limits.**
- The labels come from an 8B model, checked against 20 hand-labelled calls.
- Sentiment is directional (F1 0.58) and emotion is weak (F1 0.23).
- The data is synthetic.
- Call durations are estimated from word counts.

## Reproduce

Run from the project folder, in order. **Every output is already included**, so any step can be run on its own; only steps 3–4 need Ollama and a GPU (about 1 hour in total).

```bash
# ── 0. Setup (once) ─────────────────────────────────────────────────────────────
python3 -m venv .venv && source .venv/bin/activate        # Python 3.10+
pip install -r requirements.txt
# Ollama server: https://ollama.com/download, then:
ollama pull qwen3:8b                                      # the chosen model (~5 GB)
ollama pull llama3.1:8b && ollama pull mistral:7b         # only for E4

# ── 1. Data cleaning + EDA → the PII-masked LLM input ───────────────────────────
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb
#   unzips archive.zip → data/converted_chat.xlsx, drops 2 duplicates and call 196 (no customer turn),
#   writes data/conv.parquet (unmasked, EDA) and data/conv_masked.parquet (997 calls; the only file the LLM sees)

# ── 2. Splits: dev 20 / eval 20 / rest 957 ──────────────────────────────────────
python 02_label.py --export-splits      # data/{dev,eval,rest}.jsonl from the shipped data/splits.csv
#   Keep data/splits.csv: the hand labels (data/eval_labeled.jsonl) belong to its eval ids.
#   --make-splits builds a new one (seed 42) and refuses to overwrite an existing file.

# ── 3. Experiments on the 20 hand-labelled eval calls (§4.4, §6) ────────────────
python 02_label.py --split eval --prompt v0 --dry-run     # optional: checks files, no model call (writes a *__dryrun run)
# E1 prompt wording
python 02_label.py --split eval --mode zero --prompt v0
python 02_label.py --split eval --mode zero --prompt v1
python 02_label.py --split eval --mode zero --prompt v2
python 03_eval.py --runs eval__zero__v0__qwen3-8b eval__zero__v1__qwen3-8b eval__zero__v2__qwen3-8b \
                  --base eval__zero__v0__qwen3-8b --out outputs/eval/e1
python 04_plots.py --dir outputs/eval/e1 --best eval__zero__v1__qwen3-8b
# E2 tuning: v3 = v1 + rule fixes, written from the dev errors (dev labels: data/dev_labeled.jsonl)
python 02_label.py --split dev  --mode zero --prompt v1
python 02_label.py --split dev  --mode zero --prompt v3 --num-ctx 10240
python 03_eval.py --split dev --runs dev__zero__v1__qwen3-8b dev__zero__v3__qwen3-8b \
                  --base dev__zero__v1__qwen3-8b --out outputs/eval/dev
python 02_label.py --split eval --mode zero --prompt v3 --num-ctx 10240
python 03_eval.py --runs eval__zero__v1__qwen3-8b eval__zero__v3__qwen3-8b \
                  --base eval__zero__v1__qwen3-8b --out outputs/eval/e2
# E3 few-shot: v4 = v1 + 4 synthetic worked examples; then + 3 real calls from rest (data/fewshot.jsonl)
python 02_label.py --split eval --mode zero --prompt v4 --num-ctx 10240
python 02_label.py --split eval --mode few  --prompt v4 --shots 3 --num-ctx 10240
python 03_eval.py --runs eval__zero__v1__qwen3-8b eval__zero__v4__qwen3-8b eval__few3__v4__qwen3-8b \
                  --base eval__zero__v1__qwen3-8b --out outputs/eval/e3
# E4 models, same prompt and settings
python 02_label.py --split eval --mode zero --prompt v4 --num-ctx 10240 --model llama3.1:8b
python 02_label.py --split eval --mode zero --prompt v4 --num-ctx 10240 --model mistral:7b
python 03_eval.py --runs eval__zero__v4__qwen3-8b eval__zero__v4__llama3.1-8b eval__zero__v4__mistral-7b \
                  --base eval__zero__v4__qwen3-8b --out outputs/eval/e4

# ── 4. Final labelling: all 997 calls with the winner (qwen3:8b + v4, zero real calls; ~40 min) ──
python 02_label.py --split all --mode zero --prompt v4 --num-ctx 10240
grep -c '"error"' outputs/labels/all__zero__v4__qwen3-8b.jsonl     # expect 0; otherwise rerun with --retry-errors

# ── 5. Scoring, problems, agent performance, insights (§7) ──────────────────────
python 05_analyze.py        # outputs/final_delivery.{csv,jsonl} + outputs/analysis/: agents.csv, topic tables, summary.json, figures/

# ── 6. Reviewer tool ──────────────────────────────────────────────────
python 06_label_viewer.py   # label_viewer.html: open in a browser (offline)
```

**Notes.**
- Runs are resumable: `--fresh` restarts a run, `--retry-errors` redoes failed rows, and a changed prompt file is refused (save it as a new version).
- Temperature 0 and seed 42 make labelling repeatable on the same setup. GPU arithmetic can still change a few labels on other hardware. Every other step is deterministic.
