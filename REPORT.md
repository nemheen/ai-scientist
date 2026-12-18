# Technical report: customer-support conversation analysis with a local LLM

Full method, label definitions, experiments and results. The short overview, the machine specs and the rerun commands are in [README.md](README.md). Section numbers (§) used in the scripts refer to this file.

---

## 1. Problem definition

**Goal.** For every conversation, find out automatically:

1. **How the customer felt** (sentiment) at the start, at the end and over the whole call.
2. **What it was about**: a main topic and a sub-topic from a fixed list.
3. **What the customer wanted and whether they got it** (intent, resolution, failure reason).
4. **How well the agent did** (relevance and helpfulness of the answers).

These per-conversation labels are then rolled up into a **quality score**, **common customer problems**, **agent performance** and **business recommendations**.

**Constraints.**
- Local LLM only (Qwen3 8B by default). The run must fit an 8 GB GPU.
- No ground-truth labels come with the data. We define the labels ourselves (sections 2 and 5) and check the model against a small set we label by hand (section 4.4).

**What counts as success.**
- Labels agree with our hand-labelled eval set at an agreed level. Section 4.4 lists the metrics.
- Every label can be traced to the turns it is based on.
- The run can be repeated: fixed prompt version, temperature 0 and a fixed seed.

---

## 2. Product definition

### 2.1 What the product is

All 998 conversations come from **BrownBox**, a fictional **online retail (e-commerce) customer-support line**. Agents greet with *"Thank you for calling BrownBox Customer Support"*, so these are **phone calls between a customer and human staff**, written out as text. The calls cover orders, delivery, returns, refunds, payments, accounts and product faults for consumer goods (phones, laptops, kitchen appliances, baby products and so on).

### 2.2 Why the product matters for the label definitions

How strict sentiment and agent-conduct rules should be depends on the industry:

| | Banking / finance | **E-commerce retail (this dataset)** |
|---|---|---|
| Agent tone | Formal and regulated. Familiar address ("sister", "bro", "dear") is a violation. | Friendly and informal is fine. First names are normal. |
| A customer stating a problem | Often treated as a complaint (regulatory logging). | Normal, because that is why people call. Not negative on its own. |
| Weight on "resolved in this call" | Lower, since many issues need verification by design. | High. Most requests (cancel, track, return) can be handled in one call. |
| A refund promised in "3–5 days" | Standard. | Counts as **partial**: the customer's money has not come back yet. |

The task gives no definitions, so **boundaries is set for a retail support line**, as follows:

- **Sentiment is about the customer.** The agent is judged on separate fields (`agent_relevance`, plus the conduct checks in 2.3). If both were mixed into one sentiment label, a polite agent would hide an angry customer.
- **The agent's tone is judged loosely.** Informal but respectful language is fine. Only rudeness, blaming the customer or wrong information counts against the agent.
- **Stating a problem is not negative.** Sentiment turns negative only when the customer shows dissatisfaction (section 5.2).
- **Routine politeness is not positive.** About 60% of calls end with *"No, that's all. Thank you for your help."* (EDA §3.4). Counting that as positive would make almost every call look positive.

### 2.3 What gets labelled for each conversation

Every label is a **closed tag** (a fixed list in snake_case), so results can be counted and compared across agents, topics and prompt versions. Free text is allowed only in the `*_reason` fields.

**Overview** (the fields are listed in the order the model writes them):

| # | Field | Values | Describes |
|---|---|---|---|
| 1 | `intent_reason` → `user_intent` | 5 tags (§2.3.1) | customer |
| 2 | `topic_reason` → `main_topic`, `sub_topic` | 10 departments + `other`, 38 sub-topics (§2.3.2) | conversation |
| 3 | `emotion_reason` → `dominant_emotion` | 7 GoEmotions tags (§2.3.3) | **customer only** |
| 4 | `sentiment_reason` → `sentiment_overall` | negative / neutral / positive | **customer only** |
| 5 | `resolution_reason` → `resolution`, `failure_reason` | resolved / partial / unresolved, plus 7 failure tags (§2.3.4) | outcome |
| 6 | `agent_kpi_reason` → `agent_kpi` | 1–5 rubric (§2.3.5) | **agent only** |

#### 2.3.1 `user_intent`: what kind of help the customer wanted

Intent is the **type** of request. Topic is **what it is about**. These two are independent: "Where is my refund?" is `information` + `refunds`, and "Refund me now, this is the third call" is `complaint` + `refunds`.

| Tag | Definition | Typical first turn |
|---|---|---|
| `information` | Wants facts only: status, policy, price, availability, how something works. Nothing needs to change on BrownBox's side. | *"How much is standard shipping for shoes?"*, *"I have a question about the loyalty program."* |
| `action_request` | Wants staff to **do** something to an order or account: cancel, return, exchange, change the address, reschedule, reactivate. | *"I want to return my laptop."*, *"Please cancel my order."* |
| `troubleshooting` | Something does not work and the customer needs guided steps: login or OTP, sign-up, installation, a device fault. | *"I'm having trouble logging in with my mobile number on the app."* |
| `complaint` | Frames the call around a **failure by BrownBox** (late, damaged, wrong item, overcharge, refund delay, poor service) and wants redress. | *"It's been over a week and I still haven't received my refund."* |
| `feedback` | Praise or a suggestion with no request attached. Rare. | *"Just wanted to say the delivery guy was great."* |

**Precedence when more than one applies:** `complaint` > `action_request` > `troubleshooting` > `information`. A complaint usually contains a request ("replace it"), but the complaint framing is what matters for service quality.
**Complaint is not the same as negative sentiment.** Intent is about how the call is framed. Sentiment is about the feelings the customer shows. A calm, polite complaint is `complaint` + `neutral`.

#### 2.3.2 `main_topic` / `sub_topic`: a fixed list by department

The list was built by mining the **first customer turn of all 998 calls** with keyword patterns (the customer states their need in U1, EDA §3.4), then merging in the 17 free-text topics from the v0 dev run. `main_topic` is the **department that owns the issue**. `sub_topic` is the specific issue inside it and must belong to the chosen `main_topic`. The "≈ U1 share" column gives the rough share of keyword hits in the first turn. These overlap and are only a guide to size, not ground truth.

| `main_topic` (department) | `sub_topic` | Covers | ≈ U1 share |
|---|---|---|---|
| `orders` | `order_status` | where is my order, tracking, confirmation email | 5% |
| | `order_cancel` | cancel before or after shipping | 2% |
| | `order_modify` | change item, quantity or address on an open order | 1% |
| | `wrong_or_missing_item` | wrong item, size or colour, missing part, unexpected extra item | 2% |
| `delivery` | `delivery_delay` | not received, late, stuck in transit | 8% |
| | `failed_delivery` | missed attempt, rescheduling | — |
| | `delivery_options_cost` | expedited, standard or international shipping, delivery charges | 4% |
| | `damaged_package` | damaged or tampered on arrival | 3% |
| `returns_exchanges` | `return_request` | start a return | 22%* |
| | `exchange_replacement` | swap for the same or another item | 9% |
| | `return_pickup` | pickup scheduling, change of pickup address | 2% |
| | `return_policy` | eligibility, window, conditions | — |
| `refunds` | `refund_status` | refund not received, delayed | 8% |
| | `refund_amount` | partial or incorrect amount | — |
| | `refund_method` | COD refunds, bank or wallet credit | 3% |
| `billing_pricing` | `price_discrepancy` | price differs between pages, books, app | 2% |
| | `coupons_offers` | coupon or discount not applied, cashback | 2% |
| | `extra_charge` | charged twice, unexpected fee | 1% |
| | `invoice` | invoice, GST bill, receipt | 3% |
| `loyalty_rewards` | `points_balance` | how many points, how they are earned | 2% |
| | `points_redemption` | cannot redeem, how to redeem, expiry | |
| `account_access` | `login_verification` | login, OTP, email or phone verification | 10% |
| | `sign_up` | corporate email, international number | 2% |
| | `password_lockout` | reset, locked out, lost phone | |
| | `account_status` | deactivate, reactivate, delete | 2% |
| | `update_details` | change email, phone or name | <1% |
| `product_support` | `defect_not_working` | fault, stopped working | 16%* |
| | `installation_setup` | install, demo, setup help | 3% |
| | `warranty_claim` | warranty coverage or claim | 11% |
| | `service_center_repair` | repair status, repair denied | 1% |
| | `product_stock` | which branch has stocks available, when will be restocked | 1% |
| `pre_sales` | `availability_restock` | out of stock, restock alerts | 5% |
| | `product_information` | specs, compatibility, size, what is in the box | 1% |
| | `how_to_purchase` | buying flow, international purchase | <1% |
| | `seller_query` | third-party seller questions or issues | 2% |
| `website_app` | `site_app_error` | page or app error, feature not working (not login) | 4% |
| | `site_feedback` | suggestion about the site or app | — |
| `other` | `service_complaint` | complaint about an agent or earlier service, nothing else | 1% |
| | `other` | none of the above (last resort) | — |

\* Overlaps: "return" and "not working" often co-occur (*"my blender stopped working and I want to return it"*).

**Topic rules:**
1. Use **one** pair per call, chosen from the customer's **primary** need (usually U1). If the call moves on to something else, keep the first need unless the customer drops it.
2. **Cause or remedy:** if the customer asks for a return, exchange or refund, use the remedy department (`returns_exchanges`, `refunds`), even when the cause is a defect. Use `product_support` only when the customer wants the product **fixed**: troubleshooting, warranty or repair.
3. **Damaged on arrival** goes to `delivery/damaged_package`. **Damaged later** goes to `product_support/defect_not_working`.
4. Never seen in the data, so left out: EMI, failed payment, security or fraud, gift cards, memberships. If they appear, they go under `other/other`.
5. If more than 5% of eval calls land in `other/other`, the list is revised.

#### 2.3.3 `dominant_emotion`: the strongest emotion, used to check sentiment

Emotion is more detailed than sentiment and easier for the model to point to in the text. The model therefore labels **emotion first**, and the overall sentiment has to agree with it. All 7 tags, and their definitions, are taken **verbatim from GoEmotions** (Demszky et al. 2020), so the scheme is an existing, published one and not invented for this project:

| `dominant_emotion` | GoEmotions definition | Cue in this dataset | Allowed `sentiment_overall` |
|---|---|---|---|
| `anger` | a strong feeling of displeasure or antagonism | hostility, threats to leave, *"unacceptable"*, asks for a manager | negative |
| `annoyance` | mild anger, irritation | impatience, repetition, *"still"*, *"again"*, *"third time"*, *"that's too long"*, rejects the answer | negative |
| `nervousness` | apprehension, worry, anxiety | anxious about money, a deadline or a lost parcel (*"I'm worried it's lost"*) | negative, neutral |
| `confusion` | lack of understanding, uncertainty | doesn't understand a policy, an email or a step; asks for clarification | neutral, negative |
| `neutral` | no emotion expressed | matter-of-fact, polite formulas only | neutral |
| `relief` | reassurance and comfort, distress removed | tension released after a fix (*"Oh good, that's a relief"*) | positive |
| `gratitude` | a feeling of thankfulness and appreciation | thanks or praise **tied to something specific** (*"Thank you so much for sorting the refund so fast"*, *"Perfect, you've been really helpful"*) | positive |

- **Routine thanks is not gratitude.** *"No, that's all. Thank you for your help."* (60% of calls) is `neutral`.
- **No separate "satisfaction" tag.** GoEmotions has none. Explicit approval of the outcome (*"Perfect, that's exactly what I needed"*) goes to `gratitude` if it is directed at the agent or the help, `relief` if it follows a worry or problem, otherwise `neutral` (sentiment can still be `positive`; see below).
- If the customer is negative early and positive at the end, pick the **stronger** emotion. A recovered call can be `annoyance` or `anger` with overall `positive` only when the customer ends the call clearly satisfied (sentiment rule 4 in §5.2). This is the one exception to the table.
- A pair outside the table (for example `anger` + `neutral`) is flagged as `inconsistent` in post-processing and sent for manual review, not corrected silently.

**Sentiment** (`sentiment_overall`, one label for the whole call) is about the **customer only**, with the boundary rules defined in §5.2.

#### 2.3.4 `resolution` and `failure_reason`

| `resolution` | Meaning |
|---|---|
| `resolved` | The need was fully met **in this call**: order cancelled, information given, replacement placed. |
| `partial` | Only part was solved, or a next step was promised but not done (refund in 3–5 days, ticket, callback). |
| `unresolved` | The need was not met: refused, transferred with no outcome, or no solution. |

`failure_reason` is `none` when the call is `resolved`. Otherwise it is one of these tags:

| Tag | When |
|---|---|
| `pending_process` | Fixed in principle but waiting on time: refund window, pickup, delivery. |
| `escalated_transferred` | Passed to a supervisor or department without a final answer in the call. |
| `policy_limit` | Policy does not allow it (out of the return window, warranty void). |
| `info_unavailable` | The agent did not have or could not find the information. |
| `technical_issue` | The system, site or app blocked the fix. |
| `agent_error` | Wrong information, misunderstood the request, or skipped a needed step. |
| `customer_side` | Customer needs to do something (find the order ID, try another email) or left the call. |

#### 2.3.5 `agent_kpi`: how well the bot handled it (1–5)

This score rates **the staff's handling**, not the outcome and not the customer's mood. A call can be `unresolved` because of `policy_limit` and still score 5.

| Score | Rubric |
|---|---|
| 5 | Correct and complete. Takes the next step without being asked (offers the alternative, confirms timelines, recaps). |
| 4 | Correct and complete, with a small gap: an extra question the agent could have skipped, or a generic answer where a specific one existed. Made the customer wait. |
| 3 | Adequate. The customer had to push or repeat, or the answer was vague (*"it should arrive soon"*). |
| 2 | Partly wrong or off-topic, or an unnecessary transfer. The customer leaves unsure what happens next. |
| 1 | Wrong information, rude or blaming, or the request was ignored. |

Informal but respectful tone is fine for a retail line (§2.2). It never lowers the score on its own.

#### 2.3.6 Reasons and think traces

- **Reason before label.** Each group starts with a `*_reason` field (see the overview table), so the model writes its evidence before it picks a tag. JSON-schema decoding fixes the field order.
- **Cite turns.** Each reason is at most 2 sentences and cites turn ids (`U3` for a customer turn, `B4` for staff). `02_label.py` checks that every cited id exists in the transcript and stores any that don't in `bad_evidence` (see the known gap in §5.1).
- **Reasons are the audit trail.** When a label disagrees with a human label in evaluation, the reason shows whether the model misread the text or broke a rule.
- **Think traces (`--think`).** Qwen3 can reason freely before it answers. This trace is **not** evidence: it is long, not structured, and may cite nothing. The reason fields stay the source to audit. The trace should be saved next to the labels (`r.message.thinking` → `*.think.jsonl`) to debug failures. It is not saved yet.

---

## 3. Dataset, EDA and insights

Source: Kaggle `noysaa507/chatbot-conversation`, one column `conversation`, 1,000 rows.

### 3.1 Cleaning

| Check | Result | Action |
|---|---|---|
| Null or empty text | 0 | — |
| Exact duplicates | 2 | dropped → **998 conversations** |
| Turns parsed | 0 conversations with 0 turns | regex on `Speaker:` at line start |
| Speaker labels | **28 distinct** (Agent 8,917; Customer 8,115; Supervisor 165; Senior Agent 62; Specialist 53; Returns and Exchanges team 53; …) | everyone except `Customer` is treated as staff, grouped as frontline / escalation / department |
| False speaker labels | e.g. `Tom:`, `Senior Agent John:` | removed by hand from the speaker whitelist |
| Possibly truncated (no final punctuation) | 8 | Checked by hand: none is truncated. 7 end with a stage direction (`*hangs up*`, `[The call ends]`, `*sighs*`). Kept, because a hang-up is a real signal. Flagged with `ends_abruptly`. |
| No customer turn | 1 (id 196: a single agent line, *"You're welcome, Jane. Have a great day!"*) | **dropped → 997 conversations** (from `conv.parquet` and `splits.csv`, by `01_eda.ipynb` section 9) |
| Near-duplicate conversations | 0 pairs above TF-IDF cosine 0.85 (max 0.82) | — |
| Repeated turns inside a call | 37 calls repeat a turn of ≥ 8 words | Checked by hand: all are real. The customer re-explains the issue to a supervisor or manager after escalation (e.g. id 411), or the same troubleshooting step repeats for a second issue (e.g. id 936). Kept, because the repetition is itself a frustration and escalation signal. |
| Empty turns, IVR or bot speech | 0 / 0 | No IVR prompts ("press 1", "automated", "this call is recorded"). All speakers are human staff or the customer. |
| PII | email in 33%, phone in 14%, order/long ID in 78% of calls | **Masked in the LLM input**: `data/conv_masked.parquet` (`<EMAIL>`, `<PHONE>`, `<ID>`; names kept). `data/conv.parquet` stays unmasked for the EDA numbers. See the note below. |

**PII in the LLM input.** `01_eda.ipynb` section 9 drops call 196 (no customer turn) and saves two files with 997 calls each: `data/conv.parquet` (unmasked, used for word counts, durations and PII rates) and `data/conv_masked.parquet` (each turn passed through `mask_pii()`: emails → `<EMAIL>` in 328 calls, phone numbers → `<PHONE>` in 143, order and other IDs with ≥ 6 characters including a digit → `<ID>` in 736). `02_label.py` reads only the masked file, so the model never sees the raw values, and `data/{dev,eval,rest}.jsonl` are rebuilt from it. Turn ids are unchanged, so the hand labels still match. Not masked: names, which the agent uses as context, and one password a customer says aloud (call 723). The EDA template and n-gram counts use a separate in-memory mask (`normalise()`: also `<NUM>` and `<NAME>`).

**Fields the task asks for that the data does not have:** user ID, timestamp and real response time do not exist. We generate a `conversation_id` (row index) and **estimate call duration** from word counts: customer 190 wpm, agent 160 wpm, plus a 0.5 s gap per turn. Hold markers such as *"(after a few moments)"* are counted separately.

### 3.2 Size and shape (per conversation)

| Metric | p5 | median | p95 | max |
|---|---|---|---|---|
| words | 229 | 340 | 526 | 950 |
| turns | 12 | 17 | 25 | 42 |
| customer turns | 5 | 8 | 12 | 18 |
| agent word share | 42% | **71%** | 78% | 100% |
| words / agent turn | 20 | 26 | 36 | 50 |
| words / customer turn | 8 | 12 | 18 | 39 |

The conversations are short and fairly uniform. Even the longest (about 950 words, roughly 1,300 tokens) fits in `num_ctx=4096` with the system prompt, so no chunking is needed.

### 3.3 Escalations and transfers

- **4.6%** of calls are escalated (Supervisor, Senior Agent, Manager…).
- **2.6%** are transferred to a department (Returns, Billing, Technical…).
- No call has both.

These are free signals for "the frontline chatbot could not resolve it". They also give the LLM's `resolution` label a sanity check.

### 3.4 Insights

1. **The calls follow a heavy script.** *"Have a great day!"* appears in 65% of calls, *"My name is <NAME>"* in 64%, *"No, that's all."* (customer) in 60%, *"Thank you for your help."* (customer) in 32%. The closing turns therefore say very little about sentiment. This is why routine politeness is explicitly not positive (§2.2).
2. **The chatbot does most of the talking** (71% of words). The customer's own words are what drives sentiment, and they are short (about 12 words per turn). That makes it important to cite specific customer turns.
3. **The customer states the intent in the first turn.** The top bigrams there are *recently purchased*, *want return*, *having trouble*, *haven't received*, *placed order*, *working correctly*. The topic list (§5.3) is built from these, together with the dev-set outputs.
4. **The data is synthetic.** It is very clean and polite, with almost no profanity, and names are reused (Sarah, Tom). Expect skew towards positive or neutral, and do not generalise the class balance to real traffic.
5. **Escalation is rare** (about 7% of calls). An "unresolved" label without an escalation or transfer is worth checking by hand.

### 3.5 Chatbot Agent identification

The data has no agent ID, but the frontline agent usually introduces themselves in their first turn (*"Thank you for calling BrownBox Customer Support. My name is Tom."*). We extract the name with a regex (`[Mm]y name is|[Tt]his is <Name>`) over the first 4 staff turns:

| | value |
|---|---|
| Calls with an identified agent | **91.5%** (913 / 998) |
| Distinct names | 30 |
| Agents with ≥ 10 calls | 10, covering 875 calls |
| Agents with ≥ 20 calls | 7, covering 832 calls |
| Top agents | Sarah 364 · John 146 · Alex 123 · Rachel 81 · Jane 50 · Emily 41 · Jack 27 · Tom 19 · Lisa 13 · Mark 11 |
| Unnamed | 85 (64 of them start with the customer speaking) |

**Caveats:**
- The data is synthetic, so a name is a **persona**, not a real employee. "Sarah" handling 36% of calls reflects the generator's default name, not one person's workload.
- In production this key would be the CRM `agent_id`. Our pipeline is the same with that column swapped in.
- A call is attributed to the **frontline agent who introduced themselves**. Escalated or transferred staff (Supervisor, Returns team…) are counted separately.

Figures are in `outputs/eda/` (`hist_words.png`, `hist_turns.png`, `hist_agent_share.png`, `hist_words_per_turn.png`, `boilerplate_sentences.csv`, `length_quantiles.csv`).

---

## 4. Experiment methods

### 4.1 Pipeline

```
converted_chat.xlsx ─► 01_eda.ipynb ─► data/conv.parquet ─► 02_label.py --make-splits ─► data/splits.csv
                                                      │
                     prompts/system_<v>.txt ─────────►├─► 02_label.py ─► outputs/labels/<run>.jsonl + .config.json
                     TAXONOMY dict          ─────────►│        (Ollama, JSON-schema-constrained output)
                     data/fewshot.jsonl     ─────────►┘
                                                           ─► evaluation vs. hand labels ─► scoring ─► insights / deck
```

### 4.2 Data splits (`data/splits.csv`, seed 42)

| Split | n | Purpose |
|---|---|---|
| `dev` | 20 | Iterate on prompts. We read the outputs and fix the rules. Scored against `data/dev_labeled.jsonl`:  **Hand-labelled once.** from the §2.3 and §5 rules, with `03_eval.py --split dev`. |
| `eval` | 20 | **Hand-labelled once.** Prompt and model comparisons are reported on it. Never tuned on. |
| `rest` | 957 | Final labelling. Few-shot examples come only from here, and the script refuses examples taken from dev or eval. |

The splits are **random (seed 42)**. `make_splits()` was meant to stratify by length tercile, but it looks for an `n_words` column the data does not have, so no stratification was applied. All length groups are still represented: eval has 4 short, 9 medium and 7 long calls, and dev has 8 / 4 / 8.

**Eval is a 20-call pilot.** That is all the hand-labelling time allows. What it means for the results:
- Rare classes get only a few examples: about 4 negative calls if 20% are negative, so one error moves negative-class F1 by about 0.2. Per-class F1 for the 7 emotions and 38 sub-topics is not reported, only macro-F1 and confusion matrices.
- Paired bootstrap 95% intervals are about ±0.15–0.2 wide, so only large differences between prompts or models count as real. Every comparison is reported with its interval.

### 4.3 Model and decoding

| Setting | Value | Why |
|---|---|---|
| Runtime | Ollama, local | meets the task's local-only requirement |
| Default model | `qwen3:8b` | strong at JSON and instructions for its size; fits 8 GB for local specs|
| Compared | `llama3.1:8b`, `mistral:7b` | `--model` flag |
| Reasoning | `--think` off by default | Qwen3 thinking mode is about 5–10× slower; tested on eval only |
| Output | `format=<Pydantic JSON schema>` | constrained decoding: always valid JSON, enum values enforced |
| temperature / seed | 0 / 42 | repeatable |
| num_ctx | 8192 | covers the longest call (§3.2) |
| Retries | 1 retry on invalid output; errors logged as `{"error": ...}` | the run never stops on a bad row |

### 4.4 Experiments

Each run is named `<split>__<mode>__<prompt>__<model>`. Changing a prompt file after a run has started is refused because of the hash check, so a changed prompt has to be saved as a new version. `--fresh` deletes one run's outputs on purpose so it can start over.

| Exp | Data | Compares | Question |
|---|---|---|---|
| **E1: prompt wording** | eval | v0 vs v1 vs v2 (all zero-shot) | How sensitive is the task to the instructions? → v1 as base (§6.4) |
| **E2: tuning** | dev → eval | v1 vs **v3** = v1 + rule fixes (zero-shot) | Do the rules for the dev errors help? |
| **E3: few-shot** | eval | v1 vs **v4** = v1 + 4 synthetic examples, both with 0 real calls, then v4 + 3 real calls | Do examples help, and do made-up or real ones help more? |
| **E4: models** | eval | Qwen vs Llama vs Mistral on the E3 winner | Does the model matter? |

Each step adds one thing (rules, then made-up examples, then real calls), so every change can be attributed. Tuning decisions are made on dev only (labels in `data/dev_labeled.jsonl`, §4.2); each prompt is then run **once** on eval, and only eval results are reported. All runs use qwen3:8b unless stated, temperature 0, seed 42, and PII-masked input (§3.1); v3 and v4 runs use `--num-ctx 10240`.

**Metrics, measured on the 20 eval conversations against our hand labels** (pilot; see §4.2):
- Sentiment (3 fields), `resolution`, `dominant_emotion`: **macro-F1**, plus a confusion matrix. Macro, because negative is the rare class that matters most.
- `main_topic` / `sub_topic`: accuracy and macro-F1, plus the share labelled `Other`.
- **Primary** (the first row of the result tables in §6) = the mean of the macro-F1 scores for `sentiment_overall`, `resolution` and `dominant_emotion`. It is a single summary number added to rank runs. The per-field scores are always reported next to it, and the model choice (§6.7) rests on resolution F1 and rule consistency, not on small differences in Primary.
- `agent_relevance`: exact match and within ±1, Spearman ρ.
- Reliability: % of rows with an error, % of rows where `bad_evidence` is not empty (cited turns that do not exist), median seconds per conversation.
- Human ceiling: about 20 eval conversations labelled twice, Cohen's κ. The model is not expected to beat this.

### 4.5 Conversation quality score

The per-conversation labels are combined into a single score from 0 to 100:

```
CQS = 40·R + 40·S + 20·(agent_relevance − 1)/4
  R = 1 resolved | 0.5 partial | 0 unresolved
  S = 1 positive | 0.5 neutral | 0 negative      (customer, sentiment_overall)
```

The score is reported together with `escalated`, `transferred`, estimated duration and the number of holds, so that low scores can be explained (for example a long call that ended in escalation and was only partly resolved). The weights are a product decision: resolution matters most for a retail line. They can be tuned once eval results are in.

### 4.6 Agent KPIs and weak spots

Since there is a small, fixed set of agents (§3.5), the conversation labels are aggregated per agent. The goal is a KPI card for each agent and **the one or two areas where they fall furthest behind the team**.

**Outcome KPIs** (from labels we already produce):

| KPI | Definition |
|---|---|
| Resolution rate | % `resolved` |
| First-contact resolution (FCR) | % `resolved` **and** not escalated or transferred |
| Escalation / transfer rate | % of calls handed to a Supervisor or department |
| Relevance | mean `agent_relevance` (1–5) |
| Negative-sentiment rate | % of calls with `sentiment_overall = negative` |
| CQS | mean quality score (§4.5) |
| Handling time proxy | median estimated duration, agent word share, holds per call |

**Behaviour checks** (new LLM field `agent_checks`, each `yes` / `no` / `n.a.`): outcome KPIs say *that* an agent is behind, and these say *why*.

| Check | `yes` when the agent… |
|---|---|
| `empathy` | acknowledges the customer's problem or feeling when the customer shows frustration |
| `verification` | collects the order number or account details before acting on an account or order |
| `accuracy` | gives information that is consistent within the call (no contradictory dates, amounts or policies) |
| `ownership` | takes action or escalates, instead of deflecting ("you'll have to contact…") with no help |
| `clear_next_steps` | states what happens next and when (refund in X days, ticket number, callback) |
| `no_blame` | never blames the customer or another team |
| `closing` | checks whether anything else is needed before ending |
| `polite_tone` | uses courteous language throughout (please / thank you / sorry where fitting); no curt, cold or dismissive replies |
| `engagement` | answers every customer question, asks clarifying questions when needed, uses the customer's name or details; no copy-paste or off-topic replies |

These are retail-level rules (§2.2). Informal address is **not** a failure here, but it would be added as a check for a banking product.

**Finding weak spots:**

1. **Minimum sample.** A full card is shown only for agents with **≥ 20 calls** (7 agents, 832 calls). Agents with 10–19 calls get a "low confidence" card, and the rest are pooled as *Other / unidentified*.
2. **Topic adjustment.** Agents who take more refund or warranty calls naturally resolve fewer. For each KPI, compute the team rate per `main_topic`, then each agent's **expected** rate for their own topic mix. Report **observed − expected**.
3. **Uncertainty.** Wilson 95% intervals on rates. An agent is flagged on a KPI only when the **whole interval lies below** the topic-adjusted team rate.
4. **Weak spot = the flagged KPI or behaviour check with the biggest gap**, linked to 2–3 example calls (with `failure_reason` and the cited turns) so the coaching rests on evidence.

Example of the output format (illustrative, not real results):

```
Agent: Alex   calls 123   CQS 71 (team 76)
  FCR            58%  expected 66%  ▼ −8 pts  [CI below team]   ← weak spot
  clear_next_steps   61%  team 78%  ▼ −17 pts                    ← weak spot
  empathy        84%  team 80%   ok
  examples: conv 181 (U4–B5: refund timeline not stated), conv 512, conv 733
```

### 4.7 Script compliance: rule-based deductions

BrownBox agents follow a standard script (§3.4). Leaving out a required step is a service failure even when the problem gets solved, so these checks **lower the agent's score**. They are detected with **regex rules, not the LLM**: deterministic, free and auditable. Each rule matches on **meaning variants**, not one exact sentence, so "How can I help you?" counts the same as "How may I assist you today?".

| Step | Required element | Detected by (examples of accepted variants) | Deduction if missing |
|---|---|---|---|
| **Greeting** (first staff turn) | brand | "BrownBox" | −5 |
| | own name | "My name is …", "This is …" | −5 |
| | offer to help | "How may/can I help/assist…", "What can I do for you" | −5 |
| **Hold** (each time) | thanks after the wait | after a hold request ("please hold", "one moment", "bear with me", "let me check", "(after a few moments)"), the same or next staff turn has "Thank you for waiting / holding / your patience", "Sorry to keep you waiting" | **−10 per hold not thanked** |
| **Closing** (last staff turns) | check for more needs | "Is there anything else I can help…" | −5 |
| | invite to contact again | "If you have any further questions or concerns, please don't hesitate to contact us", "feel free to reach out" | −5 |
| | farewell | "Have a great/nice day", "Take care" | −5 |

`compliance = max(0, 100 − deductions)` per call. The agent's KPI is the mean over their calls, plus the **miss rate for each step**, which shows exactly which step a given agent tends to skip.

**Fairness rules:**
- **n.a., not failed:** if the transcript starts with the customer (25% of calls, where the greeting was not recorded), the greeting checks are skipped. If there is no hold, there is no hold check. If a call is escalated, the closing is judged on whoever ended the call.
- Deductions per call are capped at 100, so one long call cannot dominate.
- Rules are validated by hand on the eval set (precision and recall per rule) before they are used. "Let me check" sometimes means the agent answers straight away, with no real hold. If it causes false penalties, the hold rule falls back to explicit hold requests and markers only.

**Base rates across the dataset** (pattern match, before validation):

| Check | Pass rate |
|---|---|
| Greeting complete (brand + name + offer), where the agent speaks first | 96.9% |
| Hold followed by a thank-you | **66.9%** (794 of 1,187 holds in 738 calls) |
| "Anything else?" | 89.2% |
| "Contact us if you have further questions" | **64.8%** |
| Farewell | 96.0% |
| Full closing (all three) | **55.8%** |

The greeting is almost always correct. **Thanking customers after a hold and inviting them to contact the company again are where agents differ**, so these two drive most of the compliance gaps.

### 4.8 Overall agent score

```
AgentScore = 0.55 · Outcome      (resolution, FCR, sentiment recovery, relevance; §4.6, topic-adjusted)
           + 0.25 · Behaviour    (% yes on agent_checks incl. polite_tone, engagement; §4.6)
           + 0.20 · Compliance   (script deductions; §4.7)
```

Outcome carries the most weight because a perfectly scripted call that does not solve the problem is still a bad call. Compliance is weighted enough that consistently skipping "thank you for waiting" or the closing visibly lowers the score. The weights are a business choice and are easy to change.

The KPI card lists each component with its gap to the team, and the weak spot is the biggest gap across all three components, for example:

```
Agent: John   calls 146   AgentScore 74 (team 79)
  Compliance  hold not thanked  52% of holds   team 33%  ▼   ← weak spot
              no "contact us" closing  48%     team 35%  ▼
  Behaviour   engagement  88%                  team 85%  ok
  Outcome     FCR  70%  expected 68%                     ok
```
*(illustrative, not real results)*

**Validation.** The behaviour checks are added to the 20-conversation hand-labelled eval set and must reach acceptable agreement (accuracy / κ per check) before they are used on agents. A KPI built on an unreliable label is not reported.

---

## 5. Prompt definition

### 5.1 Input format

The transcript is sent as the user message:

```
TRANSCRIPT:
[U1] Customer: ...
[B2] Agent: ...
[B3] Supervisor: ...
Return the JSON object.
```

`U<n>` marks customer turns and `B<n>` marks staff turns. The prompt asks the model to cite these ids in `sentiment_reason` and `resolution_reason`, and `check_evidence()` flags any cited id that does not exist.

> ✅ **Fixed (was a known gap):** the v0 dev run used plain `Customer:` / `Agent:` lines, so the model invented turn ids (`bad_evidence` non-empty on 20/20). `02_label.py` now builds a numbered `transcript` from `_turns` (`number_turns()`): one running counter, `U` for the customer, `B` for any staff, e.g. `[B1] Agent: …` / `[U2] Customer: …`. Remaining issue: in a smoke test the model wrote reasons that cite **no** ids at all, which `bad_evidence` cannot catch, so evaluation also counts reasons with zero citations.

### 5.2 Sentiment: our definitions

**Customer only.** The agent's tone never affects these labels.

| Label | Definition (retail line) | Typical evidence |
|---|---|---|
| **negative** | The customer **expresses** dissatisfaction: complains about the service rather than just describing the problem, repeats the complaint, rejects the agent's answer, shows impatience, anger or sarcasm, threatens to cancel or leave, or asks for a supervisor. | *"That's too long."*, *"This is the third time I'm calling."*, *"Unacceptable."* |
| **neutral** | Matter-of-fact. The problem is stated as information, or the customer only uses polite formulas. **This is the default when the evidence is weak or mixed.** | *"I'd like to return my laptop."*, *"Okay."*, *"No, that's all. Thank you."* |
| **positive** | The customer **clearly** shows satisfaction, relief or praise **about the outcome or the agent**, beyond routine politeness. | *"Perfect, that's exactly what I needed!"*, *"Great, you've been really helpful."* |

**Boundary rules:**

1. **Neutral or negative:** describing a fault ("my phone doesn't charge") is neutral. Showing a feeling about it ("I'm really frustrated, I've waited two weeks") is negative. A word like *still* or *again*, used to stress a complaint, tips it to negative.
2. **Neutral or positive:** "Thank you", "Have a nice day" and "You too" are neutral. "Thank you **so much**, that solved it" is positive. The positive feeling has to be tied to something.
3. **Window:** one label, `sentiment_overall`, for the whole call. There are no separate opening or closing labels.
4. **Overall:** if the customer was negative at any point and is **not clearly satisfied by the end**, the call is negative. If they were negative but end clearly satisfied, it is positive (the problem was recovered). Otherwise it is neutral.
5. **Emotion** (`dominant_emotion`): the strongest emotion anywhere in the call, chosen from a fixed list.

**Worked example** (the refund call for a power bank paid by Cash on Delivery):
- U1 *"It's been over a week, and I still haven't received my refund."* → negative evidence: a stressed complaint about elapsed time.
- U7 *"That's too long. I need the money back as soon as possible."* → rejects the agent's answer, so negative.
- U11 *"No, that's all. Thank you for your help."* → a polite formula only, **not** satisfaction.
- **overall negative**: negative earlier and not clearly satisfied at the end. **resolution partial**: escalated, refund promised in 2–3 days.

### 5.3 Topic taxonomy

Without a fixed list, prompt v0 produced **17 distinct `main_topic` strings for 20 dev calls**, for example "Product Return/Exchange", "Product Return and Replacement" and "Product Return/Replacement" for the same thing. Free-text topics cannot be aggregated, so the list is fixed in the `TAXONOMY` dict in `02_label.py`. It is rendered into the prompt at `{taxonomy}` and used as the JSON-schema enum, so the prompt and the schema cannot drift apart. The full list (10 departments plus `other`, 38 sub-topics) and the topic rules are in **§2.3.2**. It was mined from the first customer turn of all 998 calls, plus the v0 outputs.

### 5.4 Resolution and agent relevance

- `resolved`: the need or request was fully met **within this call** (order cancelled, all information given, replacement placed).
- `partial`: only part was solved, or a next step was promised but not completed (refund pending, ticket, callback, escalation in progress).
- `unresolved`: the need was not met: refused, transferred without an outcome, or no solution.
- `agent_relevance` 1–5: how relevant, correct and helpful the staff's answers were. This is **separate from the customer's mood**. An agent can score 5 on a call where the policy forced an unresolved outcome.

### 5.5 Prompt versions

| Version | What changed | Notes |
|---|---|---|
| `v0` | Short: field list and tag names only, plus "rate the customer only, politeness ≠ positive". | Baseline. The old dev run (§6.1) used the pre-§2.3 fields; it is archived in `prompts/legacy/` and `outputs/labels/legacy/`. |
| `v1` | v0 plus the full §2.3 definitions: intent precedence, topic rules, emotion → sentiment arrows, sentiment boundary rules, failure tags, `agent_kpi` rubric, and an "Evidence and decision rules" block. | Targets the v0 failures in §6. |
| `v2` | v1 condensed to about half the length: the same fields, tags and rules, written as one compact block per field. **Zero-shot.** | Tests whether a shorter prompt loses accuracy. |
| `v3` | v1 plus rules for the five error patterns v1 showed on dev (below). The resolution and sentiment rules were revised after the first eval run to match §2.3.4 and §5.2 (§6.5). **Zero-shot.** | E2: tuned on dev, tested on eval. |
| `v4` | v1 plus **4 synthetic worked examples** (transcript → JSON) at the end: complaint/resolved/positive, complaint/partial/negative, action_request/unresolved by policy/neutral, calm complaint/resolved/neutral. | E3: identical to v1 up to the examples, so E3 measures the examples alone (v3 was not better than v1). |
| few-shot (`--mode few`) | Real labelled calls from `rest` as user/assistant message pairs, added to any prompt version. | `data/fewshot.jsonl`: ids 456, 341, 121. v3/v4 runs use `--num-ctx 10240`. |

An earlier round built v3–v5 on v2; those prompts are archived in `prompts/legacy/old_e2/`. The original v3 and the v3-based v4 are in `prompts/legacy/v3_original/` and `prompts/legacy/v3_revised/`.

#### What v1 missed on dev, and the v3 fixes

v1 was run on the 20 dev calls and compared with the dev labels (`outputs/eval/dev/`). Five error patterns came up. v3 adds one general rule per pattern to the matching section of v1, and changes nothing else (KPI rubric unchanged). The rules describe the pattern, not the specific calls.

| # | What v1 missed (dev, 20 calls) | Fix in v3 |
|---|---|---|
| 1 | **A problem was read as irritation.** `annoyance` in 11 calls (dev labels: 3), `negative` in 10 (labels: 6). Reasons like *"the customer is dissatisfied with the delayed delivery"* for calls where the customer only stated facts (296, 465, 546, 675, 824). | Emotion and sentiment: having a problem is not an emotion. `annoyance` and `negative` need the customer's own words that can be quoted ("that's too long", "this is frustrating"); otherwise `neutral`. Worry about money → `nervousness`. |
| 2 | **Real anger was downgraded.** All 3 `anger` calls (159, 737, 959: "ridiculous", "unacceptable", asks for a supervisor) became `annoyance`. | `anger` when the customer calls the service or answer ridiculous or unacceptable, says they are very unhappy, or asks for a supervisor or manager. |
| 3 | **`action_request` absorbed other intents.** Predicted in 11 calls (labels: 4): 4 complaints (late delivery 675, 770; "I have a complaint" 546; supervisor 737), 2 login or code problems (0, 465), 1 information call (555). | Intent: concrete `complaint` cases (parcel past its date, "I have a complaint", supervisor about the service); `action_request` only for the customer's own reasons; login, OTP, sign-up and setup → `troubleshooting`. |
| 4 | **Sub-topic followed the agent, not the customer.** 6 of 20 sub-topics wrong; `return_policy` when the customer wanted a return or replacement (363, 737); `refunds` for a return made to get a refund (546); 3 calls with a sub-topic outside its main topic (125, 770, 985). | Topic: pick `sub_topic` from what the customer wants; `return_policy` only for eligibility questions; returning to get a refund → `return_request`; how to buy → `pre_sales/how_to_purchase`; check that the sub-topic belongs to the main topic. |
| 5 | **Pending steps counted as `resolved`** (396: the customer has to buy the warranty online; 465: the code had not arrived). | Resolution: did the staff **complete** the action in the call (cancelled, replacement placed, pickup scheduled, label sent, question answered) → `resolved`, even if delivery comes later; only a promise or process left (refund to be paid, ticket, escalation, callback) or steps the customer must still do → `partial`; troubleshooting is `resolved` only if the fix is confirmed. *(Revised version; the original rule, "anything still to happen after the call → partial", contradicted §2.3.4.)* |

Not addressed in v3: v1 cites no turn ids in any reason (100% uncited). Rules alone did not fix this in earlier runs; examples did (E3).

#### Dev result: v1 vs v3

| Metric (dev, 20 calls, reviewed labels) | v1 | v3 original | v3 revised |
|---|---|---|---|
| **Primary** | 0.44 | **0.50** | 0.48 |
| `sentiment_overall` F1 | 0.47 | **0.56** | **0.56** |
| `dominant_emotion` F1 | 0.15 | **0.27** | 0.16 |
| `user_intent` F1 | 0.61 | **0.72** | 0.58 |
| `resolution` F1 | 0.69 | 0.65 | **0.72** |
| main / sub-topic accuracy | 0.80 / **0.70** | **0.90 / 0.70** | 0.80 / 0.60 |
| Rows breaking a consistency rule | 20% | 15% | **10%** |
| Reasons citing no turn id | 100% | 100% | 100% |

Primary v3 − v1: original +0.06 [−0.01, +0.20], revised +0.04 [−0.03, +0.18]. Dev labels: drafted with an AI assistant, then reviewed call by call by the author and corrected where they disagreed (5 labels in 2 calls changed). Labels 555 and 675 were also aligned with §2.3.4 (placed replacement / question answered → `resolved`). The original v3 improves 4 of the 5 primary components and main topic; no difference is significant. **This is an in-sample check, not evidence:** the rules were written from these 20 calls, so v3 is expected to do better here. Whether the fixes generalise is decided by the single eval run (§6).

Per pattern (original v3):
1. **Problem read as irritation: half fixed.** `negative` drops from 10 to 8 calls (465 and 824 now `neutral`), but `dominant_emotion` stays `annoyance` in 4 of the 5 calm calls. The sentiment rule worked better than the emotion rule, which leaves three `annoyance` + `neutral` pairs: all 3 consistency flags in v3 are of this kind.
2. **Anger: 1 of 3 fixed** (737). 159 and 959 are still `annoyance`.
3. **Intent: mostly fixed.** `action_request` falls from 11 to 8; the late-delivery complaints (675, 770) and one code problem (465) are now correct. 0, 546, 555 and 737 are still wrong, and two calls that were correct now get the wrong intent (396, 985).
4. **Sub-topic: the structural error is fixed, the choice is not.** No sub-topic falls outside its main topic (3 → 0), but sub-topic accuracy stays at 0.70: 546 is fixed, 159 is new, and `return_policy` is still chosen for 296 and 363.
5. **Pending steps: not fixed.** 396 and 465 are still `resolved`, and 985 is now wrongly `partial`, so resolution F1 falls slightly.

Rules alone move the model only part of the way, most on intent and sentiment, least on emotion and resolution. This is what the examples in v4 are meant to address (E3).


---

## 6. Results analysis

### 6.1 Dev run: `dev__zero__v0__qwen3-8b` (20 conversations, no taxonomy)

**These results are preliminary.** They are read by eye and have not been scored against hand labels yet.

| | Distribution |
|---|---|
| sentiment_overall | positive 12, neutral 4, negative 4 |
| dominant_emotion | frustration 13, satisfaction 4, other 3 |
| resolution | resolved 14, partial 5, unresolved 1 |
| agent_relevance | 5 → 13, 4 → 5, 3 → 2 |
| errors | 0 / 20 |
| `bad_evidence` not empty | **20 / 20** |
| latency | median 1.8 s/conv (first call 43 s: model load) |

Overall sentiment against resolution:

| overall \ resolution | resolved | partial | unresolved |
|---|---|---|---|
| positive | 12 | 0 | 0 |
| neutral | 2 | 2 | 0 |
| negative | 0 | 3 | 1 |

### 6.2 Problems found and fixes

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 1 | **Turn citations are invented** | `bad_evidence` on 20/20 rows. The input has no `[U#]` ids. | Add numbered turns to the transcript (§5.1). |
| 2 | **Overall sentiment just follows the end of the call** | overall sentiment matches the tone of the last customer turns on **20/20** rows | Rule 4 of §5.2, stated explicitly in v1. Check on eval. |
| 3 | **Closing politeness may be read as positive** | 12/20 calls positive overall, but the script ends about 60% of calls with "Thank you for your help". | Boundary rule 2 and v2 examples. Spot-check the 12 positive closings by hand. |
| 4 | **Emotion and sentiment disagree** | `dominant_emotion = frustration` on 13/20, yet only 4 overall labels are negative. | Either the emotion is over-called or the sentiment is under-called; the hand labels will tell. Tighten the negative definition (§5.2). |
| 5 | **Topics do not repeat** | 17 distinct main topics for 20 calls | Fixed taxonomy (§5.3). |
| 6 | Sentiment follows resolution very closely | every resolved call is positive or neutral, and no call is positive unless resolved | Could be genuine in this synthetic data, or the model may be inferring sentiment from the outcome. Compare with the hand labels. |

### 6.3 Scoring note: revised eval labels

All results below are scored against the **revised** eval labels (`data/eval_labeled.jsonl`, revised 2026-12-16 for consistency with §2.3 and §5; call 33's intent `inquire`, not a valid tag, was set to `information`). Compared with the first version: resolution `resolved` 8 → 11 and `partial` 11 → 8 (e.g. a placed replacement is now `resolved`, as §2.3.4 says), no `positive` calls (was 2), one fewer `complaint`. **The revision was made after the model outputs and the error analyses had been seen,** so the eval set is no longer blind; this can favour what the models already did and should be stated with every result. Model runs were not repeated: only the scoring changed.

### 6.4 E1 results: prompt wording (v0 vs v1 vs v2, zero-shot)

| Metric | v0 | v1 | v2 |
|---|---|---|---|
| **Primary** | 0.55 | 0.52 | **0.59** |
| `sentiment_overall` / `resolution` / `dominant_emotion` F1 | 0.46 / **0.82** / **0.38** | 0.56 / **0.82** / 0.17 | **0.80** / 0.71 / 0.27 |
| `user_intent` F1 | 0.39 | **0.57** | 0.36 |
| main / sub-topic accuracy | **0.70** / 0.55 | **0.70 / 0.65** | 0.60 / 0.50 |
| `agent_kpi` exact / κ | 0.50 / **0.29** | **0.60** / 0.22 | 0.30 / 0.17 |
| Rule breaks · uncited reasons · s/call | 30% · 100% · 2.2 | 20% · 100% · 2.6 | **0%** · 100% · **1.2** |

No difference is significant (primary: v1 − v0 −0.04 [−0.16, +0.19], v2 − v0 +0.04 [−0.10, +0.18]). **The task is sensitive to wording label by label, not overall:** full definitions (v1) help intent, topics and KPI; the condensed prompt (v2) is best on sentiment and fully consistent; the bare prompt (v0) is best on emotion. **v1 is kept as the base for E2 and E3**: it was chosen with the first version of the labels and still leads on intent, sub-topic and KPI; with the revised labels v2 has the higher primary score, driven by sentiment.

### 6.5 E2 results: tuning (v1 vs v3)

| Metric | v1 | v3 original | v3 revised |
|---|---|---|---|
| **Primary** | **0.52** | 0.45 ✱↓ | 0.48 |
| `sentiment_overall` / `resolution` F1 | **0.56 / 0.82** | 0.47 / 0.71 | 0.52 / 0.75 |
| `user_intent` F1 · sub-topic accuracy | **0.57 · 0.65** | 0.42 · **0.65** | 0.40 · 0.40 |
| `agent_kpi` κ · rule breaks | 0.22 · 20% | 0.34 · 30% | **0.50 · 15%** |

✱↓ significantly worse than v1: −0.06 [−0.20, −0.01]. Revised v3: −0.03 [−0.17, +0.03].

**Tuning did not help.** v3 was better on dev (0.44 → 0.50, §5.5) but worse on eval. Two of the original rules went beyond the label definitions: "anything still to happen after the call → `partial`" contradicts §2.3.4 and turned 264, 353 and 499 (return label sent, same-day delivery arranged, return instructions given) into `partial`; "negative only with quotable words" let routine closing thanks override an earlier strong complaint (447, 493: "extremely rude and unprofessional"), against §5.2 rule 4. Both were rewritten to match the definitions (§2.3, §5.2). The revised v3 is no longer significantly worse, but not better either: errors move between calls instead of disappearing (it broke 5 sub-topics that no rule mentions). With an 8B model, 20 tuning calls and tuning labels from a different annotator (dev: Claude, eval: human), more rules did not transfer. **The problem was found by reading eval errors, so the revised v3 is not a clean held-out result; the original v3 (−0.06) is.** v1 stays the best zero-shot prompt. Original runs: `outputs/labels/legacy/v3_original/`.

### 6.6 E3 results: few-shot (v1 vs v4 vs v4 + 3 real calls)

| Metric | v1 | v4 (4 synthetic examples) | v4 + 3 real calls |
|---|---|---|---|
| **Primary** | 0.52 | 0.58 | **0.59** ✱↑ |
| `sentiment_overall` / `resolution` / `dominant_emotion` F1 | 0.56 / 0.82 / 0.17 | **0.58 / 0.93** / 0.23 | **0.58** / 0.89 / **0.31** |
| `user_intent` F1 · main / sub-topic accuracy | 0.57 · 0.70 / **0.65** | **0.58** · 0.70 / 0.55 | 0.49 · **0.75** / 0.55 |
| `agent_kpi` κ · rule breaks | 0.22 · 20% | **0.60 · 0%** | 0.53 · 10% |
| Reasons citing no turn id · s/call | 100% · **2.6** | 28% · 5.5 | **14%** · 5.4 |

✱↑ significantly better than v1: +0.08 [+0.01, +0.23]. v4 without real calls: +0.06 [−0.01, +0.24].

**Examples help where rules did not.** Both example configurations improve the primary metric, resolution and KPI calibration, and they are the only change that makes the model cite turns (100% → 72–86% of reasons cite a turn id), which §1 requires for traceability. Real calls add emotion (0.23 → 0.31) but cost intent. What examples do not fix: `confusion` and `nervousness` are still almost never predicted and `anger` is often `annoyance`; none of the synthetic examples shows these classes. Cost: about twice as slow (longer prompt, `num_ctx` 10240). **v4 without real calls is used for E4**: within 0.01 of the best primary score, best resolution and no rule breaks.

### 6.7 E4 results: models (v4, zero real calls)

| Metric | qwen3:8b | llama3.1:8b | mistral:7b |
|---|---|---|---|
| **Primary** | **0.58** | 0.38 ✱↓ | **0.58** |
| `sentiment_overall` / `resolution` / `dominant_emotion` F1 | **0.58 / 0.93** / 0.23 | 0.36 / 0.63 / 0.16 | **0.58** / 0.82 / **0.34** |
| `user_intent` F1 · main / sub-topic accuracy | **0.58 · 0.70** / 0.55 | 0.50 · 0.50 / 0.40 | 0.54 · 0.65 / **0.60** |
| `agent_kpi` exact / κ | 0.60 / 0.60 | **0.85** / 0.62 | 0.65 / **0.66** |
| Rule breaks · uncited reasons · s/call | **0%** · 28% · 5.5 | 25% · **0%** · 2.3 | 20% · 1% · **2.0** |

✱↓ Llama is significantly worse than Qwen on the primary metric (−0.20 [−0.45, −0.10]), sentiment (−0.22) and resolution (−0.30). Mistral − Qwen: +0.00 [−0.19, +0.15]; resolution −0.11 [−0.31, 0.00].

**Qwen and Mistral tie; Llama is clearly worse.** Qwen is the most consistent (0% rule breaks) and best on resolution; Mistral is best on emotion and sub-topic, cites a turn in almost every reason and is 2.7× faster. **Decision: qwen3:8b with v4** for labelling `rest` (957 calls ≈ 1.5 h), because its labels need no consistency review; mistral:7b is an equal alternative if speed matters (≈ 30 min). The prompts were written on Qwen outputs, which favours Qwen.

**Caveats for all experiments:** n = 20, one run per configuration, eval labels revised after seeing outputs (§6.3), no human-agreement ceiling yet.

### 6.8 Next steps

1. Label 5–10 eval calls a second time (blind) to estimate the human-agreement ceiling.
2. Add worked examples for `confusion`, `nervousness`, `anger` and a recovered-to-positive call (new prompt version, checked on dev first).
3. Optional E5: `--think` on the chosen configuration.
4. ~~Label all calls with qwen3:8b + v4; CQS, compliance, agent cards~~ done (§7). Slides remain.
5. Add the `agent_checks` behaviour field (§4.8) and validate it on eval, so AgentScore can include Behaviour.

| run (eval, revised labels) | primary | sentiment F1 | resolution F1 | emotion F1 | uncited % | s/call |
|---|---|---|---|---|---|---|
| zero · v0 · qwen3:8b | 0.55 | 0.46 | 0.82 | **0.38** | 100 | 2.2 |
| zero · v1 · qwen3:8b | 0.52 | 0.56 | 0.82 | 0.17 | 100 | 2.6 |
| zero · v2 · qwen3:8b | **0.59** | **0.80** | 0.71 | 0.27 | 100 | **1.2** |
| zero · v3 original · qwen3:8b | 0.45 | 0.47 | 0.71 | 0.18 | 100 | 2.7 |
| zero · v3 revised · qwen3:8b | 0.48 | 0.52 | 0.75 | 0.18 | 100 | 2.7 |
| zero · v4 · qwen3:8b | 0.58 | 0.58 | **0.93** | 0.23 | 28 | 5.5 |
| few3 · v4 · qwen3:8b | **0.59** | 0.58 | 0.89 | 0.31 | 14 | 5.4 |
| zero · v4 · llama3.1:8b | 0.38 | 0.36 | 0.63 | 0.16 | **0** | 2.3 |
| zero · v4 · mistral:7b | 0.58 | 0.58 | 0.82 | 0.34 | 1 | 2.0 |

## 7. Results on all 997 calls (qwen3:8b + v4, zero real calls)

`python 05_analyze.py` → `outputs/analysis/`. All numbers are **LLM labels**, not human ones. On eval this configuration reached resolution F1 0.93, sentiment F1 0.58 and emotion F1 0.23 (§6.6), so trust resolution and topic most, and emotion least. 7.4% of rows carry a consistency flag.

**Final per-conversation file.** `outputs/final_delivery.csv` and `outputs/final_delivery.jsonl` hold one record per conversation (997). The JSONL groups the fields:

| group | fields |
|---|---|
| `sentiment` | `sentiment_overall`, `dominant_emotion`, with reasons |
| `topic` | `main_topic`, `sub_topic`, `user_intent`, with reason |
| `scoring` | `cqs` (0–100, §4.5), `resolution`, `failure_reason`, `agent_kpi` (1–5), `compliance` (0–100, §4.7), `fcr`, `handoff`, `escalated`, `transferred`, `holds`, `holds_unthanked`, with reasons |
| `conversation` | `agent`, `turns`, `customer_turns`, `agent_turns`, `words`, `est_duration_min` |

The CSV has the same fields as flat columns.

### 7.1 Sentiment

| negative | neutral | positive |
|---|---|---|
| 31.1% (310) | 62.9% (627) | 6.0% (60) |

- Negative calls are driven by **annoyance** (277 of 310). Anger appears in 29 calls (2.9%).
- **Complaints** make up 41% of calls and 84% of the negative ones (260 of 310).
- Information requests are almost never negative (4 of 263).
- Figures: `01_sentiment.png`, `02_emotion.png`.

### 7.2 Main and sub-topic per conversation

Every call's labels, reasons and scores are in `outputs/analysis/conversations.csv`. Counts are in `topics.csv`.

| main topic | share | top sub-topics (calls) |
|---|---|---|
| returns_exchanges | 20.7% | return_request 113, return_policy 41, exchange_replacement 34 |
| delivery | 18.4% | delivery_delay 88, delivery_options_cost 63 |
| account_access | 14.1% | login_verification 70 |
| product_support | 11.2% | defect_not_working 45, warranty_claim 33 |
| orders | 9.8% | order_status 46 |
| billing_pricing · website_app · refunds · pre_sales · loyalty | 8.7 · 6.6 · 5.4 · 2.9 · 2.0% | refund_status 43 |

**Topic discovery (no LLM).** To check that the fixed taxonomy does not hide topics, `05_analyze.py` clusters each customer's first substantive message (TF-IDF, k-means, k = 12). It compares the clusters with the LLM's main topic (`topic_discovery.csv`).
- **Specific openings agree with the LLM:**
  - "want return" → returns, 81% of the cluster;
  - "mobile number / email" → login_verification, 89%;
  - "loyalty program" → loyalty_rewards, 73%;
  - "haven't received" → delivery, 63%, and it is the most negative cluster (68%).
- **Generic openings are mixed** ("recent order", "need help", "recently purchased", purity 33–35%). The topic only becomes clear later in the call, which is why the LLM reads the whole transcript.
- Overall agreement is moderate (NMI 0.34, weighted purity 0.52).
- **No cluster points to a need outside the taxonomy**, and the LLM used `other` for 0.1% of calls.

### 7.3 Conversation scoring

| measure | value |
|---|---|
| CQS (§4.5), mean / median | 64.4 / 80 |
| CQS ≥ 80 / CQS < 40 | 56.5% / 24.0% of calls |
| Resolved / partial / unresolved | 64.1 / 28.6 / 7.3% |
| First-call resolution (resolved, no handoff) | 61.5% |
| Handoff (other staff speaks, or LLM says escalated/transferred) | 23.5% |
| Script compliance (§4.7), mean | 95.8 / 100 |
| Agent relevance (1–5), mean | 4.61 |

- A **handoff** is the strongest predictor of a low score: CQS 38.7 with a handoff against 72.2 without. Only 11% of handed-off calls end resolved, against 80% of the others.
- A real second speaker joins only 6.3% of calls. The rest of the handoffs are promised in the text ("I'll transfer you to our shipping team").

### 7.4 Common customer problems and behaviour

| topic | n | resolved | negative | handoff | CQS |
|---|---|---|---|---|---|
| delivery | 183 | **42%** | **68%** | **47%** | **49.5** |
| refunds | 54 | **28%** | **56%** | **46%** | **50.6** |
| returns_exchanges | 206 | 61% | 37% | 26% | 61.5 |
| account_access | 141 | 84% | 11% | 11% | 74.8 |
| website_app | 66 | 77% | 6% | 14% | 75.8 |

- **Delivery, refunds and returns** account for 74.5% of all negative calls.
- Three sub-topics alone hold 44% of them:
  - `delivery_delay`: 90% negative, CQS 40.7;
  - `return_policy`: 78% negative, CQS 37.6;
  - `refund_status`: 61% negative, CQS 48.0.
- **Why calls are not fully resolved** (358 calls):
  - escalated or transferred: 197;
  - pending process: 69;
  - policy limit: 44, mostly in returns (23);
  - information unavailable: 35.
- Agent error is almost never the reason (1 call). The problem is in **process and access**, not in agent conduct.
- Customer behaviour: customers come mostly to **complain** (41%) or **ask for information** (26%). They stay calm on account and website issues, and become annoyed when a parcel or a refund is late and the agent can only pass the case on.
- Figures: `03`–`07`. Tables: `topic_outcomes.csv`, `subtopic_outcomes.csv`, `failure_reasons.csv`, `intent_emotion.csv`.

### 7.5 Agent performance

Agent names come from "my name is …" or "this is …" in the first four staff turns, which identifies 91.5% of calls. The weak spot is the largest gap to the team (topic-adjusted for resolution and FCR). AgentScore = (0.55·Outcome + 0.20·Compliance) / 0.75. **The Behaviour part (§4.8) is left out**: the v4 prompt does not produce `agent_checks`.

| agent | calls | resolved (expected) | negative | AgentScore | weak spot |
|---|---|---|---|---|---|
| Sarah | 364 | 62% (64%) | 31% | 76.9 | none |
| John | 146 | 66% (66%) | 31% | 78.7 | hold not thanked (25% of holds) |
| Alex | 123 | 65% (64%) | 33% | 77.3 | no "contact us again" (35%) |
| Rachel | 81 | 70% (68%) | 27% | 81.5 | none |
| Jane | 50 | 60% (61%) | 44% | 73.3 | negative sentiment (+13 pts) |
| Emily | 41 | **49% (60%)** | 44% | **69.3** | negative sentiment; resolution −11 pts |
| Jack | 27 | 74% (68%) | 26% | **82.6** | none of note |
| *team* | 997 | 64% | 31% | 77.7 | |

- **Agents differ little once topic mix is accounted for.** No agent's Wilson 95% CI falls below the expected resolution or FCR rate. Emily is the closest case and worth a coaching review, but n = 41 is too small to call it.
- **The biggest misses are in the script, team-wide:**
  - the closing does not invite the customer to contact again in 30.6% of calls;
  - holds are not thanked in 18.7% of holds (67% of calls have a hold);
  - "anything else?" is missing in 10.7% of calls.
  - Greetings are near-perfect.
- Files: `agents.csv`, `compliance_steps*.csv`, `09_agent_score.png`, `10_script_misses.png`.

** Final labeled conversation is in  -> /outputs/final_delivery.jsonl; .csv **

### 7.6 Business insights and recommendations

1. **Fix delivery-delay and refund-status contacts at the source.** Together they are about 13% of volume and among the lowest CQS.
   - Send proactive delay notices and refund-status updates by SMS or email.
   - Add a self-service tracking page that shows the carrier ETA and the refund stage.
   - Expected effect: fewer negative calls, since these topics produce 3 of every 4 of them.
2. **Give frontline agents the authority to resolve these cases instead of handing them off.** The 197 escalated or transferred outcomes score half the CQS of other calls.
   - Allow agents to re-ship, credit shipping fees and confirm refund timelines up to a set limit.
   - Give them direct carrier and refund-system lookups.
   - Track the handoff rate per topic as a KPI (goal: delivery below 30%, from 47%).
3. **Rewrite the return policy wording and publish it clearly.** `return_policy` calls are 78% negative, and policy limits are the main non-escalation failure in returns. Customers learn the rules too late.
   - Show the return window and conditions on the order page and in the confirmation email.
4. **Close pending processes.** 69 calls end on "it's being processed". Give the customer a ticket and a date, and send an automatic follow-up.
5. **Coach the script, not individual agents.** Make three script steps mandatory reminders in the agent UI or as macros:
   - thank the customer after a hold;
   - "anything else?";
   - invite the customer to contact again.
   - Review Emily's calls (resolution 11 pts below the topic-adjusted expectation) and re-check once there are more of them.
6. **Keep the monitoring loop local and cheap.** qwen3:8b + v4 labels a call in about 2.3 s on one GPU, so all 997 calls take about 40 minutes.
   - Run it weekly and track CQS, handoff rate and negative share per topic.
   - Re-check against a fresh 20-call human sample each quarter.
   - Add the behaviour checks before using AgentScore for appraisals.

**Limits.**
- The labels come from an 8B model, checked against only 20 human-labelled calls.
- Emotion is the weakest field.
- Durations are estimated from word counts (§4.5), not measured.
- Agent names are self-introductions; 8.5% of calls have none.

---

## Reproduce

See [README.md → Reproduce](README.md#reproduce).
