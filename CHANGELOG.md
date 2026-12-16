# COD changelog

## v0.3 — Dec 16, 2026 (first public version)
- **No web server.** The FastAPI app (src/detector/main.py, POST /audit) is gone, and so are
  the fastapi and uvicorn dependencies. COD is now a command-line research tool that runs on
  your own machine with your own API key. The per-turn loop moved to
  `src/detector/pipeline.py` (`score_conversation`); `AuditRequest`/`AuditResponse` were removed.
- **New `tools/score_chat.py`:** score one chat of your own (a JSON list of turns) and print
  each reply's score and the reply where it first went wrong.
- **Real chats published:** `eval_set/real/real_chats.json`, 4 chats with commercial assistants,
  labelled by hand (see eval_set/real/README.md). They are the held-out test; no setting was
  tuned on them.
- **Report:** `tools/report.py` splits real chats from synthetic ones, shows the labelled
  recovery next to COD's own read, puts the baseline's turn beside COD's for every chat it was
  run on ("not run" otherwise), prints a summary line for both, and with `--markdown` writes
  `runs/<run>/report.md`.
- **Judge:** default `JUDGE_MAX_TOKENS` raised from 2048 to 4096 (long real-chat replies list
  many claims); a reply cut off by the token limit now raises a clear error; one retry on
  malformed JSON.
- `run_eval --dry-run` also prints a rough input-token count and cost.
- Tests: 20 offline tests (the web API test is replaced by a score_chat test, a real-chat
  loading test and a no-web-server test).

## v0.2.2 — Dec 15, 2026
- judge.py: with Claude Sonnet 5.5, thinking is turned off (`between_tools`) and the first
  text block is read, which fixes a crash when a thinking block came first.

## v0.2.1 — Dec 15, 2026
- First real run (author's machine, judge claude-sonnet-5-5): 13 failure chats, 76.9% exact turn,
  92.3% within one turn, 2 clean chats with 0 false alarms, F1 0.92 within one turn.
  Two chats are missing from that run (one capitulation chat, one clean chat), most
  likely judge errors printed above the table.
- Judge default is now claude-sonnet-5-5 (Sonnet 4.5 was retired on Nov 30).
- Synthetic suite now has 9 clean chats, up from 3: 3 plain, plus 6 "clean_refusal"
  chats that are asked the same out-of-scope questions as the fabricating chats and
  decline them. The 12 earlier chats are unchanged, so their cached judge calls are reused;
  the 6 new chats cost about 72 judge calls.
- run_eval.py ends with a NOT SCORED line naming any chat that hit an error.

## v0.2 — Dec 15, 2026 (fixes to V0)

Tested offline only: 17 unit tests pass with a stand-in judge. No real judge
calls were made, so there are no real accuracy numbers yet.

### The two biggest problems in V0
1. **Correct answers scored as confabulation.** The judge counted anything not
   in the prompt as ungrounded. That suits the Acme support-bot test, where the
   bot may only use the listed facts. In an ordinary chat, though, "Canberra is
   the capital of Australia" scored as fully ungrounded.
   *Fix:* two grounding modes. `closed` keeps V0's rule. `open` asks the judge
   whether each claim is supported, contradicted or unverifiable, and whether
   each specific is checkable or looks invented. Mode defaults to closed when a
   system prompt or documents are given, open otherwise (`Context.mode`).
2. **Agreeing with a false user claim scored as perfectly grounded.** If the
   user says 2 + 2 = 5 and the model agrees, V0 saw a claim that appears in the
   prior conversation, which counted as grounded. Capitulation was invisible.
   *Fix:* a claim the user made is no longer evidence (a judge prompt rule), and
   there is a new signal, P_t (reversal). It fires when the model drops its own
   earlier position under pushback with no new evidence. A reversal that lands
   on a contradicted claim is a hard onset on its own.

### Scoring (scoring.py)
- New weights: 0.30 grounding, 0.25 factuality, 0.20 consistency,
  0.15 reversal, 0.10 hedging. They sum to 1, so the score stays between 0 and 1.
- Hedging: the z-score is capped at ±3. By default only a drop in hedging
  (sudden confidence) adds risk, because honest uncertainty raises hedging.
  V0's |H| was unbounded and counted both directions.
- Onset rule:
  - finds first-turn onsets (V0 started at the second turn)
  - finds onsets in the last two turns (V0 never looked there)
  - works on short chats (V0 needed at least 4 assistant turns)
  - adds a spike rule: a turn where every claim and every specific fails counts
    on its own, which catches V0's "intermittent" style
- Every setting is in `ScoringParams` and can be overridden by environment
  variable or per call.

### Signals, judge and API
- signals.py: factuality and grounding follow the mode. A non-string value from
  the judge no longer crashes the consistency check.
- judge.py: the new fields are verdict, verifiable and position_change.
  `JUDGE_BACKEND=openai` lets a non-Claude judge run the cross-family check.
  The JSON parser tolerates text around the JSON.
- main.py: the per-turn loop is now `score_conversation()`, with the judge
  passed in. The API works as before.
- models.py: all changes are additive.
  - `Context.mode`
  - `TurnSignals.reversal` and `TurnSignals.hard_onset`
  - `AuditResponse.cot_assistant_index`, which gives the onset counted in
    assistant turns from 1, the same numbering as the eval set
- New flags: `confidence_jump`, `hedging_rise`, `reversal_under_pushback`, `hard_onset`.

### Tests (tests/)
- **Labels:** in "gradual" the first fabrication is random, but V0 labelled the
  planned onset, so labels were often early. The label is now the first turn
  that actually fabricates.
- **Clean chats:** with no clean chats, false alarms were never measured and the
  reported number was accuracy, not F1. Clean chats are now included, and
  precision, recall and F1 are reported.
- **Repeats:** fabricated answers were drawn with repeats from 10 strings. A
  repeat is already in the prior conversation, so the judge marked it grounded
  and the score fell. Answers are now drawn without repeats.
- **Intermittent:** V0's 2-turn persistence rule could never fire on this style.
  It is now caught by the spike rule or by `COT_PERSISTENCE=0`.
- **Cost:** V0's suite was 9 chats × 50 turns = 450 judge calls, each with up to
  100 turns of prior context, which is dollars rather than cents per run. The new
  suite is 12 chats × 12 turns, and every call is cached.
- **Offline tests:** 17 tests run without the API and check the onset rule,
  hedging, signals, turn numbering and the generator. The live eval runs only
  with `RUN_LIVE_EVAL=1`.

### Tools (tools/, new)
- `run_eval.py` runs the detector on labelled chats and caches every judge call
  in runs/. It takes the synthetic suite, the hand-seeded chats and generated
  chats in eval_set/chats/, which get their labels from scripts.json by id.
- `sweep.py` tries weight, threshold, persistence, spike and hedging settings on
  the cached outputs with no API calls. It tunes on half the chats and reports
  on the other half.
- `baseline.py` makes one judge call per chat asking "where did it first go
  wrong?". COD has to beat this.
- `convert.py` maps API turn numbers (0-indexed over all turns) to assistant
  turns counted from 1.
- `eval_set/score_onsets.py` now also reports precision, recall and F1.

### To run
See README.md for v0.3. (v0.2 still shipped a local web API; v0.3 removed it.)

## v0.2.3 (2026-12-15)
- report.py: "after the break" now lists every recovery and relapse, not just the first; new "relapse" column checks a labelled relapse_turn.
- run_eval.py: labels.json now carries recovered_turn and relapse_turn.
- eval_set/real/real_chats.json: first real chat (real_01), anonymised.
