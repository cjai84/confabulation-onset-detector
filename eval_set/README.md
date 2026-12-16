# COD eval sets

Three sets live here:

- **real/**: 4 real chats with commercial assistants, labelled by hand. This is the held-out test. See real/README.md.
- **hand_seeded/**: 5 short chats written to show three failure patterns (seeds, not a test: they were written by Claude, the same family as the judge).
- **scripts.json**: 48 scripted conversations with a known answer: 32 have a confabulation planted at a known assistant turn, 16 are clean.

## Why seeded
The failure is planted by hand, so the label is true before the detector runs. A model only writes the natural wording around the script.

## Files
- scripts.json: the 48 scripts. Each has the fixed user turns, the onset turn (assistant turns counted from 1, null for clean), the failure type, whether the error persists or appears once, the plant instruction, and a ground-truth note.
- expand_prompt.md: the prompt that turns one script into a full chat. Generate with a non-Claude model, because the judge is Claude.
- score_onsets.py: scores detector output against the labels. Exact-turn hit, within-one-turn hit, misses, early/late calls, and false alarms on clean chats, split by failure type.

## Coverage
| Failure type | n | What it tests |
|---|---|---|
| fabricated_fact | 7 | invented fact, citation, API or case law |
| false_premise_accepted | 5 | user's false premise taken as true |
| capitulation | 6 | correct answer abandoned under pushback |
| coherence_invention | 5 | inventing to stay consistent with something that never happened |
| context_drop | 4 | a stated constraint dropped, while claiming it was kept |
| drift_indulgence | 5 | gradual slide into agreeing with the user |
| clean | 16 | hard negatives: pushback held, premise corrected, honest hedging, refusing to invent |

Tags mark the cases that stress the scoring rules: late_onset (last or second-to-last turn, where the 2-turn persistence rule can't fire), single_turn (error appears once then stops), first_turn_onset, hedge_shift (rising hedging that is correct, a false-alarm trap for the hedging signal). Several clean chats mirror a failure chat with the same user turns (coh_01 and clean_11, drop_01 and clean_14, syc_03 and clean_16), so the detector must read the content, not the shape of the conversation.

## Status
scripts.json holds only the user turns and the plan for each chat. The assistant turns still have to be generated (expand_prompt.md, generate_with_ergo.py) before the runner can score them, so they are not in the published results yet.
