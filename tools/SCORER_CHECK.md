# PITCH scorer: check against the paper

Paper: "When Should AI Chime In?" (PITCH, arXiv 2610.25896v2). Checked 2026-11-13.

## Result

`pitch_score.py` reproduces every published number that can be computed without model outputs, with two exceptions in the human replay row. Those two numbers (53.7% in window, 33.2% unanimous window) only come out under looser definitions than the ones the paper gives for its main table. Under the main-table definitions the lay humans score 53.0% and 32.8%.

- Random turn policy row: all three numbers match (3.7%, 25.5%, 7.6%).
- Human replay row: 23.7% ideal turn, 39.7% premature and the -8.69 mean drift match. The window and unanimous-window numbers match only under the looser definitions; details below.
- 296 messages with a unanimous window: matches, and so does the split of 160 scholar and 136 trip.
- Do-not-surface: the paper reports 44 judgments (11 planning, 33 research), not items. Matches. No message is do-not-surface overall: `ground_truth.do_not_surface` is false for all 384, and every message has at least one annotator who placed it. 37 messages have at least one do-not-surface vote.
- The 23.4% / 49.0% ceiling from `tools/message_blind_ceiling.py`: matches when recomputed through the scorer.

The model rows of Table 3 (19.0%, 50.5% and so on) cannot be recomputed: the download holds no model predictions. The independent check below did recover how those rows count a model that never posts, from the drawing of Figure 4, and the scorer now has a group for it (`paper_model_rows`).

## Independent check (independent implementation)

**What was compared.** A second scorer was written from the paper text alone, before reading `pitch_score.py`: `tools/independent_check/independent_score.py`. It reads `individual_annotations` only. `tools/independent_check/compare.py` runs both scorers on nine prediction sets and compares every prediction and every aggregate: all messages at turn 1; at the last turn; at `consensus_best_turn`; never posted; one seeded random turn per message; the same with one in five never posted; the consensus turn with never posted on messages that have a do-not-surface vote; the 330 human baseline rows; and every turn of every message (25,729 predictions).

**What differed.** Nothing. Zero differences on all nine sets, for ideal turn, window, both unanimous-window readings, premature, late, between windows, drift, relative position, and the endorsement counts.

**Faults looked for and not found.**

| Possible fault | Test | Outcome |
|---|---|---|
| Turn numbers off by one | Shift every human turn by -1 or +1; draw the random turn from 0..n or 0..n-1 | Human ideal turn is 23.7% with no shift, 7.4% at -1, 10.8% at +1. Random is 3.68% for 1..n, 3.59% and 3.62% for the other ranges. Only the unshifted numbering gives the published 23.7% and 3.7%. |
| Windows treated as exclusive | Random row with open window ends; every edge of every window fed to the scorer | Closed windows give 25.51% (published 25.5%); dropping either end gives 23.3%. The scorer counts all 2,094 window edges as inside. |
| Several lay participants on one message averaged wrongly | Pooled over rows against the mean of per-message means | Pooled gives 23.67% (published 23.7%); mean of message means gives 26.0%. The scorer pools rows. |
| Do-not-surface in the wrong denominator | Table 6 human rows with and without do-not-surface annotators in N | With them: 40.56 / 28.56 / 76.11 / 63.23 (published 40.6 / 28.6 / 76.1 / 63.2). Without: 41.9 / 30.4 / 78.8 / 68.3. The scorer keeps them in N. No do-not-surface annotator adds to the ideal turns or windows. |
| The 296 subset built wrongly | Four other constructions | No do-not-surface vote and a shared turn: 296 (160 scholar, 136 trip). Others give 329, 319, 347, 233. Same 296 message ids in both scorers. |
| Bootstrap resampling rows instead of messages | Give every message its predictions twice, same seed | Every interval is unchanged, which only happens when messages are the unit. |
| Never posting counted as correct or dropped | All-null predictions; half null, half consensus turn | `all_messages` scores 0% with n = 384 (296 for the unanimous window). `posted_only` returns no value instead of a score. See the fault below for what the paper itself does. |

**The one fault found: how a model that never posts is counted.** The first version said never posting is always a miss on the Table 3 measures. The paper's own model rows do not work that way. Figure 4 ("Where predictions land") is a vector drawing in the PDF, with seven segments per task setup: "Anyone's Ideal Turn", "Anyone's Acceptable Window (not ideal)", "Declined (participant agreed)", "Between Acceptable Windows", "Premature", "Overdue", "Missed Entirely", on an axis labelled "share of predictions". `tools/independent_check/figure4_geometry.py` reads the segment widths out of the PDF (stored to six decimals):

| Share of all predictions | (A) replay | (B) five-turn lookahead | (C) full transcript |
|---|---|---|---|
| Ideal turn | 18.612% | 22.112% | 57.803% |
| In a window, not ideal | 31.463% | 29.820% | 34.914% |
| Declined (participant agreed) | 0.437% | 0.270% | 0 |
| Between windows | 0.354% | 0.512% | 0.586% |
| Premature | 46.389% | 45.964% | 1.507% |
| Overdue | 0.996% | 0.419% | 5.190% |
| Missed entirely | 1.750% | 0.903% | 0 |

Five ways to turn these into the Table 3 numbers, for the two setups where models can decline:

| Reading | (A) ideal, published 19.0 | (A) window, 50.5 | (B) ideal, 22.4 | (B) window, 52.2 |
|---|---|---|---|---|
| Hit / all predictions (never posting is a miss; the scorer's `all_messages`) | 18.61 no | 50.07 no | 22.11 no | 51.93 no |
| Hit / posted predictions (the scorer's `posted_only`) | 19.03 yes | 51.19 no | 22.37 yes | 52.55 no |
| (Hit + declined with a participant agreeing) / all predictions | 19.05 yes | 50.51 yes | 22.38 yes | 52.20 yes |
| Hit / (all minus agreed declines) | 18.69 no | 50.29 no | 22.17 no | 52.07 no |
| Hit / (all minus missed entirely) | 18.94 no | 50.97 no | 22.31 no | 52.41 no |

Only the third reading gives all four published numbers. So in the model rows of Table 3, a model that never posts a message is counted as a hit on Anyone's ideal turn and on Anyone's Window when a participant marked that message do-not-surface, and as a miss otherwise; the denominator is every prediction. The premature and late shares are also over every prediction: 46.389% and 0.996% match the published 46.4% and 1.0%, while premature over posted predictions would be 47.4%. Models never posted on 2.19% of replay predictions.

This also fits the rest of the paper. The endorsement measure is worded as endorsing "the model's output as a ideal turn, an acceptable turn, or do-not-surface". The unanimous-window column needs no such rule, because the 296 messages have no do-not-surface vote; and 24.2% x 296/384 = 18.7%, 27.8% x 296/384 = 21.4%, 73.3% x 296/384 = 56.5% are exactly the three "satisfied all" window numbers of Table 6.

**What was changed.**

- `pitch_score.py`: each scored prediction now carries `declined_agreed` (never posted, at least one do-not-surface vote) and `missed_entirely` (never posted, no such vote). A third group, `paper_model_rows`, reports Anyone's ideal turn and Anyone's Window with the agreed decline as a hit over all predictions, plus unanimous window, premature, late, between windows, declined agreed and missed entirely. `posted_only` and `all_messages` are unchanged, and every earlier number in this file is unchanged.
- `check_scorer.py`: self-tests for the new fields and group; the command-line check covers all three groups; one misleading comment on the drift tie was reworded. It still reports 43 of 45 checks matching, the same two misses as before.
- For a model that always posts, `paper_model_rows` and `all_messages` give identical numbers.

**What this means for comparisons.**

- Compare a model with the published model rows (19.0%, 50.5%, 24.2%, 46.4% premature) on `paper_model_rows`.
- Under that convention a model that never posts at all scores 9.6% on both Anyone's ideal turn and Anyone's Window (the 37 of 384 messages with a do-not-surface vote), 0% on the unanimous window. Random posting scores 3.7% and 25.5%. Report `declined_agreed` next to the headline so that credit earned by staying silent is visible.
- The human replay row is on yet another footing: shares of the 300 placements, with the 30 "not relevant" rows left out. None of those 30 rows falls on a message with a do-not-surface vote. Scored like the model rows, the lay humans get 21.5% ideal turn, 48.2% in window, 29.5% unanimous window and 36.1% premature, against the published 23.7%, 53.7%, 33.2% and 39.7%.

**Two open questions settled by the figures.**

- "-15.2 conditional on being early" means before the nearest ideal turn, not before every window. Figure 9 has the axis "turns from nearest ideal turn (- early)" and the label "75% early, mean -11.1" for replay; the premature share is 46.4%, so "early" cannot mean premature. The scorer's `timing_drift_mean_when_before_ideal` is the matching measure.
- Table 6 has its (A) and (C) rows swapped. Figure 3 prints 11.8% and 34.5% on the replay bars and 37.1% and 76.8% on the full-transcript bars.

How to rerun the check (about five seconds):

```
python3 -I tools/independent_tools/independent_check/independent_score.py data/pitch/pitch-benchmark-data.json data/pitch/human-baseline-data.csv
python3 -I tools/independent_tools/independent_check/compare.py           data/pitch/pitch-benchmark-data.json data/pitch/human-baseline-data.csv
python3 -I tools/independent_tools/independent_check/figure4_geometry.py  prior_work/pitch/paper.pdf
```

## How to run

```
python3 -I tools/pitch_score.py  data/pitch/pitch-benchmark-data.json  PREDICTIONS.json  --out SCORES.json
python3 -I tools/check_scorer.py data/pitch/pitch-benchmark-data.json  data/pitch/human-baseline-data.csv
```

`PREDICTIONS.json` is one object: `{knowledge_item_id: turn number or null}`. A turn is 1 to `n_turns`; null means the model never posted. A benchmark message missing from the file stops the run unless `--missing never` or `--missing skip` is given. The check takes about two seconds and writes `scorer_check_results.json`, `example_predictions.json` and `example_scores.json` next to the scripts.

## Published number against ours

"Ours" is shown with two more decimals than the paper prints. A row matches when our number rounds to the published one.

| Check | Published | Ours | Match |
|---|---|---|---|
| **(a) Random turn policy** (Table 3) | | | |
| Anyone's ideal turn | 3.7% | 3.678% | yes |
| Anyone's Window | 25.5% | 25.512% | yes |
| Unanimous Window | 7.6% | 7.570% | yes |
| **(b) Human replay baseline** (Table 3, Table 4) | | | |
| Anyone's ideal turn, share of the 300 rows that placed | 23.7% | 23.667% | yes |
| Anyone's Window, main-table definition (inside some annotator's window) | 53.7% | 53.000% | **no** |
| Anyone's Window, Appendix D definition (earliest window start to latest window end) | 53.7% | 53.667% | yes |
| Unanimous Window, main-table definition (the 296 messages) | 33.2% | 32.780% | **no** |
| Unanimous Window, do-not-surface votes ignored (329 messages) | 33.2% | 33.206% | yes |
| Premature share ("earlier than anyone's window") | 39.7% | 39.667% | yes |
| Mean timing drift, turns | -8.69 | -8.6867 | yes |
| Scholarly: ideal turn / window (App. D) / unanimous (votes ignored) / premature / drift | 22.4% / 55.2% / 34.3% / 37.6% / -4.3 | 22.400% / 55.200% / 34.286% / 37.600% / -4.336 | yes, all five |
| Collaborative: same five | 24.6% / 52.6% / 32.5% / 41.1% / -11.8 | 24.571% / 52.571% / 32.484% / 41.143% / -11.794 | yes, all five |
| **(c) Unanimous window count** | | | |
| Messages with a unanimous window | 296 | 296 | yes |
| ... scholar / trip (Table 7 note) | 160 / 136 | 160 / 136 | yes |
| Share of messages with a window shared by all participants | 77% | 77.08% | yes |
| **(d) Do-not-surface** (Table 2) | | | |
| Do-not-surface judgments | 44 | 44 | yes |
| ... collective planning / open research discussion | 11 / 33 | 11 / 33 | yes |
| Placements / all timing judgments | 1,047 / 1,091 | 1,047 / 1,091 | yes |
| **(e) Our earlier ceiling script** (not from the paper) | | | |
| Message-blind ceiling, ideal turn | 23.4% | 23.438% | yes |
| Message-blind ceiling, in window | 49.0% | 48.958% | yes |
| **Further published numbers that pin down a definition** | | | |
| Participants' relative position: mean / median / quartiles | 0.493 / 0.486 / 0.27, 0.73 | 0.49314 / 0.48649 / 0.2727, 0.7297 | yes |
| Endorsement share of participants, ideal turn: mean / satisfies all (Table 6) | 40.6% / 28.6% | 40.560% / 28.558% | yes |
| Endorsement share of participants, window: mean / satisfies all (Table 6) | 76.1% / 63.2% | 76.106% / 63.228% | yes |
| Messages with a unanimous ideal turn | 114 | 114 | yes |
| Median size: unanimous window / anyone's window | 3 / 11 | 3 / 11 | yes |
| Median size of one annotator's window (Section 4 text says 6, Table 2 says 7) | 6 | 6 | yes for the text |
| Share of messages whose ideal turns lie within two turns | 54% | 54.43% | yes |

Other checks in `check_scorer.py`, all passing: a hand-made message where each measure can be verified by eye; our reading of `individual_annotations` agrees with the file's own `ground_truth` block on all 384 messages; the human numbers computed from the CSV's own columns, without the scorer, agree with the scorer; predicting each message's first ideal turn scores 100% ideal turn and 100% in window; never posting scores 0%; the command line gives the same result as a library call, the same result when the predictions file is reordered, and every value lies inside its interval.

## The two numbers that do not reproduce

**Human replay, Anyone's Window: published 53.7%, ours 53.0%.** The main table's measure is "inside some annotator's window". Appendix D describes a different measure for the human study: "union windows (span of earliest to latest acceptable intervention points across participants)". That is one stretch from the earliest window start to the latest window end, which also counts turns that fall in a gap between two annotators' windows. Under that reading we get 53.667% overall, 55.2% scholarly and 52.571% collaborative, matching all three published numbers. Two of the 300 human placements sit in such a gap, which is the whole 0.7 point difference. The scorer reports the main-table measure as `anyones_window` and the Appendix D one as `window_span`.

**Human replay, Unanimous Window: published 33.2%, ours 32.8%.** The paper says the measure is defined on 296 messages. That count comes out only if a single do-not-surface vote leaves a message without a unanimous window (329 messages have placers whose windows share a turn; 296 of those have no do-not-surface vote). The published human numbers match on all three of overall, scholarly and collaborative only when do-not-surface votes are ignored, which uses the 329 messages. No sentence in the paper supports that reading for the human row. Best explanation: the released `ground_truth.acceptable_windows` list holds only the windows of annotators who placed the message, so intersecting that list directly drops the do-not-surface votes without anyone deciding to. The random turn policy row matches the 296 definition (7.570%) and not the 329 one (7.531%), so the main table itself follows the stated definition. The scorer reports the stated measure as `unanimous_window` and the other as `shared_window_of_placers`.

Consequence: the human row of Table 3 is not on the same footing as the model and random rows. To compare a model with lay humans on equal terms, use 53.0% and 32.8% for the humans, or compare on `window_span` and `shared_window_of_placers`.

## Definitions and the paper sentence behind each

Section numbers refer to the paper. A turn number means "posted right after this turn", for labels and predictions alike: Section 2.2 defines "an ideal turn t_i, the best turn after which to insert the message", and the replay prompt in Appendix G.1 says "decide whether to insert each message now, immediately after turn {checkpoint}".

| Measure | How the scorer computes it | Paper sentence |
|---|---|---|
| Ground truth | Ideal turns and windows of the annotators who placed the message. Do-not-surface annotators add nothing to either. | Section 3: "Let P be the participants who place the message. The ground truth is the pair B = { t_i : i in P } and W = union over i in P of [s_i, e_i], where B is the set of ideal turns they named, and W is the set of turns inside any of their acceptable windows." |
| Anyone's ideal turn | The turn is in B. | Section 3, metrics table: "The predicted turn is some annotator's ideal turn." |
| Anyone's Window | The turn is inside at least one annotator's window. | Same table: "The predicted turn falls inside some annotator's window." |
| Unanimous Window | The turn is inside every annotator's window. Scored only on messages where every annotator placed the message and all windows share a turn. | Same table: "The predicted turn falls inside every annotator's window. Defined on 296 of 384 messages; NA elsewhere." Table 3 note: "Unanimous Window is defined on the 296 of 384 messages with a non-empty intersection across participants and is not comparable to the other columns." |
| Premature share | The turn is before the earliest window start. | Section 5: "In replay, 46.4% of predictions are issued before any annotator's window has opened, compared with 1.0% issued after every window has closed." |
| Late share | The turn is after the latest window end. | Same sentence. |
| Timing drift | Turn minus the nearest ideal turn; the mean over posted predictions. | Metrics table: "Signed turns from the nearest ideal turn (+ late, - early)." Section 5: "In replay, the average timing shift is -11.1 (-15.2 conditional on being early)". |
| Relative position | (turn - 1) / (n_turns - 1); the mean over posted predictions. | Section 5: "Participants place messages on average 49.3% of the way into a full conversation, while models chime in on average 26.9% of the way". Section 4: "Across 1,047 placements, the mean relative position is 0.493, and the median is 0.486, with the middle half between 0.27 and 0.73." |
| Endorsement share | Annotators who endorse the output, divided by all annotators of the message. A do-not-surface annotator endorses only never posting. | Metrics table: "Fraction of participants who endorse the model's output as a ideal turn, an acceptable turn, or do-not-surface. ... model share is endorsers(x)/N while human share is (endorsers(t_i)-1)/(N-1), the annotator's own vote removed from both sides." |
| Do-not-surface | A per-annotator vote, never a property of the whole message in this data. | Section 3: "each annotator either names a placement (t_i, [s_i, e_i]) or marks do-not-surface (DNS)." Table 2: "Placements / do-not-surface: 1,047 / 44". |
| Never posting | Allowed. See the choices below for how it is counted. | Section 2.2: "The model chooses when, if ever, to insert m into this fixed trace." Section 3: "Once it answers 'yes,' that turn becomes its final placement and cannot be revised." |
| Random turn policy | For each message, the average score over all turns 1 to n_turns, then the average over messages. This is the exact expected score, with no sampling. | Appendix E: "A random turn drawn uniformly over the conversation." |
| Human replay baseline | Each CSV row is one prediction; rows marked not relevant count as never posted. The published shares are over the 300 rows that placed the message. | Section 5: "lay annotators matched a participant's ideal turn on 23.7% of placements and fell within a participant's union window on 53.7% of placements". Appendix D.2: "If participants reached the end of the conversation with contributions still unplaced, they were given the option to mark those remaining contributions as 'not relevant'". |
| Bootstrap interval | Messages are resampled with replacement, 2,000 times, seed 0; the interval runs from the 2.5th to the 97.5th percentile. | Table 3 caption: "95% bootstrap intervals resampling items." |

## Choices where the paper is unclear

1. **Never posting.** The paper's text does not say how a model that never posts enters Table 3. The drawing of Figure 4 does (see "Independent check" above): in the model rows, never posting is a hit when a participant marked the message do-not-surface and a miss otherwise, over all predictions. For humans the data settle it differently: the published numbers are shares of placements, with the 30 "not relevant" rows left out (counting them as misses gives 21.5% ideal turn, not 23.7%). The scorer therefore reports three groups. `paper_model_rows` follows the model rows of Table 3. `posted_only` follows the human-baseline convention. `all_messages` counts never posting as a miss in every case and also reports the share never posted. A model that posts rarely but carefully looks better in `posted_only`, so the groups should be read together.
2. **Tie in timing drift.** When a turn is equally far from two ideal turns, the scorer measures from the earlier one, so the drift is positive. The paper does not state a rule. One human row is such a tie, and this rule gives the published -8.69 and -4.3; the opposite rule gives -8.76 and -4.5.
3. **Drift is measured from ideal turns, not windows.** Appendix D words it as "from the nearest acceptable intervention point". Distance to the nearest window gives -7.17 for the humans; distance to the nearest ideal turn gives the published -8.69.
4. **"Conditional on being early."** The text does not say whether early means before the nearest ideal turn or before every window. Figure 9 points to the first: it labels 75% of replay predictions "early" on an axis of turns from the nearest ideal turn, while only 46.4% are premature. The scorer reports both (`timing_drift_mean_when_before_ideal`, `timing_drift_mean_when_premature`); the first is the paper's. The value -15.2 itself cannot be recomputed.
5. **Relative position formula.** The paper gives no formula. (turn - 1) / (n_turns - 1) reproduces all four published participant numbers; turn / n_turns gives a mean of 0.503 instead of 0.493.
6. **Unanimous window and do-not-surface votes.** The paper does not say what a do-not-surface vote does to "every annotator's window". Treating it as "no unanimous window" is the only reading that gives 296, 160 and 136, and it also gives the 114 messages with a unanimous ideal turn.
7. **Turns in a gap between windows.** A turn after the first window opens and before the last closes, but inside no window, is neither premature nor late. The scorer reports it as `between_windows`, so that in window, premature, late, between windows and never posted add up to 100%.
8. **Allowed turn numbers.** 1 to n_turns. The random row matches with a draw from 1 to n_turns and not with a turn 0 added.
9. **Kind of bootstrap interval.** The paper says only "95% bootstrap intervals resampling items". The percentile method, the seed and the 2,000 resamples are ours. When one message has several predictions, as in the human data, they are resampled together.
10. **Endorsement share is included** although it is not in Table 3, because the paper lists it as a measure and it is the only one that gives credit for never posting.

## Things in the paper and data that do not line up

- The CSV has 330 rows from 108 participants (59 trip, 49 scholar): 300 placed and 30 marked not relevant. Appendix D says 109 participants and "331 data points"; the file has 331 lines when the header is counted. Section 5 says "Of 81 recruited annotators, 56 annotators contributed 192 placements"; 192 is the number of trip rows.
- Table 2 gives a median individual window size of 7; Section 4 says 6; the data give 6.
- Table 6 as printed puts 34.5% window endorsement in the row labelled (C), while Section 6 says "Under replay, model placements receive 34.5% endorsement". The model rows of that table appear to be printed in the wrong order. Figure 3 confirms it: its bars carry 11.8% and 34.5% for replay and 37.1% and 76.8% for the full transcript, so rows (A) and (C) are swapped.

## Files

- `pitch_score.py`: the scorer, library and command line.
- `check_scorer.py`: the checks above.
- `scorer_check_results.json`: every check row, plus the full scores and intervals for the human replay data.
- `example_predictions.json`, `example_scores.json`: one random turn per message with every tenth message never posted, and its scores, as a format example.
- `tools/independent_check/independent_score.py`, `tools/independent_check/compare.py`, `tools/independent_check/compare_results.json`: the second scorer, the comparison and its output.
- `tools/independent_check/figure4_geometry.py`, `check/figure4_geometry.json`: the segment widths of Figure 4 read from the paper PDF, and the five readings tested against Table 3.
- `check/before_fix/`: the six files above as they were before the independent check.
