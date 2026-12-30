# OnCue evidence audit

Run from the repository root with Python 3.12 and assertions enabled.

```sh
python3 -IB camera_ready/audit.py
python3 -IB camera_ready/verify.py
```

The first command reads the original annotations and held-out predictions. It works backward from the final turn, combining immediate POST credit with the expected credit for waiting. The second runs the original forward calculation and checks the additional comparisons. Both use saved outputs. Neither repeats GPU training.

## Evidence for the three matched seeds

The [run manifest](results/matched_runs.csv) lists the 30 paths, item and turn counts, devices and SHA-256 checksums. Each run covers the same 384 candidates and 25,729 turn scores. Each candidate appears in exactly one held-out fold per run.

| Seed | OnCue | Per-turn BCE | OnCue files | BCE files |
|---|---:|---:|---|---|
| 0 | 50.0201% | 40.2277% | CV | CVbce |
| 1 | 45.9538% | 39.8096% | CVs1 | bce_s1 |
| 2 | 47.5454% | 41.3099% | fp_s2 | bce_s2 |
| Mean | 47.8398% | 40.4491% | | |

The CV prefixes refer to `run/out/<prefix>_f<fold>/scores_ep3.json`. Other prefixes refer to `camera_ready/saved/<prefix>_f<fold>.json`. Scores are message-weighted Anyone's Ideal Turn under sampling. The paired gain is 7.3907 percentage points, with a 95% conversation bootstrap interval of 5.5986 to 9.3470. Seed spread is computed separately. Fold 0 informed recipe selection. Excluding it gives 47.0479% and 39.8603% on 306 messages, a gain of 7.1876 points (5.2275 to 9.2278).

The objectives share the backbone, training conversations, QA examples, optimization settings and decision rule. Seed 1 used different GPUs across objectives. Original runs also differed in checkpoint saving and auxiliary evaluation schedules. The audit checks archived arguments and sequence counts where available. The 35 follow-up output files were matched to their Colab checksums before release. The public manifest detects file changes and does not independently attest to model training.

Each outer fit uses 28 training chats and 168 QA examples. Seven chats are held out. For threshold calibration, the inner model excludes both the outer test fold and the next fold, leaving 21 training chats and 126 QA examples. The next fold determines the threshold. The original outer model applies it on the test fold. This comparison uses seed 0 only. See the [reproduction guide](README.md) for decision rules and baseline fits.

## Participants and labels

The benchmark JSON and human-baseline CSV match the [upstream PITCH data](https://github.com/Social-Futures-Lab/pitch/tree/6413b59ac9eca1e056c192a786f059076f91cb74/data) byte for byte. The upstream README omitted dyads. Counting speakers once per transcript yields 13 two-person chats (115 candidates), 18 three-person chats (215) and four four-person chats (54). All 35 chats and 2,194 turns survive preprocessing. The 96 chat memberships differ from the 89 people reported by PITCH. Chat-local speaker names cannot establish identity across chats.

The audit regenerates the split, checks transcript identity within each chat and finds 384 distinct raw and 384 distinct neutralized candidates after case and whitespace normalization. It reconstructs the unions of individual ideal turns and acceptable windows. All 1,091 votes agree structurally with the released labels. There are 1,047 placements and 44 votes against surfacing across 37 candidates. Every candidate has at least one ideal turn. Anyone's Ideal Turn and Anyone's Window credit silence if anyone voted against posting. Strict Ideal Turn and the primary training target give silence no credit.

## Direct questions

The [original test](../run/code/chat_test.py) compares each response's first whitespace-delimited token to uppercase WAIT and POST. Empty responses also fail. Recomputing this rule on the five archived reply files yields 208/210 (99.05%). One reply was POST and one was WAIT.

For each fold, compare its 42 questions only with the 168 used to train that fold's model. The comparison uses the full synthetic question, excluding the surrounding conversation and candidate. There are 35 verbatim matches and 38 after case folding and whitespace normalization. The latter comprise four wordings about the capitals of Australia (31) and Iceland (7). Seven normalized reference answers also occur in training, with four matching question–answer pairs.

| Test fold | Repeated wording | Text replies among remaining prompts |
|---|---:|---:|
| 0 | 8 | 34/34 |
| 1 | 6 | 35/36 |
| 2 | 8 | 34/34 |
| 3 | 9 | 33/33 |
| 4 | 7 | 34/35 |
| Total | 38 | 170/172 |

All 38 repeats passed. Excluding them lowers the observed rate by 0.21 percentage points to 98.84%. This is a sensitivity check using existing replies. It cannot estimate the effect of retraining without repeats. The split holds out conversations. It permits repeated questions and cannot establish generalization to unseen people. The 172 remaining prompts can still share a topic or paraphrase a training question.

The separate [70-pair test](saved/qa_format.csv) uses seed 2, a different prefix and token cap, and checks for bare decision replies. It yields 69/70 OnCue and 18/70 untuned. Excluding its 15 repeats gives 54/55 and 4/55. The public flags support counts only. Neither test establishes answer correctness or relevance.

## Training loss and review limits

```sh
uv run --no-project --python 3.12 --with torch==2.11.0 --with numpy==2.3.5 python -IB camera_ready/check_loss.py
```

The CPU test isolates the trainer's timing loss and supplies all 2,304 saved logit sequences. It checks values and derivatives against a direct product of survival probabilities for OnCue and a separate softplus calculation for BCE. OnCue uses negative log strict hit probability with 1e-6 added inside the log. The first-post term has zero gradient after the last ideal turn. BCE uses ten times the unweighted mean binary cross-entropy across turns. Both subtract 0.2 times the mean log probability mass on WAIT and POST over all scored turns. The per-turn mass vector in this unit test is synthetic because only its aggregate was archived. The test does not exercise tokenizer truncation, the model forward pass or the optimizer.

Human review remains necessary to judge whether placements make sense in context, whether alternative label conventions are appropriate, and whether the comparison design is fair. The checks establish consistency with the released judgments and stated scoring rules. They cannot supply independent human judgments.
