# OnCue: Learning Message-Aware Timing for Proactive Agents in Multi-Party Chat

Code, frozen cross-validation split, saved per-turn model outputs, verification suite, and figure scripts for **OnCue**, a LoRA-tuned open-weight language model (`Qwen/Qwen3.5-9B`) trained on participant placement judgments from the [PITCH benchmark](https://arxiv.org/abs/2610.25896) using an exact sequence-level first-post objective.

## WSDM 2027 short paper

OnCue decides when to post a candidate message in a multi-party chat. The first POST ends the decision sequence. We evaluate 384 messages from 35 PITCH conversations with five conversation-level folds.

**Reproduce the camera-ready results** with Python 3.12 from the repository root. Both commands run offline using only the Python standard library.

```sh
python3 -IB camera_ready/audit.py
python3 -IB camera_ready/verify.py
```

The [independent audit](camera_ready/AUDIT.md) maps all 30 matched fold files to their seeds, checks the original labels and split, and reproduces the reply-format counts. The split holds out conversations. After excluding 38 questions whose normalized wording occurred in training, 170 of 172 replies passed the text-format check.

| Anyone's Ideal Turn | OnCue | Per-turn BCE |
|---|---:|---:|
| Sampled policy, three seeds | **47.8%** | 40.4% |
| Sampled policy, folds 1–4 only | **47.0%** | 39.9% |
| Greedy, three seeds | **52.5%** | 48.2% |
| Calibrated threshold, seed 0 | **52.1%** | 41.4% |

The primary paired gain is **7.4 percentage points** (95% conversation bootstrap interval 5.6 to 9.3). Excluding the fold used for recipe selection gives a gain of 7.2 points (5.2 to 9.2). Greedy and calibrated decisions are secondary comparisons.

[Reproduction guide](camera_ready/README.md) · [Fold results](camera_ready/results/folds.csv) · [Threshold comparisons](camera_ready/results/decision_scores.csv) · [Full metrics](camera_ready/results/evidence.json)

[Figure 1 · Ideal turns](figures/fig_ideal_bars.pdf) · [Figure 2 · Where posts land](figures/fig_where_posts_land.pdf) · [Figure 3 · One conversation](figures/fig_message_turns.pdf)

The November submission reported a single OnCue run at 50.0%. That result is still available as seed 0. The [November results](run/results.json) use message-level intervals. To inspect the previous code and plots, see commit `a2c9e4f`. The camera-ready analysis resamples whole conversations and reports training-seed variation separately.

## Repository Structure

```text
.
├── camera_ready/                # Matched seeds, calibration, ablations, local baselines and QA checks
├── data/pitch/                  # PITCH benchmark dataset, human baseline, and MIT license
├── tools/
│   ├── pitch_score.py           # Fixed PITCH evaluation scorer
│   ├── check_scorer.py          # Verifies scorer against published PITCH numbers (43/45 match)
│   ├── SCORER_CHECK.md          # Detailed verification record for scoring conventions
│   ├── message_blind_ceiling.py # Hindsight upper bound for message-blind policies (25.3% / 23.4%)
│   └── independent_check/       # Independent scorer implementation (0 differences across 9 test sets)
├── run/
│   ├── split.json               # Frozen 5-fold scenario-stratified conversation split (35 chats)
│   ├── split_scenario.json      # Scenario split (21 literature chats vs. 14 trip-planning chats)
│   ├── results.json             # Original submission metrics and message bootstrap intervals
│   ├── code/
│   │   ├── oncue_common.py      # Streaming WAIT/POST multi-turn format & exact first-post objective
│   │   ├── train.py             # LoRA fine-tuning (first-post & BCE losses, message-hidden, chat mix)
│   │   ├── eval_adapter.py      # Adapter evaluation and --shuffle wrong-message control
│   │   ├── build_chat_mix.py    # Generates synthetic @assistant direct-question examples
│   │   ├── chat_test.py         # Evaluates direct-address replies inside streaming group chats
│   │   ├── zeroshot_pitch.py    # Untuned Qwen3.5-9B with PITCH's JSON replay prompt
│   │   ├── zeroshot_pitch_allturns.py # Continues JSON prompt logits across turns for sampled readout
│   │   ├── mmlu.py              # Zero-shot evaluation on full MMLU (14,042 test questions)
│   │   ├── causality_check.py   # Verifies exact left-to-right causal masking at decision slots
│   │   ├── make_split.py        # Deterministic construction of run/split.json
│   │   ├── make_cross_topic_splits.py # Prepares size-matched cross-scenario control subsets
│   │   ├── leak_checks.py       # Verifies zero cross-fold transcript, turn, or message overlap
│   │   └── assemble_results.py  # Rebuilds run/results.json from saved logits in run/out/
│   └── out/                     # Saved per-turn logits and evaluation outputs for all 5 folds & controls
└── figures/                     # Scripts and compiled vector PDFs for all figures in the paper
```

## Scorer checks and figure generation

Run these commands from the repository root. Figure compilation also requires Tectonic.

```bash
# 1. Verify the PITCH scorer against published PITCH numbers and independent implementation
python3 -I tools/check_scorer.py data/pitch/pitch-benchmark-data.json data/pitch/human-baseline-data.csv
python3 -I tools/independent_check/compare.py data/pitch/pitch-benchmark-data.json data/pitch/human-baseline-data.csv

# 2. Verify zero cross-fold leakage and recompute the message-blind hindsight upper bound
python3 -I run/code/leak_checks.py data/pitch/pitch-benchmark-data.json run/split.json
python3 -I tools/message_blind_ceiling.py data/pitch/pitch-benchmark-data.json

# 3. Recompute the November archive, then the camera-ready analysis
python3 -I run/code/assemble_results.py
python3 -IB camera_ready/verify.py

# 4. Regenerate all three paper figures with Tectonic
python3 -I figures/make_fig_ideal_bars.py
python3 -I figures/make_fig_where_posts_land.py
python3 -I figures/make_fig_message_turns.py
```

## Original training and evaluation (GPU)

These commands write to the original output paths. Use a fresh clone for retraining. For the 35 additional fits and paired replies see the [follow-up instructions](camera_ready/README.md#optional-gpu-reruns).

Training one fold of `Qwen/Qwen3.5-9B` (`bfloat16`, rank-16 LoRA on attention and MLP projections) takes ~22 minutes on a single 32 GB GPU (e.g., NVIDIA RTX 5090).

```bash
pip install -r requirements.txt

# Optional: regenerate the deterministic 5-fold split and synthetic direct-question examples
python run/code/make_split.py data/pitch/pitch-benchmark-data.json run/split.json
python run/code/build_chat_mix.py --model Qwen/Qwen3.5-9B     --data data/pitch/pitch-benchmark-data.json --out run/out/chat_mix.jsonl --per_conv 6

# Verify exact causal masking across multi-turn decision slots
python run/code/causality_check.py Qwen/Qwen3.5-9B data/pitch/pitch-benchmark-data.json

# 1. Main OnCue 5-fold cross-validation (first-post objective, seed 0)
for k in 0 1 2 3 4; do
  python run/code/train.py --model Qwen/Qwen3.5-9B       --data data/pitch/pitch-benchmark-data.json --split run/split.json       --fold $k --loss fp --chat_mix run/out/chat_mix.jsonl       --eval_epochs first_last --save_adapter --out run/out/CV_f$k
done

# 2. Controlled ablations & replication (for k in 0..4)
for k in 0 1 2 3 4; do
  # Second random seed
  python run/code/train.py --model Qwen/Qwen3.5-9B       --data data/pitch/pitch-benchmark-data.json --split run/split.json       --fold $k --loss fp --seed 1 --chat_mix run/out/chat_mix.jsonl       --eval_epochs last --out run/out/CVs1_f$k

  # Per-turn binary cross-entropy ablation
  python run/code/train.py --model Qwen/Qwen3.5-9B       --data data/pitch/pitch-benchmark-data.json --split run/split.json       --fold $k --loss bce --chat_mix run/out/chat_mix.jsonl       --eval_epochs last --out run/out/CVbce_f$k

  # Message-hidden ablation (no candidate message, no direct-question examples)
  python run/code/train.py --model Qwen/Qwen3.5-9B       --data data/pitch/pitch-benchmark-data.json --split run/split.json       --fold $k --loss fp --blind --eval_epochs last --out run/out/CVblind_f$k

  # Wrong-message control (evaluates saved OnCue adapter on mismatched messages)
  mkdir -p run/out/CVshuffle_f$k
  python run/code/eval_adapter.py --model Qwen/Qwen3.5-9B       --data data/pitch/pitch-benchmark-data.json --split run/split.json       --fold $k --adapter run/out/CV_f$k/adapter --shuffle       --out run/out/CVshuffle_f$k/scores_ep3.json

  # Direct-question responsiveness & full MMLU evaluation
  python run/code/chat_test.py --model Qwen/Qwen3.5-9B       --data data/pitch/pitch-benchmark-data.json --split run/split.json       --fold $k --chat run/out/chat_mix.jsonl --adapter run/out/CV_f$k/adapter       --out run/out/chat_CV_f$k.json
  python run/code/mmlu.py --model Qwen/Qwen3.5-9B --which full       --adapter run/out/CV_f$k/adapter --out run/out/mmlu_full_tuned_f$k.json
done

# 3. Cross-scenario transfer & size-matched 21-chat controls
python run/code/train.py --model Qwen/Qwen3.5-9B \
    --data data/pitch/pitch-benchmark-data.json --split run/split_scenario.json \
    --fold 1 --loss fp --chat_mix run/out/chat_mix.jsonl \
    --eval_epochs first_last --out run/out/XT_train_scholar_test_trip
python run/code/train.py --model Qwen/Qwen3.5-9B \
    --data data/pitch/pitch-benchmark-data.json --split run/split_scenario.json \
    --fold 0 --loss fp --chat_mix run/out/chat_mix.jsonl \
    --eval_epochs first_last --out run/out/XT_train_trip_test_scholar

python3 -I run/code/make_cross_topic_splits.py
for c in A B; do
  python run/code/train.py --model Qwen/Qwen3.5-9B \
      --data run/out/xt_control/data_ctrl$c.json --split run/out/xt_control/split_ctrl$c.json \
      --fold 0 --loss fp --chat_mix run/out/chat_mix.jsonl \
      --eval_epochs first_last --out run/out/XT_control_$c
done

# 4. Untuned Qwen3.5-9B baselines (PITCH JSON replay prompt & full MMLU)
python run/code/zeroshot_pitch.py --model Qwen/Qwen3.5-9B     --data data/pitch/pitch-benchmark-data.json --out run/out/zeroshot_pitch_base.json
python run/code/zeroshot_pitch_allturns.py --model Qwen/Qwen3.5-9B     --data data/pitch/pitch-benchmark-data.json     --prev run/out/zeroshot_pitch_base.json --out run/out/zeroshot_pitch_base_allturns.json
python run/code/mmlu.py --model Qwen/Qwen3.5-9B --which full --out run/out/mmlu_full_base.json

# 5. Aggregate original metrics into run/results.json
python3 -I run/code/assemble_results.py
```

## License

Code and experiment scripts in this repository are released under the [MIT License](LICENSE). The PITCH benchmark dataset in `data/pitch/` is distributed under its original [MIT License](data/pitch/LICENSE) by the PITCH Benchmark Contributors.
