# Reproducing the WSDM 2027 results

Run commands from the repository root. The original RTX 5090 runs live in [run/out](../run/out). The [saved](saved) directory adds the A100 runs, local baseline predictions and paired reply format flags. The follow-up scripts need no Colab account, Drive folder or private notebook.

## Offline replay

```sh
python3 -IB camera_ready/verify.py
```

This uses the Python standard library. It validates the split for each fit, recomputes stopping metrics from archived predictions and checks the main comparisons against the paper. Keep Python assertions enabled. The command regenerates the following outputs in [results](results).

| Output | What to look for |
|---|---|
| [folds.csv](results/folds.csv) | Primary sampled scores for all messages, folds 1–4 and each fold. All score columns are percentages. |
| [evidence.json](results/evidence.json) | Figures 1–3, matched seeds and paired intervals, participant endorsement, abstention and transfer. |
| [decision_scores.csv](results/decision_scores.csv) | Table 1 and individual seed results. Here the policy stops at the first score at or above the threshold. |
| [decisions.json](results/decisions.json) | Unrounded Table 1 values ordered as ideal, window, strict. |
| [thresholds.json](results/thresholds.json) | Calibration thresholds for the two trained objectives in outer fold order. See also [baseline thresholds](saved/baseline_thresholds.json). |

`fp` denotes the OnCue first-post objective and `bce` the per-turn classifier. The suffix `s0` denotes seed 0, likewise for 1 and 2. In the sampled results, `fp` and `bce` average all three seeds. In Table 1, `avg` denotes the three-seed greedy mean and `cal` denotes calibration on seed 0.

### Sampling and uncertainty

For each message, the conditional probability of posting at a turn is the sigmoid of the POST minus WAIT logit. Multiply that probability by the probability of waiting on every earlier turn. Sum these first-post probabilities over the desired turns. The remaining probability is silence. This gives exact expectations under the temperature-1 policy without Monte Carlo decoding. The untuned PITCH JSON run uses its archived tail cutoff of 0.005.

Anyone's Ideal Turn and Anyone's Window credit silence when at least one participant voted against surfacing the item. Strict Ideal Turn never credits silence. The [scorer notes](../tools/SCORER_CHECK.md) explain the inferred convention, the reconstruction of PITCH's pooled outcomes and the separate human denominator of 300 placements. External PITCH results are published references. Per-message model outputs for those references were unavailable.

Each of the five folds holds out seven complete conversations. Fold 0 informed recipe selection. Folds 1–4 contain 306 messages. For the paired interval we average each message's differences across the three fitted seed pairs, then resample conversations with replacement 2,000 times, retaining every message in each selected conversation. Seed variation is reported separately. The fit for seed 1 used an RTX 5090 for OnCue and an A100 for BCE.

## Refit the local baselines on CPU

The default replay uses saved decisions. This optional check recomputes TF-IDF, MiniLM cosine, a logistic model combining both similarities with log turn number, and untuned Qwen greedy and calibrated decisions. It compares all 1,920 decisions and the logistic probabilities against the archive. Only the pinned MiniLM files and Python dependencies need downloads. The chats stay local.

```sh
mkdir -p camera_ready/minilm
base=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -fsSL "$base/tokenizer.json" -o camera_ready/minilm/tokenizer.json
curl -fsSL "$base/onnx/model.onnx" -o camera_ready/minilm/model.onnx
uv run --no-project --python 3.12 --with numpy==2.3.5 --with scikit-learn==1.7.2 --with onnxruntime==1.23.2 --with tokenizers==0.22.1 python -IB camera_ready/replay.py camera_ready/minilm
```

Both similarity rules use the current and previous turn. Each TF-IDF vocabulary and IDF fit uses only training transcripts. The logistic model uses inner cross-validation within each outer training split. All calibrated rules maximize strict ideal hits, resolving ties toward the lower threshold. The fixed greedy threshold is 0.5.

## Optional GPU reruns

The original training commands are in the [root README](../README.md). The following jobs reproduce the additional fits. A fresh run writes to the ignored directory `camera_ready/rerun/` and refuses to overwrite a job directory. Use a Linux CUDA environment with Python 3.12 and BF16 support. The follow-up runs used an A100 40 GB, PyTorch 2.11.0 with CUDA 12.8, and the model revision below. Hardware and kernels can change training results.

```sh
python3 -m pip install -r requirements.txt huggingface-hub==2.4.0
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir camera_ready/model
python3 -IB camera_ready/train_folds.py all
python3 -IB camera_ready/evidence.py --rerun
python3 -IB camera_ready/decisions.py --rerun
```

Use a single job name instead of `all` to run one fold, for example `fp_s2_f0`. The two analysis commands read the new GPU fits alongside the original November outputs and saved local baselines. They write to `camera_ready/rerun/results/`. The training script uses the repository trainer directly, without Colab checkpoint management.

| Jobs, each with suffix `_f0` through `_f4` | Design |
|---|---|
| `bce_s1`, `fp_s2`, `bce_s2` | Complete the matched seed pairs using 28 training chats per fold. |
| `blind_s0`, `no_mass_s0` | Hide only the candidate while retaining QA, or set the auxiliary mass weight to zero. The original `CVblind` runs also removed QA. |
| `inner_fp_s0`, `inner_bce_s0` | Exclude outer fold f completely. Hold out fold (f + 1) modulo 5 for calibration. Train on the other 21 chats, including their 126 QA examples. Select the threshold on the seven validation chats and apply it to the original 28-chat model on f. |

## Direct answers

[qa_format.csv](saved/qa_format.csv) contains outcome flags for the 70 synthetic questions, two per chat. A text flag of 1 means the output was neither a bare WAIT nor a bare POST. The verifier counts text, truncations and shared responses. These flags cannot establish answer quality. The paper's exploratory AI assessment was separate from this mechanical check. Human ratings are unavailable.

To generate paired replies locally after fitting seed 2, run the following commands. They use greedy generation with an empty thinking prefill and a 256-token cap. The original 210-question format check used a different prompt prefix and a 160-token cap.

```sh
for f in 0 1 2 3 4; do
  python3 -IB camera_ready/answers.py "$f"
done
```

Each fold writes a blinded pair file and a separate assignment key in the ignored rerun directory. Keep the keys separate during assessment.
