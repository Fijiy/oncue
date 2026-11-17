#!/usr/bin/env python3
"""Generate Figure 1 (fig_ideal_bars.tex and fig_ideal_bars.pdf) from run/results.json.

Run from repository root:
    python3 -I figures/make_fig_ideal_bars.py
"""
import json
import os
import shutil
import subprocess

FIG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(FIG_DIR, ".."))
RESULTS_PATH = os.path.join(ROOT, "run", "results.json")

R = json.load(open(RESULTS_PATH, encoding="utf-8"))
S = R["sampled"]
pub = R["published"]


def ours(key):
    d = S[key]["paper_rows"]["anyones_ideal_turn"]
    return d["value"], d["ci95"]


rp = pub["replay_28_configurations"]

# Ordered top-to-bottom (y = 7 down to 0 in pgfplots)
rows = [
    ("Random turn", pub["random_turn"]["ideal"], None, "pub"),
    ("28 PITCH configs, pooled", rp["ideal"], rp["ideal_ci95"], "pub"),
    ("Non-participant humans$^\\dagger$", pub["lay_humans_replay"]["ideal"], None, "pub"),
    ("Best PITCH configuration", pub["replay_best_configuration"]["ideal"], None, "pub"),
    ("Qwen3.5-9B, untuned", *ours("untuned_pitch_prompt"), "untuned"),
    ("Per-turn classification", *ours("ablation_per_turn_classification_cv"), "ablation"),
    ("OnCue (second seed)", *ours("oncue_cv_seed1"), "ablation"),
    ("\\textbf{OnCue}", *ours("oncue_cv"), "main"),
]

# Print every plotted value for verification against ledger.md
for label, val, ci, kind in rows:
    print(f"{label:32s}  {val:5.1f}  ci={ci}  ({kind})")

n = len(rows)
bar_cmds = []
for idx, (label, val, ci, kind) in enumerate(rows):
    y = (n - 1) - idx
    # Add extra gap between Published group (top 4: y=7..4) and This work (bottom 4: y=3..0)
    y_pos = y + (0.45 if idx < 4 else 0.0)
    fill_map = {
        "pub": "pubgray",
        "untuned": "untunedcol",
        "ablation": "ablcol",
        "main": "oncuecol",
    }
    col = fill_map[kind]
    bar_cmds.append(
        f"\\fill[{col}, rounded corners=0.8pt] (axis cs:0,{y_pos - 0.34:.3f}) rectangle (axis cs:{val:.3f},{y_pos + 0.34:.3f});"
    )
    if ci:
        lo, hi = ci
        bar_cmds.append(
            f"\\draw[black!80, line width=0.75pt] (axis cs:{lo:.3f},{y_pos:.3f}) -- (axis cs:{hi:.3f},{y_pos:.3f});"
        )
        bar_cmds.append(
            f"\\draw[black!80, line width=0.75pt] (axis cs:{lo:.3f},{y_pos - 0.13:.3f}) -- (axis cs:{lo:.3f},{y_pos + 0.13:.3f});"
        )
        bar_cmds.append(
            f"\\draw[black!80, line width=0.75pt] (axis cs:{hi:.3f},{y_pos - 0.13:.3f}) -- (axis cs:{hi:.3f},{y_pos + 0.13:.3f});"
        )
        txt_x = hi + 1.0
    else:
        txt_x = val + 1.0
    val_str = f"\\textbf{{{val:.1f}}}" if kind == "main" else f"{val:.1f}"
    bar_cmds.append(
        f"\\node[font=\\scriptsize, anchor=west, inner sep=1pt, text=black!88] at (axis cs:{txt_x:.3f},{y_pos:.3f}) {{{val_str}}};"
    )

ytick_positions = []
ytick_labels = []
for idx, (label, _, _, _) in enumerate(rows):
    y = (n - 1) - idx
    y_pos = y + (0.45 if idx < 4 else 0.0)
    ytick_positions.append(f"{y_pos:.3f}")
    ytick_labels.append(f"{{{label}}}")

tex = r"""\documentclass[border=1.5pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{libertine}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{pubgray}{HTML}{9EA4B0}
\definecolor{untunedcol}{HTML}{DC7B5C}
\definecolor{ablcol}{HTML}{8AC49A}
\definecolor{oncuecol}{HTML}{1B7837}
\begin{document}
\footnotesize
\begin{tikzpicture}
\begin{axis}[
  width=6.0cm,
  height=4.7cm,
  scale only axis=false,
  xmin=0, xmax=62,
  ymin=-0.65, ymax=8.15,
  xlabel={Anyone's Ideal Turn (\% of messages)},
  xtick={0,10,20,30,40,50,60},
  ytick={<<YTICKS>>},
  yticklabels={<<YTICKLABELS>>},
  axis lines*=left,
  axis line style={black!60},
  tick style={black!55},
  xmajorgrids,
  grid style={black!9},
  xlabel style={font=\footnotesize, yshift=1pt},
  xticklabel style={font=\scriptsize},
  yticklabel style={font=\scriptsize, align=right},
  clip=false,
]
\draw[black!28, densely dashed, line width=0.55pt] (axis cs:0,3.725) -- (axis cs:60,3.725);
\node[font=\tiny\itshape, text=black!50, anchor=east] at (axis cs:60,7.92) {Published in PITCH};
\node[font=\tiny\itshape, text=black!55, anchor=east] at (axis cs:60,3.42) {This work};
<<BARS>>
\end{axis}
\end{tikzpicture}
\end{document}
"""
tex = (
    tex.replace("<<YTICKS>>", ",".join(ytick_positions))
    .replace("<<YTICKLABELS>>", ",".join(ytick_labels))
    .replace("<<BARS>>", "\n".join(bar_cmds))
)

tex_path = os.path.join(FIG_DIR, "fig_ideal_bars.tex")
with open(tex_path, "w", encoding="utf-8") as f:
    f.write(tex)
print("Wrote", tex_path)

if shutil.which("tectonic"):
    subprocess.run(["tectonic", "-X", "compile", tex_path, "--outdir", FIG_DIR], check=True)
    print("Wrote", os.path.join(FIG_DIR, "fig_ideal_bars.pdf"))
