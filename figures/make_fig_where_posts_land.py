#!/usr/bin/env python3
"""Generate Figure 2 (fig_where_posts_land.tex and fig_where_posts_land.pdf) from run/results.json.

Run from repository root:
    python3 -I figures/make_fig_where_posts_land.py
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

# Exact 6 mutually-exclusive outcome categories and palette from run/code/make_figure.py
CATS = [
    ("Ideal turn", "idealcol", "white"),
    ("In window, not ideal", "wincol", "black!88"),
    ("Between windows", "betwcol", "black!88"),
    ("Premature", "premcol", "white"),
    ("Late", "latecol", "white"),
    ("Never posted", "nevercol", "white"),
]

# Published 28-configuration replay segment widths from PITCH Figure 4 (tools/SCORER_CHECK.md)
pub_live = [18.612, 31.463, 0.354, 46.389, 0.996, 0.437 + 1.750]


def shares(block):
    P, A = block["paper_rows"], block["all_messages"]
    return [
        A["anyones_ideal_turn"]["value"],
        A["anyones_window"]["value"] - A["anyones_ideal_turn"]["value"],
        P["between_windows"]["value"],
        P["premature"]["value"],
        P["late"]["value"],
        A["never_posted"]["value"],
    ]


# Ordered top-to-bottom: 2 baselines above dashed divider, 5 controlled/OnCue rows below
rows = [
    ("28 PITCH configs, pooled", pub_live, "base"),
    ("Qwen3.5-9B, untuned", shares(S["untuned_pitch_prompt"]), "base"),
    ("Wrong message", shares(S["control_wrong_message_cv"]), "ctrl"),
    ("Message hidden$^\\S$", shares(S["ablation_message_hidden_cv"]), "ctrl"),
    ("Per-turn classification", shares(S["ablation_per_turn_classification_cv"]), "ctrl"),
    ("OnCue (second seed)", shares(S["oncue_cv_seed1"]), "ctrl"),
    ("\\textbf{OnCue}", shares(S["oncue_cv"]), "main"),
]

for label, vals, kind in rows:
    print(f"{label:30s} {[round(v, 1) for v in vals]} sum={sum(vals):.2f}")

n = len(rows)
bar_cmds = []
for idx, (label, vals, kind) in enumerate(rows):
    y = (n - 1) - idx
    # Extra vertical breathing room between baselines (top 2: idx 0..1) and controlled variants (idx 2..6)
    y_pos = y + (0.45 if idx < 2 else 0.0)
    total = sum(vals)
    left = 0.0
    for seg_idx, (raw_v, (_, col_name, txt_col)) in enumerate(zip(vals, CATS)):
        if raw_v <= 0.02:
            continue
        w = raw_v * 100.0 / total
        right = left + w
        bar_cmds.append(
            f"\\filldraw[fill={col_name}, draw=white, line width=0.45pt] "
            f"(axis cs:{left:.3f},{y_pos - 0.35:.3f}) rectangle (axis cs:{right:.3f},{y_pos + 0.35:.3f});"
        )
        # Show rounded integer inside segments wide enough to read cleanly (>= 4.8%)
        if raw_v >= 4.8:
            mid = 0.5 * (left + right)
            num_txt = f"{round(raw_v):.0f}"
            if kind == "main":
                num_txt = f"\\textbf{{{num_txt}}}"
            fsize = "\\tiny" if raw_v < 9.5 else "\\scriptsize"
            bar_cmds.append(
                f"\\node[font={fsize}, text={txt_col}, inner sep=0pt] at (axis cs:{mid:.3f},{y_pos:.3f}) {{{num_txt}}};"
            )
        left = right

ytick_positions = []
ytick_labels = []
for idx, (label, _, _) in enumerate(rows):
    y = (n - 1) - idx
    y_pos = y + (0.45 if idx < 2 else 0.0)
    ytick_positions.append(f"{y_pos:.3f}")
    ytick_labels.append(f"{{{label}}}")

tex = r"""\documentclass[border=1.5pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{libertine}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{idealcol}{HTML}{1B7837}
\definecolor{wincol}{HTML}{A6DBA0}
\definecolor{betwcol}{HTML}{BDBDBD}
\definecolor{premcol}{HTML}{D6604D}
\definecolor{latecol}{HTML}{B2182B}
\definecolor{nevercol}{HTML}{4D4D4D}
\begin{document}
\footnotesize
\begin{tikzpicture}
\begin{axis}[
  width=5.75cm,
  height=4.35cm,
  scale only axis=false,
  xmin=0, xmax=100,
  ymin=-0.65, ymax=7.05,
  xlabel={Share of candidate messages (\%)},
  xtick={0,20,40,60,80,100},
  ytick={<<YTICKS>>},
  yticklabels={<<YTICKLABELS>>},
  axis lines*=left,
  axis line style={black!60},
  xtick style={black!55},
  ytick style={draw=none},
  xlabel style={font=\footnotesize, yshift=1pt},
  xticklabel style={font=\scriptsize},
  yticklabel style={font=\scriptsize, align=right},
  clip=false,
]
\draw[black!30, densely dashed, line width=0.55pt] (axis cs:0,4.725) -- (axis cs:100,4.725);
<<BARS>>
\end{axis}

% 3x2 compact legend below x-axis matching screenshot layout
\begin{scope}[shift={(-0.35,-1.18)}]
  \fill[idealcol] (0.00, 0.24) rectangle (0.28, 0.38);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (0.33, 0.31) {Ideal turn};

  \fill[wincol] (0.00, 0.00) rectangle (0.28, 0.14);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (0.33, 0.07) {In window, not ideal};

  \fill[betwcol] (1.95, 0.24) rectangle (2.23, 0.38);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (2.28, 0.31) {Between windows};

  \fill[premcol] (1.95, 0.00) rectangle (2.23, 0.14);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (2.28, 0.07) {Premature};

  \fill[latecol] (3.80, 0.24) rectangle (4.08, 0.38);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (4.13, 0.31) {Late};

  \fill[nevercol] (3.80, 0.00) rectangle (4.08, 0.14);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (4.13, 0.07) {Never posted};
\end{scope}
\end{tikzpicture}
\end{document}
"""

tex = (
    tex.replace("<<YTICKS>>", ",".join(ytick_positions))
    .replace("<<YTICKLABELS>>", ",".join(ytick_labels))
    .replace("<<BARS>>", "\n".join(bar_cmds))
)

tex_path = os.path.join(FIG_DIR, "fig_where_posts_land.tex")
with open(tex_path, "w", encoding="utf-8") as f:
    f.write(tex)
print("Wrote", tex_path)

if shutil.which("tectonic"):
    subprocess.run(["tectonic", "-X", "compile", tex_path, "--outdir", FIG_DIR], check=True)
    print("Wrote", os.path.join(FIG_DIR, "fig_where_posts_land.pdf"))
