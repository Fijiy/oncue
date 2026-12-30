#!/usr/bin/env python3
"""Generate Figure 2 (fig_where_posts_land.pdf) from verified evidence.json."""
from pathlib import Path
import json, shutil, subprocess

WORK = Path(__file__).resolve().parent
OUT_DIR = WORK

E = json.loads((WORK.parent / 'camera_ready/results/evidence.json').read_text())

CATS = [
    ('Strict ideal turn', 'idealcol', 'white'),
    ('In window, not ideal', 'wincol', 'black!88'),
    ('Between windows', 'betwcol', 'black!88'),
    ('Premature', 'premcol', 'white'),
    ('Late', 'latecol', 'white'),
    ('Never posted', 'nevercol', 'white'),
]
KEYS6 = ('strict', 'win_nonideal', 'between', 'premature', 'late', 'never')

def row_data(label, block, kind):
    vals = [block[k] for k in KEYS6]
    assert abs(sum(vals) - 100.0) < 0.01, (label, sum(vals))
    return (label, vals, block['window'], kind)

rows = [
    row_data('28 PITCH configs, pooled$^\\ddagger$', E['published_6cat'], 'base'),
    row_data('Qwen3.5-9B, PITCH JSON', E['json']['all'], 'base'),
    row_data('Qwen3.5-9B, \\texttt{WAIT}/\\texttt{POST}', E['base']['all'], 'base'),
    row_data('Local relevance logistic', E['local']['all'], 'base'),
    row_data('Wrong message (seed 0)', E['wrong_s0']['all'], 'ctrl'),
    row_data('Message hidden, QA kept (s0)', E['blind_s0']['all'], 'ctrl'),
    row_data('Per-turn BCE (3-seed mean)', E['bce']['all'], 'ctrl'),
    row_data('OnCue, no mass term (s0)', E['no_mass_s0']['all'], 'ctrl'),
    row_data('OnCue, seed 0 (initial)', E['fp_s0']['all'], 'ctrl'),
    row_data('\\textbf{OnCue (3-seed mean)}', E['fp']['all'], 'main'),
]

for label, vals, win, kind in rows:
    print(f'{label:34s} {[round(v, 1) for v in vals]} sum={sum(vals):.4f}  Win={win:5.1f}')

n = len(rows)
bar_cmds = []
ytick_positions = []
ytick_labels = []

for idx, (label, vals, win, kind) in enumerate(rows):
    y = (n - 1) - idx
    y_pos = y + (0.48 if idx < 4 else 0.0)
    ytick_positions.append(f'{y_pos:.3f}')
    ytick_labels.append(f'{{{label}}}')
    total = sum(vals)
    left = 0.0
    for raw_v, (_, col_name, txt_col) in zip(vals, CATS):
        if raw_v <= 0.02:
            continue
        w = raw_v * 100.0 / total
        right = left + w
        bar_cmds.append(
            f'\\filldraw[fill={col_name}, draw=white, line width=0.45pt] '
            f'(axis cs:{left:.3f},{y_pos - 0.35:.3f}) rectangle (axis cs:{right:.3f},{y_pos + 0.35:.3f});'
        )
        if raw_v >= 4.6:
            mid = 0.5 * (left + right)
            num_txt = f'{round(raw_v):.0f}'
            if kind == 'main':
                num_txt = f'\\textbf{{{num_txt}}}'
            fsize = '\\tiny' if raw_v < 9.5 else '\\scriptsize'
            bar_cmds.append(
                f'\\node[font={fsize}, text={txt_col}, inner sep=0pt] at (axis cs:{mid:.3f},{y_pos:.3f}) {{{num_txt}}};'
            )
        left = right
    win_txt = f'\\textbf{{{win:.1f}}}' if kind == 'main' else f'{win:.1f}'
    bar_cmds.append(
        f'\\node[font=\\scriptsize, anchor=east, inner sep=1pt, text=black!80] at (axis cs:117.5,{y_pos:.3f}) {{{win_txt}}};'
    )

y_top = (n - 1) + 0.48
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
  width=5.50cm,
  height=5.05cm,
  scale only axis=false,
  xmin=0, xmax=100,
  ymin=-0.65, ymax=<<YMAX>>,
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
\draw[black!30, densely dashed, line width=0.55pt] (axis cs:0,5.74) -- (axis cs:118,5.74);
\draw[black!18, line width=0.45pt] (axis cs:102.5,-0.55) -- (axis cs:102.5,<<YTOP>>);
\node[font=\tiny\bfseries, text=black!72, anchor=east] at (axis cs:117.5,<<YPUB>>) {Win.};
<<BARS>>
\end{axis}

% 3x2 compact legend below x-axis matching submitted figure layout
\begin{scope}[shift={(-0.55,-1.18)}]
  \fill[idealcol] (0.00, 0.24) rectangle (0.28, 0.38);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (0.33, 0.31) {Strict ideal turn};

  \fill[wincol] (0.00, 0.00) rectangle (0.28, 0.14);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (0.33, 0.07) {In window, not ideal};

  \fill[betwcol] (1.98, 0.24) rectangle (2.26, 0.38);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (2.31, 0.31) {Between windows};

  \fill[premcol] (1.98, 0.00) rectangle (2.26, 0.14);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (2.31, 0.07) {Premature};

  \fill[latecol] (3.85, 0.24) rectangle (4.13, 0.38);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (4.18, 0.31) {Late};

  \fill[nevercol] (3.85, 0.00) rectangle (4.13, 0.14);
  \node[font=\tiny, anchor=west, inner sep=1pt, text=black!88] at (4.18, 0.07) {Never posted};
\end{scope}
\end{tikzpicture}
\end{document}
"""
tex = (
    tex.replace('<<YTICKS>>', ','.join(ytick_positions))
    .replace('<<YTICKLABELS>>', ','.join(ytick_labels))
    .replace('<<BARS>>', '\n'.join(bar_cmds))
    .replace('<<YMAX>>', f'{y_top + 0.90:.3f}')
    .replace('<<YTOP>>', f'{y_top + 0.76:.3f}')
    .replace('<<YPUB>>', f'{y_top + 0.64:.3f}')
)

tex_path = WORK / 'fig_where_posts_land.tex'
tex_path.write_text(tex)
assert shutil.which('tectonic'), 'tectonic required'
subprocess.run(['tectonic', '-X', 'compile', str(tex_path), '--outdir', str(OUT_DIR)], check=True)
print('Wrote', OUT_DIR / 'fig_where_posts_land.pdf')
