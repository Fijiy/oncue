#!/usr/bin/env python3
"""Generate Figure 1 (fig_ideal_bars.pdf) from verified evidence.json and run/results.json."""
from pathlib import Path
import json, shutil, subprocess

WORK = Path(__file__).resolve().parent
OUT_DIR = WORK
ROOT = WORK.parent

E = json.loads((WORK.parent / 'camera_ready/results/evidence.json').read_text())
R = json.loads((ROOT / 'run/results.json').read_text())
pub = R['published']
rp = pub['replay_28_configurations']

def local_row(label, key, kind):
    d_all = E[key]['all']
    return (label, d_all['ideal'], d_all['ideal_chat_ci95'], E[key]['folds_1_4']['ideal'], kind)

# Ordered top-to-bottom: 4 published rows above dashed divider, 6 5-fold CV rows below
rows = [
    ('Random turn', pub['random_turn']['ideal'], None, None, 'pub'),
    ('28 PITCH configs, pooled$^*$', rp['ideal'], rp['ideal_ci95'], None, 'pub'),
    ('Non-participant humans$^\\dagger$', pub['lay_humans_replay']['ideal'], None, None, 'pub'),
    ('Best PITCH configuration', pub['replay_best_configuration']['ideal'], None, None, 'pub'),
    local_row('Qwen3.5-9B, PITCH JSON', 'json', 'untuned'),
    local_row('Qwen3.5-9B, \\texttt{WAIT}/\\texttt{POST}', 'base', 'untuned'),
    local_row('Local relevance logistic', 'local', 'untuned'),
    local_row('Per-turn BCE (3-seed mean)', 'bce', 'ablation'),
    local_row('OnCue, seed 0 (initial)', 'fp_s0', 'ablation'),
    ('\\textbf{OnCue (3-seed mean)}', E['fp']['all']['ideal'], E['fp']['all']['ideal_chat_ci95'], E['fp']['folds_1_4']['ideal'], 'main'),
]

for label, val, ci, f14, kind in rows:
    ci_s = 'None' if ci is None else f'[{ci[0]:.1f}, {ci[1]:.1f}]'
    f14_s = '--' if f14 is None else f'{f14:.1f}'
    print(f'{label:38s}  Ideal={val:5.1f}  CI={ci_s:14s}  F1-4={f14_s:5s}  ({kind})')

n = len(rows)
bar_cmds = []
ytick_positions = []
ytick_labels = []
fill_map = {'pub': 'pubgray', 'untuned': 'untunedcol', 'ablation': 'ablcol', 'main': 'oncuecol'}

for idx, (label, val, ci, f14, kind) in enumerate(rows):
    y = (n - 1) - idx
    y_pos = y + (0.48 if idx < 4 else 0.0)
    ytick_positions.append(f'{y_pos:.3f}')
    ytick_labels.append(f'{{{label}}}')
    col = fill_map[kind]
    bar_cmds.append(
        f'\\fill[{col}, rounded corners=0.8pt] (axis cs:0,{y_pos - 0.34:.3f}) rectangle (axis cs:{val:.3f},{y_pos + 0.34:.3f});'
    )
    if ci is not None:
        lo, hi = ci
        bar_cmds.append(f'\\draw[black!82, line width=0.72pt] (axis cs:{lo:.3f},{y_pos:.3f}) -- (axis cs:{hi:.3f},{y_pos:.3f});')
        bar_cmds.append(f'\\draw[black!82, line width=0.72pt] (axis cs:{lo:.3f},{y_pos - 0.13:.3f}) -- (axis cs:{lo:.3f},{y_pos + 0.13:.3f});')
        bar_cmds.append(f'\\draw[black!82, line width=0.72pt] (axis cs:{hi:.3f},{y_pos - 0.13:.3f}) -- (axis cs:{hi:.3f},{y_pos + 0.13:.3f});')
        txt_x = hi + 0.9
    else:
        txt_x = val + 0.9
    val_str = f'\\textbf{{{val:.1f}}}' if kind == 'main' else f'{val:.1f}'
    bar_cmds.append(
        f'\\node[font=\\scriptsize, anchor=west, inner sep=1pt, text=black!88] at (axis cs:{txt_x:.3f},{y_pos:.3f}) {{{val_str}}};'
    )
    f14_txt = '--' if f14 is None else (f'\\textbf{{{f14:.1f}}}' if kind == 'main' else f'{f14:.1f}')
    bar_cmds.append(
        f'\\node[font=\\scriptsize, anchor=east, inner sep=1pt, text=black!78] at (axis cs:75.0,{y_pos:.3f}) {{{f14_txt}}};'
    )

y_top = (n - 1) + 0.48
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
  width=5.80cm,
  height=5.10cm,
  scale only axis=false,
  xmin=0, xmax=65,
  ymin=-0.65, ymax=<<YMAX>>,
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
\draw[black!28, densely dashed, line width=0.55pt] (axis cs:0,5.74) -- (axis cs:75.5,5.74);
\draw[black!18, line width=0.45pt] (axis cs:65.8,-0.55) -- (axis cs:65.8,<<YTOP>>);
\node[font=\tiny\itshape, text=black!50, anchor=east] at (axis cs:64.5,<<YPUB>>) {Published in PITCH};
\node[font=\tiny\itshape, text=black!55, anchor=east] at (axis cs:64.5,5.18) {This work (5-fold CV)};
\node[font=\tiny\bfseries, text=black!72, anchor=east] at (axis cs:75.0,<<YPUB>>) {F1--4};
<<BARS>>
\end{axis}
\end{tikzpicture}
\end{document}
"""
tex = (
    tex.replace('<<YTICKS>>', ','.join(ytick_positions))
    .replace('<<YTICKLABELS>>', ','.join(ytick_labels))
    .replace('<<BARS>>', '\n'.join(bar_cmds))
    .replace('<<YMAX>>', f'{y_top + 0.85:.3f}')
    .replace('<<YTOP>>', f'{y_top + 0.72:.3f}')
    .replace('<<YPUB>>', f'{y_top + 0.58:.3f}')
)

tex_path = WORK / 'fig_ideal_bars.tex'
tex_path.write_text(tex)
assert shutil.which('tectonic'), 'tectonic required'
subprocess.run(['tectonic', '-X', 'compile', str(tex_path), '--outdir', str(OUT_DIR)], check=True)
print('Wrote', OUT_DIR / 'fig_ideal_bars.pdf')
