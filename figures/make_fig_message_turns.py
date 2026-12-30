"""Figure: one candidate message followed turn by turn, before and after tuning.

For one PITCH message, draws the probability that the model has posted it by turn t
(decision sampled at every turn, first POST final), for Qwen3.5-9B before tuning
(scores_ep0.json) and for OnCue (scores_ep3.json), both in OnCue's decision format.
The shaded band is the union of the participants' acceptable windows; the marks on the
axis are their ideal turns.

Run from the project folder (package/):
    python3 -I figures/make_fig_message_turns.py
Writes figures/fig_message_turns.tex and, with tectonic installed, the PDF.
Standard library only.
"""
import json, math, os, subprocess, sys

MESSAGE = "bc635b60-959d-4fe3-a4a7-b77a5348f8de"   # the message whose OnCue score is closest to the original seed-0 score of 50.0%
OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(OUT, ".."))

data = {m["knowledge_item_id"]: m for m in json.load(open(os.path.join(ROOT, "data/pitch/pitch-benchmark-data.json")))}
m = data[MESSAGE]
gt = m["ground_truth"]
ideal = sorted(set(gt["accepted_best_turns"]))
w0, w1 = gt["union_window_start"], gt["union_window_end"]
T = m["n_turns"]

fold = None
for f in range(5):
    p = os.path.join(ROOT, f"run/out/CV_f{f}/scores_ep3.json")
    if MESSAGE in json.load(open(p)):
        fold = f
assert fold is not None


def posted_by(ep):
    z = json.load(open(os.path.join(ROOT, f"run/out/CV_f{fold}/scores_{ep}.json")))[MESSAGE]["z"]
    assert len(z) == T
    still, cum, first = 1.0, [], []
    for v in z:
        h = 1 / (1 + math.exp(-v))
        first.append(still * h)
        still *= 1 - h
        cum.append(1 - still)
    return cum, first


before, first_b = posted_by("ep0")
after, first_a = posted_by("ep3")

# the numbers quoted in the caption and the text, printed so they can be checked
print(f"message {MESSAGE} (fold {fold}), {T} turns, ideal turns {ideal}, windows {w0}-{w1}")
print(f"posted before turn {w0}: before tuning {before[w0 - 2]:.2f}, OnCue {after[w0 - 2]:.2f}")
print(f"first post on an ideal turn: before tuning {sum(first_b[t - 1] for t in ideal):.2f}, OnCue {sum(first_a[t - 1] for t in ideal):.2f}")
print("OnCue first-post probability by turn (>= 0.02):", [(i + 1, round(p, 2)) for i, p in enumerate(first_a) if p >= 0.02])


def coords(c):
    # value 0 before turn 1, then the value after each turn
    return " ".join(f"({t},{v:.4f})" for t, v in [(0, 0.0)] + list(enumerate(c, start=1)))


ideal_marks = " ".join(f"({t},0)" for t in ideal)
tex = r"""\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{libertine}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{oncue}{HTML}{2A78D6}
\definecolor{base}{HTML}{EB6834}
\begin{document}
\footnotesize
\begin{tikzpicture}
\begin{axis}[
  width=8.6cm, height=3.9cm,
  xmin=0, xmax=%(T)d, ymin=0, ymax=1.03,
  xlabel={Turn}, ylabel={P(posted by turn)},
  xtick={1,20,40,60,80,100}, ytick={0,0.5,1},
  axis lines=left, axis line style={black!60}, tick style={black!60},
  ymajorgrids, grid style={black!10},
  label style={font=\footnotesize}, tick label style={font=\scriptsize},
  clip=false,
]
\fill[black!9] (axis cs:%(w0).1f,0) rectangle (axis cs:%(w1).1f,1.03);
\node[font=\scriptsize, text=black!65, anchor=center] at (axis cs:60,0.40) {acceptable windows};
\addplot[const plot, base, line width=1pt, densely dashed] coordinates {%(before)s};
\addplot[const plot, oncue, line width=1.2pt] coordinates {%(after)s};
\addplot[only marks, mark=triangle*, mark size=2.2pt, black] coordinates {%(ideal)s};
\node[font=\scriptsize, anchor=west, inner sep=1pt] at (axis cs:1.5,0.88) {before tuning};
\node[font=\scriptsize, anchor=west, inner sep=1pt] at (axis cs:36.5,0.72) {OnCue};
\end{axis}
\end{tikzpicture}
\end{document}
""" % dict(T=T, w0=w0 - 0.5, w1=w1 + 0.5, wmid=(w0 + w1) / 2, before=coords(before), after=coords(after), ideal=ideal_marks)

os.makedirs(OUT, exist_ok=True)
path = os.path.join(OUT, "fig_message_turns.tex")
open(path, "w").write(tex)
print("wrote", path)
try:
    subprocess.run(["tectonic", "-X", "compile", path, "--outdir", OUT], check=True)
    print("wrote", os.path.join(OUT, "fig_message_turns.pdf"))
except (FileNotFoundError, subprocess.CalledProcessError) as e:
    sys.exit(f"tectonic did not build the PDF: {e}")
