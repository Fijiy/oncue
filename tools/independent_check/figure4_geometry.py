"""Read the bar widths of Figure 4 ("Where predictions land") out of the PITCH paper PDF.

Run: python3 -I figure4_geometry.py <pitch_2610.25896.pdf> [--out FILE.json]
Standard library only (zlib and re). The PDF is only read as bytes; nothing in it is executed.

Why: the download has no model predictions, so the model rows of Table 3 cannot be recomputed.
But Figure 4 is a vector drawing: one stacked bar per task setup, seven segments per bar, drawn
on an axis that runs from 0% to 100% "share of predictions". The segment edges are stored with
six decimals, so each share can be read back to about 0.001 points. That is enough to tell which
denominator and which treatment of "never posted" give the published Table 3 numbers.

Legend of Figure 4, in drawing order:
  Anyone's Ideal Turn | Anyone's Acceptable Window (not ideal) | Declined (participant agreed) |
  Between Acceptable Windows | Premature | Overdue | Missed Entirely
"""
import argparse
import json
import os
import re
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = r"(-?\d+(?:\.\d+)?)"
TOKEN = re.compile(
    NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s+rg"                       # 1-3 fill colour, RGB
    r"|" + NUM + r"\s+g(?![a-zA-Z])"                                    # 4 fill colour, grey
    r"|" + NUM + r"\s+" + NUM + r"\s+m\s+" + NUM + r"\s+" + NUM + r"\s+l\s+" + NUM + r"\s+" + NUM
    + r"\s+l\s+" + NUM + r"\s+" + NUM + r"\s+l\s+h\s+f"                 # 5-12 filled four-corner path
    r"|\[((?:[^\]\\]|\\.)*)\]\s*TJ", re.S)                              # 13 text


def text_of(array_body):
    parts = re.findall(r"\(((?:[^()\\]|\\.)*)\)", array_body, re.S)
    s = "".join(parts).replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
    # every glyph is stored as a pair whose first byte prints as a blank
    if len(s) % 2 == 0 and all(c in " \x00" for c in s[0::2]):
        s = s[1::2]
    return s.strip()


def figure_stream(pdf_bytes):
    for m in re.finditer(rb"stream\r?\n", pdf_bytes):
        start = m.end()
        end = pdf_bytes.find(b"endstream", start)
        try:
            data = zlib.decompress(pdf_bytes[start:end])
        except Exception:
            continue
        text = data.decode("latin-1")
        labels = [text_of(t.group(13)) for t in TOKEN.finditer(text) if t.group(13) is not None]
        if "Missed Entirely" in labels and "Premature" in labels:
            return text
    raise SystemExit("Figure 4 drawing not found in this PDF")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--out", default=os.path.join(HERE, "figure4_geometry.json"))
    args = ap.parse_args()
    with open(args.pdf, "rb") as f:
        text = figure_stream(f.read())

    colour = None
    rects, ticks, legend, pending_swatch, row_names = [], {}, {}, None, []
    for t in TOKEN.finditer(text):
        if t.group(1) is not None:
            colour = tuple(round(float(t.group(i)), 3) for i in (1, 2, 3))
        elif t.group(4) is not None:
            colour = (round(float(t.group(4)), 3),) * 3
        elif t.group(5) is not None:
            xs = [float(t.group(i)) for i in (5, 7, 9, 11)]
            ys = [float(t.group(i)) for i in (6, 8, 10, 12)]
            rect = (colour, min(xs), max(xs), min(ys), max(ys))
            height = rect[4] - rect[3]
            if abs(height - 4.9) < 0.01:          # a legend swatch; its label is the next text
                pending_swatch = colour
            else:
                rects.append(rect)
        else:
            label = text_of(t.group(13))
            if pending_swatch is not None:
                legend[pending_swatch] = label
                pending_swatch = None
            elif re.fullmatch(r"\d+%", label):
                ticks.setdefault(label, t.start())
            elif label.startswith("("):
                row_names.append(label)

    # the plot area is the big white rectangle; bars are the rectangles about 29.8 high
    bars = [r for r in rects if abs((r[4] - r[3]) - 29.8168) < 0.01]
    x0 = min(r[1] for r in bars)
    x100 = max(r[2] for r in bars)
    rows = {}
    for r in bars:
        rows.setdefault(round(r[4], 3), []).append(r)
    names = ["(A) turn-by-turn replay", "(B) replay with five-turn lookahead", "(C) selection from the full transcript"]
    published = {  # Table 3 (ideal, window) and Section 5 (premature, late) of the paper
        names[0]: {"ideal": 19.0, "window": 50.5, "premature": 46.4, "late": 1.0},
        names[1]: {"ideal": 22.4, "window": 52.2},
        names[2]: {"ideal": 57.8, "window": 92.7},
    }
    out = {"axis": {"x_at_0_percent": x0, "x_at_100_percent": x100}, "legend": {str(k): v for k, v in legend.items()}, "rows": {}}
    for name, y in zip(names, sorted(rows, reverse=True)):    # top bar first
        seg = {}
        for colour_, xa, xb, _, _ in sorted(rows[y], key=lambda r: (r[1], r[2])):
            seg[legend[colour_]] = seg.get(legend[colour_], 0.0) + 100 * (xb - xa) / (x100 - x0)
        ideal = seg["Anyone's Ideal Turn"]
        window = ideal + seg["Anyone's Acceptable Window (not ideal)"]
        declined = seg["Declined (participant agreed)"]
        missed = seg["Missed Entirely"]
        posted = 100 - declined - missed
        readings = {
            "A. hit / all predictions (never posting is a miss)": (ideal, window),
            "B. hit / posted predictions (never posting dropped)": (100 * ideal / posted, 100 * window / posted),
            "C. (hit + declined with a participant agreeing) / all predictions": (ideal + declined, window + declined),
            "D. hit / (all - declined with a participant agreeing)": (100 * ideal / (100 - declined), 100 * window / (100 - declined)),
            "E. hit / (all - missed entirely)": (100 * ideal / (100 - missed), 100 * window / (100 - missed)),
        }
        pub = published[name]
        table = {}
        for label, (i, w) in readings.items():
            table[label] = {"ideal": round(i, 3), "window": round(w, 3),
                            "ideal_matches": round(i, 1) == pub["ideal"], "window_matches": round(w, 1) == pub["window"]}
        row = {"segments_pct_of_all_predictions": {k: round(v, 4) for k, v in seg.items()},
               "sum_of_segments": round(sum(seg.values()), 4), "never_posted_pct": round(declined + missed, 4),
               "published": pub, "readings": table}
        if "premature" in pub:
            row["premature_and_late"] = {
                "premature / all predictions": round(seg["Premature"], 3), "premature / posted": round(100 * seg["Premature"] / posted, 3),
                "late / all predictions": round(seg["Overdue"], 3), "late / posted": round(100 * seg["Overdue"] / posted, 3)}
        out["rows"][name] = row

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
