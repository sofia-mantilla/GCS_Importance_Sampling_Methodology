"""Replace the x-axis label of Fig. 7 in the rendered PNG. A stopgap, deliberately.

Fig. 7's axis reads "Margin of the certified upper band above the true probability".
"True probability" is the phrase Reviewer 3 item 8 objected to in the main-text legend,
and it is not what the axis measures: the comparison is against the evaluation-sample
rate, which is what the caption says.

`make_safety_margin_figure.py` already has the corrected label, but it cannot be re-run.
It reads the 11,400 margins from /tmp/margins.npy, written by a stress-test run whose
context is gone, and that file is not in the repository. Recomputing the margins would
change two numbers the figure prints and the paper quotes: the median margin (+0.0119,
stable) and the closest approach (+0.0012, the smallest of 11,400 draws, which is not).
Rather than alter a reported result to correct a label, the label alone is replaced.

Nothing else in the image is touched. The replacement is rendered by matplotlib at the
same dpi, font and size as the original, so it is the same text the script would have
drawn. If /tmp/margins.npy is ever recovered, run `make_safety_margin_figure.py` instead
and delete this script.

Usage:  .venv/bin/python notebooks/relabel_fig7_axis.py
"""
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

FIG = Path(__file__).resolve().parent.parent / "figures" / "Fig_safety_margin.png"
NEW = "Margin of the certified upper band above the evaluation-sample rate"
DPI, FONTSIZE = 400, 9.5
WHITE = 250            # anything lighter than this counts as background


def last_text_block(dark):
    """Row range of the lowest band of ink: the x-axis label."""
    rows = np.flatnonzero(dark.any(axis=1))
    if rows.size == 0:
        raise SystemExit("no ink found in the image")
    breaks = np.flatnonzero(np.diff(rows) > 1)
    start = rows[breaks[-1] + 1] if breaks.size else rows[0]
    return int(start), int(rows[-1])


def render(text):
    """The replacement label, as matplotlib would have drawn it."""
    fig = plt.figure(figsize=(12, 1), dpi=DPI)
    fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=FONTSIZE, color="black")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, bbox_inches="tight", pad_inches=0, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    im = Image.open(FIG).convert("RGB")
    a = np.array(im)
    dark = a.min(axis=2) < WHITE

    r0, r1 = last_text_block(dark)
    cols = np.flatnonzero(dark[r0:r1 + 1].any(axis=0))
    c0, c1 = int(cols[0]), int(cols[-1])
    print(f"  old label: rows {r0}-{r1} ({r1 - r0 + 1} px tall), "
          f"columns {c0}-{c1} ({c1 - c0 + 1} px wide), centre x = {(c0 + c1) / 2:.0f}")

    new = render(NEW)
    print(f"  new label: {new.width} x {new.height} px")
    if abs(new.height - (r1 - r0 + 1)) > 4:
        raise SystemExit(f"height mismatch: {new.height} vs {r1 - r0 + 1}; "
                         "the original was not drawn at this dpi or font size")

    # erase the old label across the full width, then centre the new one on the same spot
    a[r0 - 2:r1 + 3, :, :] = 255
    cx, cy = (c0 + c1) / 2, (r0 + r1) / 2
    x = int(round(cx - new.width / 2))
    y = int(round(cy - new.height / 2))
    out = Image.fromarray(a)
    out.paste(new, (x, y))
    out.save(FIG)
    print(f"  pasted at ({x}, {y}); wrote {FIG}")


if __name__ == "__main__":
    main()
