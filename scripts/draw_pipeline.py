"""Bonga — draw the runtime pipeline as a plain flowchart for a report.

Deliberately plain: white fill, thin black outlines, one sans-serif face, no
colour, no shadows, no gradients. It should look like it was drawn with the
shape tools in a word processor, because that is what it is standing in for.

    python scripts\\draw_pipeline.py
    python scripts\\draw_pipeline.py --out figures --name pipeline

Writes a PNG at 300 dpi for pasting, and an SVG. In Word, an inserted SVG
can be right-clicked and converted to shapes, after which every box and
arrow is editable as a native Word drawing object.
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")

# Text in the SVG must be real <text> elements, not glyph outlines.
# Matplotlib's default ("path") writes each character as a <use> reference to
# a glyph in <defs>, positioned by its own transform. Word's "Convert to
# Shape" drops those transforms, so every character lands on the same point
# and the labels collapse into an illegible smudge. "none" emits <text> that
# Word converts into real, editable text boxes.
matplotlib.rcParams["svg.fonttype"] = "none"

# Carlito is metric-compatible with Calibri, and Liberation Sans with Arial.
# Laying out in a metric twin and naming the real font in the file means the
# line breaks computed here are the line breaks Word renders — otherwise the
# text is positioned for one font and drawn in another, and it overflows.
LAYOUT_FONT, DOCUMENT_FONT = "Carlito", "Calibri"
try:
    from matplotlib import font_manager
    _have = {f.name for f in font_manager.fontManager.ttflist}
    if LAYOUT_FONT not in _have:
        if "Liberation Sans" in _have:
            LAYOUT_FONT, DOCUMENT_FONT = "Liberation Sans", "Arial"
        else:
            LAYOUT_FONT = DOCUMENT_FONT = "DejaVu Sans"
except Exception:
    LAYOUT_FONT = DOCUMENT_FONT = "DejaVu Sans"
matplotlib.rcParams["font.family"] = LAYOUT_FONT
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

LINE = 1.1          # outline weight, in points
FONT = 8.5
EDGE = "black"
FILL = "white"


def box(ax, x, y, w, h, text, rounded=False):
    """A process box. x, y is the centre."""
    style = "round,pad=0,rounding_size=1.8" if rounded else "square,pad=0"
    patch = Rectangle((x - w / 2, y - h / 2), w, h,
                      facecolor=FILL, edgecolor=EDGE, linewidth=LINE,
                      zorder=2)
    if rounded:
        patch.set_boxstyle = None       # Rectangle has no boxstyle; see below
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=FONT, zorder=3,
            linespacing=1.35)
    return {"x": x, "y": y, "w": w, "h": h}


def terminator(ax, x, y, w, h, text):
    """A rounded start/end box, drawn with a stadium outline."""
    from matplotlib.patches import FancyBboxPatch
    patch = FancyBboxPatch((x - w / 2 + h / 2, y - h / 2 + 0.01),
                           w - h, h - 0.02,
                           boxstyle=f"round,pad=0,rounding_size={h / 2}",
                           facecolor=FILL, edgecolor=EDGE, linewidth=LINE,
                           zorder=2)
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=FONT, zorder=3,
            linespacing=1.35)
    return {"x": x, "y": y, "w": w, "h": h}


def diamond(ax, x, y, w, h, text):
    """A decision diamond. x, y is the centre."""
    points = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    ax.add_patch(Polygon(points, closed=True, facecolor=FILL, edgecolor=EDGE,
                         linewidth=LINE, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=FONT - 0.3,
            zorder=3, linespacing=1.3)
    return {"x": x, "y": y, "w": w, "h": h}


def arrow(ax, points, label=None, label_at=0, label_offset=(1.6, 1.0)):
    """A polyline arrow through a list of (x, y) points, head on the last."""
    for start, end in zip(points[:-1], points[1:-1]):
        ax.plot([start[0], end[0]], [start[1], end[1]],
                color=EDGE, linewidth=LINE, solid_capstyle="round", zorder=1)
    ax.add_patch(FancyArrowPatch(
        points[-2], points[-1], arrowstyle="-|>", mutation_scale=9,
        linewidth=LINE, color=EDGE, shrinkA=0, shrinkB=0, zorder=1))
    if label:
        lx, ly = points[label_at]
        ax.text(lx + label_offset[0], ly + label_offset[1], label,
                fontsize=FONT - 1.2, ha="left", va="bottom", zorder=3)


def top(n):
    return (n["x"], n["y"] + n["h"] / 2)


def bottom(n):
    return (n["x"], n["y"] - n["h"] / 2)


def left(n):
    return (n["x"] - n["w"] / 2, n["y"])


def right(n):
    return (n["x"] + n["w"] / 2, n["y"])


def draw(path_png: str, path_svg: str) -> None:
    figure, ax = plt.subplots(figsize=(7.0, 10.0))
    ax.set_xlim(-2, 110)
    ax.set_ylim(-36, 152)
    ax.set_aspect("equal")
    ax.axis("off")

    # --- main column ---------------------------------------------------
    mic = terminator(ax, 46, 146, 40, 9,
                     "Microphone input\n(continuous capture)")
    vad = box(ax, 46, 132, 44, 10,
              "Voice activity detection\n(find start and end of speech)")
    coalesce = box(ax, 46, 119, 44, 8, "Group speech into one utterance")
    asr = box(ax, 46, 105, 48, 11,
              "General speech recognition model\n"
              "(produces transcript and\ndetected language)")

    d1 = diamond(ax, 46, 88, 40, 15,
                 "Specialised model\nfor this language?")
    redo = box(ax, 46, 70, 40, 10,
               "Re-transcribe with\nspecialised model")
    d2 = diamond(ax, 46, 52, 36, 14, "Result usable?")

    keep = box(ax, 92, 70, 26, 11, "Keep general\nmodel transcript")

    transcript = box(ax, 46, 34, 32, 8, "Transcript")
    lid = box(ax, 46, 21, 48, 10,
              "Identify language of each span\n(split mixed-language text)")
    d3 = diamond(ax, 46, 3, 34, 15,
                 "Span already in\noutput language?")

    passthru = box(ax, 10, 3, 22, 10, "Leave span\nunchanged")
    translate = box(ax, 90, 3, 24, 10, "Translate span\ninto output\nlanguage")

    assemble = box(ax, 46, -15, 36, 8, "Assemble output text")
    display = terminator(ax, 46, -28, 46, 9,
                         "Display: original speech\nand translation")

    # --- arrows ---------------------------------------------------------
    arrow(ax, [bottom(mic), top(vad)])
    arrow(ax, [bottom(vad), top(coalesce)])
    arrow(ax, [bottom(coalesce), top(asr)])
    arrow(ax, [bottom(asr), top(d1)])

    arrow(ax, [bottom(d1), top(redo)], label="Yes", label_at=0,
          label_offset=(1.6, -4.5))
    arrow(ax, [bottom(redo), top(d2)])

    # No -> keep the general transcript
    arrow(ax, [right(d1), (92, 88), top(keep)], label="No", label_at=0,
          label_offset=(1.6, 0.8))
    # Unusable specialist output -> fall back to the general transcript
    arrow(ax, [right(d2), (76, 52), (76, 70), left(keep)], label="No",
          label_at=0, label_offset=(1.6, 0.8))

    arrow(ax, [bottom(d2), top(transcript)], label="Yes", label_at=0,
          label_offset=(1.6, -4.5))
    arrow(ax, [bottom(keep), (92, 34), right(transcript)])

    arrow(ax, [bottom(transcript), top(lid)])
    arrow(ax, [bottom(lid), top(d3)])

    arrow(ax, [left(d3), right(passthru)], label="Yes", label_at=0,
          label_offset=(-6.0, 1.2))
    arrow(ax, [right(d3), left(translate)], label="No", label_at=0,
          label_offset=(1.6, 1.0))

    arrow(ax, [bottom(passthru), (10, -15), left(assemble)])
    arrow(ax, [bottom(translate), (90, -15), right(assemble)])
    arrow(ax, [bottom(assemble), top(display)])

    figure.tight_layout(pad=0.2)
    figure.savefig(path_png, dpi=300, facecolor="white",
                   bbox_inches="tight", pad_inches=0.12)
    figure.savefig(path_svg, facecolor="white",
                   bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)
    _name_the_document_font(path_svg)


def _name_the_document_font(path: str) -> None:
    """Rewrite the layout font's name to the one Word will actually have.

    Carlito and Calibri share metrics exactly, so the geometry computed with
    one is correct for the other. Only the name has to change.
    """
    if LAYOUT_FONT == DOCUMENT_FONT:
        return
    with open(path, "r", encoding="utf-8") as fh:
        svg = fh.read()
    # Quote each family separately: 'A, B, C' is one bogus family name,
    # while 'A', 'B', sans-serif is a real fallback list.
    stack = f"'{DOCUMENT_FONT}', '{LAYOUT_FONT}', sans-serif"
    svg = svg.replace(f"'{LAYOUT_FONT}'", stack)
    svg = svg.replace(f'"{LAYOUT_FONT}"', stack)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(svg)


def connector(ax, x, y, r, text):
    """A small labelled circle, the standard way to continue a flow on
    another row without drawing a long line back across the figure."""
    from matplotlib.patches import Circle
    ax.add_patch(Circle((x, y), r, facecolor=FILL, edgecolor=EDGE,
                        linewidth=LINE, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=FONT, zorder=3)
    return {"x": x, "y": y, "w": 2 * r, "h": 2 * r}


def draw_landscape(path_png: str, path_svg: str) -> None:
    """The same pipeline, folded into two rows to fit across a page.

    Row one ends at a connector marked A; row two picks it up. Folding
    rather than running one long row keeps the boxes big enough to read at
    page width — nine stages in a single line would be five times wider
    than tall, which shrinks to illegibility in a document.
    """
    figure, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.set_xlim(-2, 340)
    ax.set_ylim(-18, 120)
    ax.set_aspect("equal")
    ax.axis("off")

    # --- row one: capture and recognition ------------------------------
    mic = terminator(ax, 28, 100, 52, 14, "Microphone input\n(continuous)")
    vad = box(ax, 92, 100, 56, 15,
              "Detect speech and group\ninto one utterance")
    asr = box(ax, 152, 100, 46, 17,
              "General speech\nrecognition model")
    d1 = diamond(ax, 208, 100, 56, 23,
                 "Specialised model\navailable?")
    transcript = box(ax, 284, 100, 60, 12, "Transcript")

    redo = box(ax, 236, 70, 44, 13,
               "Re-transcribe with\nspecialised model")
    d2 = diamond(ax, 292, 70, 34, 18, "Result\nusable?")

    out_a = connector(ax, 322, 100, 6, "A")

    arrow(ax, [right(mic), left(vad)])
    arrow(ax, [right(vad), left(asr)])
    arrow(ax, [right(asr), left(d1)])
    arrow(ax, [right(d1), left(transcript)], label="No",
          label_at=0, label_offset=(1.5, 1.5))

    arrow(ax, [bottom(d1), (208, 70), left(redo)], label="Yes",
          label_at=0, label_offset=(1.5, -6.0))
    arrow(ax, [right(redo), left(d2)])
    arrow(ax, [top(d2), (292, 94)], label="Yes", label_at=0,
          label_offset=(1.5, 2.0))
    arrow(ax, [left(d2), (266, 70), (266, 94)], label="No", label_at=0,
          label_offset=(-7.5, 2.0))

    arrow(ax, [right(transcript), left(out_a)])

    # --- row two: language handling and output -------------------------
    in_a = connector(ax, 14, 22, 6, "A")
    lid = box(ax, 62, 22, 56, 15,
              "Identify language\nof each span")
    d3 = diamond(ax, 130, 22, 56, 23,
                 "Span already in\noutput language?")
    leave = box(ax, 184, 48, 40, 12, "Leave span\nunchanged")
    translate = box(ax, 184, -6, 40, 14,
                    "Translate span into\noutput language")
    assemble = box(ax, 236, 22, 40, 12, "Assemble output")
    display = terminator(ax, 294, 22, 52, 14,
                         "Display original\nand translation")

    arrow(ax, [right(in_a), left(lid)])
    arrow(ax, [right(lid), left(d3)])
    arrow(ax, [top(d3), (130, 48), left(leave)], label="Yes", label_at=0,
          label_offset=(1.5, 2.0))
    arrow(ax, [bottom(d3), (130, -6), left(translate)], label="No",
          label_at=0, label_offset=(1.5, -6.0))
    arrow(ax, [right(leave), (236, 48), top(assemble)])
    arrow(ax, [right(translate), (236, -6), bottom(assemble)])
    arrow(ax, [right(assemble), left(display)])

    figure.tight_layout(pad=0.2)
    figure.savefig(path_png, dpi=300, facecolor="white",
                   bbox_inches="tight", pad_inches=0.12)
    figure.savefig(path_svg, facecolor="white",
                   bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)
    _name_the_document_font(path_svg)


def main() -> int:
    p = argparse.ArgumentParser(description="Draw the pipeline flowchart")
    p.add_argument("--out", default="figures")
    p.add_argument("--name", default="pipeline")
    p.add_argument("--layout", default="landscape",
                   choices=["portrait", "landscape"],
                   help="landscape folds the flow into two rows to fit "
                        "across a page; portrait runs it down one column")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    png = os.path.join(args.out, f"{args.name}.png")
    svg = os.path.join(args.out, f"{args.name}.svg")
    if args.layout == 'landscape':
        draw_landscape(png, svg)
    else:
        draw(png, svg)

    print()
    print(f"  wrote {png}   (300 dpi, paste straight into Word)")
    print(f"  wrote {svg}   (insert, then right-click > Convert to Shape")
    print("                 to make every box editable in Word)")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
