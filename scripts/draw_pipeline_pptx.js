/**
 * Bonga — the runtime pipeline as native Office shapes.
 *
 * Word's "Convert to Shape" on an SVG is lossy. This skips the conversion
 * entirely: every box, diamond and arrow here is already a PowerPoint shape,
 * so selecting all of them and pasting into Word gives native Word drawing
 * objects with real, editable text.
 *
 *   node scripts/draw_pipeline_pptx.js figures/pipeline.pptx
 *
 * Then: open it, Ctrl+A, Ctrl+C, and paste into Word.
 */

const pptxgen = require("pptxgenjs");

// Diagram units, matching scripts/draw_pipeline.py so the two stay in step.
const X0 = -2, X1 = 340, Y0 = -18, Y1 = 120;
const MARGIN = 0.2;                       // inches
const SCALE = 9.6 / (X1 - X0);            // inches per diagram unit
const SLIDE_W = 10;
const SLIDE_H = (Y1 - Y0) * SCALE + 2 * MARGIN;

const EDGE = "000000";
const FILL = "FFFFFF";
const FONT = "Calibri";
const LINE_W = 1;

const ix = (x) => (x - X0) * SCALE + MARGIN;        // diagram x -> inches
const iy = (y) => (Y1 - y) * SCALE + MARGIN;        // diagram y -> inches (flipped)
const iw = (w) => w * SCALE;

let slide;
let S;            // pres.ShapeType — it lives on the instance, not the module

/** A box, diamond, stadium or circle, with its label inside it. */
function node(kind, cx, cy, w, h, text, fontSize = 9) {
    const shapes = {
        rect: "rect", round: "roundRect", diamond: "diamond", circle: "ellipse",
    };
    slide.addText(text, {
        shape: S[shapes[kind]],
        x: ix(cx) - iw(w) / 2,
        y: iy(cy) - iw(h) / 2,
        w: iw(w),
        h: iw(h),
        fill: { color: FILL },
        line: { color: EDGE, width: LINE_W },
        align: "center",
        valign: "middle",
        fontFace: FONT,
        fontSize,
        color: EDGE,
        margin: 0,
        isTextBox: false,
        ...(kind === "round" ? { rectRadius: 0.45 } : {}),
    });
    return { x: cx, y: cy, w, h };
}

const top = (n) => [n.x, n.y + n.h / 2];
const bottom = (n) => [n.x, n.y - n.h / 2];
const left = (n) => [n.x - n.w / 2, n.y];
const right = (n) => [n.x + n.w / 2, n.y];

/** One straight segment; the head is drawn only on the last one. */
function segment([x1, y1], [x2, y2], head) {
    const ax1 = ix(x1), ay1 = iy(y1), ax2 = ix(x2), ay2 = iy(y2);
    const line = { color: EDGE, width: LINE_W };
    if (head) line.endArrowType = "triangle";
    slide.addShape(S.line, {
        x: Math.min(ax1, ax2),
        y: Math.min(ay1, ay2),
        w: Math.abs(ax2 - ax1),
        h: Math.abs(ay2 - ay1),
        // A line fills its bounding box from top-left to bottom-right unless
        // flipped, so the flips are what point the arrowhead the right way.
        flipH: ax2 < ax1,
        flipV: ay2 < ay1,
        line,
    });
}

/** A polyline arrow through a list of diagram points. */
function arrow(points) {
    for (let i = 0; i < points.length - 1; i++) {
        segment(points[i], points[i + 1], i === points.length - 2);
    }
}

/** A small free-standing Yes/No label. */
function tag(text, cx, cy) {
    const w = 0.34, h = 0.17;
    slide.addText(text, {
        x: ix(cx) - w / 2,
        y: iy(cy) - h / 2,
        w, h,
        align: "center",
        valign: "middle",
        fontFace: FONT,
        fontSize: 8,
        color: EDGE,
        margin: 0,
        isTextBox: true,
    });
}

function build(outfile) {
    const pres = new pptxgen();
    pres.defineLayout({ name: "FIGURE", width: SLIDE_W, height: SLIDE_H });
    pres.layout = "FIGURE";
    S = pres.ShapeType;
    slide = pres.addSlide();

    // --- row one: capture and recognition ---------------------------
    const mic = node("round", 28, 100, 52, 14, "Microphone input\n(continuous)");
    const vad = node("rect", 92, 100, 56, 15,
        "Detect speech and group\ninto one utterance");
    const asr = node("rect", 152, 100, 46, 17,
        "General speech\nrecognition model");
    const d1 = node("diamond", 208, 100, 56, 23,
        "Specialised model\navailable?", 8);
    const transcript = node("rect", 284, 100, 60, 12, "Transcript");
    const redo = node("rect", 236, 70, 44, 13,
        "Re-transcribe with\nspecialised model");
    const d2 = node("diamond", 292, 70, 34, 18, "Result\nusable?", 8);
    const outA = node("circle", 322, 100, 12, 12, "A");

    arrow([right(mic), left(vad)]);
    arrow([right(vad), left(asr)]);
    arrow([right(asr), left(d1)]);
    arrow([right(d1), left(transcript)]);
    tag("No", 245, 103);
    arrow([bottom(d1), [208, 70], left(redo)]);
    tag("Yes", 212, 83);
    arrow([right(redo), left(d2)]);
    arrow([top(d2), [292, 94]]);
    tag("Yes", 297, 86);
    arrow([left(d2), [266, 70], [266, 94]]);
    tag("No", 269, 76);
    arrow([right(transcript), left(outA)]);

    // --- row two: language handling and output ----------------------
    const inA = node("circle", 14, 22, 12, 12, "A");
    const lid = node("rect", 62, 22, 56, 15,
        "Identify language\nof each span");
    const d3 = node("diamond", 130, 22, 56, 23,
        "Span already in\noutput language?", 8);
    const leave = node("rect", 184, 48, 40, 12, "Leave span\nunchanged");
    const translate = node("rect", 184, -6, 40, 14,
        "Translate span into\noutput language");
    const assemble = node("rect", 236, 22, 40, 12, "Assemble output");
    const display = node("round", 294, 22, 52, 14,
        "Display original\nand translation");

    arrow([right(inA), left(lid)]);
    arrow([right(lid), left(d3)]);
    arrow([top(d3), [130, 48], left(leave)]);
    tag("Yes", 135, 38);
    arrow([bottom(d3), [130, -6], left(translate)]);
    tag("No", 135, 5);
    arrow([right(leave), [236, 48], top(assemble)]);
    arrow([right(translate), [236, -6], bottom(assemble)]);
    arrow([right(assemble), left(display)]);

    return pres.writeFile({ fileName: outfile });
}

const outfile = process.argv[2] || "figures/pipeline.pptx";
build(outfile).then(() => {
    console.log(`  wrote ${outfile}`);
    console.log("  Open it, Ctrl+A, Ctrl+C, then paste into Word.");
    console.log("  Every box and arrow arrives as a native Word shape.");
});
