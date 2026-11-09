/**
 * Bonga — build the state-of-play document for the group.
 *
 *   node scripts/build_status_doc.js [outputPath]
 *
 * Regenerate this rather than editing the .docx by hand: every number in
 * it came from a script in this repository, and a figure typed into Word
 * is a figure nobody can trace back to the run that produced it.
 */

const fs = require("fs");
const path = require("path");
const {
  AlignmentType, Document, Footer, HeadingLevel, ImageRun, LevelFormat,
  Packer, PageBreak, PageOrientation, Paragraph, ShadingType, Table,
  TableCell, TableRow, TextRun, WidthType,
} = require("docx");

const OUT = process.argv[2] || "Bonga_status_Nov2026.docx";
const FIGURES = process.argv[3] || "figures";
const PAGE = { width: 12240, height: 15840 };      // US Letter, DXA
const TEXT_WIDTH = 12240 - 1440 - 1440;

function p(text, opts = {}) {
  return new Paragraph({
    spacing: { after: opts.after === undefined ? 120 : opts.after },
    alignment: opts.align,
    children: [new TextRun({
      text,
      bold: opts.bold,
      italics: opts.italics,
      size: opts.size || 22,
      color: opts.color,
    })],
  });
}

function runs(parts, after = 120) {
  return new Paragraph({
    spacing: { after },
    children: parts.map((part) => new TextRun({
      text: part.t, bold: part.b, italics: part.i, size: 22,
      font: part.mono ? "Consolas" : undefined,
    })),
  });
}

function h(text, level) {
  return new Paragraph({
    heading: level,
    spacing: { before: 280, after: 140 },
    children: [new TextRun({ text, bold: true })],
  });
}

/** Tables need a width on the table AND on every cell, both in DXA. */
function table(header, rows, weights) {
  const total = weights.reduce((a, b) => a + b, 0);
  const widths = weights.map((w) => Math.round((w / total) * TEXT_WIDTH));

  const cell = (text, i, opts = {}) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    shading: opts.head
      ? { type: ShadingType.CLEAR, fill: "E8E8E8" }   // never SOLID
      : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      spacing: { after: 0 },
      alignment: /^[\d.,%\s\u2212+-]+$|^\d+ of \d+$/.test(String(text))
        ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: [new TextRun({
        text: String(text), bold: opts.head || opts.strong, size: 20,
      })],
    })],
  });

  return new Table({
    columnWidths: widths,
    width: { size: TEXT_WIDTH, type: WidthType.DXA },
    rows: [
      new TableRow({
        tableHeader: true,
        children: header.map((t, i) => cell(t, i, { head: true })),
      }),
      ...rows.map((r) => new TableRow({
        children: r.map((t, i) =>
          cell(typeof t === "object" ? t.t : t, i,
               { strong: typeof t === "object" && t.b })),
      })),
    ],
  });
}

function figure(file, caption) {
  const full = path.join(FIGURES, file);
  if (!fs.existsSync(full)) {
    return [p(`[missing figure: ${full}]`, { italics: true })];
  }
  return [
    new Paragraph({
      spacing: { before: 120, after: 60 },
      alignment: AlignmentType.CENTER,
      children: [new ImageRun({
        type: "png",
        data: fs.readFileSync(full),
        transformation: { width: 430, height: 239 },
      })],
    }),
    p(caption, { italics: true, size: 18, align: AlignmentType.CENTER }),
  ];
}

const body = [];

// --- cover -----------------------------------------------------------
body.push(new Paragraph({
  spacing: { after: 80 },
  children: [new TextRun({ text: "Bonga — where the project stands",
                           bold: true, size: 40 })],
}));
body.push(p("Real-time multilingual speech translation · CSC 457/557 · "
            + "University of South Dakota", { size: 20, color: "555555" }));
body.push(p("Written for Ian and Aditya · November 2026",
            { size: 20, color: "555555", after: 280 }));

body.push(p("Everything below was measured by a script in the repository, "
  + "and every command that produced a number is given so you can re-run "
  + "it. Where something is assumed rather than measured it says so. The "
  + "short version: recognition is the bottleneck, translation is not, and "
  + "the gap between word and character error rates turned out to be the "
  + "most useful diagnostic we have."));

// --- 1. what is measured ---------------------------------------------
body.push(h("1. Recognition varies by an order of magnitude across languages",
             HeadingLevel.HEADING_1));
body.push(p("60 sentences from FLEURS, read aloud in each language. The same "
  + "sentences in all four, so content and length are held constant and only "
  + "the language moves. One model (whisper-small) throughout, language "
  + "pinned per clip."));
body.push(table(
  ["Language", "WER", "CER", "gap (pt)", "Wrong script"],
  [["Spanish", { t: "6.9%", b: true }, "2.0%", "5", "0"],
   ["Hindi", "44.9%", "28.9%", "16", "0"],
   ["Nepali", "77.7%", "50.2%", "28", { t: "7 of 60", b: true }],
   ["Swahili", "81.5%", "19.8%", { t: "62", b: true }, "0"],
   ["Swahili (fine-tuned)", { t: "30.4%", b: true }, "11.2%", "19", "0"]],
  [34, 16, 16, 17, 17]));
body.push(p("A control rules out the obvious confound: the Nepali sample is "
  + "entirely male (a property of the corpus, not of our sampling), so we "
  + "measured Spanish on its male clips alone — 6.2% against 6.9% for mixed. "
  + "Speaker gender is not what separates these languages.", { after: 200 }));

body.push(h("2. The WER/CER gap says which kind of failure it is",
             HeadingLevel.HEADING_1));
body.push(p("Swahili and Nepali have similar word error rates and fail "
  + "completely differently. Swahili: 62-point gap, 45 of 60 clips diagnosed "
  + "as word-boundary errors — the sounds arrive, the boundaries do not, "
  + "which is what an agglutinative language does to WER. Nepali: a better "
  + "WER but a far worse CER, 14 clips 'not heard', and 7 returned in the "
  + "wrong writing system (Bengali, Malayalam, Kannada where Devanagari was "
  + "expected). That is not mishearing, it is failing to identify the "
  + "language."));
body.push(p("This made a prediction and the prediction held: fine-tuning on "
  + "Swahili cut WER from 81.5% to 30.4% and collapsed the gap from 62 "
  + "points to 19 — it repaired exactly the failure the gap had named. "
  + "Ranked by WER, Swahili looks worst; ranked by CER, Nepali does. CER is "
  + "the ranking that reflects what the model actually heard.", { after: 200 }));

body.push(h("3. Translation is uniform — recognition carries the whole gap",
             HeadingLevel.HEADING_1));
body.push(p("FLEURS reads FLORES-200, which is parallel, so a human English "
  + "translation already exists for every clip. Translating the correct "
  + "transcript and scoring chrF against it measures the translator alone:"));
body.push(table(
  ["Language", "Translation ceiling (chrF)"],
  [["Hindi", "64.2%"], ["Nepali", "62.3%"],
   ["Spanish", "61.8%"], ["Swahili", "60.8%"]],
  [60, 40]));
body.push(p("A 3.4-point spread, against 75 points in recognition. We assumed "
  + "low-resource languages would be hard throughout the pipeline; the "
  + "translator does not distinguish them. Caution: ~62% chrF is not '38% of "
  + "meaning lost' — chrF never reaches 100% because many translations are "
  + "valid.", { after: 200 }));

body.push(h("4. A fine-tune transfers segmentation, not hearing",
             HeadingLevel.HEADING_1));
body.push(table(
  ["Test set", "WER", "CER"],
  [["FLEURS read Swahili — general model", "81.5%", "19.8%"],
   ["FLEURS read Swahili — specialist", "30.4%", { t: "11.2%", b: true }],
   ["market + matatu code-switched — general", "87.0%", "25.0%"],
   ["market + matatu code-switched — specialist", "72.0%", { t: "24.6%", b: true }]],
  [60, 20, 20]));
body.push(p("In its own register the fine-tune halves CER: it genuinely hears "
  + "better. Out of register it improves WER by 15 points while CER moves "
  + "0.4 — noise. The boundaries get fixed and the sounds do not. This caps "
  + "what more KenSpeech-style data can buy us: more read news Swahili will "
  + "keep improving boundaries on code-switched speech and will not make the "
  + "model hear it.", { after: 200 }));

body.push(new Paragraph({ children: [new PageBreak()] }));

body.push(h("5. The whole pipeline, end to end", HeadingLevel.HEADING_1));
body.push(p("42 of our own clips, Swahili and English, output English, "
  + "specialist routing on: 52% transcript WER, 54% of meaning retained."));
body.push(table(
  ["Register", "Clips", "WER", "Meaning kept"],
  [["read", "16", "36%", "70%"],
   ["free (spontaneous)", "10", "47%", "60%"],
   ["read-mixed (code-switched)", "16", { t: "70%", b: true },
    { t: "33%", b: true }]],
  [46, 14, 20, 20]));
body.push(p("Code-switched speech is where the product fails, and it fails at "
  + "recognition. No language labelling repairs “Maanzai imati imejaa. "
  + "Mtasimama tumbaka ngara.” This is why the span-detection work below, "
  + "though it quadrupled switch detection against human labels, moved this "
  + "number not at all — it sits downstream of the binding constraint. Worth "
  + "saying plainly: an improvement that is real and irrelevant is different "
  + "from one that is neither."));
body.push(p("Two of the sixteen single-language clips were sent to a decoder "
  + "for the wrong language — English audio labelled Swahili at 100% "
  + "confidence, routed to the Swahili specialist, returning grammatical "
  + "Swahili nonsense. “Could you help me find the bus station?” became "
  + "“The flock is similar to the black bastion.” Meaning retained on "
  + "those two: 17%, against 56% elsewhere.", { after: 200 }));

body.push(h("6. The span detector, measured against human labels",
             HeadingLevel.HEADING_1));
body.push(p("The Bangor Miami corpus labels the language of every word, so "
  + "bonga/lid.py can be scored rather than trusted. 30,019 utterances, "
  + "243,252 words:"));
body.push(table(
  ["Threshold (chars)", "Embedded words right", "Switches found",
   "Monolingual kept whole"],
  [["120 (was)", "9.1%", "1.4%", "100.0%"],
   ["60", "26.0%", "10.4%", "99.8%"],
   ["30", "41.4%", "21.9%", "99.5%"],
   ["0 (now)", { t: "43.1%", b: true }, { t: "22.8%", b: true }, "99.5%"]],
  [28, 26, 22, 24]));
body.push(p("Sentences under 120 characters were judged as a single language "
  + "and conversational turns are 25–35 characters, so intra-sentential "
  + "switching was undetectable by construction. At the old setting the "
  + "detector scored 0.1% BELOW a baseline that labels every word with the "
  + "matrix language. 22.8% is still poor — the remaining ceiling is the "
  + "word-level identifier itself, not the threshold.", { after: 200 }));

body.push(new Paragraph({ children: [new PageBreak()] }));

// --- data -------------------------------------------------------------
body.push(h("7. The data we have", HeadingLevel.HEADING_1));
body.push(table(
  ["Corpus", "Covers", "On disk", "Licence"],
  [["FLEURS", "es, hi, ne, sw (+ en)", "240 clips, 60 paired sentences",
    "CC BY 4.0"],
   ["KenSpeech", "Swahili (Kenyan)", "114 clips, speaker-disjoint",
    "CC BY 4.0"],
   ["Bangor Miami", "Spanish–English conversation",
    "30,157 labelled utterances (text only)", "cite the corpus"],
   ["Own recordings", "sw, en", "42 clips, 1 speaker", "ours"],
   ["Jamaican Patois", "—", { t: "nothing", b: true }, "—"]],
  [22, 26, 34, 18]));
body.push(p("FLEURS publishes gender but no speaker identifier, so its splits "
  + "are disjoint by sentence and not by voice. That makes it good evaluation "
  + "material and poor fine-tuning material, and we use it only to evaluate. "
  + "The Miami audio is 35 hours and we have not downloaded it — the "
  + "transcripts alone were enough to score the span detector, because the "
  + "detector reads text and never hears anything.", { after: 180 }));

body.push(h("One instance from each class", HeadingLevel.HEADING_2));
body.push(p("Waveform, spectrogram, and the transcript that labels it — the "
  + "speech-corpus equivalent of showing an example image per class.",
  { after: 100 }));
for (const [file, caption] of [
  ["sample_es_read.png", "Spanish (es_419), read — FLEURS"],
  ["sample_hi_read.png", "Hindi (hi_in), read — FLEURS"],
  ["sample_ne_read.png", "Nepali (ne_np), read — FLEURS"],
  ["sample_sw_read.png", "Swahili (sw_ke), read — FLEURS"],
]) {
  body.push(...figure(file, caption));
}

body.push(new Paragraph({ children: [new PageBreak()] }));

// --- open work ---------------------------------------------------------
body.push(h("8. What is still open", HeadingLevel.HEADING_1));
body.push(table(
  ["Open item", "Why it matters", "Cost"],
  [["H6: code-switching in a high-resource pair",
    "Our central claim, still untested. Needs Spanish–English code-switched "
    + "AUDIO; FLEURS has none. Bangor Miami media is the route.",
    "35 GB download, then a measurement run"],
   ["Jamaican Patois",
    "No data, no FLORES code, no translation model. The most exposed claim "
    + "in the proposal.",
    "unknown — may need rescoping"],
   ["Router sends English to the Swahili decoder",
    "2 clips of 16, 17% meaning retained. No text-based guard works: the "
    + "output is fluent in the wrong language.",
    "a second decode per clip, measurable"],
   ["Two-way conversation and speech output",
    "Bonga transcribes and translates but never speaks. That is the "
    + "difference between a transcriber and an interpreter.",
    "not started"],
   ["Hindi and Nepali prompts",
    "No longer needed — FLEURS supplies audio with references, so nobody has "
    + "to write prompts in a language they do not speak.",
    "closed"]],
  [26, 50, 24]));

body.push(h("9. Reproducing any number here", HeadingLevel.HEADING_1));
for (const line of [
  "python scripts\\fetch_fleurs.py --langs es,hi,ne,sw --sentences 60 --eval-out testset_fleurs",
  "python scripts\\compare_models.py --clips \"testset_fleurs\\fl-es-*.wav\" --models \"small\" --source es",
  "python scripts\\error_profile.py --worst 5",
  "python scripts\\score_translation.py --langs es,hi,ne,sw --model small",
  "python scripts\\fetch_miami.py --transcripts Miami --spans-out testset_miami",
  "python scripts\\score_spans.py --clips-dir testset_miami",
  "python scripts\\end_to_end.py --limit 0",
  "python scripts\\check_proposal.py",
]) {
  body.push(new Paragraph({
    spacing: { after: 40 },
    children: [new TextRun({ text: line, font: "Consolas", size: 18 })],
  }));
}
body.push(p("Every compare_models run also archives its transcripts under "
  + "testset\\runs\\, so error_profile.py and score_translation.py re-score "
  + "them without loading a model.", { after: 180 }));

body.push(h("Attribution", HeadingLevel.HEADING_1));
body.push(p("FLEURS (Google Research) and KenSpeech (Kencorpus, Maseno "
  + "University) are CC BY 4.0: attribution is required wherever the data, "
  + "or anything trained on it, is shown. The Bangor Miami corpus asks to be "
  + "named as such, linked, and cited — Deuchar, M., & Parafita Couto, M. "
  + "(2011), The Bangor Miami Corpus, TalkBank, doi:10.21415/T5J01D. "
  + "ATTRIBUTION.txt sits beside each dataset on disk; keep it there."));

const doc = new Document({
  creator: "Bonga project",
  title: "Bonga — where the project stands",
  styles: {
    default: { document: { run: { font: "Calibri", size: 22 } } },
  },
  sections: [{
    properties: {
      page: { size: { width: PAGE.width, height: PAGE.height,
                      orientation: PageOrientation.PORTRAIT } },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({
            text: "Bonga status · generated by scripts/build_status_doc.js",
            size: 16, color: "888888" })],
        })],
      }),
    },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(OUT, buffer);
  console.log(`wrote ${OUT} (${(buffer.length / 1024).toFixed(0)} KB)`);
});
