const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  ImageRun, PageBreak, ExternalHyperlink, convertInchesToTwip,
} = require("docx");

const FONT = "Times New Roman";
const BODY = 22;        // half-points => 11pt
const SMALL = 18;       // 9pt, for tables
const TINY = 16;        // 8.5pt, references
const CONTENT_DXA = 9360;   // Letter width minus 1" margins each side

const p = (text, opts = {}) => new Paragraph({
  alignment: opts.align || AlignmentType.JUSTIFIED,
  spacing: { after: opts.after === undefined ? 70 : opts.after, line: 235 },
  indent: opts.indent,
  children: [new TextRun({ text, font: FONT, size: opts.size || BODY,
                           bold: opts.bold, italics: opts.italics })],
});

const rich = (runs, opts = {}) => new Paragraph({
  alignment: opts.align || AlignmentType.JUSTIFIED,
  spacing: { after: opts.after === undefined ? 70 : opts.after, line: 235 },
  indent: opts.indent,
  children: runs.map(r => typeof r === "string"
    ? new TextRun({ text: r, font: FONT, size: opts.size || BODY })
    : new TextRun({ text: r.t, font: FONT, size: opts.size || BODY,
                    bold: r.b, italics: r.i })),
});

const heading = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_1,
  spacing: { before: 130, after: 70 },
  children: [new TextRun({ text, font: FONT, size: 24, bold: true, color: "000000" })],
});

const sub = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_2,
  spacing: { before: 100, after: 60 },
  children: [new TextRun({ text, font: FONT, size: BODY, bold: true, color: "000000" })],
});

const bullet = (text) => new Paragraph({
  bullet: { level: 0 },
  spacing: { after: 40, line: 240 },
  children: [new TextRun({ text, font: FONT, size: BODY })],
});

const cell = (text, w, opts = {}) => new TableCell({
  width: { size: w, type: WidthType.DXA },
  shading: opts.head ? { type: ShadingType.CLEAR, fill: "EEEEEE" } : undefined,
  margins: { top: 40, bottom: 40, left: 80, right: 80 },
  children: [new Paragraph({
    alignment: opts.align || AlignmentType.LEFT,
    spacing: { after: 0, line: 220 },
    children: [new TextRun({ text, font: FONT, size: opts.size || SMALL,
                             bold: opts.head || opts.bold })],
  })],
});

const table = (widths, rows, opts = {}) => new Table({
  columnWidths: widths,
  width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA },
  rows: rows.map((cells, i) => new TableRow({
    tableHeader: i === 0,
    children: cells.map((text, j) =>
      cell(text, widths[j], { head: i === 0, size: opts.size })),
  })),
});

const link = (text, url) => new ExternalHyperlink({
  link: url,
  children: [new TextRun({ text, font: FONT, size: TINY,
                           style: "Hyperlink" })],
});

const ref = (n, body, url) => new Paragraph({
  spacing: { after: 28, line: 205 },
  children: [
    new TextRun({ text: `${n}. `, font: FONT, size: TINY }),
    ...body.map(r => typeof r === "string"
      ? new TextRun({ text: r, font: FONT, size: TINY })
      : new TextRun({ text: r.t, font: FONT, size: TINY, italics: r.i })),
    ...(url ? [new TextRun({ text: " ", font: FONT, size: TINY }),
               link(url, url)] : []),
  ],
});

// ---------------------------------------------------------------- title page
const title = [
  new Paragraph({ spacing: { before: 1200, after: 400 },
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Real-time Speech Translation, Classification and Transcription",
                             font: FONT, size: 32, bold: true })] }),
  p("Class: Data Analysis, Decision-Making and Data Visualization",
    { align: AlignmentType.CENTER, bold: true, after: 500 }),
  p("Department of Computer Science", { align: AlignmentType.CENTER, bold: true, after: 60 }),
  p("University of South Dakota", { align: AlignmentType.CENTER, bold: true, after: 500 }),
  p("Group members", { align: AlignmentType.CENTER, bold: true, after: 60 }),
  p("Linus Kanyingi · Ian Adams · Aditya Yadav",
    { align: AlignmentType.CENTER, after: 500 }),
  p("Supervisor: Dr. Lina Chato", { align: AlignmentType.CENTER, bold: true, after: 60 }),
  p("Fall 2026", { align: AlignmentType.CENTER, after: 500 }),
  table([680, 5200, 1800, 1680], [
    ["No.", "Student name", "CSC 457 / 557", "Section"],
    ["1", "Linus Kanyingi", "557", "U16"],
    ["2", "Ian Adams", "557", "U16"],
    ["3", "Aditya Yadav", "457", "U15"],
  ]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ------------------------------------------------------------------- content
const body = [
  heading("1. Objective"),
  p("Speech translation systems are built and benchmarked on one clean language per recording. Real bilingual conversation is not like that: speakers switch language inside a single sentence, speak quickly and informally, and use vocabulary absent from public corpora. A system that assumes one language per utterance fails on the most ordinary speech there is."),
  p("We will build and evaluate a real-time speech translation system that treats intra-sentential code-switching as the normal case, runs on a laptop CPU, and presents output in a single language chosen by the listener."),
  sub("Specific objectives"),
  bullet("O1. Capture, segment, recognise, identify language and translate continuously, faster than real time on a CPU."),
  bullet("O2. Accept mixed-language speech and emit one listener-chosen output language, translating only the spans not already in it."),
  bullet("O3. Build an evaluation method that attributes failure to recognition, language routing or translation separately."),
  bullet("O4. Quantify the register gap (read → read code-switched → spontaneous) within one language, one speaker, one microphone."),
  bullet("O5. Evaluate five language pairs chosen by the native or fluent speakers available to the group — Spanish–English, Hindi–English, Hindi–Nepali, Swahili–English and Jamaican Patois–English — which also spans a wide range of available training data."),
  bullet("O6. Improve the weakest measured component by parameter-efficient fine-tuning, evaluated on a speaker-disjoint split."),
  rich([{ t: "Methodological stance. ", b: true },
        "Off-the-shelf models are benchmarked before anything is trained, and failure is attributed to a component rather than reported as one aggregate score. Both commitments were earned: two separate interventions improved recognition measurably and did not help the listener, because the gain was absorbed further down the pipeline."]),

  heading("2. Data"),
  p("The main task is sequence-to-sequence — the label for a clip is a free-text transcription, so there is no class count. The one categorical sub-task is spoken language identification, with six categories: English, Spanish, Hindi, Nepali, Swahili and Jamaican Patois (Patwa). Clips containing a language switch carry more than one language label. Every sample has audio, a transcript, a language label, a register label, and a translation where available."),
  table([1700, 2300, 2300, 3060], [
    ["Dataset", "Languages", "Size", "Labels"],
    ["FLEURS", "English, Spanish, Hindi, Nepali, Swahili", "~10 h training audio per language", "Audio + transcript"],
    ["Common Voice", "The five languages above", "Varies widely by language", "Audio + transcript"],
    ["KenSpeech", "Kenyan Swahili", "5,820 clips, ~13 speakers", "Audio + transcript, speaker, gender"],
    ["FLORES+", "English, Spanish, Hindi, Nepali, Swahili", "~2,009 aligned sentences per language", "Parallel text, for translation scoring"],
    ["JamPatoisNLI", "Jamaican Patois", "650 sentence pairs", "Text only — no audio"],
  ]),
  p("FLEURS is the backbone because the same sentences appear in every language at roughly equal size, which removes content and volume as confounds when comparing languages. Jamaican Patois is absent from it, and from the FLORES-200 inventory the translation model uses, so Patwa will be handled as a recognition-and-adaptation problem rather than a standard translation target.", { size: 20, after: 140 }),
  sub("Our own recordings"),
  table([2600, 1500, 1600, 3660], [
    ["Category", "Recorded", "Planned", "Purpose"],
    ["Swahili, read", "8", "—", "Clean single-language baseline"],
    ["English, read", "8", "—", "Clean single-language baseline"],
    ["Spanish, read", "0", "12", "Baseline for the high-resource pair"],
    ["Swahili–English, read mixed", "16", "—", "Code-switching with carefulness held constant"],
    ["Spanish–English, read mixed", "0", "8", "High-resource control for O5"],
    ["Swahili–English, spontaneous", "10", "—", "Matches real use"],
    ["Total", "42", "20", "62 when complete"],
  ]),
  p("The three-way register split is the design point: between read monolingual and spontaneous speech two variables move at once — carefulness and language mixing — so the read-mixed category holds carefulness constant and varies only the mixing. Audio is standardised to 16 kHz mono, samples run 3–15 seconds, public datasets keep their official splits, and our own recordings are split by speaker rather than by clip. Because the data is audio rather than images, we will display waveforms and spectrograms with their transcripts as the sample instance for each category. The main limitation is that public corpora are overwhelmingly monolingual read speech while our own code-switched set is still small, so figures from it are reported as preliminary.", { size: 20 }),

  heading("3. Hypotheses and Expectations"),
  p("Each is stated so that it can fail. Preliminary figures come from runs on the current Swahili–English set and are indicative only at this sample size.", { after: 140 }),
  table([560, 3300, 2700, 2800], [
    ["", "Hypothesis", "Preliminary evidence", "What would count against it"],
    ["H1", "The full pipeline runs faster than real time on a laptop CPU.", "Batching into whole utterances moved it from 1.82× to 0.44× real time.", "Latency exceeding 1× once more languages are loaded."],
    ["H2", "High-resource pairs (Spanish–English) degrade less on code-switched speech than low-resource pairs (Swahili–English).", "Not yet measured — the central experiment.", "No significant difference across the five pairs, which would make scarcity the wrong explanation."],
    ["H3", "Accuracy falls from read, to read code-switched, to spontaneous speech.", "Read Swahili ~30% WER, ~71% meaning kept; market and matatu speech ~32%.", "Spontaneous speech performing as well as read speech."],
    ["H4", "Scoring recognition, routing and translation separately shows translation losing more meaning than recognition.", "Near-perfect Swahili transcripts still produce wrong English.", "Meaning loss tracking word error rate exactly."],
    ["H5", "Translating only the spans not already in the listener's language beats translating the whole utterance.", "Assumed, not yet tested; a known span-labelling defect works against it.", "Whole-utterance translation scoring equal or better."],
    ["H6", "Parameter-efficient fine-tuning of the weakest component raises end-to-end meaning retained.", "Not started. Published work on four African languages code-switched with English cut absolute WER by up to 20%.", "A component improving while the listener's output does not."],
  ]),
  p("Gains are judged at the listener's output, not at the component, because an improvement at one stage can be absorbed downstream. Results will be reported whether or not they support these hypotheses.", { size: 20 }),

  heading("4. Project Process and Design"),
  sub("4.1 Runtime pipeline"),
];

// figure
const figure = fs.readFileSync("/mnt/user-data/outputs/figures/pipeline_landscape.png");
body.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 60, after: 60 },
  children: [new ImageRun({ data: figure, type: "png",
                            transformation: { width: 430, height: 180 } })],
}));
body.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 140 },
  children: [new TextRun({ text: "Figure 1. Runtime pipeline, from microphone to displayed translation.",
                           font: FONT, size: 18, italics: true })],
}));

body.push(
  rich([{ t: "Design decision. ", b: true },
        "Whisper-family encoders process a fixed 30-second window regardless of input length, so decoding cost is per call, not per second of audio. Chopping speech finely to cut latency multiplies cost per second and falls behind real time. The whole utterance is therefore the efficient unit, and the system is consecutive rather than simultaneous by design."], { size: 20 }),
  sub("4.2 Instruments and metrics"),
  p("Four instruments, because one score cannot attribute failure: model comparison (word and character error rate, latency, by language and register); run analysis, which slices a saved run by category, clip length and worst cases without re-decoding; an end-to-end measure of how much meaning reaches the listener; and a translator probe measuring what translation loses with no recognition error at all. The design element worth highlighting is the ceiling comparison \u2014 scoring output against the reference charges translation error to the recogniser, while scoring against the same translator applied to a perfect transcript isolates the recogniser\u2019s contribution. Metrics are word error rate; character error rate, whose gap from WER separates mis-segmentation from not hearing; chrF against the ceiling translation; latency ratio, where the worst case matters more than the mean; and human adequacy judgement, which is unavoidable because chrF scores \u201Che is not coming\u201D against \u201Che is coming\u201D at 0.67.", { size: 20 }),
  sub("4.3 Threats to validity"),
  p("Our own cells hold 8 to 16 clips, and several early conclusions were overturned by the next measurement. They come from a single speaker, so accent and microphone are confounded with everything else, and recording counts will differ across pairs by speaker availability. Author-written prompts are less code-switched than natural speech, and author-chosen vocabulary overlaps the test set. Span-level language labels mislabel loanwords, so mixed-register meaning figures are measured against a partly faulty reference. Finally, Spanish and Patwa prompts read by non-fluent speakers carry a different accent distribution than native speech; this will be reported rather than glossed.", { size: 20 }),
  heading("References"),
  ref(1, [{ t: "Radford, A. et al. Robust Speech Recognition via Large-Scale Weak Supervision.", i: true }, " arXiv:2212.04356 — recognition architecture; the 30-second window."]),
  ref(2, [{ t: "NLLB Team et al. No Language Left Behind.", i: true }, " arXiv:2207.04672 — the translation model and the FLORES-200 inventory."]),
  ref(3, [{ t: "Ògúnrèmí, T., Manning, C. D., Jurafsky, D. Multilingual self-supervised speech representations improve the speech recognition of low-resource African languages with codeswitching.", i: true }, " arXiv:2311.15077 — closest related work; supports H6."]),
  ref(4, [{ t: "Madden, J. et al. Towards Robust Speech Recognition for Jamaican Patois Music Transcription.", i: true }, " arXiv:2507.16834 — 42.58 h transcribed; Whisper Large 0.89 WER zero-shot, ~0.30 fine-tuned."]),
  ref(5, [{ t: "Code-Switching in End-to-End Automatic Speech Recognition: A Systematic Literature Review.", i: true }, " arXiv:2507.07741 — survey for related work."]),
  ref(6, [{ t: "Hu, E. J. et al. LoRA: Low-Rank Adaptation of Large Language Models.", i: true }, " arXiv:2106.09685 — the fine-tuning method in O6."]),
  ref(7, [{ t: "Popović, M. chrF: character n-gram F-score for automatic MT evaluation.", i: true }, " WMT 2015, ACL Anthology W15-3049 — the meaning-retention metric."]),
  ref(8, [{ t: "Ardila, R. et al. Common Voice: A Massively-Multilingual Speech Corpus.", i: true }, " arXiv:1912.06670 / LREC 2020."]),
  ref(9, [{ t: "Wanjawa, B. et al. Kencorpus: A Kenyan Language Corpus of Swahili, Dholuo and Luhya.", i: true }, " arXiv:2208.12081."]),
  ref(10, ["KenSpeech dataset — 5,820 Kenyan Swahili clips with transcripts, CC BY 4.0."], "https://huggingface.co/datasets/Kencorpus/KenSpeech"),
  ref(11, ["FLORES-200 language code inventory (Hugging Face) — 204 codes; confirms Jamaican Patois is absent."]),
);

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
      },
    },
    children: [...title, ...body],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = process.argv[2] || "proposal.docx";
  fs.writeFileSync(out, buf);
  console.log(`  wrote ${out}`);
});
