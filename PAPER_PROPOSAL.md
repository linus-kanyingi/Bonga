# Bonga — paper proposal

Real-time speech translation for code-switched conversational speech

**Revision 2** — updated after the team meeting of 18 October 2026. Changes
from Revision 1: six language categories instead of Swahili alone; Spanish–
English is now the first pair implemented; Nepali chosen over Bhojpuri and
Awadhi; Jamaican Patois (Patwa) added with a stated caveat; data sources
named as candidates rather than commitments.

> Figures marked **[measured]** come from runs in this project.
> **[published]** figures come from the cited paper. **[to verify]** means we
> have not confirmed it yet.

---

## 1. Objectives

**Problem.** Speech translation is built and benchmarked on one clean
language per recording. Real bilingual conversation switches language inside
a single sentence. A system that assumes one language per utterance fails on
the most ordinary speech there is — Swahili and English in Nairobi, Spanish
and English in much of the Americas, Hindi and English across South Asia.

**General objective.** Build and evaluate a real-time speech translation
system that treats intra-sentential code-switching as the normal case, runs
on commodity CPU hardware without a GPU, and presents output in a single
language chosen by the listener.

### Specific objectives

| | Objective | Status |
|---|---|---|
| **O1** | Continuous capture → segmentation → recognition → language identification → translation, faster than real time on a laptop CPU | Achieved: 0.30–0.37× real time **[measured]** |
| **O2** | Accept mixed-language speech; emit one listener-chosen output language, translating only the spans not already in it | Implemented |
| **O3** | An evaluation method that attributes failure to recognition, routing or translation separately | Implemented — four instruments, §4 |
| **O4** | Quantify the register gap (read → read code-switched → spontaneous) within one language, one speaker, one microphone | Measured on a small sample; needs scale |
| **O5** | Establish whether code-switching failure is caused by data scarcity or by architecture, by testing a **high-resource pair** (Spanish–English) alongside a low-resource one (Swahili–English) | **New — the paper's central experiment** |
| **O6** | Improve the weakest measured component by parameter-efficient fine-tuning, with speaker-disjoint evaluation | Not started |

**Why Spanish–English first.** It is the cleanest available control. Both
languages are high-resource and both are well served by the off-the-shelf
models, so data scarcity is removed as an explanation. If code-switched
Spanish–English still degrades, the failure is architectural and applies to
every pair. If it does not degrade, then Swahili's problem is scarcity, and
the remedy is data rather than design. Either result is publishable, and we
cannot get it from Swahili alone.

### Methodological stance

**Measure before training.** Off-the-shelf models are benchmarked first;
training is proposed only where a measured gap justifies it.

**Attribute, don't aggregate.** Two separate interventions in this project
improved recognition measurably and did not help the listener, because the
gain was absorbed downstream. Only an end-to-end measure revealed that.

---

## 2. Data

### 2.1 Task type

This is **sequence-to-sequence**: the label for a clip is a free-text
transcription, so there is no class count for the main task. The one
categorical sub-task is **spoken language identification — 6 classes**
(below). Where the template asks for class sizes, the analogous axes are
**language** and **register**, both given here.

### 2.2 The six language categories

| # | Language | Recognition support | Translation support | Data outlook |
|---|---|---|---|---|
| 1 | English | native | native | abundant |
| 2 | Spanish | native | native | abundant |
| 3 | Hindi | native | native | abundant |
| 4 | Nepali | native | native | moderate |
| 5 | Swahili | native, weak in practice | native | moderate; Kenyan variety scarce |
| 6 | **Patwa** (Jamaican Patois) | **none** | **none** | scarce |

Nepali was chosen over Bhojpuri and Awadhi on a team member's advice:
Nepali is the official language of Nepal and is supported by both model
families, whereas Bhojpuri and Awadhi are separate languages and would each
be a project of their own.

**Patwa needs its caveat stated up front, because it changes the work.** The
FLORES-200 inventory used by the translation model contains 204 language
codes and **Jamaican Patois is not among them**; the only Caribbean creole
present is Haitian Creole, which is French-based. The recognition model has
no Patois either: published results put off-the-shelf Whisper Large at
**0.89 WER on Patois against about 0.05 on standard English** **[published]**.

That same paper shows the problem is tractable: fine-tuning on roughly 40
hours of manually transcribed Patois brought the medium model to about
**0.30 WER** **[published]**. So Patwa is a fine-tuning project plus an open
question about how to translate out of a language the translator does not
know. Because Patois is English-lexified, one defensible route is to treat
Patwa → English as dialect normalisation rather than cross-language
translation. **That open question is arguably the most novel element of this
proposal, and it should not be hidden in a table.**

### 2.3 Candidate corpora

**Three of these are now obtained and measured; the rest remain
candidates.** Substitutions are reported here rather than treated as
deviations.

| Corpus | Covers | Size | Labels | Licence |
|---|---|---|---|---|
| **Multilingual parallel read speech** (FLEURS) — **obtained** | `es_419`, `hi_in`, `ne_np`, `sw_ke` (also `en_us`) | test split: 348 / 265 / 343 / 312 sentences respectively, 1.6–2.6 recordings each; **230 sentences present in all four** | audio + punctuated and normalised transcript, gender | **CC BY 4.0 [verified]** |
| **Spontaneous Spanish–English conversation** (Bangor Miami) | Spanish ↔ English code-switching | 35 h, 56 recordings, 84 speakers | CHAT transcripts with **per-word language tags**, speaker, millisecond offsets | free for research; **citation required** |
| **Kenyan Swahili speech** (KenSpeech) | Swahili (Kenyan) | 5,820 clips, ~13 speakers; parent corpus reports 27 h 31 m transcribed | audio + transcript, speaker, gender | CC BY 4.0 |
| **Kenyan multi-language audio** (KenCorpus audio) | Swahili, Dholuo, Luhya varieties | 915 clips, interview/news/story | **no transcript column** | CC BY 4.0 |
| **Crowd-sourced read speech** (Common Voice) | en, es, hi, ne, sw | varies widely by language | audio + sentence | CC0 — **not used**: FLEURS is parallel and Common Voice is not |
| **Patois speech** | Patwa | 5,110 recordings / 42.58 h (music) **[published]** | manual transcription | availability **[to verify]** |
| **Own recordings** | sw, en | 42 clips, 1 speaker **[measured]** | verbatim transcription + register tag | project-owned |

Obtained totals on disk: **240 FLEURS clips** (60 paired sentences × 4
languages), **114 KenSpeech clips** (speaker-disjoint evaluation split) and
**42 own recordings**. Spanish, Hindi and Nepali audio comes from FLEURS
rather than from our own voices, which removes a confound the earlier plan
carried: none of the authors is a native speaker of Spanish, Hindi or
Nepali, so self-recorded prompts would have measured the authors'
pronunciation as much as the models.

FLEURS is the backbone for the cross-language comparison because it is
**parallel** — the same sentences in every language, at roughly equal size.
That removes content and volume as confounds, so a difference between
languages is a difference in the models rather than in the test material.

Three honest notes. The transcribed Kenyan speech is **read**, while the
spontaneous Kenyan speech is **untranscribed** — the asymmetry is itself a
finding. The Patois corpus is **music**, a register mismatch for
conversation. And FLEURS publishes **gender but no speaker identifier**, so
the speaker-disjoint split used for KenSpeech cannot be reproduced on it:
the FLEURS splits are disjoint by sentence, not by voice. That makes FLEURS
sound evaluation material and poor fine-tuning material, and this paper
uses it only for evaluation.

The Bangor Miami corpus answers a gap no read corpus can: **no read-speech
corpus contains code-switching**, because nobody reading a written sentence
produces "pero el meeting is at five". Its per-word language tags are also
the only ground truth available for the span detector described in §4.1.

### 2.4 Register categories (our own recordings)

| Category | Clips | Language | Register | Purpose |
|---|---|---|---|---|
| `read / sw` | 8 | Swahili only | read | clean baseline |
| `read / en` | 8 | English only | read | clean baseline |
| `read / es` | 12 | Spanish only | read | **new** — Spanish baseline |
| `read-mixed / sw` | 16 | Swahili + English | read | code-switching, carefulness held constant |
| `read-mixed / es` | 8 | Spanish + English | read | **new** — high-resource control (O5) |
| `free / sw` | 10 | mixed | spontaneous | matches real use |

The three-way register split is the design point. Between read monolingual
and spontaneous speech, *two* variables move — carefulness and language
mixing. `read-mixed` holds carefulness constant and varies only the mixing,
which is the only way to attribute the loss. Measured English content by
category: `read/sw` 0%, `read-mixed` 13%, `free` 33% **[measured]** — the
spontaneous speech is more code-switched than our written prompts, a
limitation of author-written material.

### 2.5 Displaying an instance from each category

A speech corpus has no images, so "show an instance from each class" means
showing what one labelled utterance looks like: **waveform, spectrogram, and
the transcript that labels it.** A script in the repository renders one
figure per category and emits the size table beside it, choosing for each
category the clip nearest that category's median duration so the figure is
typical rather than extreme, and choosing it deterministically so a figure
in a draft still matches the data later.

```
python scripts\dataset_figures.py --clips "testset\*.wav" --out figures
```

### 2.6 Limitations we are not hiding

The original version of this section said that 42 clips from one speaker
support *direction*, not measurement, and that expanding the evaluation set
was the first task. That task is done: 240 paired FLEURS clips and 114
speaker-disjoint KenSpeech clips now carry the cross-language result in §3.
What replaces it are four limitations that the larger data did not remove.

1. **FLEURS has no speaker labels**, so its splits are sentence-disjoint
   and not voice-disjoint (above). Evaluation only.
2. **The Nepali sample is entirely male** — not a selection artifact but a
   property of the corpus: 0% of the 726 Nepali recordings in the split are
   female, against 33% for Spanish and 50% for Hindi. A control was run
   rather than a caveat offered: male-only Spanish scores **6.2% WER**
   against **6.9%** for mixed Spanish, so speaker gender is not what
   separates Spanish from Nepali.
3. **Jamaican Patois still has no data at all.** It is absent from FLEURS,
   has no FLORES-200 code, and therefore has no translation model either.
   It remains the proposal's most exposed claim.
4. **60 sentences per language, one recording each.** Enough to separate
   7% from 81%; not enough to separate two languages a few points apart.

---

## 3. Hypotheses and expectations

Stated so each can fail. Seven have now been tested; three were rejected,
which is why they are listed rather than quietly dropped.

### Supported

**H11 (new, and the strongest result here). Recognition quality on
identical content varies by an order of magnitude across the proposed
languages.** Measured on the same 60 FLEURS sentences, read aloud in each
language, decoded by the same `whisper-small` model with the language
pinned per clip **[measured]**:

| Language | WER | CER | WER − CER | wrong script |
|---|---|---|---|---|
| Spanish | **6.9%** | 2.0% | 5 pt | 0 |
| Hindi | 44.9% | 28.9% | 16 pt | 0 of 60 |
| Nepali | 77.7% | 50.2% | 28 pt | **7 of 60** (+1 empty) |
| Swahili | 81.5% | 19.8% | **62 pt** | 0 |
| Swahili, fine-tuned specialist | **30.4%** | 11.2% | 19 pt | 0 |

Because the sentences are identical across languages, the spread is not a
difference in test material. Content, length and recording protocol are
held constant; only the language moves. The speaker-gender control in §2.6
rules out the other candidate confound.

**H12 (new). The gap between word and character error rates identifies
*which kind* of failure a language suffers, and therefore whether
fine-tuning can repair it.** Two languages with similar WER fail
differently **[measured]**:

* **Swahili** — 81.5% WER against 19.8% CER, a 62-point gap, with 45 of 60
  clips diagnosed as word-boundary errors. The sounds arrive; the
  boundaries do not. Swahili is agglutinative, so one misplaced boundary
  destroys two words.
* **Nepali** — a *better* 77.7% WER but a far worse 50.2% CER, 14 clips
  diagnosed "not heard", and 7 returned in the **wrong writing system**
  (Bengali, Malayalam, Kannada where Devanagari was expected). This is not
  mishearing; it is failure to identify the language at all.

The diagnosis made a prediction and the prediction held: fine-tuning on
Swahili cut WER from **81.5% to 30.4%** on the same clips and collapsed the
gap from 62 points to 19 — it repaired precisely the failure the gap had
named. Ranked by WER, Swahili looks like the worst language in the set;
ranked by CER, Nepali does. **CER is the ranking that reflects what the
model actually heard, and the paper reports both.**

**H14 (new). Translation quality is uniform across these four languages;
recognition carries the entire disparity.** Measured by translating the
*correct* transcript of each clip and scoring chrF against the human
English sentence — available because FLEURS reads FLORES-200, which is
parallel, so a reference translation already exists for every clip
**[measured]**:

| Language | translation ceiling (chrF) |
|---|---|
| Hindi | 64.2% |
| Nepali | 62.3% |
| Spanish | 61.8% |
| Swahili | 60.8% |

A 3.4-point spread, against the 75-point spread in recognition (H11). The
proposal assumed low-resource languages would be hard throughout the
pipeline; the translator does not distinguish them. Two cautions. A ~62%
chrF against a single human translation is not "38% of meaning lost" —
chrF never reaches 100% because many translations are valid, an effect
this project already measured when stripping punctuation cost ~14% partly
through penalised paraphrase. And the end-to-end figures from that run are
not yet comparable across languages, because the archived recogniser
output it drew on used the fine-tuned specialist for Swahili and the
general model for the other three.

**H15 (new). A fine-tune transfers word segmentation across registers but
does not transfer hearing.** The Swahili specialist against the general
model, same clips **[measured]**:

| Test set | WER | CER |
|---|---|---|
| FLEURS read Swahili, general | 81.5% | 19.8% |
| FLEURS read Swahili, specialist | 30.4% | **11.2%** |
| market + matatu code-switched, general | 87.0% | 25.0% |
| market + matatu code-switched, specialist | 72.0% | **24.6%** |

In its own register the fine-tune halves CER — it genuinely hears better.
Out of register it improves WER by 15 points while CER moves 0.4 points,
which is noise: the boundaries get fixed and the sounds do not. This sets
a ceiling on what more KenSpeech-style data can buy, and is the sharpest
support available for H8 — register-matched data is not merely more
efficient per minute, it buys a different thing.

**H7. Accuracy estimates from 8–16 clip cells are unstable.** Supported,
emphatically. The registered Swahili figure measured on 8 clips was 37%;
measured on 114 speaker-disjoint KenSpeech clips the same family of models
gave 50–58%, and on 60 FLEURS clips the general model gave 81.5%
**[measured]**. The prediction was a move of more than 5 points; the
observed move exceeds 40. A corollary the project learned the hard way:
two separate runs of the same model over the same 60 clips produced
bit-identical scores, so the instability is sampling, not decoding
nondeterminism.

**H1. Spontaneous speech degrades recognition substantially relative to read
speech, same speaker and language.** Swahili read 39% WER → spontaneous 59%
WER **[measured]**. Wide interval at this sample size.

**H2. Confidence-gated model routing harms the utterances it is meant to
protect.** The router withheld the specialised model whenever the general
model's language confidence fell below a threshold. Withheld clips: **98%
WER, 28% of meaning retained.** Routed clips: **46% WER, 53% retained**
**[measured]**. Every clip in the bad group was there because of that
threshold. Low confidence signals that the general model is out of its
depth, which argues *for* consulting a specialist. Partly confounded: low
confidence may also mark intrinsically harder audio.

### Rejected

**H3. Word error rate overstates user-facing harm** (because agglutinative
word-boundary errors survive translation). Rejected: mean WER 60% against
50% of meaning lost — they track **[measured]**.

**H4. Spoken language misidentification is a major loss source.** Rejected:
46% meaning retained on misidentified clips vs 51% on the rest
**[measured]**. Most apparent misidentifications were mislabelled
references.

**H5. Translation is brittle to unpunctuated recogniser output, and this
explains much of the loss.** Rejected as primary: with every word correct
and punctuation stripped, 86% of meaning survives; with real recognition
output, 54%. Punctuation costs ~14%, part of which is the metric penalising
valid paraphrase **[measured]**. Mishearing dominates.

### To be tested — what the paper proposes

**H6 (central). If code-switching degrades a high-resource pair, the cause
is architectural rather than scarcity.** Prediction: Spanish–English
code-switched speech will degrade relative to monolingual Spanish, but by
*less* than Swahili–English does. A large residual degradation indicts the
architecture; a small one indicts Swahili data.

*Status: the monolingual denominators now exist* — Spanish 6.9%, Swahili
81.5% general and 30.4% fine-tuned (H11) — *but the code-switched numerator
does not, because FLEURS contains no code-switched speech.* H6 is therefore
still untested, and testing it is what the Bangor Miami corpus (§2.3) is
for. Stating this plainly matters: H11 is a result about languages in
isolation and must not be read as evidence for or against H6.

**H13 (new). A Nepali fine-tune will recover substantially less than the
Swahili fine-tune did.** Rationale: fine-tuning repaired Swahili's
word-boundary failure (H12), but Nepali's failure is language
identification, and 7 of 60 clips decode into the wrong script. If a Nepali
fine-tune on comparable data recovers anything close to Swahili's 51
points, H12's account of the two failure modes is wrong. Falsifiable, and
cheap once Nepali training data is obtained.

**H8. Register-matched data is worth more per minute than
register-mismatched data.** Prediction: 20 minutes of spontaneous
code-switched speech beats several hours of read speech on the spontaneous
test set. Supported in direction by published work on four South African
languages code-switched with English, where fine-tuning multilingual
self-supervised representations cut absolute WER by up to 20%
**[published]**.

**H9. Span-level translation with passthrough beats whole-utterance
translation on code-switched input.** Still untested, but now *testable*,
which it was not. The span detector it rests on has been scored against
the Bangor Miami corpus's own per-word language labels — 30,019 utterances,
243,252 words — and detected **1.4% of 2,879 real switches**, scoring 0.1%
*below* a baseline that labels every word with the utterance's matrix
language **[measured]**.

One threshold caused it: sentences under 120 characters were judged as a
single language, and conversational turns are 25–35 characters, so
intra-sentential switching was undetectable by construction. Scanning
every sentence word by word raises switch detection to **22.8%** and
correct labelling of non-matrix words from 9.1% to **43.1%**, costing 0.7%
of monolingual utterances a spurious split **[measured]**.

22.8% is not good, and the remaining ceiling is the word-level identifier
rather than the threshold. So H9 cannot be answered affirmatively on the
current implementation — but the instrument to answer it now exists, and
the defect that prompted this (*"Mimi ni customer wa kawaida"* passing
through untranslated) is fixed and under test.

**H10. Patwa → English is better modelled as dialect normalisation than as
cross-language translation**, given that Patois is English-lexified and
absent from the translation model's inventory. Exploratory.

---

## 4. Project process and design

### 4.1 Runtime pipeline

```mermaid
flowchart TD
    A[Microphone<br/>continuous capture] --> B[Voice activity detection]
    B -->|utterance boundaries| C[Utterance coalescing]
    C --> D[General ASR model<br/>transcript + language]
    D --> E{Specialised model<br/>for this language?}
    E -->|yes| F[Re-transcribe]
    E -->|no| G[Keep transcript]
    F --> H{Empty or degenerate?}
    H -->|yes| G
    H -->|no| I[Transcript]
    G --> I
    I --> J[Text language identification<br/>split into spans]
    J --> K{Span already in<br/>output language?}
    K -->|yes| L[Pass through]
    K -->|no| M[Translate span]
    L --> N[Assemble]
    M --> N
    N --> O[Display:<br/>original + translation]
```

**Design decision to defend.** Whisper-family encoders process a fixed
30-second window regardless of input length, so decode cost is per-call, not
per-second. Chopping speech finely to cut latency multiplies cost per second
and falls behind real time. Batching into whole utterances moved the system
from 1.82× to 0.44× real time **[measured]**. The utterance is therefore the
efficient unit, and the system is consecutive rather than simultaneous by
design.

### 4.2 Experimental process — data to justified result

```mermaid
flowchart LR
    subgraph P1[1 · Data]
        A1[Record register-controlled<br/>sets per language] --> A2[Verbatim human<br/>transcription]
        A3[Public corpora] --> A4[Speaker-disjoint<br/>split]
        A2 --> A5[(Evaluation set)]
        A4 --> A5
        A4 --> A6[(Training set)]
    end
    subgraph P2[2 · Baseline]
        A5 --> B1[Benchmark<br/>off-the-shelf models]
        B1 --> B2[Per language,<br/>per register]
        B2 --> B3[Save every<br/>transcript]
    end
    subgraph P3[3 · Attribution]
        B3 --> C1[WER vs CER:<br/>misheard or mis-segmented]
        B3 --> C2[End-to-end vs<br/>perfect-transcript ceiling]
        B3 --> C3[Translator<br/>in isolation]
        B3 --> C4[Routing<br/>decisions]
    end
    subgraph P4[4 · Intervene]
        C1 & C2 & C3 & C4 --> D1[Identify weakest<br/>component]
        D1 --> D2[Cheapest fix first:<br/>config, routing, vocabulary]
        D2 --> D3[Fine-tune only if<br/>still justified]
    end
    subgraph P5[5 · Justify]
        D3 --> E1[Re-measure on<br/>held-out speakers]
        E1 --> E2{Did the gain reach<br/>the listener?}
        E2 -->|no| D1
        E2 -->|yes| E3[Report with sample<br/>size and interval]
    end
```

### 4.2a The whole pipeline, as it stands

42 own-recorded clips, Swahili and English, output English, specialist
routing on **[measured]**: **48% transcript WER, 57% of meaning retained.**

| Register | Clips | WER | Meaning kept | before the routing fix |
|---|---|---|---|---|
| read | 16 | **26%** | **79%** | 36% / 70% |
| free (spontaneous) | 10 | 47% | 60% | unchanged |
| read-mixed (code-switched) | 16 | **70%** | **33%** | unchanged |

The read row moved because of a routing fix described below; the other two
did not move at all, which is what we should expect — the fix addresses
language identification, and those registers were not failing on that.

Code-switched speech is where the product fails, and it fails at
recognition: no span labelling repairs *"Maanzai imati imejaa. Mtasimama
tumbaka ngara."* This is why the span work under H9, though it quadrupled
switch detection against human labels, moved this number not at all — it
sits downstream of the binding constraint. Reporting that is the point:
an improvement that is real and irrelevant is worth distinguishing from an
improvement that is neither.

**Language misidentification: 2 clips of 16, now 0.** The failure was
not what it first appeared. The detector was not confidently wrong; it was
*unsure* — it reported Bengali at 47%, Arabic at 42% and Persian at 39%
on three English clips. The `sw @100%` visible in the logs was the Swahili
specialist's own self-report after routing. The real defect was in the
fallback: when the detector gave no usable answer, the router walked the
expected languages and took the first with a specialist. Swahili was the
only language with one, so *"this is probably English"* was not an outcome
the code could produce, however plainly English the audio was.

The remedy — decode once per expected language, keep whichever the model
scores higher on its own mean log-probability — was measured before it was
built **[measured]**. On the 16 single-language clips, Whisper's language
argmax was right 10 times; comparing forced decodes was right 16. Cost:
+0.04s per clip, which is near-free because a wrong-language auto-decode
triggers Whisper's temperature retries and is itself slow. After the fix:
`en-02` went from 20% to 100% of meaning retained, `en-03` from 13% to
69%, and no clip in the set is now misidentified.

One known hole remains, and it is a coin flip rather than a bug. `sw-01`
is Swahili decoded as Portuguese (*"Habear e assuboir. O mesmo card
eleu."*). The text identifier splits that garbage 18 characters English to
18 characters Swahili, `max()` breaks the tie toward English, English is
an expected language with no specialist, and the router therefore
concludes nothing needs doing. The text-based guard that protects quiet
English sentences from being sent to a Swahili model is the same guard
that protects this garbage from being re-examined.

### 4.3 Instruments and metrics

Four instruments, because one score cannot attribute failure: **model
comparison** (WER, CER, latency by language and register); **run analysis**
(slices a saved run by category, length, worst cases, without re-decoding);
**end-to-end measure** (how much meaning reaches the listener); and
**translator probe** (what translation loses with no recognition error).

The design element worth highlighting is the **ceiling comparison**.
Scoring output against the reference charges translation error to the
recogniser. Scoring against *the same translator applied to the perfect
transcript* isolates the recogniser's contribution.

Metrics: **WER**; **CER** (the WER–CER gap separates mis-segmentation from
not hearing); **chrF** against the ceiling translation; **latency ratio**
(worst case matters more than mean); and **human adequacy judgement**, which
is unavoidable — chrF scores *"he is not coming"* against *"he is coming"*
at 0.67.

### 4.4 Threats to validity

1. **Sample size** — cells of 8–16 clips; four conclusions already overturned.
2. **Single speaker** in our own set: accent and microphone confounded with everything.
3. **Author-written prompts** — less code-switched than natural speech, and author-chosen vocabulary overlaps the test set, flattering vocabulary-biasing experiments.
4. **Broken ceiling on code-switched input** (H9) — mixed-register meaning figures are measured against a partly faulty reference.
5. **Single-valued language labels** on clips containing two languages — this produced the spurious H4 result.
6. **Non-native reading** — Spanish and Patwa prompts read by non-fluent speakers measure a different accent distribution than native speech, and this must be reported, not glossed.

---

## 5. References

**On provenance:** the system was built from documentation and measurement,
not from literature. Every item below was opened and verified on 18 October
2026. Verify author lists and venues against the publisher's page before
submission; arXiv listings do not always carry final venue details.

### Core papers

1. Radford, A. et al. *Robust Speech Recognition via Large-Scale Weak Supervision.* arXiv:2212.04356 — the recognition architecture; source of the fixed 30-second window constraint. <https://arxiv.org/abs/2212.04356>
2. NLLB Team et al. *No Language Left Behind: Scaling Human-Centered Machine Translation.* arXiv:2207.04672 — the translation model and the FLORES-200 inventory. <https://arxiv.org/abs/2207.04672>
3. Ògúnrèmí, T., Manning, C. D., Jurafsky, D. *Multilingual self-supervised speech representations improve the speech recognition of low-resource African languages with codeswitching.* arXiv:2311.15077 — **closest related work**; four South African languages code-switched with English, up to 20% absolute WER reduction. Supports H8. <https://arxiv.org/abs/2311.15077>
4. Madden, J., Stone, M., Johnson, D., Geddez, D. (Jamaica Artificial Intelligence Association). *Towards Robust Speech Recognition for Jamaican Patois Music Transcription.* arXiv:2507.16834 — 5,110 recordings / 42.58 h; Whisper Large zero-shot 0.89 WER on Patois vs ~0.05 on English; fine-tuned medium ~0.30 WER; power-law scaling. **The evidential basis for every Patwa claim above.** <https://arxiv.org/abs/2507.16834>
5. *Code-Switching in End-to-End Automatic Speech Recognition: A Systematic Literature Review.* arXiv:2507.07741 — survey for positioning related work. We have the listing, not the full text. <https://arxiv.org/abs/2507.07741>
6. Hu, E. J. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685 — the fine-tuning method in O6. <https://arxiv.org/abs/2106.09685>
7. Popović, M. *chrF: character n-gram F-score for automatic MT evaluation.* WMT 2015, ACL Anthology W15-3049. <https://aclanthology.org/W15-3049/>
8. Wanjawa, B., Muchemi, L., Ombui, E. et al. *Kencorpus: A Kenyan Language Corpus of Swahili, Dholuo and Luhya for NLP Tasks.* arXiv:2208.12081. <https://arxiv.org/abs/2208.12081>
9. Ardila, R. et al. *Common Voice: A Massively-Multilingual Speech Corpus.* arXiv:1912.06670 / LREC 2020. <https://arxiv.org/abs/1912.06670>

### Data sources

10. KenSpeech — 5,820 Kenyan Swahili clips with transcripts, CC BY 4.0. <https://huggingface.co/datasets/Kencorpus/KenSpeech>
11. KenCorpus audio — 915 clips, five Kenyan languages, no transcript column. <https://huggingface.co/datasets/Kencorpus/KenCorpus_audio>
12. Kencorpus project page — 176 h collected, 27 h 31 m transcribed Swahili. <https://kencorpus.maseno.ac.ke/corpus-datasets/>
13. FLEURS language inventory — confirms `en_us`, `es_419`, `hi_in`, `ne_np`, `sw_ke`, ~10 h train per language. <https://lhotse.readthedocs.io/en/latest/_modules/lhotse/recipes/fleurs.html>
14. FLORES-200 code inventory — 204 codes; **confirms Jamaican Patois is absent.** <https://huggingface.co/spaces/vsrinivas/Transcribe_English_Audio_into_any_Language/blob/main/Flores200_language_codes.csv>

### Software

faster-whisper / CTranslate2 (int8 CPU inference); lingua-language-detector
(intra-sentential language identification); Hugging Face `transformers` and
`datasets`; FastAPI and Uvicorn.

### Gaps to fill before submission

Simultaneous / streaming speech translation (latency–quality trade-offs —
needed to defend the consecutive design); Sheng and urban African youth
language in NLP; spoken language identification for code-switched audio;
inter-annotator agreement for verbatim transcription of code-switched
speech.
