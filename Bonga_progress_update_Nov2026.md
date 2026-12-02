# Bonga — what to change in the progress report and the slides

Written 9 November 2026, against the drafts in Drive. Everything below is
**measured and reproducible** from the scripts in this repository; the run
archives are in `testset\runs\` and `testset\end_to_end.json`.

Both drafts are good. They are also out of date: they were written before
the Bangor Miami corpus, the FLEURS fetch, the router fix and the span
scoring. Three things the drafts list as *planned* have now been **done**,
and one of them came out **against** our hypothesis.

---

## 0. The headline changes

| The draft says | What we now know |
|---|---|
| "The central pending comparison is Spanish–English versus Swahili–English" | Done. 117 Spanish–English clips, 5 speakers, Bangor Miami. |
| "test whether preserving already-target-language spans outperforms whole-utterance translation; that benefit is currently an assumption" | Measured. **H9 is not supported.** |
| "Spanish, read: 0 recorded, 12 planned" | 240 FLEURS clips fetched across 4 languages; no Spanish recording needed. |
| "read Swahili ≈30% WER, ≈71% meaning" | Still right, and now one cell of a three-register table. |
| "market/matatu speech ≈32% meaning" | That cell is **read code-switched**, not spontaneous. Worth correcting. |

---

## 1. Verified numbers

### 1.1 Register, in-house Swahili–English (42 clips, after the router fix)

| Register | n | WER | Meaning kept |
|---|---|---|---|
| Read, monolingual | 16 | 30.0% | 71.3% |
| Read, code-switched | 16 | **71.4%** | **32.3%** |
| Spontaneous | 10 | 46.6% | 60.0% |
| All | 42 | 49.7% | 53.8% |

**The interesting line is the middle one.** Code-switching hurts *more than
spontaneity does*: read code-switched speech is worse on both measures than
unscripted monolingual-ish speech. That is the project's thesis showing up
in its own data, and the draft does not say it anywhere.

### 1.2 Spontaneous code-switched Spanish–English (Bangor Miami, 117 clips, 5 speakers)

| | WER | Meaning kept |
|---|---|---|
| Whole pipeline, `--expect es,en` | 54.1% | 52.7% |

### 1.3 Read speech versus spontaneous code-switched speech, same language, same model

| | WER |
|---|---|
| Spanish, read (FLEURS, 60 sentences) | **6.9%** |
| Spanish–English, spontaneous code-switched (Miami, 117 clips) | **54–67%** |

Roughly a tenfold gap on the same model and the same language. This is the
single clearest number in the project.

### 1.4 Pinning the spoken language is backwards on code-switched speech

Same 117 clips, `whisper-small`:

| Configuration | WER |
|---|---|
| Pin Spanish (`--source es`) | 67.0% |
| Pin nothing (`--source auto`) | 59.0% |
| Constrain to {es, en}, decide per utterance | 54.1% |

Pinning makes Whisper *translate* embedded English into Spanish instead of
transcribing it. Constraining the candidate set without forcing a choice
beats both extremes. Caveat for the paper: the 54.1% comes from a different
harness (`end_to_end.py`) than the other two (`compare_models.py`), and
unpinned decoding has a far worse tail — that run emitted Japanese, Dutch,
Indonesian, Urdu, Swedish, Greek and Catalan.

### 1.5 H9 is not supported — the span detector does not earn its keep

`lid.py` against **30,019 human-labelled utterances, 243,252 words** (Bangor
Miami per-word language labels):

| | |
|---|---|
| Matrix-language baseline (label every word the majority language) | 97.5% |
| `lid.py` | 97.8% |
| Switches detected | 22.8% |
| Monolingual utterances left whole | 99.3% |

Broken down: `lid.py` **fixes 2,578 embedded words** the baseline gets wrong
and **breaks 1,839 matrix words** the baseline gets right — a net gain of
**739 words out of 243,252**. It is conservative (it almost never chops a
clean sentence) but it misses more than three switches in four.

This is a clean negative result on a large human-labelled corpus. Report it
as such. It is more useful than a weak positive because it says where the
effort should go.

### 1.6 Translation is not the bottleneck

chrF against the human English sentence (FLEURS is n-way parallel, so the
English already exists for every clip). Translation ceiling — the translator
given a *perfect* transcript:

| Language | Ceiling (chrF) |
|---|---|
| Spanish | 61.8% |
| Swahili | 60.8% |
| Hindi | 64.2% |
| Nepali | 62.3% |

Flat across four languages of very different resource levels. **Recognition
carries the entire cross-language disparity.** The translator is not what
separates Swahili from Spanish.

### 1.7 The routing fix (an engineering result worth one line)

The language router had two defects: it fell back to the first expected
language with a specialist regardless of evidence, and it paid for the same
decode twice. Fixing both, on the in-house 42:

| | WER | Meaning |
|---|---|---|
| Before | 59.7% | 50.0% |
| After | 49.7% | 53.8% |

Read-register WER went 46.0% → 30.0%. Forced-decode language identification
beat Whisper's own language argmax 20/26 against 16/26 on the probe set.

---

## 2. Report — section-by-section edits

### Abstract — replace the results sentence

The current sentence stops at the old preliminary numbers. Replace from
"Early tests report…" to the end of that sentence with:

> Measurements separate the stages. On read speech the pipeline reaches
> 6.9% word error rate for Spanish, but on spontaneous code-switched
> Spanish–English conversation the same model reaches only 54%, with 53% of
> meaning retained. Within a controlled Swahili–English set, read
> code-switched speech (71.4% WER) is harder than spontaneous monolingual
> speech (46.6% WER), indicating that language mixing, not spontaneity
> alone, drives the loss. The translation stage is not the bottleneck: its
> ceiling is flat at 60.8–64.2% chrF across four languages of very different
> resource levels. A span-level language identifier, tested against 243,252
> human-labelled words, improves word-level language accuracy by only 0.3
> points over a matrix-language baseline and detects 22.8% of switches, so
> the assumed benefit of span-aware translation is not supported at this
> stage.

### Data — add two rows and correct one

Add to the public-dataset table:

> **Bangor Miami** — Spanish–English bilingual conversation, Miami. 69
> transcripts, 48,521 utterances, 7% code-switched, 89 speakers, with
> per-word language labels. Used for both audio evaluation (117 clips, 5
> speakers, speaker-disjoint) and as ground truth for span-level language
> identification (30,019 utterances). Behind a TalkBank account; not
> redistributed.

Correct the in-house table: Spanish is no longer "0 recorded / 12 planned".
We fetched **240 FLEURS clips** across Spanish, Swahili, Hindi and Nepali
with gender-balanced, speaker-disjoint sampling, and **114 KenSpeech**
Swahili clips, so no Spanish recording was needed.

State the split rule explicitly, because it is a strength: splits are
**speaker-disjoint by hash threshold per speaker**, so a speaker's side does
not change when more data is added.

### Methods — add three paragraphs

> **Model routing.** A general model transcribes first and is also used as
> the language detector. Where the detector is not decisive, each expected
> language is decoded once and the one the model scores highest on its own
> duration-weighted mean log-probability is kept. On a 26-clip probe this
> identified the language correctly 20 times against 16 for Whisper's own
> language argmax.
>
> **Live captioning.** Captions use LocalAgreement-2 (Macháček et al.,
> 2023): a small model re-decodes the growing buffer, and a word is
> displayed as settled once two consecutive decodes agree on it in the same
> position. Settled words are never revised. The cost is one decode of
> latency per word.
>
> **A measured latency floor.** Whisper's encoder always runs over a
> 30-second window regardless of utterance length, so one caption update
> costs a fixed amount on CPU. This sets a hard floor on caption latency
> that no parameter changes: word-level simultaneity would require a
> streaming architecture rather than tuning.

### Experiments and Results — this section needs the most work

Keep Experiment 1 (batching) as it is. Replace Experiment 2 and the
"next experiments" paragraph with Experiments 2–5 drawn from §1 above:

- **Experiment 2 — register.** The three-register table (§1.1). Finding:
  code-switching costs more than spontaneity.
- **Experiment 3 — high- versus low-resource code-switching.** §1.2 and
  §1.3. State the confound plainly: the Spanish–English set is spontaneous
  Bangor Miami and the Swahili–English set is read in-house, so register and
  corpus are not held constant. The high-resource pair did better *on the
  harder register*, which is suggestive but not conclusive.
- **Experiment 4 — language pinning.** §1.4.
- **Experiment 5 — span-level language identification (H9).** §1.5. Report
  the negative result.

Then keep one forward-looking paragraph: the remaining comparison is
Swahili–English *spontaneous* against Spanish–English *spontaneous* on
matched registers, which needs register-matched Swahili recording.

### Conclusion — the honest summary

> Three results stand out. Recognition, not translation, carries the
> cross-language gap: the translation ceiling is flat across four languages
> while recognition varies by an order of magnitude. Code-switching is a
> larger source of loss than spontaneity in our controlled set. And the
> span-level language identification on which span-aware translation depends
> does not currently outperform a trivial matrix-language baseline, so that
> part of the design is unsupported by our own measurements. We report it
> because a negative result on 243,252 human-labelled words is more
> informative than a weak positive.

### Future Work — replace with what is actually left

> Four things remain. First, register-matched Swahili–English spontaneous
> recording, so the cross-language comparison holds register constant.
> Second, a stronger span-level language identifier, or the removal of span
> machinery in favour of the matrix-language baseline it fails to beat.
> Third, a streaming recogniser — a CTC or transducer architecture — to
> remove the fixed caption-latency floor imposed by Whisper's 30-second
> encoder window; this would mean giving up the Whisper fine-tune, which
> does not transfer across architectures. Fourth, a transcript correction
> interface for acquiring register-matched code-switched data, which exists
> in no public corpus for Swahili–English. Model-drafted transcripts will
> not be used as training labels until a human has marked them checked.

### References — add four

> Deuchar, M., & Parafita Couto, M. C. *Bangor Miami Corpus.* TalkBank.
> doi:10.21415/T5J01D
>
> Conneau, A., et al. (2023). FLEURS: Few-shot Learning Evaluation of
> Universal Representations of Speech. SLT 2022. arXiv:2205.12446
>
> Macháček, D., Dabre, R., & Bojar, O. (2023). Turning Whisper into
> Real-Time Transcription System. IJCNLP-AACL 2023. arXiv:2307.14743
>
> Goyal, N., et al. (2022). The FLORES-101 Evaluation Benchmark for
> Low-Resource and Multilingual Machine Translation. TACL.
> arXiv:2106.03193

---

## 3. Slides — compliance gaps first

The assignment lists 13 required slides. The deck has 15 and is missing
three required items:

1. **Slide 1 is missing the course number and section, the semester/year and
   the presentation date.** Add them.
2. **There is no Presentation Outline slide** (required, slide 3). The
   current slide 3 is Research Questions — keep it, insert an outline
   before it.
3. **Team Contributions is missing entirely** (required, slide 11), and
   the **References slide (14) is empty**.

### Typos to fix before presenting

| Slide | Text | Problem |
|---|---|---|
| 1 | "Code-switched speech and stuff" | placeholder subtitle, in the title slide |
| 7 | "…consecutive, not simultaneous, translation.tive, not simultaneous." | duplicated fragment |
| 10 | "…does not always improve the final result. insufficient." | stray word |
| 10 | "…separately from recognition.ated independently of ASR." | duplicated fragment |

### Slides to replace

**Slide 9 — Experiment 1** keep as is.

**Slide 10 — replace "Experiment 2: Translation quality" with a register
table:**

> **Register, not language, is the variable**
> Swahili–English, 42 clips, same model
>
> | Register | WER | Meaning kept |
> |---|---|---|
> | Read, monolingual | 30.0% | 71.3% |
> | Read, code-switched | 71.4% | 32.3% |
> | Spontaneous | 46.6% | 60.0% |
>
> *Code-switching costs more than spontaneity does.*

**Insert a slide — the tenfold gap:**

> **The same model, the same language**
> Spanish, read (FLEURS): **6.9% WER**
> Spanish–English, spontaneous code-switched (Bangor Miami, 117 clips):
> **54% WER**
>
> *That gap is the problem this project exists for.*

**Insert a slide — the negative result. Present it; it is the strongest
methodological point in the deck:**

> **What we expected, and what we found**
> Span-level language ID, tested against 243,252 human-labelled words
>
> | | |
> |---|---|
> | Matrix-language baseline | 97.5% |
> | Our span detector | 97.8% |
> | Switches detected | 22.8% |
>
> *Fixes 2,578 embedded words, breaks 1,839 others. Net +739 of 243,252.*
> *H9 is not supported, and we are reporting it.*

**Slide 12 — Next steps**, replace with: register-matched Swahili
spontaneous recording; a stronger span detector or none; a streaming
recogniser to remove the latency floor; a correction interface for data that
no corpus has.

**Slide 14 — References**, fill from the report's reference list.

**Add a Team Contributions slide** before References.

---

## 4. What we should not claim

Keep these out, or hedge them explicitly. A supervisor will find them.

- **The Spanish/Swahili comparison is confounded.** Different corpus,
  different register, different speakers. It is suggestive, not conclusive.
- **Five speakers is five speakers.** The Miami set is dominated by two
  (56 and 31 of 117 clips). Say so.
- **Do not quote a real-time factor from the unpinned run.** Per-clip times
  in that run drift from 3s to 12s and back, which is thermal throttling on
  the laptop, not the model.
- **The 54.1% and the 59.0%/67.0% come from different harnesses.** Say so,
  or re-run on identical footing before the final report.
- **"Meaning kept" is chrF against a human English sentence**, not a human
  adequacy judgement. The report promises human judgements; we have not done
  them yet.
