# Slide deck — paste-ready text

Against the deck in Drive (15 slides). Your template is Slidesgo, so this is
text to paste into the existing design rather than a replacement file.

Required by the assignment and **currently missing**: course number and
section, semester/year and presentation date on slide 1; a Presentation
Outline slide; a Team Contributions slide; and the References slide is empty.

---

## Fix first — four paste artefacts

| Slide | Currently reads | Should read |
|---|---|---|
| 1 | "Code-switched speech and stuff" | see below |
| 7 | "...consecutive, not simultaneous, translation.tive, not simultaneous." | "Processing complete utterances avoids repeated encoder calls. This is consecutive translation, not simultaneous." |
| 10 | "...does not always improve the final result. insufficient." | "Better recognition does not always improve the final result." |
| 10 | "...separately from recognition.ated independently of ASR." | "Translation must be evaluated separately from recognition." |

---

## Slide 1 — Title

> **Real-Time Speech Translation**
> Classification and Transcription of Code-Switched Speech
>
> Linus Kanyingi · Ian Adams · Aditya Yadav
> CSC 457/557 — Section [FILL IN]
> Fall 2026
> Advisor: Dr. Lina Chato
> Presented [FILL IN DATE]

---

## Slide 3 — NEW: Presentation Outline

Insert before Research Questions; renumber what follows.

> **Outline**
>
> 1. Inspiration and goal
> 2. Research questions and related work
> 3. Data
> 4. Method and evaluation design
> 5. Experiments and results
> 6. Conclusion and limitations
> 7. Future work
> 8. Team contributions · References · Q&A

---

## Slide 5 — Data, replace the numbers

> **Data sources**
>
> **Public corpora**
> FLEURS — 240 clips, Spanish / Swahili / Hindi / Nepali
> KenSpeech — 114 Kenyan Swahili clips, speaker-disjoint
> Bangor Miami — 117 Spanish–English conversation clips, 5 speakers
>  …plus 30,019 utterances with per-word language labels
> FLORES-200 — human English reference for every FLEURS clip
>
> **Recorded in-house**
> 8 Swahili read · 8 English read
> 16 Swahili–English read code-switched
> 10 Swahili–English spontaneous
>
> All splits speaker-disjoint. 16 kHz mono, 3–15 s.

Note for the speaker: Spanish recording is no longer needed — FLEURS and
Bangor Miami replaced it, which is why the "20 clips planned" line is gone.

---

## Slide 5b — NEW: what one data point looks like

From the meeting: show a sample instance rather than a full graph, and say
what we did to the data.

> **One clip, one row**
>
> `mia-spa-zeledon01-00167308.wav`
> transcript — "que by the way se vino ilegal"
> labels — lang `es` · register `free` · speaker `CAR` · mixed `true`
> spans — `[es] que` `[en] by the way` `[es] se vino ilegal`
>
> **What we did to it**
> resampled to 16 kHz mono · register labelled · FLEURS sampled alternating
> male/female · Miami spans parsed from CHAT with millisecond offsets ·
> splits speaker-disjoint by hash
>
> Most corpora arrived transcribed. The in-house spontaneous clips did not,
> and were transcribed by hand — which is why that cell is the smallest.

The per-word spans are the point of this slide: that field is what makes the
H9 experiment possible at all.

---

## Slide 5c — BACKUP: dataset composition figure

`figures\dataset_composition.png` is ready to drop in. Decide at 11:30
whether she wants the figure or the sample row; the deck reads fine with
either, or both.

> **513 clips · 96.8 minutes**
> [figure]
>
> 88% of our audio is read speech. The two conditions the project exists
> for — code-switched and spontaneous — are 12%.

Say out loud: *"This imbalance isn't a choice. It's what public corpora
contain, and it's why the rest of our recording effort goes to spontaneous
code-switched Swahili–English rather than to more read speech."*

---

## Slide 10 — REPLACE with the register result

> **Register, not language, is the variable**
> Swahili–English · 42 clips · same model
>
> | Register | WER | Meaning kept |
> |---|---|---|
> | Read, monolingual | 30.0% | 71.3% |
> | **Read, code-switched** | **71.4%** | **32.3%** |
> | Spontaneous | 46.6% | 60.0% |
>
> Code-switching costs more than spontaneity does.

Say out loud: *"The middle row is the finding. Mixing languages hurt us more
than people talking naturally did."*

---

## Slide 10b — NEW: the tenfold gap

> **Same model. Same language.**
>
> Spanish, read aloud (FLEURS) — **6.9% WER**
> Spanish–English, real conversation (Bangor Miami, 117 clips) — **54% WER**
>
> The difficulty is in the material, not the language.

---

## Slide 10c — NEW: the negative result

This is the strongest methodological slide in the deck. Present it.

> **What we expected, and what we found**
> Span-level language ID vs. 243,252 human-labelled words
>
> | | |
> |---|---|
> | Matrix-language baseline | 97.5% |
> | Our span detector | 97.8% |
> | Switches detected | 22.8% |
>
> Fixes 2,578 embedded words. Breaks 1,839 others.
> Net gain: 739 words out of 243,252.
>
> **H9 is not supported — and we are reporting it.**

Say out loud: *"We assumed span-aware translation would beat translating the
whole utterance. Measured against a trivial baseline on a quarter of a
million human-labelled words, it does not."*

---

## Slide 10d — NEW: the result that revised itself

`figures\switch_roc.png`. This is the strongest slide in the deck — it shows
you checked your own negative result instead of filing it.

> **Then we checked whether we had just tuned it badly**
> [ROC figure]
>
> | | |
> |---|---|
> | Word level — is this word foreign? | **AUC 0.974** |
> | Utterance level — is there a switch? | **AUC 0.897** |
> | lid.py as shipped | 22.8% of switches at 0.5% false splits |
> | Threshold retuned, scored on held-out half | **36.7% at 0.3%** |
>
> The signal was there. Our decision rule was throwing it away.

Say out loud: *"The 22.8% was one operating point. Swept across every
threshold, the detector has an AUC of 0.97 at the word level — it is not
blind. We picked the cut-off on one half of the data and scored it on the
other half it had never seen: 1.6 times the switches, for fewer false
splits. So the approach is sound and our implementation is not. That is a
different conclusion with a different fix, and we would have reported the
wrong one if we had stopped at a single number."*

If she asks why ROC here and not for the recognition numbers: recognition
and translation emit free text, not a thresholded decision with a score
behind it, so a ROC curve is undefined for them — that is why they are
scored with WER, CER and chrF.

### Backup slide — the operating points (keep hidden unless asked)

If she asks "why is recall only 37% when the AUC is 0.97", show this. It is
the same curve, read as a table.

> **What the curve costs at each setting** — utterance level
>
> | Allow this many false splits | We find this many switches |
> |---|---|
> | 0.5% (where we ship) | 38% |
> | 1% | 49% |
> | 2% | 66% |
> | 5% | 76% |
> | 10% | 81% |
>
> Word level at 0.5%: **72%** of embedded words.

The answer to give: *"AUC is the whole curve. Recall at 0.5% false splits is
one point on it, and we deliberately chose a very strict one — a false split
chops a clean sentence and sends half of it to the wrong translator, which
the listener sees, whereas a missed switch degrades quietly. Allow 2% and we
find 66%. That trade is now a measured dial rather than a guess."*

---

## Slide 11 — Limitations, replace with the current ones

> **What these numbers do not show**
>
> **Confounded comparison** — the Spanish set is spontaneous public data,
> the Swahili set is read in-house recording. Register is not held constant.
>
> **Few speakers** — two speakers supply 87 of the 117 Miami clips.
>
> **chrF, not humans** — "meaning kept" is an automatic score. Human
> adequacy judgements are still to be collected.
>
> **Small in-house cells** — 10 to 16 clips per register.

---

## Slide 12 — Next steps

> **What remains for Week 15**
>
> 01 Record register-matched Swahili–English spontaneous speech — no public
>  corpus has it
> 02 Replace the span detector, or drop the span machinery for the baseline
>  it failed to beat
> 03 Collect human adequacy judgements to validate chrF
> 04 Adapt the weakest measured component and re-evaluate end to end

---

## Slide 13 — Conclusion, replace

> **Where we stand**
>
> Recognition, not translation, carries the gap — the translation ceiling is
> flat at 60.8–64.2% chrF while recognition varies tenfold.
>
> Code-switching costs more than spontaneity.
>
> Our span detector does not beat a trivial baseline, so part of our own
> design is unsupported.
>
> A single wrong parameter cost more than any model choice: 54% → 83% WER,
> and the output stayed fluent and confident.

---

## Slide — NEW: Team Contributions (required, before References)

Three strands, from the group meeting. Put the right name against each.

> **Team contributions**
>
> **[NAME]** — data collection, experiments and comparative analysis
>
> **[NAME]** — system architecture, pipeline, evaluation harness, web
> interface
>
> **[NAME]** — user interface and presentation materials
>
> Each member can describe at least one experiment end to end.

---

## Slide 14 — References, currently empty

> Radford et al. (2022). *Robust Speech Recognition via Large-Scale Weak
> Supervision.* arXiv:2212.04356
>
> NLLB Team et al. (2022). *No Language Left Behind.* arXiv:2207.04672
>
> Conneau et al. (2023). *FLEURS.* arXiv:2205.12446
>
> Deuchar & Parafita Couto. *Bangor Miami Corpus.* TalkBank.
> doi:10.21415/T5J01D
>
> Wanjawa et al. (2022). *Kencorpus.* arXiv:2208.12081
>
> Macháček, Dabre & Bojar (2023). *Turning Whisper into Real-Time
> Transcription System.* arXiv:2307.14743
>
> Ògúnrèmí, Manning & Jurafsky (2023). arXiv:2311.15077
>
> Popović (2015). *chrF.* WMT 2015
>
> Hu et al. (2021). *LoRA.* arXiv:2106.09685
>
> Madden et al. (2025). arXiv:2507.16834
>
> Template design: Slidesgo. Icons: Flaticon, Freepik.

---

## If you demo live

1. Settings → expect `sw, en`; routing **on**; caption style **Immediate**.
2. Speak the line you already tested — it worked.
3. Switch to a clip: `mia-spa-zeledon01-01747204.wav` (0% WER, keeps "fire
   extinguishers" as an English span), then
   `mia-spa-zeledon01-00167308.wav` ("que by the way se vino ilegal").
4. One honest failure: `mia-spa-herring03-01126773.wav` comes out in
   Japanese when nothing is pinned. That is your argument for constraining
   the expected languages, shown live.

Do not quote a real-time factor from the unpinned run — those timings drift
from 3 s to 12 s within the run, which is the laptop throttling, not the model.
