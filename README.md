# Bonga

Real-time multilingual speech translation for how people actually talk.
Listens through the microphone, transcribes as you speak — including when you
switch language mid-sentence — and shows everything in the one language you
chose.

Built in Python with swappable components, so every model in the chain can be
measured and replaced independently.

**Status: Step 4 shipped, and measured.** Web interface with live captions,
a clip player and streaming transcription. The recognition, translation and
language-detection halves have all now been scored against human references.

---

## Start here

Windows + PowerShell, because that is what we all run. `GUIDE.md` has the
longer setup walkthrough and a file-by-file code map; this is the short
version.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts\check_env.py      # before anything else
python scripts\selftest.py       # 179 checks, no models, no mic, ~2s
python scripts\selftest_web.py   # 34 checks, no models, no mic
python scripts\serve.py          # then open http://127.0.0.1:8000
```

Run both self-tests after **any** change. They take seconds and they have
caught every class of bug in this project that was otherwise invisible until
someone was staring at a wrong translation and blaming the model.

**If the page loads but says "disconnected":** you installed `uvicorn`
without `[standard]`. It cannot serve WebSockets and the whole page runs
over one. `requirements.txt` pins the right thing; `serve.py` now checks and
tells you.

### The models

Nothing is bundled. First run downloads roughly 3.5 GB: `whisper-small`
(~480 MB, int8), `whisper-tiny` for live captions, and
NLLB-200-distilled-600M (~2.5 GB). `scripts\fetch_models.py` pulls them
ahead of time so a demo never waits on a download.

The Swahili fine-tune lives in `models\` and is **not in git** (`.gitignore`
excludes `models/`). Ask Linus for it, or rebuild it with
`scripts\convert_model.py`. Without it everything still runs — Swahili just
goes through the general model.

### The test sets

`testset*\` folders are **not in git** either (`.gitignore` excludes `*.wav`
and `*.mp3`). Rebuild them yourself:

```powershell
python scripts\fetch_fleurs.py --langs es,sw,hi,ne --eval-out testset_fleurs
python scripts\fetch_kencorpus.py --eval-out testset_ken
```

Bangor Miami is different — see **Data and licences** below.

---

## What the web UI does

```powershell
python scripts\serve.py
python scripts\serve.py --host 0.0.0.0    # reach it from your phone on the same wifi
```

- **Live captions that settle.** A small model re-reads the sentence you are
  still speaking. Words that two consecutive decodes agree on are frozen and
  drawn solid; the unsettled tail is faded. Settings → *Live caption style*
  switches between **Settled** (steady, one update behind) and **Immediate**
  (every word as it is heard, rewrites itself).
- **Play a recorded clip instead of talking.** The footer has a filter box,
  a picker over every clip in `testset*\`, an **Open a file** button and
  drag-and-drop. A clip is replayed on its own timeline through the same
  agreement and the same display as the microphone, with an audio player so
  you can hear what is being transcribed.
- **Code-switching on screen.** A mixed turn shows its spans:
  `[ES] Buenos días, necesito ir al hospital  [EN KEPT] but I have no insurance`.
- **Responsiveness presets.** Settings → *Responsiveness* sets the four waits
  between you stopping and the translation appearing, and prints the
  arithmetic. The measured decode time is shown beside the captions.

**What it cannot do:** word-by-word captions at the speed you actually talk.
Whisper's encoder always runs over a 30-second window however short your
sentence is, so one caption update costs a fixed amount on CPU — that number
on screen *is* the frame rate. Removing it needs a streaming architecture
(CTC or transducer), not tuning. That is future work, and it would mean
giving up the Whisper fine-tune, which does not transfer.

---

## The scripts

Run anything with `--help`. Everything prints what the number means, not
just the number.

**Setup and models**

| | |
|---|---|
| `check_env.py` | run before installing anything |
| `fetch_models.py` | download the weights ahead of time |
| `convert_model.py` | Hugging Face → CTranslate2 for a fine-tune |
| `selftest.py` | 179 checks: no models, no mic, no downloads |
| `selftest_web.py` | 34 checks on the server, socket and clip player |

**Running it**

| | |
|---|---|
| `serve.py` | the web interface |
| `listen.py` | continuous listening in the terminal |
| `demo_once.py` | one clip through the whole pipeline |
| `languages.py` | the per-language model registry |

**Getting data**

| | |
|---|---|
| `fetch_fleurs.py` | FLEURS read speech, any language, speaker-disjoint split |
| `fetch_kencorpus.py` | KenSpeech Swahili |
| `fetch_miami.py` | Bangor Miami Spanish–English conversation |
| `record_set.py`, `record_test.py` | record your own |
| `make_dataset.py` | build a fine-tuning set |

**Measuring**

| | |
|---|---|
| `compare_models.py` | WER/CER per model on a clip folder |
| `end_to_end.py` | the whole pipeline, scored on meaning kept |
| `score_translation.py` | chrF against human English, translator vs recogniser |
| `score_spans.py` | `lid.py` against per-word human labels |
| `probe_language_id.py` | does forced decoding beat Whisper's language argmax |
| `error_profile.py` | what *kind* of errors a run made |
| `rescore_run.py` | re-score saved transcripts after fixing a reference |
| `check_proposal.py` | which hypotheses in the proposal have evidence |

---

## Results so far

Numbers below supersede the older per-step measurements further down this
file, which were taken on smaller or differently-built test sets. The
proposal and its hypothesis numbering are in `PAPER_PROPOSAL.md`.

### Pinning the spoken language is backwards on code-switched speech

117 code-switched Spanish–English clips from Bangor Miami, five speakers,
`whisper-small`:

| | WER |
|---|---|
| pin Spanish (`--source es`) | 67.0% |
| pin nothing (`--source auto`) | 59.0% |
| the pipeline — constrain to {es, en}, decide per utterance | 54% |

Pinning makes Whisper *translate* the embedded English into Spanish instead
of transcribing it. Constraining the candidate set without forcing a choice
beats both extremes. Unpinned has a much worse tail, though: that run
produced Japanese, Dutch, Indonesian, Urdu, Swedish, Greek and Catalan.

The 54% comes from `end_to_end.py`, a different harness from
`compare_models.py` — confirm on identical footing before it goes in a paper.

### Spontaneous speech is roughly ten times harder than read speech

Same model, same language: **6.9% WER** on read Spanish from FLEURS,
**59–67%** on spontaneous code-switched Spanish. That gap, not the language,
is the problem this project exists for.

### End to end

117 clips, `--expect es,en --out en`: **54% transcript WER, 53% meaning
kept**. With the wrong `--expect` (the default `sw,en`) the same clips scored
83% WER and 27% meaning — Whisper labelled Spanish as Swahili at 100%
confidence, the Swahili specialist rewrote it as fluent Swahili, and NLLB
turned that into confident English nonsense. A one-flag misconfiguration cost
more than any model choice in this project. `end_to_end.py` now warns.

### H9 is not supported — the span detector does not earn its keep

`lid.py` against 30,019 human-labelled Bangor Miami utterances, 243,252
words:

| | |
|---|---|
| matrix-language baseline | 97.5% |
| `lid.py` | 97.8% |
| switches detected | 22.8% |
| monolingual utterances left whole | 99.3% |

Broken down: `lid.py` **fixes 2,578 embedded words** the baseline gets wrong
and **breaks 1,839 matrix words** the baseline gets right — net 739 words out
of 243,252. It is conservative (it rarely chops a clean sentence) but it
misses more than three switches in four, and its worst cases are whole
utterances handed the wrong single language.

A cleanly measured negative result on a large human-labelled corpus, and more
useful than a weak positive: it says where the effort should go.

### Translation is not the bottleneck

chrF against human English (FLEURS is n-way parallel, so the English sentence
already exists): the translation ceiling is flat at **60.8–64.2%** across
Spanish, Swahili, Hindi and Nepali. Recognition carries the entire
cross-language disparity.

---

## Data and licences

**Read this before sharing anything from `testset*\` or `Miami\`.**

| Source | Licence | Can we redistribute? |
|---|---|---|
| FLEURS | CC BY 4.0 | yes, with attribution |
| KenSpeech | **CC BY 4.0** | yes, **attribution required wherever the data or anything trained on it appears** |
| Bangor Miami | TalkBank terms, behind a login | **no — each person downloads it themselves** |

Bangor Miami media sits behind a TalkBank account. Do not pass the audio or
the derived clips around; run `fetch_miami.py` yourself after downloading the
recordings you need. Cite it wherever the data or anything trained on it
appears:

> Deuchar, M. & Parafita Couto, M. C. *Bangor Miami Corpus.* TalkBank.
> doi:10.21415/T5J01D

`ATTRIBUTION.txt` is written beside every fetched test set. Keep it there.

**A standing rule for this project:** a model-drafted transcript never
becomes a training label until a human has marked it checked. Correcting a
model with its own output is how it learns its own mistakes.

---

## Sharing the code

The repository is <https://github.com/linus-kanyingi/Bonga>. Push and pull —
do not pass zips around. `.gitignore` already excludes the things that must
not travel: `.venv/`, `models/`, `cache/`, `recordings/`, and every `*.wav`
and `*.mp3`. Everything excluded is either rebuildable from the fetch
scripts or is someone else's licensed data.

The working folder is around 3.8 GB with the caches and test sets in it. The
code is a few megabytes.

---

## Build plan

| Step | What ships | State |
|-----|-----|-----|
| 0 | Environment check, mic capture, recording test | done |
| 1 | Mic → transcribe → translate, one clip at a time, with timings | done |
| 2 | Benchmark by language, per-language model registry | done |
| 3 | Continuous listening with voice activity detection | done |
| 4 | Web UI — conversation-first, model settings in a separate panel | done |
| 4b | Live captions, clip player, streaming agreement, measurement harness | **you are here** |
| 5 | Two-way conversation and text-to-speech | |
| 6 | Streaming recogniser — captions at speaking speed | future work |

The ordering is deliberate. We test existing models before training anything,
and we measure before we optimize.

---

## Architecture

```
microphone
    │
    ▼
bonga.audio      capture, device selection, level metering
    │            (Step 3: voice activity detection, streaming)
    ▼
bonga.asr        speech → text, mixed languages and all
    │            backend: faster-whisper (CPU int8)
    ▼
bonga.lid        WHERE the speaker switched language
    │            backend: lingua (text spans)
    ▼
bonga.mt         each span → the one chosen output language
    │            backends: NLLB-200-600M (quality) | Opus-MT (speed)
    ▼
bonga.tts        (Step 5) output text → speech
```

Each layer sits behind a small interface, so swapping faster-whisper for a
cloud API, or NLLB for a fine-tuned model, touches one file.

## The core rule

**The listener picks one output language, and everything arrives in it —
no matter how many languages the speaker used.**

This is deliberately *not* "detect the language and translate to the other
one". People here speak Swahili and English in the same sentence, and a
Hindi speaker talking to friends mixes Hindi and English the same way. A
pipeline built around one language per utterance cannot represent that.

So Bonga transcribes whatever mix it hears, finds where the language
changes, and translates each piece into your chosen language:

| you speak | you select | you read |
|---|---|---|
| Swahili | English | English |
| English + Swahili | English | English — your English words kept verbatim |
| English + Swahili | French | French, both halves |
| English + Swahili | `original` | exactly as you said it, mixed |

Two details that matter:

**Parts already in your language are not re-translated.** If you said
something in English and asked for English, those words pass through
untouched. Round-tripping them through the translator would paraphrase your
own sentence back at you.

**The output language does not have to be one that was spoken.** Speak
English and Swahili, read French.

```powershell
python scripts\demo_once.py --output en
python scripts\demo_once.py --output fr
python scripts\demo_once.py --output original
```

---

## Step 4 — the web interface

```powershell
pip install -r requirements.txt      # uvicorn[standard], not plain uvicorn
python scripts\serve.py
```

Open <http://127.0.0.1:8000>. Press Start and talk.

The conversation screen holds the conversation and nothing else: what you
said, what it became, and one selector for the language you want to read.
Everything technical lives in a settings drawer.

**The microphone stays on the server side.** Streaming audio out of a
browser and back would add a network hop, a codec and a resampling step to a
pipeline whose whole budget is a few seconds — and the browser is on the
same machine anyway. The page is the screen and the controls.

```powershell
python scripts\serve.py --host 0.0.0.0     # read it from your phone on the same wifi
```

Models load when you press Start, not when the server boots, so the page
comes up instantly and tells you what it is loading.

---

## Step 3 — just talk

```powershell
python scripts\listen.py --output en --expect sw,en
```

No Enter key. It hears when you start and stop, and translates each
utterance while you carry on with the next one.

**Consecutive, not simultaneous.** You speak, you pause, the translation
appears about three seconds later. That is what the hardware allows, and the
reason is worth knowing: Whisper encodes a fixed 30-second window no matter
how much audio you give it. Measured here, a 4.6s clip ran at 0.53x and a
25s clip at 0.14x — same model, same machine. Chopping speech into small
pieces to "reduce latency" would multiply the cost per second and fall
behind immediately. The whole utterance is the efficient unit.

Three threads, because transcription takes seconds and the microphone must
not stop while it happens:

```
capture thread   PortAudio -> queue of raw blocks
segment loop     blocks -> 30ms frames -> VAD -> whole utterances
worker thread    utterances -> pipeline -> results
```

The worker is single-threaded on purpose. Two Whisper decodes at once on a
CPU do not go twice as fast, they contend. What matters is the backlog: if
utterances arrive faster than they are processed, Bonga says so and drops
rather than building an invisible lag.

Tuning worth knowing:

```powershell
python scripts\listen.py --silence 500        # snappier, cuts you off more
python scripts\listen.py --silence 1000       # patient, better for slow speech
python scripts\listen.py --sensitivity 2.5    # noisier room
python scripts\listen.py --max-utterance 15   # shorter hard cut
```

At the end it reports whether it actually kept up.

### Measured

A live session, `--batch 5 --silence 1000`, Swahili and English mixed:

| | |
|---|---|
| speech captured | 58.4s |
| time processing | 25.5s |
| kept up at | **0.44x realtime** |
| dropped | none |

An earlier run of the same kind managed 1.82x and fell behind. The
difference was not the model — it was utterance length. Each decode costs
about 3.8s whatever it contains, so utterances averaging 2.27s could never
keep up, and batching them to ~6.5s fixed it without changing a single
model.

---

## Step 0 — setup

### 1. Create a virtual environment

Open PowerShell in this folder (`Documents\Bonga`) and run:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activate script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`.

### 2. Check the environment before installing anything

```powershell
python scripts\check_env.py
```

It will report Python version, RAM, disk, microphones, and which packages are
missing. Nothing is installed yet, so most will show `[MISSING]` — that is
expected. **Paste the whole output into the chat.**

### 3. Install the Step 0 packages

```powershell
python -m pip install --upgrade pip
pip install numpy sounddevice soundfile
```

### 4. Test the microphone

```powershell
python scripts\record_test.py --list
```

Note the index of the mic you want. Windows lists the same physical mic several
times under different host APIs; prefer **WASAPI** where there is a choice.

Then record five seconds of Swahili and five of English:

```powershell
python scripts\record_test.py --label sw1 --seconds 5 --device 1
python scripts\record_test.py --label en1 --seconds 5 --device 1
```

Drop `--device` to use the system default.

The script reports the level in dBFS. Around **-30 to -15 dBFS** is healthy.
Below -60 means the mic captured silence and we have the wrong device.

Play the files in `recordings\` back. If you hear yourself clearly, Step 0 is
done — **report the levels and we move to Step 1.**

Keep those recordings. They become the first entries in our test set.

---

## Step 1 — the pipeline

### 1. Install the models

torch must come from the CPU index, otherwise pip pulls ~2.5 GB of unusable
CUDA wheels:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Then confirm nothing is missing:

```powershell
python scripts\check_env.py
```

### 2. Run the self-test first

```powershell
python scripts\selftest.py
```

115 checks, about a second, no models and no microphone. It exercises
output-language routing, code-switched input, sentence splitting, audio file
handling, and how the pipeline behaves on silence, on weak detection, and on
a translator that throws. If this fails, the problem is the
code, not the models — worth knowing before a 3.5 GB download.

### 3. Download the models first, on their own

```powershell
pip install hf_xet          # several times faster HF downloads
python scripts\fetch_models.py
```

~3.5 GB into `%USERPROFILE%\.cache\huggingface`. Downloads resume where they
stopped, so a dropped connection costs you one file, not the whole lot.
`--check` reports what is already cached.

Doing this separately matters: model loading must be completely finished
before anything asks you to speak, or the first latency measurement includes
a multi-gigabyte download and tells you nothing.

### 4. Translate something

```powershell
python scripts\demo_once.py
```

Speak, press Enter.

Useful variations:

```powershell
# keep going, clip after clip — closest thing to a real conversation
python scripts\demo_once.py --loop

# re-run on audio you already have: repeatable, no mic, no talking
python scripts\demo_once.py --file recordings\sw1-20260912-120000.wav

# pick the language you want to read
python scripts\demo_once.py --output fr

# the speed/quality knobs
python scripts\demo_once.py --asr-model tiny     # much faster, much worse
python scripts\demo_once.py --asr-model medium   # slower, better Swahili
python scripts\demo_once.py --mt opus            # small fast translator
python scripts\demo_once.py --beam 5             # better decoding, ~2x slower
```

### 5. What to look at in the output

Every run prints timings:

```
  timings
    audio             4.10s
    transcribe        2.30s   (0.56x realtime)
    translate         0.80s
    total             3.15s   (0.77x realtime)
```

**Realtime factor is the number that decides Step 3.** Below 1.0 means the
machine transcribes faster than you speak, so streaming can keep up. Above
1.0 means it falls further behind the longer you talk, and we need a smaller
model, fewer beams, or shorter chunks before live mode is worth building.

The header also shows the detected language and how confident Whisper was.
Below 60% gets flagged — that usually means the clip was short or noisy,
not that the model is broken.

---

## Step 2 — measuring the gap

### What the first real run showed

Seven clips on an Intel CPU, whisper-small int8, greedy:

| | |
|---|---|
| Transcribe time | ~3.4 s regardless of clip length (10 s or 25 s of audio) |
| Realtime factor | 0.14x – 0.34x typical |
| Worst case | 0.98x on one clip |
| English accuracy | good — near-verbatim |
| Swahili accuracy | bad — long stretches of invented words |

Two conclusions, and they point in opposite directions.

**Speed is a solved problem.** At 0.16x realtime there is roughly 6x of
unused headroom. Whisper decodes in 30-second windows, which is why a 25 s
clip costs about the same as a 10 s one. We are nowhere near the CPU limit.

**Swahili accuracy is the bottleneck.** Same microphone, same voice, same
session: English comes back clean, Swahili comes back as "Lakin niko sasa
sinan bumi yaksema". That rules out the mic, the levels, and the accent —
whisper-small simply has weak Swahili.

The one 0.98x clip was not longer, it was *harder*. When a decode looks bad,
Whisper silently retries the same window at six increasing temperatures. That
is a 10x latency spike, and it is a quality signal wearing a latency costume.
`--no-fallback` caps it.

### What to do about it

Spend the headroom on a bigger model. `medium` is roughly 3x slower than
`small`, which on these numbers means about 0.5x realtime — still
comfortably live, and materially better at Swahili.

```powershell
python scripts\fetch_models.py --asr-model medium
python scripts\compare_models.py --models small,medium --source sw
```

Pin the language with `--source`. Auto-detection was returning 33-84%
confidence on code-switched clips, and one clip came back as Sinhala.
Leaving detection on measures two failures at once.

### Result: medium's cost depends on whether you pin the language

| run | small | medium |
|---|---|---|
| 18 clips, auto-detect | 0.26x avg / 1.18x worst | 1.07x avg / **4.37x worst** |
| 2 clips, `--source sw` | 0.29x avg / 0.40x worst | **0.67x avg / 0.84x worst** |

The first row looked fatal. The second row is workable.

The difference is Whisper's temperature retries. On a decode it is unsure
about — and an unpinned language makes it much less sure — it silently
re-runs the same window up to six times. Pinning the language removes most of
those retries, and medium drops from 1.07x to 0.67x.

So medium is *possible*, but with no headroom: 0.84x worst case leaves almost
nothing for translation on top, and none for streaming overlap. Treat it as
the ceiling, not the default.

### The remaining lever: different weights, same size

A fine-tuned `small` runs at exactly small's speed — the architecture is
unchanged, only the weights differ. That is the one move that can buy Swahili
accuracy without costing latency.

```powershell
python scripts\convert_model.py --list
python scripts\convert_model.py PaschalK/whisper-swahili-small
python scripts\compare_models.py --models small,models\whisper-swahili-small-ct2 --source sw --only-referenced
```

faster-whisper runs CTranslate2 models, so HF fine-tunes need converting
once. `convert_model.py` does that and prints the command to measure the
result.

A caution on the large-v3-turbo Swahili fine-tunes: turbo shrinks the
*decoder*, not the encoder, and on CPU the encoder is a large share of the
cost. Given medium's 24-layer encoder already ran at 1.07x, a 32-layer one is
unlikely to fit. Measure before believing it.

### The blended number was hiding the real problem

First scored run, `--source sw`, two code-switched clips:

| | small | medium |
|---|---|---|
| blended WER | 59.9% | 45.4% |

Splitting one clip by language tells a completely different story:

| portion | small, with `--source sw` |
|---|---|
| English half | **0.0%** — perfect |
| Swahili half | **100.0%** — every word wrong |

And forcing Swahili actively damages English in the same clip: on clip 2's
English portion, `small` scored 47.4% WER — it turned "or is it morning or is
it evening" into "orizit muli orizit imiwe". The same portion under `medium`
scored 5.3%.

So there are two separate failures, and averaging them together measures
neither:

1. `small` cannot do Swahili at all. Not "weakly" — 100% word error.
2. Pinning a language corrupts the *other* language in a mixed sentence.

Both test clips mixed English and Swahili mid-sentence, which is how people
actually speak here — but it is not what the app is for. Bonga's use case is
two people who each speak *one* language. Measuring on code-switched clips
answers a question we are not asking.

### Recording a test set that measures the right thing

```powershell
python scripts\record_set.py --lang sw
python scripts\record_set.py --lang en
```

It shows a sentence, you read it, it records and writes the reference
automatically — because the sentence was known before you spoke. No
transcribing by hand, no unconsciously cleaning up what you said, and every
clip strictly one language.

```powershell
python scripts\compare_models.py --clips "testset\sw-*.wav" `
    --references testset\references.json --models small,medium
```

### Getting a real accuracy number

Side-by-side transcripts show you the difference; Word Error Rate measures
it. That needs a reference — someone has to write down what was actually
said. There is no way around it.

```powershell
python scripts\compare_models.py --init-references
```

That writes `recordings\references.json` with one entry per clip. Type what
you really said, verbatim, including the false starts. Four or five filled in
is enough to separate "the model is weak" from "that clip was mumbled".

Then re-run the comparison and you get WER per clip and per model, with the
edit types broken out — substitutions mean mishearing, insertions usually
mean hallucination.

### Superseded: the language-pair model

Earlier versions used a `--pair en,sw` bounce — hear one language, translate
to the other. That is gone. It could not represent a sentence containing both
languages, which is most sentences here. See **The core rule** above.

`--source` still exists, but only as a testing tool: pinning one language
measurably damages the other half of a mixed sentence (47.4% WER versus 5.3%
on the same English words), so it is never the right setting for real use.

---

## Measured: Swahili, 8 clean clips, language pinned

| model | WER | CER | speed | worst |
|---|---|---|---|---|
| whisper-small (stock) | 93.3% | 14.2% | 0.42x | 0.80x |
| whisper-medium (stock) | 66.9% | 11.9% | 1.44x | 1.85x |
| **ASR-Swahili-Small (fine-tuned)** | **37.1%** | **5.9%** | **0.51x** | **0.67x** |

The fine-tune beats stock `small` by 2.5x on WER and 2.4x on CER at
essentially the same speed, and beats `medium` on both while running 2.8x
faster. One clip came back exactly right, 0% WER.

This is the registry's whole thesis working: same size, same speed,
different weights.

Two other things that run proved:

**Pinning the language was worth as much as changing the model.** Unpinned,
the same clips came back in Portuguese, Arabic and Telugu script, and `small`
ran at 0.99x. Pinned, everything stayed Swahili and `small` ran at 0.42x.

**Whisper always processes a 30-second window.** These clips average 4.6s,
so a 4s clip costs nearly what a 25s clip costs. That is why short clips show
much worse ratios than long ones, and it is a hard constraint on streaming:
chunking speech into 2-second pieces would be ruinously expensive.

### The cost of specialising

A model fine-tuned on Swahili buys that accuracy by specialising, and what it
usually gives up is every other language. That is a problem here specifically,
because code-switched speech puts both languages in ONE utterance and only one
model gets to run.

So measure it before trusting the registry entry:

```powershell
python scripts\record_set.py --lang en
python scripts\compare_models.py --clips "testset\*.wav" --models "small,@sw"
```

With more than one language in the test set, the summary adds a per-language
breakdown and says plainly when no single model wins everything.

---

## Language support is not one number

The thing that took a while to see: "Whisper is bad at this" is not a property
of Whisper, it is a property of Whisper **for a given language**. Its training
data is overwhelmingly English and major European languages. Same model, same
machine, same speaker:

| tier | languages | what to expect at `small` |
|---|---|---|
| strong | English, Spanish, French, Portuguese, German, Italian, Dutch | usable as-is |
| good | Russian, Polish, Ukrainian, Turkish, Japanese, Chinese, Indonesian | usable; errors on names and numbers |
| fair | Hindi, Arabic, Korean, Vietnamese, Thai, Persian, Bengali, Tamil, Urdu | needs `medium` or a specialised model |
| weak | **Swahili**, Amharic, Somali, Yoruba, Hausa, Zulu | stock Whisper is not usable |

So there is no single "make it better" fix, because there is no single quality
level to fix. Spanish and French will likely work today at `small`; Swahili
will not, at any size that fits this CPU.

The design consequence is a per-language model registry rather than one global
model choice:

```powershell
python scripts\languages.py                 # the whole table
python scripts\languages.py --weak          # only what needs work
python scripts\languages.py --register sw models\whisper-sw-ct2 --wer 0.22
```

Register a better model for Swahili and Swahili improves while nothing else
changes. Register one for Hausa later and the same thing happens again. That
is the shape the project needs to serve thirty languages rather than two.

**The tiers are expectations, not measurements.** They exist to decide what to
test first. `compare_models.py` produces real numbers, and a measured number
always outranks a tier — which is why `--register` stores the WER alongside
the model.

---

## Known constraints

- **CPU only.** Every model choice here is bounded by that. `small` is the
  largest Whisper that keeps up with speech on a CPU; `medium` is about 3x
  slower and will lag.
- **Swahili in Whisper is weaker than English.** Measuring exactly how much
  weaker is the entire point of Step 2 — that measurement is what tells us
  whether fine-tuning is worth it, and on what.
- **Opus-MT's Swahili pair is `swc` (Congo Swahili)** in Helsinki's naming.
  It is the pair that actually exists, and it handles standard Kiswahili
  acceptably, but it is not the same dialect. Step 2 measures the cost.
- **Language detection needs a few seconds of audio.** Whisper guesses from
  the opening window, so one-word clips are unreliable. Bonga flags a weak
  guess rather than silently translating from the wrong language.
