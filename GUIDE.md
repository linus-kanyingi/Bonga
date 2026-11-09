# Bonga: getting started and code map

Two parts: how to get the project running from the zip, and what every file does.

---

## Part 1: Opening the project from the zip (Windows)

**You need:** Python 3.11 ([python.org](https://www.python.org/downloads/); tick *"Add python.exe to PATH"* during install), a microphone, about 6 GB of free disk space, and an internet connection for the first run.

### 1. Unzip

Extract the zip somewhere simple, for example `Documents\Bonga`. Then open PowerShell in that folder: in File Explorer, open the folder, click the address bar, type `powershell` and press Enter.

### 2. Delete the old `.venv` folder if the zip has one

A virtual environment only works on the computer that created it, because it has Linus's paths built in. If you see a `.venv` folder, delete it. You'll make a fresh one next.

### 3. Create and activate your own environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`. **Run this activate step every time you open a new PowerShell window.**

### 4. Install the packages (the order matters)

```powershell
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Install torch first, from the CPU link. Otherwise pip downloads about 2.5 GB of graphics-card files you can't use.

### 5. Check everything is in place

```powershell
python scripts\check_env.py
python scripts\selftest.py
```

`check_env` lists anything that's missing. `selftest` runs about 130 checks in a second, with no models and no mic. **If selftest fails, stop and report it.** That means a code problem, not a setup problem.

### 6. Download the models (one time, about 3.5 GB)

```powershell
python scripts\fetch_models.py
```

If the connection drops, run the same command again. It resumes where it stopped.

### 7. The Swahili model

Check whether the zip has a `models\ASR-Swahili-Small-ct2` folder.

- **If it does:** nothing to do.
- **If it doesn't** (it's 238 MB, so it may have been left out), build it:

  ```powershell
  pip install ctranslate2
  python scripts\convert_model.py Mollel/ASR-Swahili-Small
  ```

  This downloads a community Swahili model and converts it into the format Bonga runs.

### 8. Run it

```powershell
python scripts\record_test.py --list      # find your mic's number
python scripts\serve.py                   # start the web app
```

Open <http://127.0.0.1:8000> in a browser, press **Start**, and talk.

The terminal version, with no browser:

```powershell
python scripts\listen.py --output en --expect sw,en
```

---

## Part 2: How it works

Everything follows one path:

```
microphone ──> detect speech ──> transcribe ──> find languages ──> translate ──> screen
 (capture)       (vad)          (asr/router)       (lid)            (mt)        (web)
```

1. **Capture** reads audio from the mic continuously.
2. **Voice activity detection (VAD)** decides when someone starts and stops talking, and cuts the audio into utterances.
3. **Transcription** uses a general Whisper model, which also detects the language. If the speech is Swahili, a Swahili-trained model redoes it.
4. **Language identification** finds where the speaker switches language inside a sentence ("nimeenda *meeting* hiyo").
5. **Translation** converts only the parts that aren't already in the listener's chosen language. English stays English; Swahili gets translated.
6. **Display** shows the original words and the translation.

`pipeline.py` does steps 3-5 for one piece of audio. `stream.py` wraps it so it runs continuously on live speech.

---

## Part 3: What each file does

### The app: `bonga\`

| File | What it does |
|---|---|
| `config.py` | All the settings in one place. It holds the list of 31 supported languages and their codes, plus the defaults: which model, beam size, output language. **Start reading here.** |
| `pipeline.py` | **The heart of Bonga.** Takes audio in and returns transcript plus translation. Handles the "only translate what isn't already in your language" rule. |
| `stream.py` | Makes it live. Runs three threads at once (mic, speech detection, transcription) so the mic never stops while a sentence is being processed. |
| `lid.py` | Language identification on *text*. Splits a sentence into Swahili parts and English parts. |
| `registry.py` | Remembers which model is best for each language, stored in `models\registry.json`. |
| `metrics.py` | Scoring: word error rate, character error rate and chrF. Used to measure accuracy honestly. |
| `prompts.py` | The sentences you read aloud when recording test clips, plus the "talk freely about..." scenarios. |
| `vocab.py` | Word lists (prices, numbers, transport, market) used to nudge recognition toward the words people actually say in those places. |

### Speech recognition: `bonga\asr\`

| File | What it does |
|---|---|
| `base.py` | The shape every recogniser must follow. Swapping in a new model means writing one class. |
| `whisper_local.py` | Runs Whisper on the CPU (faster-whisper, int8). |
| `router.py` | Runs the general model first, then hands the audio to the Swahili specialist when that will do better. |

### Translation: `bonga\mt\`

| File | What it does |
|---|---|
| `base.py` | The shape every translator must follow, plus a detector for broken "repeating" translations. |
| `nllb_local.py` | Meta's NLLB translator, covering about 200 languages. **The default.** |
| `opus_local.py` | Opus-MT, a smaller alternative for single language pairs. |

### Audio: `bonga\audio\`

| File | What it does |
|---|---|
| `capture.py` | Records from the microphone; loads and saves WAV files. |
| `devices.py` | Lists microphones and picks the right one. |
| `vad.py` | Detects when speech starts and ends. It adapts to background noise, so a cough or a passing bus isn't treated as a sentence. |

### Web interface: `bonga\web\`

| File | What it does |
|---|---|
| `server.py` | The FastAPI server. Sends transcripts to the browser live over a WebSocket. |
| `static\index.html` | The page you see: the flowing transcript, a live caption line, the language picker and a settings drawer. |

### Scripts: `scripts\` (the things you run)

**Setup**

| Script | Use it to |
|---|---|
| `check_env.py` | Check Python, RAM, disk, mics and missing packages |
| `selftest.py` | Run ~130 automatic checks. Run it after any code change. |
| `fetch_models.py` | Download the models before first use |
| `convert_model.py` | Convert a Hugging Face Whisper model into the format Bonga runs |
| `record_test.py` | Test the mic and list devices |

**Using Bonga**

| Script | Use it to |
|---|---|
| `serve.py` | Start the web app, the normal way to use Bonga |
| `listen.py` | Live translation in the terminal |
| `demo_once.py` | Record one clip, then transcribe and translate it, with timings |

**Collecting data**

| Script | Use it to |
|---|---|
| `record_set.py` | Record test clips, either reading prompts (`--set sw`, `--set market`) or talking freely (`--free`) |
| `make_dataset.py` | Package recorded clips into a training dataset |
| `languages.py` | See or register the best model per language |

**Measuring accuracy**

| Script | Use it to |
|---|---|
| `compare_models.py` | Compare models on the test clips (word error, speed) |
| `explain_run.py` | Slice the last comparison by prompt set, clip length or worst clips, without re-running models |
| `end_to_end.py` | Measure what the listener actually reads: the full pipeline, scored against a perfect-transcript translation |
| `probe_translator.py` | Test the translator alone, to see how much meaning it loses without any recognition errors |

### Data folders

| Folder | What's in it |
|---|---|
| `testset\` | Test clips (`.wav`) plus `references.json`, which records what was really said in each |
| `recordings\` | Audio saved from live sessions |
| `dataset\` | Training data built by `make_dataset.py` |
| `models\` | Converted models and `registry.json` |

---

## Where things stand

Measured on 42 test clips (read Swahili, read English, market/matatu speech and free talk):

- **English** works well with the general model.
- **Clean read Swahili** is decent: about 30% word error, and about 71% of the meaning reaches the listener.
- **Market and matatu speech is the weak spot**, at about 32% meaning kept.
- The latest finding is that the **translator (NLLB)** now loses more than recognition does. Near-perfect Swahili transcripts still come out as wrong English. `probe_translator.py` is the next thing to run.

## A suggested reading order for the code

1. `bonga\config.py`: the settings and vocabulary
2. `bonga\pipeline.py`: the whole flow for one clip
3. `bonga\asr\router.py` and `bonga\lid.py`: how languages are handled
4. `bonga\stream.py`: how it runs live
5. `bonga\web\server.py`: how it reaches the browser
