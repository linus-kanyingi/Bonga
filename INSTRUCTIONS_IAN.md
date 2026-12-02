# Recording Patois clips — what to do

Ian — this should take about an hour, and there is **no transcription
work**. You read prepared sentences, so the reference text is already
known.

## Before you start, two honest things

**Only do this if you actually speak Patois.** Not "can do the accent" —
speak it. If you don't, the recordings measure someone performing a
language rather than speaking it, and that is worse than having no data.
Say so and we will drop it; nothing else in the project depends on it.

**This measures recognition only.** Patois has no code in NLLB, so the
translation stage of our pipeline cannot run on it at all. We are not
going to produce a Patois translation number, and the paper will say so.
What we get is the first real measurement of how badly speech recognition
handles a language with essentially no support — which is the end point
of the whole argument the project is making.

---

## 1. Get set up

You need Python 3.11, the repo, a quiet room and whatever microphone you
normally use. A headset is better than a laptop mic; a phone held close
is better than a laptop mic too.

```
git clone https://github.com/linus-kanyingi/Bonga
cd Bonga
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\check_env.py
```

If `check_env.py` complains about your microphone, fix that before going
further.

## 2. Build the reading sheet

```
python scripts\fetch_patois.py
```

This tries to download JamPatoisNLI, a published Patois dataset, and turns
it into 60 numbered blocks of about ten seconds each.

**If the download fails** — likely, and not a problem — write your own
sentences instead, one per line in a text file, and run:

```
python scripts\fetch_patois.py --from-file my_sentences.txt
```

Your own sentences are honestly better evidence, because they are
certainly natural. Aim for 60 to 150 short sentences; the script packs
them into clips. Write things you would actually say — asking directions,
complaining about a price, talking about your day. Mixing in English the
way you normally would is fine and in fact useful, since that is what the
project is about.

Either way you end up with `testset_patois\recording_sheet.md`. Open it.

## 3. Read the sheet first

Before recording anything, read through it. **If a line is not something
you would ever say, change it** in your sentences file and rebuild, or
just tell us. A sentence you have to perform measures the wrong thing.
This matters more than getting to 60.

## 4. Record

```
python scripts\record_set.py --prompts-file testset_patois\prompts.json --outdir testset_patois --count 60
```

It shows one block at a time, you press Enter, speak, press Enter again.
It handles the file naming and writes the reference text for you.

Four things that affect the result more than you'd think:

- **Read at your normal speed.** Do not enunciate for the machine. A model
  that only works when you speak carefully is not a model that works.
- **Say the whole block as one continuous take**, not sentence by sentence.
- If you fumble, just redo that one — it will ask.
- Keep the same distance from the mic throughout. Changing it mid-session
  adds a variable we cannot separate from the language.

You can stop and resume. `--start 25` picks up at block 25.

## 5. Check it

```
python scripts\fetch_patois.py --check
```

This tells you if any clips are missing, if any are in the wrong format,
and how many minutes you recorded. Fix anything it flags.

## 6. Send it back

Commit and push, or zip `testset_patois\` and send it. It will be small —
sixty ten-second clips is about ten minutes of audio.

```
git add testset_patois
git commit -m "Patois read clips, 60"
git push
```

Note `.gitignore` excludes `*.wav`, so you will need `git add -f
testset_patois` to include the audio, **and that is a decision to make
deliberately**: your voice goes into a repository. If you would rather it
did not, zip it and send it directly instead.

---

## What happens to it

It becomes a test set, not training data. Sixty clips cannot train
anything. We score it with:

```
python scripts\compare_models.py --clips "testset_patois\*.wav" --source en
```

`--source en` is deliberate — Whisper has no Patois, so we tell it the
nearest language it does have and measure how far off it lands. The
interesting number is the gap between word error rate and character error
rate: a big gap means it heard the sounds and spelled them in English, a
small gap with high character error means it did not hear them at all.

Anything you record stays a reference only after a human has checked it.
We do not let model output become its own training label.
