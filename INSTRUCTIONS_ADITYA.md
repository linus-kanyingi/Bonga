# Experiment 8 — do humans agree with our automatic score?

Aditya — this is the last unclaimed item from our "Before final
submission" slide, and it needs no microphone, no quiet room and no
Spanish.

**You fill in one sheet: your own.** There is one sheet per person, and
nobody fills more than one. Yours is 50 rows and takes about 45 minutes.
Budget another hour or so on top for handing the other sheets out and
running the scoring.

**Two raters is enough.** Three is tighter, but the scoring works fine
with two, so do not hold the experiment up waiting for a third person.
One rater is not enough — the headline result is whether independent
people agree with each other, and with a single rater there is nothing
to compare.

## Why it exists

Every "meaning kept" number in our report is **chrF** — character n-gram
overlap between what the pipeline produced and what it would have produced
from a perfect transcript. It is automatic, and it has a known blind spot:
a dropped "not" reverses a sentence while barely moving the score.

Our progress report already admits this in the Limitations section. This
experiment turns that admission into a measurement.

## What raters actually compare

Two English texts, side by side:

| column | what it is |
|---|---|
| `what_was_meant` | English produced from the **correct human transcript** |
| `what_the_system_said` | English produced from **what the system heard** |

Both are English, so **no rater needs Spanish or Swahili.** The only
question is whether recognition damage changed the message.

## Build the sheets

```
python scripts\build_rating_sheet.py --count 50 --raters 3 --names aditya,linus,ian
```

This writes `ratings\ratings_<name>.csv` for each rater, plus
`ratings\key.json`.

**Do not give anyone key.json.** It holds the chrF scores, and the whole
point is that raters cannot see the number they are testing.

Two things the script does on purpose. It samples **across the score
range** rather than at random, so the sheet contains clips the metric
rated badly as well as clips it rated well — a random sample of mostly-good
output would not test the disagreement we are looking for. And it **shuffles
each rater's row order differently**, so agreement cannot come from
position.

## The scale

Three points, no comfortable middle:

- **same** — a listener would get the same message
- **partly** — some of it survives; something important is missing or wrong
- **lost** — a listener would be misled, or get nothing

Fill the rating column with one of those three words. The notes column is
free text and worth using when something is odd.

**Watch for two specific failures**, because they are the ones chrF cannot
see and they are the most quotable results this experiment can produce.

*Negation.* A missing or added "not" reverses a sentence while barely
moving the character overlap.

*Invention.* The recogniser sometimes adds a sentence nobody said. Item 26
of the current sheet is a real example: the speaker said only "What? But
no matter, when you move every weekend I'm there", and the system produced
"- What? - I'm not sure. But just like you do every weekend, I'm there."
The "I'm not sure." is fabricated. A rater catches that instantly; chrF
counts it as a few extra characters.

Note either case in the notes column.

Rate independently. Do not discuss items while rating — if the raters
converge by talking, the agreement number means nothing.

## Which sheets are the real ones

These sheets are built from `testset/end_to_end_colab.json` — the run with
the corrected language detector, which is the system we are submitting
(51% transcript WER, 53% meaning kept, 117 clips).

**If you received an earlier zip, delete it.** The first version was built
from the November run with the old detector, and 32 of its 50 clips now
produce different output. Rating those would describe a configuration we
are not shipping.

Two clips are deliberately held out of the sheets, and both reasons are
recorded on the rows themselves in the results file rather than hidden in
the script:

- one clip whose text the run log cut off at 180 characters — a rater
  would mark it "lost" because the logger truncated it, not because the
  system failed;
- one clip where the translator renders the Spanish diminutive "negrito"
  as an English racial slur. It stays in the results, so no reported
  average changes, but it is not going into a spreadsheet handed to a
  teammate. It is worth a sentence in the Limitations section in its own
  right: a translation system that introduces a slur that was not in the
  speech is a harm the chrF score cannot see at all.

## Score it

```
python scripts\score_ratings.py
```

It reports, in this order:

1. **Whether the raters agree with each other** (pairwise agreement and
   Fleiss' kappa). Read this first. If agreement is poor, the correlation
   below is not worth reading — and that is itself a finding worth
   reporting: it would mean "did the meaning survive" is not a
   well-defined question for code-switched speech.
2. **Whether chrF separates what humans separate** — the mean chrF of the
   clips humans called same, partly and lost. If those three numbers are
   far apart, the automatic score is tracking something real.
3. **Where they disagree**, including an automatic check for clips where a
   negation appears on one side and not the other.

## Writing it up

Experiment 8 in `Bonga_Final_Report_DRAFT.docx` is a highlighted TO FILL
block. It needs: how many clips, how many raters, the scale, how sheets
were distributed, then the three results above.

One sentence you must include, or a reviewer will find it: **both sides of
every pair are machine translations**, one of them from a perfect
transcript. So this validates whether chrF tracks human judgement of
*recognition damage*. It says nothing about whether our translations are
good in absolute terms. Those are different claims.

## If you want a second job

Nobody has rehearsed the Zoom demo. Run it start to finish on a machine
that isn't Linus's — `python scripts\serve.py`, press **Get ready**, wait
for "Ready", pick a clip, press **Play it** — and write down what breaks.
You would also be the first person to use the interface who did not build
it, which is the only way to find out whether it makes sense to anyone
else.

There is also a five-minute job: re-run Experiment 4's third row through
`compare_models.py` so all three rows come from the same harness. It
deletes a sentence of hedging from the paper.
