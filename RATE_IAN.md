# 45 minutes, today — rate 50 pairs

Ian, this is the last missing piece of the paper. Section 6.9 is an
empty box until two people do this. Linus is doing his sheet now.

## What you're looking at

Open `ratings_ian.csv` in Excel or Google Sheets. Fifty rows, two
English columns:

| column | what it is |
|---|---|
| `what_was_meant` | English made from the **correct human transcript** |
| `what_the_system_said` | English made from **what our system heard** |

Both are English. You need no Spanish and no Swahili.

## What to do

Fill the `rating` column with exactly one of:

- **same** — a listener gets the same message
- **partly** — some survives, something important is wrong or missing
- **lost** — a listener is misled, or gets nothing

Use the `notes` column whenever something is odd.

**Two things to watch for.** A missing or added "not" — that reverses a
sentence while the text still looks close. And invented content: the
system sometimes adds a sentence nobody said. Both are failures our
automatic score cannot see, and catching them is the single most useful
thing you can do here.

## Three rules that make it count

1. **Do not discuss any item with Linus until both sheets are back.**
   Whether you two agree independently is the actual result. If you
   converge by talking, the number means nothing.
2. **Do not open `key.json`** if you come across it. It holds the scores
   we are testing against. Seeing them makes your ratings worthless.
3. **Judge what you read, not what you think we want.** A sheet full of
   "same" and a sheet full of "lost" are equally useless. Your honest
   read is the whole point.

## When you're done

Send `ratings_ian.csv` straight back to Linus. That's it — he runs the
scoring.

If you only get through part of it, send what you have. Thirty rated
rows beats fifty rushed ones, and the scoring handles a partial sheet.
