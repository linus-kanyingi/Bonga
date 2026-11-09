"""Bonga — measure what the listener actually reads.

Everything we have measured so far scores the TRANSCRIPT. But nobody using
Bonga reads the transcript. They read a translation, in a language they
chose, of something someone said near them. That is the product, and it is
not what WER measures.

The gap is not academic. On the market and matatu clips we measured 72%
WER against 25% CER — the model was hearing the sounds and putting the word
boundaries in the wrong places. Swahili is agglutinative, so "nishuke
nitembee" coming back as "ni shuka ni tambae" scores 100% wrong and may
translate to the same English sentence. A month of data collection aimed at
that 72% could buy nothing a listener would notice.

So this runs the whole pipeline and compares two English outputs:

    HEARD    what a listener sees now
    CEILING  what a listener would see if recognition were perfect
             (the same translator, run on the written reference)

Comparing against the CEILING rather than against the reference is the
point. The translator has its own error rate, and charging that to the ASR
would send us off fixing the wrong component.

    python scripts\\end_to_end.py --clips "testset\\*.wav" --limit 12
    python scripts\\end_to_end.py --clips "testset\\free-*.wav" --out en

Read the output. The score sorts the list; it does not tell you whether a
sentence survived. "He is not coming" and "he is coming" score 0.67
against each other and mean opposite things.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.audio import load_audio  # noqa: E402
from bonga.config import SAMPLE_RATE, ASRConfig, BongaConfig  # noqa: E402
from bonga.metrics import chrf, word_error_rate  # noqa: E402
from bonga.pipeline import BongaPipeline  # noqa: E402
from bonga.prompts import REGISTERS  # noqa: E402
from bonga.vocab import describe as describe_vocab  # noqa: E402
from bonga.vocab import hotwords_for  # noqa: E402


def load_references(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception:
        return {}
    out = {}
    for key, value in raw.items():
        if isinstance(value, str):
            out[key] = {"text": value, "lang": None, "kind": None}
        elif isinstance(value, dict):
            out[key] = {"text": str(value.get("text", "")),
                        "lang": value.get("lang"),
                        "kind": value.get("kind")}
    return out


def kind_of(name: str, references: dict) -> str:
    """Same filename fallback compare_models uses, so the tables agree.

    Without it every clip recorded before the tag existed lands in one
    bucket called '?', which is how the last run reported 26 clips of
    English, Swahili and free speech as if they were one thing.
    """
    kind = (references.get(name, {}) or {}).get("kind")
    if kind:
        return kind
    if name.startswith("free-"):
        return "free"
    if any(name.startswith(f"{reg}-") for reg in REGISTERS):
        return "read-mixed"
    return "read"


def band(score: float) -> str:
    if score >= 0.80:
        return "the same thing"
    if score >= 0.60:
        return "mostly there"
    if score >= 0.40:
        return "half lost"
    return "gone"


def spread(clips: list, references: dict, limit: int) -> list:
    """Take `limit` clips ACROSS the categories, not the first `limit`.

    This used to be clips[:limit], and with the default limit of 12 over a
    42-clip set that meant the alphabetically first twelve: all eight
    English clips, four spontaneous ones, and not a single Swahili read
    clip. The summary then printed a "read" row covering 8 clips that were
    entirely English, and reported 32% WER against 50% from an earlier run
    over the whole set — a difference that was the sampling, not the
    system.

    Round-robin over (language, kind) buckets, deterministically, so a
    limited run is a small version of the full run instead of a corner
    of it.
    """
    buckets = {}
    for clip in clips:
        entry = references.get(os.path.basename(clip), {})
        key = (entry.get("lang") or "??", kind_of(os.path.basename(clip),
                                                 references))
        buckets.setdefault(key, []).append(clip)

    chosen, order = [], sorted(buckets)
    while len(chosen) < limit and any(buckets[k] for k in order):
        for key in order:
            if buckets[key] and len(chosen) < limit:
                chosen.append(buckets[key].pop(0))
    return sorted(chosen)


def main() -> int:
    p = argparse.ArgumentParser(description="Measure the end-to-end output")
    p.add_argument("--clips", default=os.path.join("testset", "*.wav"))
    p.add_argument("--references", default=None,
                   help="default: references.json beside the clips")
    p.add_argument("--out", default="en", help="output language (default en)")
    p.add_argument("--expect", default="sw,en",
                   help="languages in the room, for routing and detection")
    p.add_argument("--model", default=None, help="override the ASR model")
    p.add_argument("--limit", type=int, default=12,
                   help="how many clips (0 for all); each costs seconds. "
                        "Spread across languages and registers, not taken "
                        "from the top of the list")
    p.add_argument("--kind", default=None,
                   help="only clips of this kind: read, read-mixed, free")
    p.add_argument("--hotwords", default=None,
                   help="bias recognition toward a vocabulary: money, "
                        "transport, market, work, greeting, street, "
                        "matatu, all")
    p.add_argument("--save", default=os.path.join("testset", "end_to_end.json"))
    args = p.parse_args()

    clips = sorted(glob.glob(args.clips))
    if not clips:
        print(f"\n  No clips matched {args.clips}\n")
        return 2

    ref_path = args.references or os.path.join(
        os.path.dirname(clips[0]) or ".", "references.json")
    references = load_references(ref_path)

    clips = [c for c in clips
             if references.get(os.path.basename(c), {}).get("text", "").strip()]
    if args.kind:
        clips = [c for c in clips
                 if kind_of(os.path.basename(c), references) == args.kind]
    if args.limit:
        clips = spread(clips, references, args.limit)

    if not clips:
        print("\n  Nothing to measure — no clips with a written reference.\n")
        return 2

    expected = tuple(x.strip() for x in args.expect.split(",") if x.strip())
    config = BongaConfig(output_lang=args.out, expected_langs=expected)
    if args.model:
        config.asr = ASRConfig(model_size=args.model)
    if args.hotwords:
        try:
            config.asr.hotwords = hotwords_for(args.hotwords)
        except ValueError as exc:
            print(f"\n  {exc}\n")
            return 2

    print()
    print("=" * 74)
    print("  BONGA — end to end, what the listener reads")
    print("=" * 74)
    print(f"  clips        {len(clips)}")
    print(f"  output       {args.out}")
    print(f"  expecting    {', '.join(expected)}")

    # The expected set decides which specialist may run. Point it at the
    # wrong languages and Whisper labels Spanish as Swahili at 100%, the
    # Swahili model rewrites it as fluent Swahili, and NLLB turns that
    # into confident English nonsense — 27% meaning retained, with no
    # error anywhere. The clips know their own language; say so.
    labelled = sorted({(e.get("lang") or "") for e in references.values()
                       if isinstance(e, dict)} - {""})
    unexpected = [c for c in labelled if c not in expected]
    if unexpected:
        print()
        print(f"  WARNING: these clips are labelled "
              f"{', '.join(labelled)}, and --expect says "
              f"{', '.join(expected)}.")
        print(f"  {', '.join(unexpected)} cannot be recognised or routed "
              f"correctly, and the")
        print("  output will be fluent nonsense rather than a visible error.")
        print(f"    python scripts\\end_to_end.py --clips \"{args.clips}\" "
              f"--expect {','.join(labelled)} --out {args.out}")
        print()
    if args.hotwords:
        print(f"  vocabulary   {args.hotwords} — {describe_vocab(args.hotwords)}")
    print("  loading models (translation is downloaded on first use)...")

    pipeline = BongaPipeline(config=config)
    pipeline.warmup(args.out)

    rows = []
    for index, clip in enumerate(clips, start=1):
        key = os.path.basename(clip)
        entry = references[key]
        reference = entry["text"].strip()

        audio = load_audio(clip, SAMPLE_RATE)
        started = time.perf_counter()
        result = pipeline.process(audio, output_lang=args.out)
        elapsed = time.perf_counter() - started

        ceiling, _ = pipeline.translate_text(
            reference, args.out, default_lang=entry.get("lang") or "en")

        score = chrf(ceiling, result.output_text)
        wer = word_error_rate(reference, result.transcript.text).wer

        heard_langs = sorted({s.lang for s in result.spans})
        expected_lang = entry.get("lang")
        # Only single-language READ clips have a label worth checking
        # against. A free-speech clip labelled 'sw' is routinely 90%
        # English — flagging those produced eight "misdetections" of which
        # five were the label being wrong, not the recogniser.
        checkable = kind_of(key, references) == "read"
        misdetected = bool(
            checkable and expected_lang and heard_langs
            and expected_lang not in heard_langs)

        rows.append({
            "clip": key,
            "kind": kind_of(key, references),
            "ref_lang": expected_lang,
            "detected": result.transcript.language,
            "detected_p": round(result.transcript.language_probability, 3),
            "backend": result.transcript.backend,
            "span_langs": heard_langs,
            "misdetected": misdetected,
            "notes": result.notes,
            "said": reference,
            "heard": result.transcript.text,
            "output": result.output_text,
            "ceiling": ceiling,
            "chrf": round(score, 3),
            "transcript_wer": round(wer, 3),
            "seconds": round(elapsed, 2),
        })

        print()
        print("-" * 74)
        flag = "  << language" if misdetected else ""
        print(f"  {index}/{len(clips)}  {key}   "
              f"meaning {score:.0%} ({band(score)})   "
              f"transcript WER {wer:.0%}{flag}")
        print(f"    lang     said {expected_lang or '?'} | "
              f"whisper {result.transcript.language} "
              f"@{result.transcript.language_probability:.0%} | "
              f"spans {','.join(heard_langs) or '-'} | "
              f"{result.transcript.backend or 'primary'}")
        print(f"    said     {reference[:180]}")
        print(f"    heard    {result.transcript.text[:180] or '(nothing)'}")
        print(f"    OUTPUT   {result.output_text[:180] or '(nothing)'}")
        print(f"    ceiling  {ceiling[:180] or '(nothing)'}")

    pipeline.close()

    print()
    print("=" * 74)
    print("  SUMMARY")
    print("=" * 74)

    mean_chrf = sum(r["chrf"] for r in rows) / len(rows)
    mean_wer = sum(r["transcript_wer"] for r in rows) / len(rows)
    print(f"  clips                      {len(rows)}")
    print(f"  average transcript WER     {mean_wer:.0%}")
    print(f"  average meaning kept       {mean_chrf:.0%}   ({band(mean_chrf)})")

    by_kind = {}
    for row in rows:
        by_kind.setdefault(row["kind"] or "?", []).append(row)
    if len(by_kind) > 1:
        print()
        print(f"  {'kind':<14} {'clips':>6} {'WER':>8} {'meaning kept':>14}")
        for kind in sorted(by_kind):
            group = by_kind[kind]
            w = sum(r["transcript_wer"] for r in group) / len(group)
            c = sum(r["chrf"] for r in group) / len(group)
            print(f"  {kind:<14} {len(group):>6} {w:>7.0%} {c:>13.0%}")

    bad = [r for r in rows if r["misdetected"]]
    print()
    print("  LANGUAGE DETECTION")
    print("  " + "-" * 70)
    checkable = [r for r in rows if r["kind"] == "read"]
    print(f"  checked                            {len(checkable)} single-language "
          f"clips (of {len(rows)})")
    print(f"  clips whose language was misread   {len(bad)}")
    print("  Free and code-switched clips are not checked: their language")
    print("  label is one word for a clip containing two languages.")
    if bad:
        hurt = sum(r["chrf"] for r in bad) / len(bad)
        rest = [r for r in rows if not r["misdetected"]]
        ok = sum(r["chrf"] for r in rest) / len(rest) if rest else float("nan")
        print(f"  meaning kept when misread          {hurt:.0%}")
        print(f"  meaning kept otherwise             {ok:.0%}")
        print()
        for r in bad:
            print(f"    {r['clip']:<22} said {r['ref_lang']} -> "
                  f"heard {r['detected']} @{r['detected_p']:.0%} "
                  f"({r['backend'] or 'primary'})")
        print()
        print("  These are not recognition failures. The audio was sent to a")
        print("  decoder for the wrong language, which then produced fluent")
        print("  nonsense in that language. No amount of training data for")
        print("  the RIGHT language fixes a clip that never reaches it.")

    gap = mean_wer - (1 - mean_chrf)
    print()
    if gap > 0.15:
        print(f"  The transcript is {mean_wer:.0%} wrong but "
              f"{mean_chrf:.0%} of the meaning survives.")
        print("  Most of that word error is landing somewhere the listener")
        print("  never sees. Fixing WER is not the same as fixing Bonga, and")
        print("  a data-collection project aimed at WER would be aimed at the")
        print("  wrong number.")
    elif gap < -0.15:
        print("  Meaning is being lost FASTER than the transcript is wrong —")
        print("  translation is destroying things recognition got right.")
        print("  Look at the translator before touching the ASR.")
    else:
        print("  Word error and meaning loss track each other here, so WER is")
        print("  a fair proxy after all and the earlier conclusions stand.")

    print()
    print("  Now read the lines above. The score sorts them; it cannot tell")
    print("  you that a dropped 'not' reversed a sentence. Count how many of")
    print(f"  these {len(rows)} you would have understood as the listener —")
    print("  that number is the only one that describes the product.")

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as fh:
            json.dump({"when": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "output_lang": args.out, "rows": rows},
                      fh, ensure_ascii=False, indent=2)
        print(f"\n  saved to {args.save}")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
