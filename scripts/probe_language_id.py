"""Bonga — can the model tell us which language it just heard?

Two clips in the 42-clip set are destroyed by a single decision. English
audio is labelled Swahili at 100% confidence, routed to the Swahili
specialist, and comes back as grammatical Swahili nonsense:

    "Could you help me find the bus station?"
      -> "Kundi huye hivyo kwa ndema bastion."
      -> "The flock is similar to the black bastion."

Meaning retained on those clips: 17%, against 56% elsewhere. No text-based
guard catches it, because the output is fluent in the wrong language
rather than degenerate.

The proposed remedy is to stop trusting Whisper's language argmax and
instead decode once per expected language, keeping whichever the model
scores higher on its own average log-probability. That is an ASSUMPTION
until measured, and this script measures it before any of it is built
into bonga/asr/router.py.

    python scripts\\probe_language_id.py
    python scripts\\probe_language_id.py --clips "testset\\en-*.wav" --langs en,sw

What it reports, per clip: what the auto-detector said, what each forced
decode scored, which language the score picks, and whether that matches
the truth. Then the two numbers that decide it — how often each method is
right, and what the extra decode costs.

If forced-decode scoring is no better than the detector, the fix is dead
and we have spent twenty minutes instead of a day. That is the point.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from bonga.audio.capture import load_audio  # noqa: E402
from bonga.config import ASRConfig  # noqa: E402
from bonga.metrics import word_error_rate  # noqa: E402


def weighted_logprob(segments) -> tuple:
    """Duration-weighted mean avg_logprob, and the text, from raw segments.

    Weighted by duration rather than averaged per segment: a half-second
    segment and a twenty-second one are not equal evidence, and Whisper
    splits differently depending on the language it is decoding into, so
    an unweighted mean would compare different segmentations.
    """
    total_seconds, total = 0.0, 0.0
    pieces, no_speech = [], []
    for segment in segments:
        span = max(float(segment.end) - float(segment.start), 0.0)
        logprob = float(getattr(segment, "avg_logprob", 0.0) or 0.0)
        total_seconds += span
        total += logprob * span
        pieces.append((segment.text or "").strip())
        value = getattr(segment, "no_speech_prob", None)
        if value is not None:
            no_speech.append(float(value))
    if total_seconds <= 0:
        return None, " ".join(p for p in pieces if p), None
    mean_no_speech = sum(no_speech) / len(no_speech) if no_speech else None
    return total / total_seconds, " ".join(p for p in pieces if p), mean_no_speech


def truth_for(name: str, references: dict):
    entry = references.get(name)
    if isinstance(entry, dict):
        return entry.get("lang")
    return None


def main() -> int:
    p = argparse.ArgumentParser(description="Does forced decoding identify "
                                            "the language better than the "
                                            "detector?")
    p.add_argument("--clips", default=os.path.join("testset", "*.wav"))
    p.add_argument("--langs", default="en,sw",
                   help="candidate languages to force, comma-separated")
    p.add_argument("--model", default="small")
    p.add_argument("--references", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--criterion", default="label", choices=("label", "wer"),
                   help="label: is the picked language the labelled one — "
                        "only meaningful on single-language clips. "
                        "wer: does the picked decode have the lowest word "
                        "error rate — the question that still has an answer "
                        "on code-switched speech")
    p.add_argument("--specialists", default=None,
                   help="per-language models the router would use, e.g. "
                        "\"sw=models\\ASR-Swahili-Small-ct2\"")
    args = p.parse_args()

    candidates = [c.strip() for c in args.langs.split(",") if c.strip()]
    if len(candidates) < 2:
        print("\n  Give at least two candidate languages to choose between.\n")
        return 2

    clips = sorted(glob.glob(args.clips))
    if not clips:
        print(f"\n  No clips matched {args.clips}\n")
        return 2

    ref_path = args.references or os.path.join(
        os.path.dirname(clips[0]) or ".", "references.json")
    references = {}
    if os.path.exists(ref_path):
        with open(ref_path, "r", encoding="utf-8") as fh:
            references = json.load(fh)

    # Only clips whose true language is known AND single — a clip
    # containing two languages has no right answer to score against.
    scoreable = []
    for clip in clips:
        name = os.path.basename(clip)
        lang = truth_for(name, references)
        entry = references.get(name) or {}
        kind = entry.get("kind") if isinstance(entry, dict) else None
        text = (entry.get("text") or "").strip() if isinstance(entry, dict) else ""
        if args.criterion == "wer":
            # Code-switched clips belong here. "Which language is this"
            # has no answer for them, but "which decode is closer to what
            # was said" does, and that is the question the router is
            # really asking when it chooses a decoder.
            if text and lang in candidates:
                scoreable.append((clip, name, lang))
        elif lang in candidates and kind != "read-mixed":
            scoreable.append((clip, name, lang))
    if args.limit:
        scoreable = scoreable[:args.limit]

    if not scoreable:
        print(f"\n  None of those clips has a known language among "
              f"{', '.join(candidates)}.\n")
        return 2

    from bonga.asr.whisper_local import FasterWhisperASR

    engine = FasterWhisperASR(ASRConfig(model_size=args.model))

    # The router uses a specialist where it has one, so a probe that only
    # ever uses the general model would be measuring a pipeline nobody
    # runs.
    engines = {}
    if args.specialists:
        for pair in args.specialists.split(","):
            if "=" not in pair:
                continue
            code, path = pair.split("=", 1)
            engines[code.strip()] = FasterWhisperASR(
                ASRConfig(model_size=path.strip()))

    def decoder_for(code):
        return engines.get(code, engine)

    print()
    print("=" * 78)
    print("  BONGA — language identification by forced decoding")
    print("=" * 78)
    print(f"  clips       {len(scoreable)}")
    print(f"  candidates  {', '.join(candidates)}")
    print(f"  model       {args.model}")
    print()

    detector_right, score_right = 0, 0
    auto_seconds, forced_seconds = 0.0, 0.0
    rows = []
    agreed = 0
    wer_auto, wer_picked, wer_oracle = [], [], []

    for clip, name, truth in scoreable:
        audio = load_audio(clip)

        started = time.perf_counter()
        segments, info = engine._run(audio, None)
        _, auto_text, _ = weighted_logprob(segments)
        auto_seconds += time.perf_counter() - started
        detected = info.language
        detected_p = float(info.language_probability or 0.0)

        scores = {}
        for language in candidates:
            started = time.perf_counter()
            segments, _ = decoder_for(language)._run(audio, language)
            value, text, no_speech = weighted_logprob(segments)
            forced_seconds += time.perf_counter() - started
            scores[language] = {"score": value, "text": text,
                                "no_speech": no_speech}

        usable = {k: v["score"] for k, v in scores.items()
                  if v["score"] is not None}
        picked = max(usable, key=usable.get) if usable else None

        if args.criterion == "wer":
            reference = (references.get(name) or {}).get("text") or ""
            for code, row in scores.items():
                row["wer"] = word_error_rate(reference, row["text"]).wer
            auto_wer = word_error_rate(reference, auto_text).wer
            best_by_wer = min(scores, key=lambda c: scores[c]["wer"])
            agree = picked == best_by_wer
            agreed += int(agree)
            wer_auto.append(auto_wer)
            wer_picked.append(scores[picked]["wer"] if picked else auto_wer)
            wer_oracle.append(scores[best_by_wer]["wer"])

            mark = "ok " if agree else "BAD"
            print(f"  {name:<26} auto {auto_wer:.0%} WER "
                  f"({detected} @{detected_p:.0%})")
            line = "  ".join(
                f"{k}: {v['wer']:.0%} WER"
                + (f" @{v['score']:.3f}" if v["score"] is not None else "")
                for k, v in scores.items())
            print(f"      {mark} score picks {picked}, lowest WER is "
                  f"{best_by_wer}   {line}")
            continue

        detector_right += int(detected == truth)
        score_right += int(picked == truth)
        rows.append((name, truth, detected, detected_p, picked, scores))

        mark = "ok " if picked == truth else "BAD"
        detector_mark = "ok " if detected == truth else "BAD"
        print(f"  {name:<26} said {truth}")
        print(f"      detector  {detector_mark} {detected} @{detected_p:.0%}")
        line = "  ".join(
            f"{k}={v['score']:.3f}" if v["score"] is not None else f"{k}=n/a"
            for k, v in scores.items())
        print(f"      forced    {mark} picks {picked}   {line}")

    total = len(scoreable)

    if args.criterion == "wer":
        def mean(xs):
            return sum(xs) / len(xs) if xs else 0.0
        print()
        print("=" * 78)
        print(f"  clips                       {total}")
        print(f"  score picks the better decode "
              f"{agreed}/{total} ({agreed / total:.0%})")
        print()
        print(f"  average WER, decoder chosen by...")
        print(f"    Whisper on its own        {mean(wer_auto):.1%}")
        print(f"    the model's own score     {mean(wer_picked):.1%}")
        print(f"    an oracle (lowest WER)    {mean(wer_oracle):.1%}")
        print()
        gain = mean(wer_auto) - mean(wer_picked)
        head = mean(wer_picked) - mean(wer_oracle)
        print(f"  the method is worth         {gain:+.1%} WER")
        print(f"  a perfect chooser would add {head:+.1%} more")
        print()
        if gain <= 0.005:
            print("  Not worth the decode. Letting the score choose is no")
            print("  better than letting Whisper choose, so changing the")
            print("  guard would spend compute to stand still.")
        elif head > gain:
            print("  Worth something, but most of the available gain is")
            print("  still on the table — the scoring heuristic, not the")
            print("  guard, is what limits this.")
        else:
            print("  Worth building. The score captures most of what a")
            print("  perfect chooser would get.")
        print()
        print("  'oracle' is not achievable — it peeks at the reference.")
        print("  It is here to say how much room the method had.")
        print("=" * 78)
        print()
        return 0

    print()
    print("=" * 78)
    print(f"  detector correct        {detector_right}/{total} "
          f"({detector_right / total:.0%})")
    print(f"  forced-decode correct   {score_right}/{total} "
          f"({score_right / total:.0%})")
    print()
    print(f"  one auto decode         {auto_seconds / total:.2f}s per clip")
    print(f"  {len(candidates)} forced decodes         "
          f"{forced_seconds / total:.2f}s per clip")
    print(f"  cost of the method      "
          f"{(forced_seconds - auto_seconds) / total:+.2f}s per clip")
    print()
    if score_right > detector_right:
        print("  Forced decoding wins. The fix is worth building, and the")
        print("  cost above is what it buys the accuracy with.")
    elif score_right == detector_right:
        print("  No better than the detector. Building this would spend a")
        print("  decode per clip for nothing — look elsewhere for the fix.")
    else:
        print("  WORSE than the detector. avg_logprob across forced")
        print("  languages is not comparable the way the idea assumed.")
    print()
    print("  Read the per-clip lines before trusting the summary: a method")
    print("  that is right overall but wrong on the clips that currently")
    print("  fail has not fixed anything.")
    print("=" * 78)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
