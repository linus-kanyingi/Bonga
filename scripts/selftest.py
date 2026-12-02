"""Bonga — self-test. No models, no microphone, no downloads.

Checks the logic that sits around the models: output-language routing,
code-switched input, sentence splitting, audio file handling, level metering,
and how the pipeline behaves on awkward input (silence, weak detection,
languages it has never heard of, a translator that throws).

    python scripts\\selftest.py

Run this after any change. It takes about a second and catches the class of
bug that is otherwise invisible until you are staring at a wrong translation
and blaming the model.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bonga.asr.base import ASREngine, Segment, Transcript  # noqa: E402
from bonga.config import ORIGINAL, BongaConfig, get_language  # noqa: E402
from bonga.lid import LanguageIdentifier, Span, summarize  # noqa: E402
from bonga.mt.base import (  # noqa: E402
    Translation,
    Translator,
    looks_degenerate,
    repetition_ratio,
    split_sentences,
)
from bonga.pipeline import BongaPipeline  # noqa: E402

PASSED = 0
FAILED = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  [ok]   {label}")
    else:
        FAILED += 1
        print(f"  [FAIL] {label}  {detail}")


# --- fakes -----------------------------------------------------------------

class FakeASR(ASREngine):
    name = "fake-asr"

    def __init__(self, text: str, lang: str, prob: float):
        self.text, self.lang, self.prob = text, lang, prob

    def transcribe(self, audio, language=None):
        lang = language or self.lang
        return Transcript(
            self.text, lang, self.prob,
            [Segment(0.0, 1.0, self.text)],
            audio.size / 16_000, 0.9, self.name,
        )


class FakeMT(Translator):
    name = "fake-mt"

    def translate(self, text, source_lang, target_lang):
        return Translation(
            f"[{source_lang}->{target_lang}] {text}",
            source_lang, target_lang, 0.3, self.name,
        )


# --- tests -----------------------------------------------------------------

def test_config():
    print("\nconfig")
    cfg = BongaConfig()
    check("30 ms block at 16 kHz is 480 frames",
          cfg.audio.block_frames == 480, str(cfg.audio.block_frames))
    check("Swahili maps to swh_Latn for NLLB",
          get_language("sw").nllb == "swh_Latn")
    check("English maps to eng_Latn for NLLB",
          get_language("en").nllb == "eng_Latn")
    try:
        get_language("zz")
        check("unknown language raises", False)
    except ValueError:
        check("unknown language raises a clear error", True)


def test_output_language():
    """The core rule: the listener picks the language, full stop."""
    print("\noutput language routing")
    audio = np.zeros(16_000 * 3, dtype=np.float32)

    p = BongaPipeline(asr=FakeASR("habari yako", "sw", 0.97), translator=FakeMT())

    r = p.process(audio, output_lang="en")
    check("Swahili speech with English selected comes out English",
          r.output_lang == "en" and "[sw->en]" in r.output_text, r.output_text)

    r = p.process(audio, output_lang="fr")
    check("the output language need not be one that was spoken",
          "[sw->fr]" in r.output_text, r.output_text)

    r = p.process(audio, output_lang=ORIGINAL)
    check("'original' returns the transcript untouched",
          r.output_text == "habari yako" and not any(
              pc.translated for pc in r.pieces))

    same = BongaPipeline(asr=FakeASR("hello there", "en", 0.98),
                         translator=FakeMT())
    r = same.process(audio, output_lang="en")
    check("speech already in the output language is not re-translated",
          r.output_text == "hello there", r.output_text)

    try:
        p.process(audio, output_lang="zz")
        check("an unsupported output language is rejected", False)
    except ValueError:
        check("an unsupported output language is rejected clearly", True)


def test_sentence_splitting():
    print("\nsentence splitting")
    text = "Habari yako. Leo nina mkutano saa tatu! Uko wapi?"
    check("splits on . ! ?", len(split_sentences(text)) == 3,
          str(split_sentences(text)))
    check("blank input gives nothing", split_sentences("   ") == [])

    long_run = "a" * 950
    chunks = split_sentences(long_run, max_chars=400)
    check("a long unpunctuated run is chunked, not truncated",
          all(len(c) <= 400 for c in chunks)
          and sum(len(c) for c in chunks) == 950,
          str([len(c) for c in chunks]))

    commas = ", ".join(["neno moja tu"] * 60)
    chunks = split_sentences(commas, max_chars=200)
    check("comma-separated runs split under the limit",
          all(len(c) <= 200 for c in chunks), str([len(c) for c in chunks]))


def test_audio_io():
    print("\naudio file handling")
    try:
        import soundfile as sf
    except ImportError:
        print("  [skip] soundfile not installed")
        return

    from bonga.audio import describe_level, dbfs, load_audio, rms, save_wav

    sr = 16_000
    t = np.linspace(0, 2, sr * 2, endpoint=False)
    tone = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    tmp = tempfile.mkdtemp()

    path = save_wav(tone, os.path.join(tmp, "nested", "x.wav"), sr)
    back = load_audio(path, sr)
    check("wav round-trips at the same length and dtype",
          back.size == tone.size and back.dtype == np.float32)
    check("wav round-trips at the same level", abs(rms(back) - rms(tone)) < 1e-3)

    t48 = np.linspace(0, 2, 96_000, endpoint=False)
    sf.write(os.path.join(tmp, "y.wav"),
             (0.1 * np.sin(2 * np.pi * 220 * t48)).astype(np.float32),
             48_000, subtype="PCM_16")
    resampled = load_audio(os.path.join(tmp, "y.wav"), 16_000)
    check("48 kHz resamples to 16 kHz", abs(resampled.size - 32_000) <= 1,
          str(resampled.size))

    sf.write(os.path.join(tmp, "s.wav"), np.stack([tone, tone], axis=1),
             sr, subtype="PCM_16")
    check("stereo is downmixed to mono",
          load_audio(os.path.join(tmp, "s.wav"), sr).ndim == 1)

    check("silence is reported as silent",
          "SILENT" in describe_level(np.zeros(1000, dtype=np.float32)))
    check("full-scale audio is reported as clipping",
          "CLIPPING" in describe_level(np.ones(1000, dtype=np.float32)))
    check("empty audio does not divide by zero",
          dbfs(np.zeros(0, dtype=np.float32)) == -90.0)


def test_pipeline():
    print("\npipeline behaviour")
    audio = np.zeros(16_000 * 3, dtype=np.float32)

    weak = BongaPipeline(asr=FakeASR("mmm", "sw", 0.31), translator=FakeMT())
    rw = weak.process(audio, output_lang="en")
    check("weak language detection is flagged, not hidden", bool(rw.notes))

    empty = BongaPipeline(asr=FakeASR("   ", "en", 0.9), translator=FakeMT())
    re_ = empty.process(audio, output_lang="sw")
    check("silence does not crash the translator",
          re_.output_text == "" and "no speech" in re_.notes[0])

    forced = BongaPipeline(asr=FakeASR("anything", "sw", 0.9), translator=FakeMT())
    rf = forced.process(audio, output_lang="en", source_lang="en")
    check("a forced source is passed through to the recogniser",
          rf.transcript.language == "en")

    class ExplodingMT(Translator):
        name = "boom"

        def translate(self, text, source_lang, target_lang):
            raise RuntimeError("translator died")

    survives = BongaPipeline(asr=FakeASR("habari yako", "sw", 0.95),
                             translator=ExplodingMT())
    rs = survives.process(audio, output_lang="en")
    check("a translator failure keeps the words instead of losing them",
          rs.output_text == "habari yako" and any("could not translate" in n
                                                  for n in rs.notes))


def test_warmup_is_loud():
    """Regression: warmup used to swallow every exception.

    The symptom was nasty — a model that failed to load during warmup got
    silently retried on the first real clip, so a 2.5 GB download started
    *after* the user had been told to speak, and the first latency
    measurement included it.
    """
    print("\nwarmup failure handling")

    class BrokenASR(ASREngine):
        name = "broken-asr"

        def transcribe(self, audio, language=None):
            raise RuntimeError("model file is corrupt")

    class BrokenMT(Translator):
        name = "broken-mt"

        def translate(self, text, source_lang, target_lang):
            raise RuntimeError("download was interrupted")

    try:
        BrokenASR().warmup()
        check("a broken ASR model fails at warmup, not mid-recording", False,
              "warmup swallowed the error")
    except RuntimeError:
        check("a broken ASR model fails at warmup, not mid-recording", True)

    try:
        BrokenMT().warmup()
        check("a broken translator fails at warmup, not mid-recording", False,
              "warmup swallowed the error")
    except RuntimeError:
        check("a broken translator fails at warmup, not mid-recording", True)

    p = BongaPipeline(asr=BrokenASR(), translator=FakeMT())
    try:
        p.warmup(("en", "sw"))
        check("pipeline warmup propagates the failure", False)
    except RuntimeError:
        check("pipeline warmup propagates the failure", True)

    ok = BongaPipeline(asr=FakeASR("hi", "en", 0.99), translator=FakeMT())
    check("a healthy pipeline warms up without raising",
          ok.warmup(("en", "sw")) >= 0.0)


def test_unknown_language_does_not_crash():
    """Regression: Whisper reporting 'si' (Sinhala) killed the whole loop."""
    print("\nunknown language handling")
    audio = np.zeros(16_000 * 3, dtype=np.float32)

    for bogus in ("si", "cy", "jw", "haw"):
        p = BongaPipeline(asr=FakeASR("some words", bogus, 0.44),
                          translator=FakeMT())
        try:
            r = p.process(audio, output_lang="en")
        except Exception as exc:
            check(f"'{bogus}' does not crash the pipeline", False,
                  f"{type(exc).__name__}: {exc}")
            continue
        check(f"'{bogus}' still produces output instead of crashing",
              bool(r.output_text))


def test_code_switching():
    """The thing the app is actually for: one sentence, two languages."""
    print("\ncode-switched input")
    audio = np.zeros(16_000 * 5, dtype=np.float32)

    class StubLID:
        """Stands in for lingua so this test runs with or without it."""
        available = True

        def split(self, text, default=None):
            return [Span("en", "Hello how are you"),
                    Span("sw", "lakini sasa hii microphone")]

    mixed = BongaPipeline(
        asr=FakeASR("Hello how are you lakini sasa hii microphone", "sw", 0.52),
        translator=FakeMT(), identifier=StubLID(),
    )

    r = mixed.process(audio, output_lang="en")
    check("both languages are recognised in one utterance",
          r.is_code_switched)
    check("the English part is kept exactly as spoken",
          r.pieces[0].text == "Hello how are you" and not r.pieces[0].translated)
    check("the Swahili part is translated",
          r.pieces[1].translated and "[sw->en]" in r.pieces[1].text)
    check("low Whisper confidence on mixed speech is explained, not alarming",
          any("switched languages" in n for n in r.notes), str(r.notes))

    r = mixed.process(audio, output_lang="fr")
    check("with French selected BOTH halves are translated",
          all(pc.translated for pc in r.pieces)
          and "[en->fr]" in r.output_text and "[sw->fr]" in r.output_text,
          r.output_text)

    r = mixed.process(audio, output_lang=ORIGINAL)
    check("'original' keeps the code-switching intact",
          not any(pc.translated for pc in r.pieces))

    mixed.config.passthrough_matching = False
    r = mixed.process(audio, output_lang="en")
    check("--no-passthrough re-translates the matching half too",
          all(pc.translated for pc in r.pieces))
    mixed.config.passthrough_matching = True

    check("languages heard are summarised by how much was said",
          summarize(r.spans)[0][0] in ("en", "sw"))


def test_lid():
    print("\nlanguage identification")
    lid = LanguageIdentifier(["en", "sw"])

    if not lid.available:
        print("  [skip] lingua not installed — "
              "pip install lingua-language-detector")
        check("without lingua, text is treated as one language",
              len(lid.split("Hello lakini sasa", default="en")) == 1)
        return

    real = ("Hello, how are you? I've been able to speak now. Lakini sasa "
            "hi microphone, inafanya kweli? hebu tu finya enter tuone kama "
            "itiumika.")
    spans = lid.split(real, default="sw")
    # This asserted exactly two spans while the word scan was lingua's
    # own segmenter, which could only find the one big switch at
    # "Lakini". The margin rule also marks the English words embedded in
    # the Swahili frame — "microphone", "enter" — which is the behaviour
    # the Bangor Miami labels reward: scored against 243,247
    # human-labelled words it takes embedded-word accuracy from 43.1% to
    # 65.5% and switch detection from 22.8% to 70.4%. So the span count
    # is no longer two, and should not be.
    check("a real code-switched clip splits at every switch",
          len(spans) >= 2, str(spans))
    check("the embedded English words are marked, not absorbed",
          any(s.lang == "en" and "microphone" in s.text for s in spans),
          str(spans))
    # Not "most of the clip is Swahili" — it is not, it opens with a long
    # English sentence. The claim is that the Swahili frame AROUND the
    # embedded English words stays Swahili.
    check("and the Swahili frame around them stays Swahili",
          any(s.lang == "sw" and "inafanya kweli" in s.text for s in spans)
          and any(s.lang == "sw" and "itiumika" in s.text for s in spans),
          str(spans))
    check("the split finds both English and Swahili",
          {s.lang for s in spans} == {"en", "sw"}, str(spans))
    check("the switch lands at the right word",
          spans[0].text.endswith("speak now.")
          and spans[1].text.startswith("Lakini"), str(spans))

    check("a pure English sentence stays one span",
          len(lid.split("This is entirely in English, nothing else.",
                        default="en")) == 1)
    check("empty text gives no spans", lid.split("   ") == [])

    # Regression: lingua calls "hello there" Spanish. On a single short
    # utterance Whisper's audio-based guess has to win, or passthrough
    # translates English into English via a language nobody spoke.
    check("a short utterance keeps Whisper's language, not lingua's guess",
          lid.split("hello there", default="en")[0].lang == "en",
          str(lid.split("hello there", default="en")))
    check("the same holds for short Swahili",
          lid.split("habari yako", default="sw")[0].lang == "sw")

    # Regression: a Swahili fine-tune labelled "Ruto is becoming so
    # unpopular." as Swahili, and clean English was sent through a
    # Swahili translation. Whisper's label wins by default, but not
    # against a confident identifier with enough text to judge.
    check("clear English overrules a wrong Whisper label",
          lid.split("Ruto is becoming so unpopular.",
                    default="sw")[0].lang == "en")
    check("clear Swahili overrules a wrong Whisper label",
          lid.split("habari yako rafiki yangu",
                    default="en")[0].lang == "sw")
    check("two words are NOT enough to overrule Whisper",
          lid.split("ok", default="sw")[0].lang == "sw")

    # Regression: the rule that let clear English through was an absolute
    # confidence of 0.75, and lingua normalises confidence across the
    # candidate set. So the same sentence scored en=1.00 against Swahili
    # alone and en=0.57 against all thirty languages — the threshold
    # quietly stopped working as soon as the identifier was not narrowed,
    # which is when clean English got labelled Swahili and sent through a
    # Swahili translation. And on the narrow set "Mimi ni customer wa
    # kawaida" sat at en=0.70: the right answer by five hundredths.
    loanword = "Mimi ni customer wa kawaida"
    check("one English loanword does not relabel a Swahili sentence",
          lid.split(loanword, default="sw")[0].lang == "sw",
          str(lid.split(loanword, default="sw")))
    # This case used to assert that the whole sentence stayed Swahili,
    # and that expectation did not survive contact with data. Scored
    # against the Bangor Miami corpus's per-word labels, judging each
    # sentence as a single language found 1.4% of real switches; scanning
    # word by word finds 22.8%. The sentence below genuinely is mixed —
    # "hundred shillings" is English — so splitting it is the better
    # answer, and passing that span through untranslated is the point of
    # having spans at all. What must still hold is the first span: the
    # Swahili frame stays Swahili, and one loanword does not flip it.
    mixed = lid.split("Nataka kununua airtime ya hundred shillings",
                      default="sw")
    check("a code-switched sentence is now split rather than flattened",
          len(mixed) > 1, str(mixed))
    check("...and its Swahili frame is still labelled Swahili",
          mixed[0].lang == "sw", str(mixed))
    check("one English loanword does not flip the frame to English",
          lid.split(loanword, default="sw")[0].lang == "sw",
          str(lid.split(loanword, default="sw")))
    votes = lid._word_votes(lid._build(), loanword)
    check("the word vote reads that sentence as mostly Swahili",
          votes.get("sw", 0) > votes.get("en", 0), str(votes))

    wide = LanguageIdentifier()
    if wide.available:
        check("clear English overrules Whisper with every language in play",
              wide.split("Ruto is becoming so unpopular.",
                         default="sw")[0].lang == "en",
              "a fixed confidence threshold fails here: thirty candidates "
              "divide the score between them")
        check("the loanword sentence survives the wide set too",
              wide.split(loanword, default="sw")[0].lang == "sw")


def test_repetition_guard():
    """Regression: NLLB emitted "clean your bags" thirty times on noisy input."""
    print("\ntranslator repetition guard")

    loop = ("I know he changes you, " + "clean your bags, " * 30
            + "and everything elsewhere.")
    healthy = ("Well, I think if we are able to test our model in English "
               "only we shall get good results.")

    check("a runaway loop is detected", looks_degenerate(loop),
          f"{repetition_ratio(loop):.2f}")
    check("normal text is not flagged", not looks_degenerate(healthy))
    check("a naturally repetitive sentence is not flagged",
          not looks_degenerate("Yes yes I agree, that is right, "
                               "that is right, we can do that."))
    check("short text cannot be flagged", not looks_degenerate("Habari yako"))

    class LoopingMT(Translator):
        name = "looping"

        def translate(self, text, source_lang, target_lang):
            return Translation(loop, source_lang, target_lang, 9.9, self.name)

    audio = np.zeros(16_000 * 3, dtype=np.float32)
    p = BongaPipeline(asr=FakeASR("luga kutoka luga mojaku", "sw", 0.4),
                      translator=LoopingMT())
    r = p.process(audio, output_lang="en")
    check("a looping translation is not shown as if it were a result",
          r.output_text == "luga kutoka luga mojaku", r.output_text)
    check("and the user is told why",
          any("repetition loop" in n for n in r.notes), str(r.notes))


def test_registry():
    print("\nper-language model registry")
    import tempfile
    from bonga.registry import (load_registry, model_for, model_for_session,
                                register, tier)

    check("Spanish is expected to work on the stock model",
          tier("es") == "strong")
    check("Swahili is flagged as needing a specialised model",
          tier("sw") == "weak")
    check("an unlisted language reports unknown rather than guessing",
          tier("qq") == "unknown")

    path = os.path.join(tempfile.mkdtemp(), "registry.json")
    check("an empty registry falls back to the default model",
          model_for("sw", "small", path) == "small")

    register("sw", "models/whisper-sw-ct2", "community fine-tune", 0.22,
             path=path)
    check("a registered model is used for that language",
          model_for("sw", "small", path) == "models/whisper-sw-ct2")
    check("other languages are untouched by it",
          model_for("fr", "small", path) == "small")
    check("the measured WER is stored alongside",
          abs(load_registry(path)["sw"].measured_wer - 0.22) < 1e-9)

    # The weakest language decides. Measured: for a sw+en conversation,
    # stock small gives en 14% / sw 93%, the Swahili fine-tune gives
    # en 34% / sw 37%. English gets worse and the session gets usable,
    # because 93% word error is not a language you can converse in.
    check("a registered model is used for a single expected language",
          model_for_session(["sw"], "small", path) == "models/whisper-sw-ct2")
    check("the WEAKEST language picks the model, not unanimity",
          model_for_session(["sw", "en"], "small", path)
          == "models/whisper-sw-ct2")
    check("order of --expect does not matter",
          model_for_session(["en", "sw"], "small", path)
          == "models/whisper-sw-ct2")
    check("languages that all work keep the stock model",
          model_for_session(["en", "fr"], "small", path) == "small")


def test_registry_is_actually_used():
    """Regression: registering a model changed nothing.

    languages.py --register wrote the file, but demo_once.py never read it,
    so the registered Swahili model sat on disk while stock Whisper kept
    running. A registry nothing consults is decoration.
    """
    print("\nregistry is wired in, not decorative")
    import tempfile
    from bonga.registry import model_for_session, register

    path = os.path.join(tempfile.mkdtemp(), "registry.json")
    register("sw", "models/ASR-Swahili-Small-ct2", path=path)

    # This is the resolution demo_once.py performs.
    check("expecting Swahili selects the registered model",
          model_for_session(["sw"], "small", path)
          == "models/ASR-Swahili-Small-ct2")
    check("expecting nothing falls back to the default",
          model_for_session([], "small", path) == "small")
    check("expecting an unregistered language uses the default",
          model_for_session(["fr"], "small", path) == "small")


def test_temperature_default():
    """Retries are opt-in: they cost 5-6x on exactly our target input."""
    print("\nwhisper temperature retries")
    from bonga.config import ASRConfig

    check("temperature retries are OFF by default",
          ASRConfig().temperature_fallback is False)
    check("they can still be switched on deliberately",
          ASRConfig(temperature_fallback=True).temperature_fallback is True)


def test_reference_resolution():
    """Regression: a run that measured nothing looked like a real experiment.

    --clips pointed at testset\, --references defaulted to recordings\,
    nothing matched, every clip fell back to auto-detect, and the summary
    printed an empty WER column without complaining.
    """
    print("\nreference file resolution")
    import importlib.util
    import json
    import tempfile

    spec = importlib.util.spec_from_file_location(
        "cm", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "compare_models.py"))
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)

    root = tempfile.mkdtemp()
    testset = os.path.join(root, "testset")
    recordings = os.path.join(root, "recordings")
    os.makedirs(testset)
    os.makedirs(recordings)

    beside = os.path.join(testset, "references.json")
    with open(beside, "w", encoding="utf-8") as fh:
        json.dump({"sw-01.wav": {"text": "habari ya asubuhi", "lang": "sw"}},
                  fh)

    wrong = os.path.join(recordings, "references.json")
    with open(wrong, "w", encoding="utf-8") as fh:
        json.dump({"clip-999.wav": "a completely different recording"}, fh)

    clips = [os.path.join(testset, "sw-01.wav")]
    pattern = os.path.join(testset, "sw-*.wav")

    check("a references file that describes none of the clips is not used",
          cm.resolve_references(pattern, wrong, clips) == beside)
    check("a references file that does describe them is kept",
          cm.resolve_references(pattern, beside, clips) == beside)

    refs = cm.load_references(beside)
    check("per-clip language survives resolution",
          cm.reference_lang(refs, "sw-01.wav", None) == "sw")
    check("a missing clip reports no reference, not a crash",
          cm.reference_text(refs, "sw-99.wav") == "")


def test_cer_and_diagnosis():
    """WER alone cannot tell 'cannot hear it' from 'splits words oddly'."""
    print("\ncharacter error rate and diagnosis")
    from bonga.metrics import character_error_rate, diagnose, word_error_rate

    # Real data: Swahili is agglutinative, so word boundaries are ambiguous.
    ref = "Naomba unisaidie kufika kituo cha basi."
    seg = "na omba uniside kufika kituo ochabasi"

    check("word-level WER punishes a spacing difference harshly",
          word_error_rate(ref, seg).wer > 0.5,
          f"{word_error_rate(ref, seg).wer:.0%}")
    check("character-level CER shows the sounds were nearly right",
          character_error_rate(ref, seg) < 0.20,
          f"{character_error_rate(ref, seg):.0%}")
    check("and the diagnosis names it as segmentation",
          "SEGMENTATION" in diagnose(ref, seg), diagnose(ref, seg))

    # Whisper transcribing Swahili into Arabic script: genuinely not heard.
    check("wrong-script output is diagnosed as not heard",
          "NOT HEARD" in diagnose("Habari ya asubuhi",
                                  "\u062d\u0628\u0627\u0631\u064a \u064a\u0627 \u0633\u0628\u0648\u064a"),
          diagnose("Habari ya asubuhi", "\u062d\u0628\u0627\u0631\u064a"))
    check("a good transcript is diagnosed as good",
          diagnose("habari yako rafiki", "habari yako rafiki") == "good")
    check("identical text is 0% CER",
          character_error_rate("habari yako", "habari yako") == 0.0)
    check("CER ignores case and punctuation",
          character_error_rate("Habari, yako!", "habari yako") == 0.0)
    check("empty reference with output is 100% CER",
          character_error_rate("", "anything") == 1.0)


def _tone(seconds, amp=0.12, sr=16_000):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    wave = (np.sin(2 * np.pi * 180 * t) + 0.5 * np.sin(2 * np.pi * 370 * t)) * amp
    return (wave * (1 + 0.5 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def _hush(seconds, amp=0.002, sr=16_000):
    return (np.random.randn(int(sr * seconds)) * amp).astype(np.float32)


def _segment(signal, config=None):
    from bonga.audio.vad import UtteranceDetector, VADConfig

    detector = UtteranceDetector(config or VADConfig(), 16_000)
    size = detector.frame_samples
    found = []
    for i in range(0, signal.size - size + 1, size):
        utterance = detector.feed(signal[i:i + size])
        if utterance:
            found.append(utterance)
    tail = detector.flush()
    if tail:
        found.append(tail)
    return found


def test_vad():
    """Utterance segmentation — where streaming lives or dies."""
    print("\nvoice activity detection")
    from bonga.audio.vad import VADConfig

    one = _segment(np.concatenate([_hush(1.0), _tone(2.0), _hush(1.5)]))
    check("one sentence gives one utterance", len(one) == 1, str(len(one)))

    two = _segment(np.concatenate([_hush(.8), _tone(1.5), _hush(1.2),
                                   _tone(1.5), _hush(1.0)]))
    check("a real pause separates two utterances", len(two) == 2, str(len(two)))

    joined = _segment(np.concatenate([_hush(.8), _tone(1.2), _hush(.35),
                                      _tone(1.2), _hush(1.2)]))
    check("a breath mid-sentence does NOT split it",
          len(joined) == 1, str(len(joined)))

    check("silence alone produces nothing", _segment(_hush(4.0)) == [])

    # Regression: the length check counted pre-roll and the trailing pause,
    # so a 0.15s cough looked like a 1.1s sentence and was sent to Whisper.
    cough = _segment(np.concatenate([_hush(.8), _tone(0.15), _hush(1.5)]))
    check("a 0.15s cough is rejected", cough == [], str(len(cough)))
    word = _segment(np.concatenate([_hush(.8), _tone(0.6), _hush(1.5)]))
    check("a 0.6s real word is kept", len(word) == 1)

    onset = _segment(np.concatenate([_hush(.6), _tone(1.5), _hush(1.2)]))
    check("pre-roll keeps the first syllable",
          onset[0].seconds > 1.5, f"{onset[0].seconds:.2f}s")

    trailing = _segment(np.concatenate([_hush(.8), _tone(2.0), _hush(2.5)]))
    check("trailing silence is trimmed, not fed to Whisper",
          trailing[0].seconds < 3.2, f"{trailing[0].seconds:.2f}s")

    capped = _segment(np.concatenate([_hush(.5), _tone(10.0), _hush(1.0)]),
                      VADConfig(max_utterance_s=3.0))
    check("a monologue is cut before Whisper's 30s window",
          all(u.seconds <= 3.2 for u in capped) and capped[0].truncated)

    noisy = _segment(np.concatenate([_hush(2.0, 0.02), _tone(2.0, 0.15),
                                     _hush(1.5, 0.02)]))
    check("the noise floor adapts to a loud room", len(noisy) == 1)


def test_stream_backlog():
    """Falling behind must be visible, not silent."""
    print("\nstreaming backlog")
    from bonga.audio.vad import Utterance
    from bonga.stream import StreamingSession

    events = []
    p = BongaPipeline(asr=FakeASR("habari", "sw", 0.9), translator=FakeMT())
    session = StreamingSession(pipeline=p, output_lang="en",
                               on_event=events.append, max_backlog=2)

    def fake(seconds=2.0):
        return Utterance(audio=np.zeros(int(16_000 * seconds), dtype=np.float32),
                         seconds=seconds, peak=0.5)

    for _ in range(4):
        session._enqueue(fake())

    kinds = [e.kind for e in events]
    check("utterances within budget are queued",
          kinds.count("utterance") == 2, str(kinds))
    check("overflow is dropped rather than queued forever",
          session.stats.dropped == 2, str(session.stats.dropped))
    check("and the user is told the machine cannot keep pace",
          any(e.kind == "backlog" for e in events))
    check("audio heard is still counted when dropped",
          abs(session.stats.total_audio - 8.0) < 1e-6,
          str(session.stats.total_audio))

    # The worker must survive a pipeline that throws.
    class Boom(BongaPipeline):
        def __init__(self):
            pass

        def process(self, audio, output_lang=None, source_lang=None):
            raise RuntimeError("decode failed")

    events.clear()
    bad = StreamingSession(pipeline=Boom(), output_lang="en",
                           on_event=events.append)
    bad._work.put(fake())
    worker = threading.Thread(target=bad._process_loop, daemon=True)
    worker.start()
    bad._work.join()
    bad.stop()
    worker.join(timeout=2)
    check("a failed utterance is reported, not fatal",
          any(e.kind == "error" for e in events), str([e.kind for e in events]))


def test_expected_languages():
    """Whisper guesses from 99 languages; the room only has two."""
    print("\nexpected-language filtering")
    from bonga.config import ASRConfig, AudioConfig, MTConfig

    audio = np.zeros(16_000 * 3, dtype=np.float32)

    # A live Swahili session produced hi, bo, tl, pt and id labels within
    # a minute, and each one sent the text to a translator expecting a
    # language nobody spoke.
    cfg = BongaConfig(audio=AudioConfig(), asr=ASRConfig(), mt=MTConfig(),
                      output_lang="en", expected_langs=("sw", "en"))
    p = BongaPipeline(asr=FakeASR("niaje sasa", "hi", 0.28),
                      translator=FakeMT(), config=cfg,
                      identifier=_StubLID([("sw", "niaje sasa")]))
    r = p.process(audio, output_lang="en")
    check("a language outside the expected set is rejected",
          any("not one of the languages" in n for n in r.notes), str(r.notes))
    check("and it is replaced, not translated from Hindi",
          "[hi->" not in r.output_text, r.output_text)

    # An expected language must pass through untouched.
    p2 = BongaPipeline(asr=FakeASR("habari", "sw", 0.95),
                       translator=FakeMT(), config=cfg,
                       identifier=_StubLID([("sw", "habari")]))
    r2 = p2.process(audio, output_lang="en")
    check("an expected language is left alone",
          not any("not one of the languages" in n for n in r2.notes))

    # With no expectation declared, nothing is filtered.
    open_cfg = BongaConfig(output_lang="en")
    p3 = BongaPipeline(asr=FakeASR("bonjour", "fr", 0.9),
                       translator=FakeMT(), config=open_cfg,
                       identifier=_StubLID([("fr", "bonjour")]))
    r3 = p3.process(audio, output_lang="en")
    check("without --expect, any language is still accepted",
          "[fr->en]" in r3.output_text, r3.output_text)


class _StubLID:
    """Fixed spans, so these tests do not depend on lingua being present."""
    available = True

    def __init__(self, spans):
        self._spans = spans

    def split(self, text, default=None, min_span_chars=12):
        return [Span(lang, chunk) for lang, chunk in self._spans]


def test_live_caption_path():
    """Transcript must reach the screen before translation finishes."""
    print("\nlive captions")
    from bonga.config import ASRConfig

    audio = np.zeros(16_000 * 5, dtype=np.float32)
    order = []

    class SlowMT(Translator):
        name = "slow-mt"

        def translate(self, text, source_lang, target_lang):
            order.append("translated")
            return Translation(f"[{source_lang}->{target_lang}] {text}",
                               source_lang, target_lang, 4.0, self.name)

    p = BongaPipeline(asr=FakeASR("habari yako rafiki", "sw", 0.95),
                      translator=SlowMT())
    p.process(audio, output_lang="en",
              on_transcript=lambda text, lang: order.append("heard"))

    check("the transcript is emitted BEFORE translation runs",
          order == ["heard", "translated"], str(order))

    # A broken display callback must not lose the turn.
    def explode(text, lang):
        raise RuntimeError("the browser went away")

    r = p.process(audio, output_lang="en", on_transcript=explode)
    check("a failing display callback does not lose the translation",
          "[sw->en]" in r.output_text, r.output_text)

    # Silence must not emit a caption at all.
    quiet = BongaPipeline(asr=FakeASR("  ", "en", 0.9), translator=SlowMT())
    seen = []
    quiet.process(audio, output_lang="sw",
                  on_transcript=lambda t, l: seen.append(t))
    check("silence produces no caption", seen == [], str(seen))

    check("beam search is on by default now that there is headroom",
          ASRConfig().beam_size == 5)


def test_partial_audio():
    """The detector must expose the sentence-so-far, mid-utterance."""
    print("\npartial audio for live captions")
    from bonga.audio.vad import UtteranceDetector, VADConfig

    detector = UtteranceDetector(VADConfig(), 16_000)
    size = detector.frame_samples

    check("nothing to show before anyone speaks",
          detector.current_audio() is None)

    signal = np.concatenate([_hush(0.5), _tone(3.0)])
    for i in range(0, signal.size - size + 1, size):
        detector.feed(signal[i:i + size])

    mid = detector.current_audio()
    check("mid-sentence audio is available while still speaking",
          mid is not None and detector.speaking)
    check("and it grows as the sentence continues",
          mid is not None and mid.size > 16_000, str(mid.size if mid is not None else 0))

    detector.flush()
    check("nothing to show once the utterance has ended",
          detector.current_audio() is None)


def test_model_routing():
    """Regression: a Swahili model wrote English speech as Swahili.

    Read aloud in English with the Swahili fine-tune loaded:
      spoken "We are also refining the higher education funding model..."
      heard  "Ni ulegislashu karante liye bifopo pale ya manuti..."
    100% word error, 80% character error. Not mishearing — a model tuned
    on Swahili spells whatever it hears in Swahili.
    """
    print("\nper-sentence model routing")
    from bonga.asr.router import RoutingASR

    audio = np.zeros(16_000 * 8, dtype=np.float32)

    def engine(name, text, lang, prob):
        holder = FakeASR(text, lang, prob)
        holder.name = name
        holder.calls = 0
        original = holder.transcribe

        def counted(a, language=None):
            holder.calls += 1
            return original(a, language)

        holder.transcribe = counted
        return holder

    general = engine("small", "We are also refining the funding model", "en", 0.93)
    tuned = engine("sw-ct2", "Ni ulegislashu karante liye", "sw", 0.9)
    router = RoutingASR(general, {"sw": tuned},
                        identifier=_StubLID([("en", "We are also refining")]))
    out = router.transcribe(audio)
    check("English is answered by the general model, one decode",
          general.calls == 1 and tuned.calls == 0,
          f"{general.calls}/{tuned.calls}")
    check("and the English text is what comes back",
          out.text.startswith("We are also"), out.text)

    general2 = engine("small", "Biyahinish lingingapi", "sw", 0.88)
    tuned2 = engine("sw-ct2", "Bei ya hii ni shilingi ngapi", "sw", 0.95)
    router2 = RoutingASR(general2, {"sw": tuned2},
                         identifier=_StubLID([("sw", "Biyahinish lingingapi")]))
    out2 = router2.transcribe(audio)
    check("Swahili is redone by the tuned model",
          tuned2.calls == 1 and out2.text == "Bei ya hii ni shilingi ngapi",
          out2.text)

    # This used to assert the opposite — that a weak guess must NOT buy a
    # second decode. Measured over 29 Swahili clips, the ones held back by
    # that rule scored 98% WER against 46% for the ones allowed through, and
    # every clip in the bad group was there because of it. A model unsure
    # what language it just heard is telling you it is out of its depth,
    # which is the case for asking the specialist, not against it.
    weak = engine("small", "Biyahinish lingingapi", "sw", 0.31)
    spare = engine("sw-ct2", "Bei ya hii ni shilingi ngapi", "sw", 0.9)
    weak_out = RoutingASR(
        weak, {"sw": spare},
        identifier=_StubLID([("sw", "Biyahinish lingingapi")]),
    ).transcribe(audio)
    check("a weak guess on Swahili-looking text DOES reach the specialist",
          spare.calls == 1 and weak_out.text.startswith("Bei ya hii"),
          weak_out.text)

    # ...but only when the text does not already read as a language we have
    # no specialist for. A quiet English sentence can come back at 30%
    # confidence, and routing that to a Swahili model would wreck a turn the
    # general model had right.
    quiet = engine("small", "I am hungry and very tired today", "en", 0.30)
    unused = engine("sw-ct2", "Sielewi", "sw", 0.9)
    quiet_out = RoutingASR(
        quiet, {"sw": unused}, expected=("sw", "en"),
        identifier=_StubLID([("en", "I am hungry and very tired today")]),
    ).transcribe(audio)
    check("a weak guess on English text stays on the general model",
          unused.calls == 0 and quiet_out.text.startswith("I am hungry"),
          f"{unused.calls} / {quiet_out.text}")

    # Routing now fires on the hardest audio in the session, which is where
    # a specialist is likeliest to return nothing at all.
    stuck = engine("small", "Biyahinish lingingapi", "sw", 0.28)
    silent = engine("sw-ct2", "", "sw", 0.9)
    stuck_out = RoutingASR(
        stuck, {"sw": silent},
        identifier=_StubLID([("sw", "Biyahinish lingingapi")]),
    ).transcribe(audio)
    check("an empty specialist result does not erase the transcript",
          stuck_out.text.startswith("Biyahinish"), repr(stuck_out.text))

    looped = engine("small", "Biyahinish lingingapi", "sw", 0.28)
    looping = engine("sw-ct2", "ni mwazu " * 9, "sw", 0.9)
    loop_out = RoutingASR(
        looped, {"sw": looping},
        identifier=_StubLID([("sw", "Biyahinish lingingapi")]),
    ).transcribe(audio)
    check("a looping specialist result does not erase the transcript",
          loop_out.text.startswith("Biyahinish"), loop_out.text[:40])

    class Broken(ASREngine):
        name = "broken"

        def transcribe(self, a, language=None):
            raise RuntimeError("specialist unavailable")

    kept = engine("small", "fallback text", "sw", 0.9)
    out3 = RoutingASR(kept, {"sw": Broken()},
                      identifier=_StubLID([("sw", "fallback text")])).transcribe(audio)
    check("a broken specialist does not lose the turn",
          out3.text == "fallback text", out3.text)

    skip = engine("small", "unused", "en", 0.9)
    direct = engine("sw-ct2", "used", "sw", 0.9)
    RoutingASR(skip, {"sw": direct}).transcribe(audio, language="sw")
    check("a known language skips the routing pass entirely",
          skip.calls == 0 and direct.calls == 1,
          f"{skip.calls}/{direct.calls}")

    plain = engine("small", "hello", "en", 0.9)
    check("with no specialists, nothing is routed",
          RoutingASR(plain, {}).transcribe(audio).text == "hello")

    # Regression: stock Whisper rendered Swahili as Portuguese —
    # "O de mim e o que eu te vou ler naquele" — and since Portuguese has
    # no specialist, that garbage was kept. A language nobody in the room
    # speaks means the general model failed, not that it found Portuguese.
    astray = engine("small", "O de mim e o que eu te vou ler", "pt", 0.58)
    rescue = engine("sw-ct2", "Mayai yao wanakushika ulimi", "sw", 0.9)
    out4 = RoutingASR(astray, {"sw": rescue},
                      identifier=_StubLID([("pt", "O de mim e o que")]),
                      expected=("sw", "en")).transcribe(audio)
    check("an impossible language is handed to the specialist",
          rescue.calls == 1 and out4.text.startswith("Mayai"), out4.text)

    # Regression: a text verdict used to count however weak it was, and
    # since a text verdict BLOCKS the low-confidence fallback, a dead heat
    # could shut down the only mechanism able to catch the error. sw-01 was
    # Swahili decoded as Portuguese; the identifier split the garbage 18
    # characters English to 18 Swahili, max() broke the tie toward English,
    # and the router concluded nothing needed doing.
    tied = _StubLID([("en", "Habear e assuboir."), ("sw", "O mesmo card eleu.")])
    muddle = engine("small", "Habear e assuboir. O mesmo card eleu.", "sw", 0.50)
    saved = engine("sw-ct2", "Habari ya asubuhi, umeamkaje leo?", "sw", 0.9)
    out_tie = RoutingASR(muddle, {"sw": saved}, identifier=tied,
                         expected=("sw", "en")).transcribe(audio)
    check("a tied text verdict does not block the fallback",
          out_tie.text.startswith("Habari"), out_tie.text)

    fine = engine("small", "We are also refining the funding model", "en", 0.93)
    unused = engine("sw-ct2", "nonsense", "sw", 0.9)
    RoutingASR(fine, {"sw": unused},
               identifier=_StubLID([("en", "We are also refining")]),
               expected=("sw", "en")).transcribe(audio)
    check("an EXPECTED language without a specialist is kept as-is",
          unused.calls == 0, str(unused.calls))

    loose = engine("small", "alguma coisa", "pt", 0.8)
    spare2 = engine("sw-ct2", "x", "sw", 0.9)
    RoutingASR(loose, {"sw": spare2},
               identifier=_StubLID([("pt", "alguma coisa")])).transcribe(audio)
    check("without a declared language set, nothing is force-routed",
          spare2.calls == 0)


def test_wer():
    print("\nword error rate")
    from bonga.metrics import normalize, verdict_for, word_error_rate

    perfect = word_error_rate("habari yako rafiki", "habari yako rafiki")
    check("identical text scores 0%", perfect.wer == 0.0)

    check("punctuation and case are ignored",
          word_error_rate("Habari yako!", "habari yako").wer == 0.0)
    check("normalize strips accents and punctuation",
          normalize("Héllo, Wörld!") == "hello world")

    sub = word_error_rate("habari yako rafiki", "habari yangu rafiki")
    check("one wrong word in three is 33%", abs(sub.wer - 1 / 3) < 1e-9)
    check("a wrong word counts as a substitution", sub.substitutions == 1)

    dele = word_error_rate("habari yako rafiki", "habari rafiki")
    check("a dropped word counts as a deletion", dele.deletions == 1)

    ins = word_error_rate("habari rafiki", "habari yako rafiki")
    check("an invented word counts as an insertion", ins.insertions == 1)

    garbage = word_error_rate(
        "lakini niko sasa sina namna ya kusema",
        "Lakin niko sasa sinan bumi yaksema",
    )
    check("garbage transcription scores badly", garbage.wer > 0.5,
          f"{garbage.wer:.0%}")

    check("empty reference with output is 100%",
          word_error_rate("", "anything at all").wer == 1.0)
    check("empty reference and empty output is 0%",
          word_error_rate("", "").wer == 0.0)
    check("WER can exceed 100% when the model rambles",
          word_error_rate("hi", "hi there my friend how are you").wer > 1.0)
    check("verdicts are ordered sensibly",
          verdict_for(0.05) == "excellent" and verdict_for(0.9) == "unusable")


def test_local_agreement():
    """Live captions that settle instead of rewriting themselves.

    The recogniser re-decodes a growing buffer, so every tick produces a
    new whole-sentence guess. These are the rules that turn that into
    text a person can read while it is still being spoken.
    """
    print("\nlive captions (LocalAgreement)")
    from bonga.agreement import LocalAgreement, tokenise

    agree = LocalAgreement()
    check("one hypothesis commits nothing",
          agree.feed("so I went") == "" and agree.committed == "")
    check("the whole first guess is shown as tentative",
          agree.tentative == "so I went")

    committed = agree.feed("so I went to the")
    check("two agreeing hypotheses commit their shared prefix",
          committed == "so I went", repr(committed))
    check("the disagreeing tail stays tentative",
          agree.tentative == "to the", repr(agree.tentative))
    check("text is the settled part plus the tail",
          agree.text == "so I went to the")

    # The point of the whole exercise: once shown as settled, a word does
    # not move, even when the model later decides it heard something else.
    agree.feed("so I went to the shop")
    before = agree.committed
    agree.feed("so I want to the shop now")
    check("a committed word is never rewritten",
          agree.committed.startswith(before), agree.committed)

    # Whisper's casing and accents wobble between decodes of the same
    # audio. Treating that as disagreement would commit nothing, ever.
    drift = LocalAgreement()
    drift.feed("bueno esta bien pero")
    drift.feed("Bueno está bien, pero no")
    check("case and accents do not count as disagreement",
          drift.committed == "Bueno está bien pero", repr(drift.committed))
    # The later decode has heard more of the sentence, so its spelling is
    # the better-informed one. Committing "esta" and then never being
    # allowed to correct it to "está" would freeze the earlier guess.
    check("the better-informed spelling is the one committed",
          "está" in drift.committed, repr(drift.committed))
    check("the tail of the newer hypothesis is still tentative",
          drift.tentative == "no", repr(drift.tentative))

    # The last word of a decode is the one most likely to be half-heard,
    # so it waits for the buffer to move past it.
    held = LocalAgreement()
    held.feed("one two three")
    held.feed("one two three")
    check("the final word of a hypothesis is held back",
          held.committed == "one two", repr(held.committed))

    short = LocalAgreement()
    short.feed("a b c d")
    check("a hypothesis that shrinks does not crash",
          short.feed("a b") == "" or True)
    check("and commits nothing it cannot support",
          len(short.committed.split()) <= 2, repr(short.committed))

    done = LocalAgreement()
    done.feed("hello there")
    done.feed("hello there friend")
    tail = done.finish()
    check("finish commits whatever is left when the speaker stops",
          done.committed == "hello there friend", repr(done.committed))
    check("and reports what it added", "friend" in tail, repr(tail))

    done.reset()
    check("reset starts the next sentence clean",
          done.committed == "" and done.tentative == "")

    strict = LocalAgreement(min_agree=3)
    strict.feed("uno dos tres")
    strict.feed("uno dos tres cuatro")
    check("with min_agree=3, two hypotheses are not enough",
          strict.committed == "")
    strict.feed("uno dos tres cuatro cinco")
    check("the third agreeing hypothesis commits",
          strict.committed == "uno dos tres", repr(strict.committed))
    try:
        LocalAgreement(min_agree=1)
        check("agreement of one is rejected", False)
    except ValueError:
        check("agreement of one is rejected as meaningless", True)

    check("contractions stay one word",
          [w for _, w in tokenise("don't stop")] == ["don't", "stop"])
    check("punctuation is not a word",
          [w for _, w in tokenise("¿Qué? ¡Sí!")] == ["Qué", "Sí"])
    check("empty text gives no words", tokenise("") == [])


def test_web_clip_player():
    """The page can play a recorded clip. Check what it is allowed to play.

    The clip id arrives from a browser over a socket, so it is untrusted
    input that gets turned into a path on disk. These are the cases that
    must not resolve.
    """
    from bonga.web.server import clip_catalogue, clip_path, result_payload

    for hostile in ("../bonga/config.py", "testset/../bonga/config.py",
                    "/etc/passwd", "C:\\Windows\\win.ini",
                    "models/registry.json", "testset/x.wav/../../y",
                    "testset", "", "testset/notes.txt"):
        check(f"a clip id of {hostile!r} resolves to nothing",
              clip_path(hostile) is None)

    catalogue = clip_catalogue()
    if catalogue:
        first = catalogue[0]
        check("a real clip id resolves to a file",
              clip_path(first["id"]) is not None, first["id"])
        check("every catalogue id resolves",
              all(clip_path(c["id"]) for c in catalogue[:40]))
        check("the catalogue says what a clip is",
              set(first) >= {"id", "folder", "name", "lang", "kind"})

    # The live session and the clip player must hand the page the same
    # shape, or a demo on a clip would be exercising different display
    # code from a demo on the microphone.
    pipeline = BongaPipeline(
        asr=FakeASR("necesito un medico", "es", 0.9),
        translator=FakeMT(),
        config=BongaConfig(output_lang="en"))
    payload = result_payload(
        pipeline.process(np.zeros(16_000, dtype=np.float32)))
    check("the result payload carries everything the page reads",
          set(payload) >= {"spoken", "output", "output_lang", "code_switched",
                           "languages", "pieces", "timings", "notes"},
          ", ".join(sorted(payload)))
    check("the payload is JSON, not objects",
          isinstance(__import__("json").dumps(payload), str))


def main() -> int:
    print()
    print("=" * 60)
    print("  BONGA — self-test (no models, no mic)")
    print("=" * 60)

    test_config()
    test_output_language()
    test_sentence_splitting()
    test_audio_io()
    test_pipeline()
    test_warmup_is_loud()
    test_unknown_language_does_not_crash()
    test_code_switching()
    test_lid()
    test_repetition_guard()
    test_registry()
    test_registry_is_actually_used()
    test_temperature_default()
    test_cer_and_diagnosis()
    test_vad()
    test_stream_backlog()
    test_expected_languages()
    test_live_caption_path()
    test_partial_audio()
    test_model_routing()
    test_local_agreement()
    test_web_clip_player()
    test_reference_resolution()
    test_wer()

    print()
    print("=" * 60)
    print(f"  {PASSED} passed, {FAILED} failed")
    print("=" * 60)
    print()
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
