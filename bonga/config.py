"""Shared configuration for Bonga.

Everything tunable lives here so the rest of the code stays boring.
Audio is fixed at 16 kHz mono float32 because that is what Whisper wants;
resampling later costs latency we do not need to spend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

# --- audio constants -------------------------------------------------------

SAMPLE_RATE = 16_000          # Hz, what Whisper expects
CHANNELS = 1                  # mono
DTYPE = "float32"             # sounddevice gives us -1.0..1.0 floats
BLOCK_MS = 30                 # 30 ms blocks: the frame size WebRTC-style VAD likes


# --- language table --------------------------------------------------------
# Add a row here and the whole app learns a new language.
#   whisper: ISO-639-1 code Whisper uses
#   nllb:    FLORES-200 code NLLB uses
#   rtl:     right-to-left script, matters for the UI in Step 4

@dataclass(frozen=True)
class Language:
    code: str
    name: str
    native_name: str
    whisper: str
    #: FLORES-200 code, or None when NLLB has no code for this language.
    #: Jamaican Patois is the case this exists for: it is in neither
    #: Whisper's nor NLLB's inventory, so it can be recognised (badly,
    #: through the English decoder) but not translated out of. Marking that
    #: honestly in the table beats leaving the language out and pretending
    #: the question does not arise.
    nllb: Optional[str]
    rtl: bool = False

    @property
    def translatable(self) -> bool:
        return self.nllb is not None


LANGUAGES: Dict[str, Language] = {
    # --- European ---
    "en": Language("en", "English", "English", "en", "eng_Latn"),
    "fr": Language("fr", "French", "Français", "fr", "fra_Latn"),
    "es": Language("es", "Spanish", "Español", "es", "spa_Latn"),
    "pt": Language("pt", "Portuguese", "Português", "pt", "por_Latn"),
    "de": Language("de", "German", "Deutsch", "de", "deu_Latn"),
    "it": Language("it", "Italian", "Italiano", "it", "ita_Latn"),
    "nl": Language("nl", "Dutch", "Nederlands", "nl", "nld_Latn"),
    "pl": Language("pl", "Polish", "Polski", "pl", "pol_Latn"),
    "ru": Language("ru", "Russian", "Русский", "ru", "rus_Cyrl"),
    "uk": Language("uk", "Ukrainian", "Українська", "uk", "ukr_Cyrl"),
    "tr": Language("tr", "Turkish", "Türkçe", "tr", "tur_Latn"),

    # --- Asian ---
    "zh": Language("zh", "Chinese", "中文", "zh", "zho_Hans"),
    "ja": Language("ja", "Japanese", "日本語", "ja", "jpn_Jpan"),
    "ko": Language("ko", "Korean", "한국어", "ko", "kor_Hang"),
    "hi": Language("hi", "Hindi", "हिन्दी", "hi", "hin_Deva"),
    "bn": Language("bn", "Bengali", "বাংলা", "bn", "ben_Beng"),
    "ur": Language("ur", "Urdu", "اردو", "ur", "urd_Arab", rtl=True),
    "ta": Language("ta", "Tamil", "தமிழ்", "ta", "tam_Taml"),
    "ne": Language("ne", "Nepali", "नेपाली", "ne", "npi_Deva"),

    # --- Caribbean ---
    # Patwa has no Whisper language and no FLORES-200 code. Published
    # results put stock Whisper Large at 0.89 WER on Patois against ~0.05 on
    # English (arXiv:2507.16834), so the English decoder is the documented
    # starting point, not a good one. nllb=None keeps the pipeline from
    # silently translating it as though a model existed.
    "jam": Language("jam", "Jamaican Patois", "Patwa", "en", None),
    "id": Language("id", "Indonesian", "Bahasa Indonesia", "id", "ind_Latn"),
    "vi": Language("vi", "Vietnamese", "Tiếng Việt", "vi", "vie_Latn"),
    "th": Language("th", "Thai", "ไทย", "th", "tha_Thai"),

    # --- Middle East ---
    "ar": Language("ar", "Arabic", "العربية", "ar", "arb_Arab", rtl=True),
    "fa": Language("fa", "Persian", "فارسی", "fa", "pes_Arab", rtl=True),
    "he": Language("he", "Hebrew", "עברית", "he", "heb_Hebr", rtl=True),

    # --- African ---
    "sw": Language("sw", "Swahili", "Kiswahili", "sw", "swh_Latn"),
    "am": Language("am", "Amharic", "አማርኛ", "am", "amh_Ethi"),
    "so": Language("so", "Somali", "Soomaali", "so", "som_Latn"),
    "yo": Language("yo", "Yoruba", "Yorùbá", "yo", "yor_Latn"),
    "ha": Language("ha", "Hausa", "Hausa", "ha", "hau_Latn"),
    "zu": Language("zu", "Zulu", "isiZulu", "zu", "zul_Latn"),
    "af": Language("af", "Afrikaans", "Afrikaans", "af", "afr_Latn"),
}


def get_language(code: str) -> Language:
    """Look up a language by ISO code, with a useful error if it is missing."""
    try:
        return LANGUAGES[code]
    except KeyError:
        known = ", ".join(sorted(LANGUAGES))
        raise ValueError(f"Unknown language {code!r}. Known codes: {known}") from None


def is_known(code: str) -> bool:
    """Whether Bonga can handle this language code.

    Whisper can report any of ~99 languages, including ones we have no
    NLLB mapping for. It guesses wildly on short or code-switched audio —
    Swahili gets called Sinhala often enough to matter. Callers must check
    this rather than assuming a detected code is usable.
    """
    return code in LANGUAGES


# --- component configs -----------------------------------------------------

@dataclass
class AudioConfig:
    sample_rate: int = SAMPLE_RATE
    channels: int = CHANNELS
    device: Optional[int] = None      # None = system default input device
    block_ms: int = BLOCK_MS

    @property
    def block_frames(self) -> int:
        """Samples per block."""
        return int(self.sample_rate * self.block_ms / 1000)


@dataclass
class ASRConfig:
    backend: str = "faster-whisper"
    # tiny / base / small / medium / large-v3
    # On CPU, `small` is the sweet spot. `medium` is roughly 3x slower.
    model_size: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"        # int8 is the fast CPU path
    language: Optional[str] = None    # None = auto-detect
    # Beam search. Greedy (1) was right when we were running at 1.8x and
    # losing; at 0.44x there is room to spend. Beams typically buy 10-20%
    # relative WER for roughly 1.5-2x the decode, which is the best
    # accuracy-per-second available without changing models.
    beam_size: int = 5
    vad_filter: bool = True           # drop silence before decoding

    # When a decode looks bad (low logprob, or repetitive output), Whisper
    # retries the whole window at increasing temperatures — up to six passes.
    #
    # Default OFF, which is not the Whisper default, and the reason matters:
    # the retries fire when the model is UNSURE, and mixing two languages in
    # one sentence makes it unsure every time. So on exactly the input Bonga
    # exists to handle, this costs 5-6x. Measured here: 15s of code-switched
    # audio took 20.0s to transcribe (1.50x realtime) with retries on, versus
    # ~3.4s for comparable audio without them.
    #
    # The retries also do not fix code-switching — they re-roll the same
    # monolingual decode at a higher temperature. Paying 6x for that is a bad
    # trade. Turn it back on with --fallback for single-language dictation,
    # where it does help on genuinely hard audio.
    temperature_fallback: bool = False

    #: Stops the decoder repeating itself. Whisper degenerates into loops
    #: on audio it cannot make out, and with retries off it has no way back.
    #: Preventing the loop is free; retrying the window is not.
    repetition_penalty: float = 1.15
    no_repeat_ngram_size: int = 4

    #: Words Whisper should expect — names, places, jargon. Proper nouns are
    #: where it fails worst, because they are rare in training and it has no
    #: way to guess them. "Ruto", "Nairobi", "Kiswahili", "Sheng" cost
    #: nothing to supply and are exactly what gets mangled otherwise.
    hotwords: Optional[str] = None

    #: Free text prefixed to the decode to set register and vocabulary.
    #: Also the only way to hint punctuation and casing style.
    initial_prompt: Optional[str] = None


@dataclass
class MTConfig:
    backend: str = "nllb"             # "nllb" (better) or "opus" (faster)
    model_name: str = "facebook/nllb-200-distilled-600M"
    device: str = "cpu"
    max_new_tokens: int = 256
    num_beams: int = 1

    # Seq2seq translators fall into repetition loops when the input is
    # garbage — and garbage is exactly what weak ASR hands them. Left
    # unchecked NLLB will emit "clean your bags" thirty times and burn
    # twelve seconds doing it. These three settings are what stop that.
    no_repeat_ngram_size: int = 3      # never repeat any 3-word sequence
    repetition_penalty: float = 1.1    # mild discouragement, not distortion
    #: Cap output length relative to input. A translation is never
    #: legitimately five times longer than what went in.
    max_length_ratio: float = 3.0


#: Ask for this instead of a language code to get the transcript exactly as
#: spoken, code-switching and all, with no translation step.
ORIGINAL = "original"


@dataclass
class BongaConfig:
    audio: AudioConfig = None
    asr: ASRConfig = None
    mt: MTConfig = None

    #: The one language everything is shown in — an ISO code, or ORIGINAL.
    #: This is the user's choice in the UI, and it is independent of what
    #: was spoken: speak English and Swahili, read French.
    output_lang: str = "en"

    #: Force the spoken language instead of detecting it. Normally None.
    #: Forcing damages code-switched speech, so this is a testing tool.
    source_lang: Optional[str] = None

    #: Languages the user says will actually be spoken. Whisper picks from
    #: ~99 languages on every utterance and guesses wildly on short or
    #: accented audio — a live Swahili session produced Hindi, Tibetan,
    #: Tagalog, Portuguese and Indonesian labels within a minute. Knowing
    #: the two or three languages in the room throws those out instead of
    #: translating from a language nobody spoke.
    expected_langs: tuple = ()

    #: Pick the recogniser per utterance rather than per session.
    #: A general model runs first (it is the better language detector);
    #: when it reports a language with a specialised model registered,
    #: that utterance is redone with the specialist. English costs one
    #: decode, a specialist language costs two.
    route_by_language: bool = True

    #: Leave text that is already in the output language exactly as spoken,
    #: rather than round-tripping it through the translator and being
    #: paraphrased.
    passthrough_matching: bool = True

    def __post_init__(self):
        # Dataclass default_factory would work too; this is friendlier to read.
        if self.audio is None:
            self.audio = AudioConfig()
        if self.asr is None:
            self.asr = ASRConfig()
        if self.mt is None:
            self.mt = MTConfig()


def can_translate(code: str) -> bool:
    """Whether Bonga has a translation model for this language.

    Distinct from is_known(): a language can be recognisable and still have
    no translation target. Callers that skip this check end up handing None
    to the translator and failing deep inside it, with an error that names
    a tokenizer rather than the real limitation.
    """
    entry = LANGUAGES.get(code)
    return bool(entry and entry.nllb)
