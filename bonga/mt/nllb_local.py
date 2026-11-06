"""NLLB-200 running locally on the CPU through transformers.

NLLB ("No Language Left Behind") covers 200 languages including Swahili
(swh_Latn), and its Swahili is noticeably better than the small Opus-MT
pairs. The distilled 600M checkpoint is the largest that stays usable on a
CPU: expect a few hundred milliseconds per sentence, not per word.

Language selection is not a prompt — the source is set on the tokenizer and
the target is forced as the first generated token. Get either wrong and the
model quietly produces fluent text in the wrong language.
"""

from __future__ import annotations

import time
from typing import List, Optional

from bonga.config import MTConfig, get_language
from bonga.mt.base import Translation, Translator, split_sentences


class NLLBTranslator(Translator):
    def __init__(self, config: Optional[MTConfig] = None, cpu_threads: int = 0):
        self.config = config or MTConfig()
        if "nllb" not in self.config.model_name:
            self.config.model_name = "facebook/nllb-200-distilled-600M"
        self.cpu_threads = cpu_threads
        self.name = f"nllb:{self.config.model_name.split('/')[-1]}"
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._load_seconds = 0.0

    # --- model lifecycle ---------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "NLLB needs torch and transformers.\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                "  pip install transformers sentencepiece"
            ) from exc

        if self.cpu_threads:
            torch.set_num_threads(self.cpu_threads)

        name = self.config.model_name
        print(f"  loading translator '{name}' (~2.5 GB on first run)")

        started = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(name)
        self._model.eval()
        self._torch = torch
        self._load_seconds = time.perf_counter() - started
        print(f"  loaded in {self._load_seconds:.1f}s")

    @property
    def load_seconds(self) -> float:
        return self._load_seconds

    # --- language codes ----------------------------------------------------

    def _lang_token_id(self, flores_code: str) -> int:
        """Resolve a FLORES-200 code to its token id.

        transformers moved this around between versions: `lang_code_to_id`
        existed, then was deprecated, then removed. Try the stable path first.
        """
        tokenizer = self._tokenizer

        token_id = tokenizer.convert_tokens_to_ids(flores_code)
        unk = getattr(tokenizer, "unk_token_id", None)
        if token_id is not None and token_id != unk:
            return token_id

        mapping = getattr(tokenizer, "lang_code_to_id", None)
        if mapping and flores_code in mapping:
            return mapping[flores_code]

        raise ValueError(
            f"Tokenizer does not know language code {flores_code!r}. "
            f"Check transformers version and the FLORES code in bonga/config.py."
        )

    def supports(self, source_lang: str, target_lang: str) -> bool:
        try:
            get_language(source_lang)
            get_language(target_lang)
            return True
        except ValueError:
            return False

    # --- inference ---------------------------------------------------------

    def translate(self, text: str, source_lang: str, target_lang: str) -> Translation:
        started = time.perf_counter()

        if not text.strip():
            return Translation("", source_lang, target_lang, 0.0, self.name)

        if source_lang == target_lang:
            return Translation(
                text, source_lang, target_lang,
                time.perf_counter() - started, self.name,
            )

        self._ensure_loaded()

        src = get_language(source_lang).nllb
        tgt = get_language(target_lang).nllb
        for code, flores, role in ((source_lang, src, "source"),
                                   (target_lang, tgt, "target")):
            if flores is None:
                raise ValueError(
                    f"NLLB has no code for {get_language(code).name} "
                    f"({code}), so it cannot be used as a {role} language. "
                    f"Bonga can still recognise it; use output_lang="
                    f"'original' to show it as spoken."
                )

        sentences = split_sentences(text)
        if not sentences:
            return Translation("", source_lang, target_lang, 0.0, self.name)

        translated = self._translate_batch(sentences, src, tgt)

        return Translation(
            text=" ".join(translated).strip(),
            source_lang=source_lang,
            target_lang=target_lang,
            latency=time.perf_counter() - started,
            backend=self.name,
        )

    def _translate_batch(self, sentences: List[str], src: str, tgt: str) -> List[str]:
        torch = self._torch
        tokenizer = self._tokenizer

        tokenizer.src_lang = src
        encoded = tokenizer(
            sentences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )

        forced_bos = self._lang_token_id(tgt)

        # A translation is never legitimately several times longer than its
        # input. Capping relative to the source is what turns a runaway loop
        # from a twelve-second stall into a slightly truncated sentence.
        input_tokens = int(encoded["input_ids"].shape[1])
        max_new = min(
            self.config.max_new_tokens,
            max(32, int(input_tokens * self.config.max_length_ratio)),
        )

        with torch.inference_mode():
            generated = self._model.generate(
                **encoded,
                forced_bos_token_id=forced_bos,
                max_new_tokens=max_new,
                num_beams=self.config.num_beams,
                no_repeat_ngram_size=self.config.no_repeat_ngram_size,
                repetition_penalty=self.config.repetition_penalty,
            )

        return [
            t.strip()
            for t in tokenizer.batch_decode(generated, skip_special_tokens=True)
        ]

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
