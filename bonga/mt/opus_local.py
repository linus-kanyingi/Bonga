"""Opus-MT — small, fast, bilingual translation models from Helsinki-NLP.

Roughly 75M parameters against NLLB's 600M, so about 5-10x faster on CPU and
a fraction of the download. Quality on Swahili is lower and the models are
older, but this is the backend to reach for if NLLB turns out too slow to
feel live. Step 2 measures the actual trade.

Helsinki's naming is inconsistent across language pairs, so each direction
carries a list of candidate repo names and we take the first that loads.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from bonga.mt.base import Translation, Translator, split_sentences

# (source, target) -> repo names to try, best first.
# "swc" is Congo Swahili in Helsinki's naming; it is the pair that actually
# exists for Swahili, and it works acceptably on standard Kiswahili.
_CANDIDATES: Dict[Tuple[str, str], List[str]] = {
    ("en", "sw"): ["Helsinki-NLP/opus-mt-en-swc", "Helsinki-NLP/opus-mt-en-sw"],
    ("sw", "en"): ["Helsinki-NLP/opus-mt-swc-en", "Helsinki-NLP/opus-mt-sw-en",
                   "Helsinki-NLP/opus-mt-mul-en"],
    ("en", "fr"): ["Helsinki-NLP/opus-mt-en-fr"],
    ("fr", "en"): ["Helsinki-NLP/opus-mt-fr-en"],
    ("en", "es"): ["Helsinki-NLP/opus-mt-en-es"],
    ("es", "en"): ["Helsinki-NLP/opus-mt-es-en"],
    ("en", "ar"): ["Helsinki-NLP/opus-mt-en-ar"],
    ("ar", "en"): ["Helsinki-NLP/opus-mt-ar-en"],
}


class OpusMTTranslator(Translator):
    """One model per direction, loaded on demand and cached."""

    def __init__(self, config=None, cpu_threads: int = 0):
        from bonga.config import MTConfig

        self.config = config or MTConfig(backend="opus")
        self.cpu_threads = cpu_threads
        self.name = "opus-mt"
        self._cache: Dict[Tuple[str, str], tuple] = {}
        self._torch = None

    def supports(self, source_lang: str, target_lang: str) -> bool:
        return (source_lang, target_lang) in _CANDIDATES

    def _load_pair(self, source_lang: str, target_lang: str):
        key = (source_lang, target_lang)
        if key in self._cache:
            return self._cache[key]

        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Opus-MT needs torch and transformers.\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                "  pip install transformers sentencepiece sacremoses"
            ) from exc

        if self.cpu_threads:
            torch.set_num_threads(self.cpu_threads)
        self._torch = torch

        candidates = _CANDIDATES.get(key)
        if not candidates:
            raise ValueError(
                f"Opus-MT has no model for {source_lang} -> {target_lang}. "
                f"Use the NLLB backend for this pair."
            )

        errors = []
        for repo in candidates:
            try:
                print(f"  loading opus-mt '{repo}' (~300 MB)")
                started = time.perf_counter()
                tokenizer = AutoTokenizer.from_pretrained(repo)
                model = AutoModelForSeq2SeqLM.from_pretrained(repo)
                model.eval()
                print(f"  loaded in {time.perf_counter() - started:.1f}s")
                self._cache[key] = (tokenizer, model, repo)
                return self._cache[key]
            except Exception as exc:               # repo missing, offline, etc.
                errors.append(f"    {repo}: {type(exc).__name__}: {exc}")

        raise RuntimeError(
            f"Could not load any Opus-MT model for {source_lang} -> {target_lang}:\n"
            + "\n".join(errors)
        )

    def translate(self, text: str, source_lang: str, target_lang: str) -> Translation:
        started = time.perf_counter()

        if not text.strip() or source_lang == target_lang:
            return Translation(
                text if source_lang == target_lang else "",
                source_lang, target_lang,
                time.perf_counter() - started, self.name,
            )

        tokenizer, model, repo = self._load_pair(source_lang, target_lang)
        torch = self._torch

        sentences = split_sentences(text)
        if not sentences:
            return Translation("", source_lang, target_lang, 0.0, self.name)

        encoded = tokenizer(
            sentences, return_tensors="pt", padding=True,
            truncation=True, max_length=512,
        )
        input_tokens = int(encoded["input_ids"].shape[1])
        max_new = min(
            self.config.max_new_tokens,
            max(32, int(input_tokens * self.config.max_length_ratio)),
        )

        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new,
                num_beams=self.config.num_beams,
                no_repeat_ngram_size=self.config.no_repeat_ngram_size,
                repetition_penalty=self.config.repetition_penalty,
            )
        out = [t.strip() for t in
               tokenizer.batch_decode(generated, skip_special_tokens=True)]

        return Translation(
            text=" ".join(out).strip(),
            source_lang=source_lang,
            target_lang=target_lang,
            latency=time.perf_counter() - started,
            backend=f"opus-mt:{repo.split('/')[-1]}",
        )

    def close(self) -> None:
        self._cache.clear()
