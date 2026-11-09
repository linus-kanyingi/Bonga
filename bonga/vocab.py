"""Domain vocabulary to bias recognition toward the words in the room.

Whisper decodes with a language model, so it prefers word sequences it has
seen often. Kenyan prices, fares and produce are not those sequences, and
the failures look exactly like that: "Bei ya hii" came back as "Bia hii"
(beer), "mia mbili" as "ambili", "hamsini" as "msini". The sounds were
close; the model reached for commoner words.

faster-whisper takes a `hotwords` string that nudges the decoder toward a
vocabulary. Bonga already passes one through to the decoder — nothing ever
set it. These are the sets to set it with, chosen by CONTEXT rather than by
language, because a listener in a market and a listener in a meeting need
different words even when both are speaking Swahili.

**A warning about measuring this.** Any word picked by looking at the test
clips makes the test flatter itself: the model gets told the answer. These
lists are written from what the domains contain, not from our references —
but the two overlap by their nature, so an improvement measured on the
current test set is an optimistic bound. Fresh clips are the only way to
know what this really buys. That is not a reason to skip the measurement,
only a reason not to register the number it produces.

Biasing is not free either. Hotwords make the decoder likelier to emit
these words, including when they were not said, so a set aimed at the wrong
context can be worse than none. Pick the one that matches the room.
"""

from __future__ import annotations

from typing import Dict, List

#: Numbers and money — the single highest-value set. Almost every failure
#: in the market and matatu clips was a price or a quantity, and those are
#: the words where being wrong actually costs the listener something.
MONEY: List[str] = [
    "bei", "pesa", "shilingi", "elfu", "mia", "sarafu", "chenji", "change",
    "moja", "mbili", "tatu", "nne", "tano", "sita", "saba", "nane", "tisa",
    "kumi", "ishirini", "thelathini", "arobaini", "hamsini", "sitini",
    "sabini", "themanini", "tisini", "laki", "milioni", "nusu", "robo",
    "ngapi", "punguza", "ongeza", "jumla", "bakisha",
]

#: Getting around: fares, stages, directions.
TRANSPORT: List[str] = [
    "matatu", "nauli", "stage", "stendi", "shuka", "shukisha", "dere",
    "makanga", "abiria", "gari", "basi", "boda", "safari", "barabara",
    "njia", "kona", "mbele", "nyuma", "kushoto", "kulia", "mpaka",
    "kituo", "route", "direct", "town", "bump",
]

#: Buying food and household goods.
MARKET: List[str] = [
    "kilo", "gramu", "lita", "mboga", "nyanya", "vitunguu", "sukuma",
    "viazi", "mchele", "unga", "maziwa", "mayai", "matunda", "ndizi",
    "embe", "duka", "soko", "mteja", "customer", "fresh", "bidhaa",
]

#: Work and meetings — the register that code-switches hardest.
WORK: List[str] = [
    "mkutano", "meeting", "deadline", "ripoti", "report", "bajeti",
    "budget", "mradi", "project", "timu", "team", "kazi", "ofisi",
    "mteja", "client", "schedule", "update", "review", "follow",
]

#: Greetings and small talk that carry meaning a listener would miss.
GREETING: List[str] = [
    "habari", "asubuhi", "mchana", "jioni", "usiku", "karibu", "asante",
    "samahani", "tafadhali", "pole", "hujambo", "sijambo", "mambo",
    "niaje", "sasa", "poa", "salama", "kwaheri",
]

SETS: Dict[str, List[str]] = {
    "money": MONEY,
    "transport": TRANSPORT,
    "market": MARKET,
    "work": WORK,
    "greeting": GREETING,
}

#: What a listener in a street or a market most likely needs. Money is in
#: every one of these because a misheard price is the error that costs.
CONTEXTS: Dict[str, List[str]] = {
    "street": ["greeting", "transport", "money"],
    "market": ["market", "money", "greeting"],
    "matatu": ["transport", "money", "greeting"],
    "work": ["work", "greeting"],
    "all": ["money", "transport", "market", "work", "greeting"],
}


def hotwords_for(context: str) -> str:
    """One space-separated string for faster-whisper's `hotwords`.

    Raises on an unknown context rather than silently biasing toward
    nothing — a typo that quietly disables the feature would look like
    "hotwords did not help" in a measurement.
    """
    if context in SETS:
        names = [context]
    elif context in CONTEXTS:
        names = CONTEXTS[context]
    else:
        known = ", ".join(sorted(set(SETS) | set(CONTEXTS)))
        raise ValueError(f"Unknown vocabulary {context!r}. Known: {known}")

    words: List[str] = []
    for name in names:
        for word in SETS[name]:
            if word not in words:
                words.append(word)
    return " ".join(words)


def describe(context: str) -> str:
    if context in SETS:
        return f"{len(SETS[context])} words"
    if context in CONTEXTS:
        total = len(hotwords_for(context).split())
        return f"{' + '.join(CONTEXTS[context])} ({total} words)"
    return ""
