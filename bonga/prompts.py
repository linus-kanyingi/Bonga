"""Sentences to read aloud when building a test set or training data.

Two kinds of prompt set here, for two different jobs, and mixing them up
costs you a measurement:

**Clean sets** (`sw`, `en`) are strictly one language. They exist for
MEASUREMENT. A word error rate only means something against a reference in
a single language — mix two and you cannot tell a recognition failure from
a language-detection failure.

**Register sets** (`street`, `market`, `work`, `matatu`, `class`, `news`)
are how people actually talk, code-switching included. They exist for
TRAINING. These are the sentences that break the model, so they are the
sentences worth learning from.

A caution on the register sets: these are written as plausible Nairobi
speech, but plausible is not the same as native. **Edit anything that does
not sound like something you would really say.** A prompt you have to
perform is worse than no prompt — you will read it carefully, the model
will do unusually well on it, and the measurement will flatter itself.
Sheng especially moves faster than any list can keep up with.
"""

from __future__ import annotations

from typing import Dict, List

#: Strictly one language. For measuring word error honestly.
CLEAN: Dict[str, List[str]] = {
    "sw": [
        "Habari ya asubuhi, umeamkaje leo?",
        "Naomba unisaidie kufika kituo cha basi.",
        "Bei ya hii ni shilingi ngapi?",
        "Nitakuwa hapo saa nne asubuhi.",
        "Sielewi vizuri, tafadhali rudia polepole.",
        "Chakula kilikuwa kitamu sana, asante.",
        "Tunaweza kukutana kesho jioni?",
        "Nina njaa na nimechoka sana leo.",
        "Gari langu limeharibika njiani.",
        "Daktari atakuona baada ya dakika kumi.",
        "Samahani, sikusikia uliyosema.",
        "Tafadhali andika jina lako hapa.",
    ],
    "en": [
        "Good morning, how did you sleep last night?",
        "Could you help me find the bus station?",
        "How much does this cost in shillings?",
        "I will be there at ten in the morning.",
        "I don't understand, please repeat that slowly.",
        "The food was delicious, thank you very much.",
        "Can we meet tomorrow evening?",
        "I am hungry and very tired today.",
        "My car broke down on the way here.",
        "The doctor will see you in ten minutes.",
        "Sorry, I did not hear what you said.",
        "Please write your name down here.",
    ],
}


#: How people actually talk. For training, and for finding what breaks.
REGISTERS: Dict[str, Dict[str, object]] = {
    "street": {
        "about": "asking directions, greetings, small talk in passing",
        "prompts": [
            "Niaje boss, hii road inaenda wapi?",
            "Uko na dakika? Nataka kukuuliza kitu kidogo.",
            "Hiyo stage iko mbele kidogo, karibu na hiyo duka ya blue.",
            "Sorry nimechelewa, traffic ilikuwa mbaya sana kutoka town.",
            "Unajua hapa kuna ATM yoyote karibu?",
            "Tuonane hapo kwa hiyo corner, nimefika in five.",
            "Si we tu nishow, nitajua kufika mwenyewe.",
            "Kuna place naweza pata network hapa?",
        ],
    },
    "market": {
        "about": "prices, haggling, buying — numbers and quantities",
        "prompts": [
            "Hii ni ngapi? Hapana, hiyo ni bei ya juu sana.",
            "Nipe ya mia mbili, nitachukua tatu.",
            "Unaweza punguza kidogo? Mimi ni customer wa kawaida.",
            "Nataka kilo mbili za nyanya na vitunguu ya hamsini.",
            "Hii mboga ni fresh? Ya jana au ya leo asubuhi?",
            "Nimebeba mia tano tu, hakuna change hapa?",
            "Wacha nizunguke kwanza, nitarudi baadaye.",
            "Kama utaniuzia elfu moja na mia tano tunamalizana.",
        ],
    },
    "work": {
        "about": "meetings, deadlines, decisions — heavier English mix",
        "prompts": [
            "Tuko behind schedule, so tunahitaji ku-push deadline mpaka Friday.",
            "Can we align on this kabla ya hiyo client meeting ya kesho?",
            "Nimekuwa reviewing hiyo proposal na kuna sections ziko unclear.",
            "Let's take that offline, tutaongea after the standup.",
            "Hiyo budget haiwezi work, tunahitaji kuangalia numbers tena.",
            "Nitatuma hiyo report leo jioni, nikimaliza hii section ya data.",
            "Who is owning this deliverable? Nataka kujua point of contact.",
            "Tuweke follow-up meeting Thursday morning, saa tatu ikuwe sawa?",
        ],
    },
    "matatu": {
        "about": "the bus, fares, noise — overlapping and fast",
        "prompts": [
            "Manze hii mat imejaa, nitasimama tu mpaka Ngara.",
            "Fare ni ngapi mpaka town? Jana ilikuwa hamsini.",
            "Shukisha hapa mbele, hapo kwa hiyo bump.",
            "Dere punguza speed bwana, hii ni too much.",
            "Umenipatia change ya kumi tu, nilikupatia mia mbili.",
            "Hii route inapitia Westlands ama inaenda direct?",
            "Beba mzigo yangu carefully, kuna vitu breakable ndani.",
            "Tumekwama hapa nusu saa, si bora nishuke nitembee.",
        ],
    },
    "class": {
        "about": "teaching and explaining — clearer speech, technical words",
        "prompts": [
            "Fungueni page arobaini na tano, tutaanza na hiyo diagram.",
            "Nani anaweza explain hii concept kwa maneno yake mwenyewe?",
            "Hiyo assignment mtaleta Monday, hakuna extension.",
            "Kama haujaelewa, uliza sasa badala ya kukaa kimya.",
            "Tutafanya practical kesho, kwa hivyo mbeba notebooks zenu.",
            "Hii topic itakuja kwa exam, so msiipitishe haraka.",
            "Group discussion iwe ya watu watano, si zaidi ya hapo.",
            "Nimeweka hizo slides kwa portal, mnaweza download saa hii.",
        ],
    },
    "news": {
        "about": "broadcast register — formal, full sentences, names",
        "prompts": [
            "Serikali imetangaza mabadiliko mapya kuhusu bei ya mafuta.",
            "Bunge litakutana wiki ijayo kujadili hiyo mswada.",
            "Wakazi wa eneo hilo wamelalamika kuhusu ukosefu wa maji.",
            "Timu ya taifa itacheza mechi yake ya kwanza Jumamosi ijayo.",
            "Hali ya hewa inatarajiwa kubadilika kuanzia siku ya Jumanne.",
            "Kampuni hiyo imesema itaajiri wafanyakazi elfu moja mwaka huu.",
            "Msemaji wa wizara amethibitisha kwamba ripoti hiyo ni ya kweli.",
            "Bei ya unga imeshuka kwa asilimia kumi katika maduka mengi.",
        ],
    },
}


#: Situations to talk about freely, for capturing real speech rather than
#: read speech. There is no reference — you write what you actually said
#: afterwards, which is slower but produces the only data that matches how
#: the app is really used.
SCENARIOS: List[str] = [
    "Describe your morning — how you got here, what the traffic was like.",
    "Explain to a friend what Bonga does and why you are building it.",
    "Haggle for something at a market. Play both sides if you like.",
    "Give someone directions from where you are to the nearest shop.",
    "Talk about a news story you read this week.",
    "Explain a work problem you are stuck on, the way you would to a colleague.",
    "Tell someone about a trip you took — where, who with, what happened.",
    "Complain about something. Prices, traffic, weather, anything.",
    "Describe what is in the room around you right now.",
    "Argue for something you believe, as you would with friends.",
]


def prompt_set(name: str) -> List[str]:
    """Sentences for a named set, clean or register."""
    if name in CLEAN:
        return list(CLEAN[name])
    if name in REGISTERS:
        return list(REGISTERS[name]["prompts"])
    known = ", ".join(sorted(set(CLEAN) | set(REGISTERS)))
    raise ValueError(f"Unknown prompt set {name!r}. Known: {known}")


def describe_set(name: str) -> str:
    if name in CLEAN:
        return "one language only — for measuring word error"
    if name in REGISTERS:
        return str(REGISTERS[name]["about"])
    return ""


def all_sets() -> List[str]:
    return sorted(CLEAN) + sorted(REGISTERS)
