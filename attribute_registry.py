"""Domain registry of the attributes a Liberty question can ask about.

Each attribute records
  * whether its value depends on the characterization condition
    (process corner, temperature, voltage -- "PVT"), and
  * which chunk type holds it in the RAG data.

The clarification logic uses ``pvt_dependent`` to decide what to ask the
user, instead of deciding from the shape of the question.  Synonyms live
in the ``patterns`` of one attribute, so supporting a new phrasing means
editing this table only.
"""

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Attribute:
    key: str
    label: str
    pvt_dependent: bool
    chunk_type: str
    patterns: tuple = ()
    # Generic phrases that only count when nothing more specific was found
    # (for example the bare word "pins").
    weak_patterns: tuple = ()
    # Which unit the value is expressed in: "time", "capacitance",
    # "leakage_power", "energy", "area", "bits", "words" or "" (none).
    unit_kind: str = ""
    regexes: tuple = field(default=(), init=False, repr=False, compare=False)
    weak_regexes: tuple = field(default=(), init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(
            self, "regexes", tuple(re.compile(p) for p in self.patterns)
        )
        object.__setattr__(
            self, "weak_regexes", tuple(re.compile(p) for p in self.weak_patterns)
        )


# Order matters: multi-word and specific phrases come first.  A phrase that
# has been matched is blanked out, so a later, more generic attribute cannot
# match the same words again ("address width" is not also a "width").
REGISTRY = (
    # "What is the unit of ...?" -- units are declared once per library and
    # never depend on the characterization condition.
    Attribute(
        "units", "units", False, "library_overview",
        patterns=(
            r"\b(what|which)( are| is)?( the)? units?\b",
            r"\bunits? (of|for|used|does|do|is|are)\b",
            r"\bin what units?\b",
            r"\bunit of measure(ment)?\b",
            r"\bmeasured in\b",
        ),
    ),
    # ---------------- PVT-independent (static) ----------------
    Attribute(
        "address_width", "address width", False, "cell_overview",
        unit_kind="bits",
        patterns=(
            r"\baddress (bits?|width|bus|lines?|size|range)\b",
            r"\bnumber of address\b",
            r"\bhow many address\b",
            r"\bwidth of (the )?address\b",
        ),
    ),
    # Dynamic, but listed early so "pulse width" is not read as a data width.
    Attribute(
        "min_period", "minimum clock period / pulse width", True, "pin",
        unit_kind="time",
        patterns=(
            r"\bmin(imum)? (clock )?(period|pulse width)\b",
            r"\bpulse width\b",
            r"\bclock period\b",
            r"\bmax(imum)? (clock )?(frequency|freq)\b",
            r"\bfmax\b",
            r"\bmax(imum)? transition\b",
        ),
    ),
    Attribute(
        "data_width", "data width", False, "cell_overview",
        unit_kind="bits",
        patterns=(
            r"\bdata (width|bits?|bus|size)\b",
            r"\bword (width|size|length)\b",
            r"\bbits per word\b",
            r"\bbit width\b",
            r"\bbits? wide\b",
            r"\bhow wide\b",
            r"\bwidth\b",
        ),
    ),
    Attribute(
        "word_depth", "word depth", False, "cell_overview",
        unit_kind="words",
        patterns=(
            r"\b(word|memory|array) depth\b",
            r"\bdepth\b",
            r"\bnumber of (words|rows|entries|locations)\b",
            r"\bhow many (words|rows|entries|locations)\b",
            r"\bwords? count\b",
            r"\bmemory locations\b",
        ),
    ),
    Attribute(
        "organization", "memory organization", False, "cell_overview",
        patterns=(
            r"\borgani[sz]ations?\b",
            r"\b(memory|array|sram) (structure|configuration|architecture|geometry|dimensions?)\b",
            r"\bwords? (x|by) bits?\b",
            r"\bmemory type\b",
            r"\bhow is the (memory|sram) (arranged|organi[sz]ed|structured)\b",
        ),
    ),
    Attribute(
        "capacity", "storage capacity", False, "cell_overview",
        unit_kind="bits",
        patterns=(
            r"\bcapacit(y|ies)\b",
            r"\bstorage\b",
            r"\btotal (number of )?bits\b",
            r"\bhow many bits\b",
            r"\bnumber of bits\b",
            r"\b(memory|sram) size\b",
            r"\bsize in bits\b",
            r"\bbit count\b",
            r"\bkilobits?\b",
            r"\bkbits?\b",
            r"\bhow much (data|memory)\b",
        ),
    ),
    Attribute(
        "area", "cell area", False, "cell_overview",
        unit_kind="area",
        patterns=(
            r"\bareas?\b",
            r"\bcell sizes?\b",
            r"\bmacro size\b",
            r"\bphysical size\b",
            r"\bfootprint\b",
            r"\bdie size\b",
            r"\bsilicon (size|area)\b",
        ),
    ),
    Attribute(
        "pin_directions", "pin directions", False, "cell_overview",
        patterns=(
            r"\bdirections?\b",
            r"\binout\b",
            r"\bbidirectional\b",
            r"\bwhich pins are (inputs?|outputs?)\b",
        ),
        weak_patterns=(r"\b(input|output) (pins?|ports?|signals?)\b",),
    ),
    Attribute(
        "pin_names", "pin names", False, "cell_overview",
        patterns=(
            r"\bpin (names?|list|count)\b",
            r"\b(names?|list|number) of (the )?(pins|ports|terminals|signals)\b",
            r"\b(what|which|list( all)?|show( me)?( all)?) (the )?(pins|ports|terminals)\b",
            r"\bhow many (pins|ports|terminals)\b",
            r"\b(power|supply) pins?\b",
            r"\b(ports|terminals)\b",
        ),
        weak_patterns=(r"\bpins\b",),
    ),
    # ---------------- PVT-dependent (characterization) ----------------
    Attribute(
        "setup", "setup time", True, "timing_arc",
        unit_kind="time",
        patterns=(r"\bset ?up\b",),
    ),
    Attribute(
        "hold", "hold time", True, "timing_arc",
        unit_kind="time",
        patterns=(r"\bhold\b",),
    ),
    Attribute(
        "constraint", "timing constraint", True, "timing_arc",
        unit_kind="time",
        patterns=(r"\b(rise|fall) constraint\b", r"\bconstraints?\b"),
    ),
    Attribute(
        "delay", "propagation delay", True, "timing_arc",
        unit_kind="time",
        patterns=(
            r"\bdelays?\b",
            r"\bclk to q\b",
            r"\bclock to (q|output)\b",
            r"\baccess time\b",
            r"\bcell (rise|fall)\b",
            r"\bpropagation\b",
            r"\blatency\b",
        ),
    ),
    Attribute(
        "transition", "transition time", True, "timing_arc",
        unit_kind="time",
        patterns=(
            r"\btransitions?\b",
            r"\bslew\b",
            r"\b(rise|fall) time\b",
        ),
    ),
    Attribute(
        "leakage", "leakage power", True, "cell_overview",
        unit_kind="leakage_power",
        patterns=(
            r"\bleakage( power| current)?\b",
            r"\bstatic power\b",
            r"\bstandby power\b",
            r"\bidle power\b",
        ),
    ),
    Attribute(
        "internal_power", "internal power", True, "power_arc",
        unit_kind="energy",
        patterns=(
            r"\binternal power\b",
            r"\b(read|write|disabled|active) (mode )?power\b",
            r"\bdynamic power\b",
            r"\bswitching power\b",
            r"\bpower arcs?\b",
            r"\b(rise|fall) power\b",
            r"\bpower (consumption|dissipation)\b",
            r"\bpower\b",
        ),
    ),
    Attribute(
        "capacitance", "pin capacitance", True, "pin",
        unit_kind="capacitance",
        patterns=(r"\bcapacitance\b", r"\bpin cap\b", r"\bcapacitive\b"),
    ),
    Attribute(
        "timing", "timing characteristics", True, "timing_arc",
        unit_kind="time",
        patterns=(r"\btiming\b",),
    ),
)

BY_KEY = {attribute.key: attribute for attribute in REGISTRY}

# Questions that ask for an explanation, not a value.
CONCEPTUAL = re.compile(
    r"\b(explain|describe|what does|what do|function of|purpose|role of|"
    r"how does|how do|why|meaning|definition|define)\b"
)

# "all corners", "across all conditions", "every voltage" ...
_SWEEP_SCOPE = r"(characteri[sz]ed |available |supported |operating |listed )?"
_ALL = r"(all|every|each|any)( of)?( the)? "
SWEEP_PATTERNS = {
    "process_corner": re.compile(
        rf"\b{_ALL}{_SWEEP_SCOPE}(process )?corners?\b|\bacross {_SWEEP_SCOPE}(process )?corners\b"
    ),
    "temperature_c": re.compile(
        rf"\b{_ALL}{_SWEEP_SCOPE}temperatures?\b|\bacross {_SWEEP_SCOPE}temperatures\b"
    ),
    "voltage_v": re.compile(
        rf"\b{_ALL}{_SWEEP_SCOPE}(supply )?voltages?\b|\bacross {_SWEEP_SCOPE}(supply )?voltages\b"
    ),
}
SWEEP_ALL = re.compile(
    rf"\b{_ALL}{_SWEEP_SCOPE}(pvt|conditions?|operating points?|characteri[sz]ation (files|conditions))\b"
    rf"|\bacross {_SWEEP_SCOPE}(pvt|conditions|operating points)\b"
    r"|\bfor all pvt\b"
)

ALL_MACROS = re.compile(
    r"\b(all|every|each)( of)?( the)?( supported| available)? "
    r"(sram|sram macros?|macros?|sizes|configurations|memories|srams)\b"
)

SIZE = re.compile(r"\b(\d{1,5})\s*(?:x|×|by)\s*(\d{1,3})\b")


def normalize(question):
    text = question.lower()
    text = re.sub(r"[_\-/]+", " ", text)
    return re.sub(r"\s+", " ", text)


def is_conceptual(question):
    return bool(CONCEPTUAL.search(normalize(question)))


def detect_attributes(question):
    """Return the registry attributes the question asks about, in order."""

    text = normalize(question)
    found = []

    def consume(attribute, regexes, text):
        hit = False
        for regex in regexes:
            text, count = regex.subn(lambda m: " " * len(m.group()), text)
            hit = hit or bool(count)
        if hit:
            found.append(attribute)
        return text

    for attribute in REGISTRY:
        text = consume(attribute, attribute.regexes, text)

    # Generic phrases ("pins") only count for pure static questions that
    # are not asking for an explanation.
    if not any(a.pvt_dependent for a in found) and not is_conceptual(question):
        for attribute in REGISTRY:
            if attribute not in found and attribute.weak_regexes:
                text = consume(attribute, attribute.weak_regexes, text)

    order = {attribute.key: i for i, attribute in enumerate(REGISTRY)}
    return sorted(found, key=lambda a: order[a.key])


def detect_sweeps(question):
    """Fields the user wants across all values, e.g. {"process_corner"}."""

    text = normalize(question)

    if SWEEP_ALL.search(text):
        return {"process_corner", "temperature_c", "voltage_v"}

    return {
        name
        for name, regex in SWEEP_PATTERNS.items()
        if regex.search(text)
    }


def detect_sizes(question):
    """Explicit NxM sizes written in the question, e.g. [(128, 8)]."""

    sizes = []

    for words, bits in SIZE.findall(normalize(question)):
        pair = (int(words), int(bits))
        if pair not in sizes:
            sizes.append(pair)

    return sizes


def mentions_all_macros(question):
    return bool(ALL_MACROS.search(normalize(question)))
