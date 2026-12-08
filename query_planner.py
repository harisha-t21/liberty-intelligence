"""Attribute-aware planning of a question.

Decides, per requested attribute, what is needed to answer it:

  * PVT-independent attributes (area, organization, pins ...) need at
    most an SRAM macro.
  * PVT-dependent attributes (timing, power ...) need the macro and the
    characterization condition -- but only the parts that cannot be
    inferred from the data or that the user wants swept.

Everything here is deterministic and works without the language model,
so it can be tested offline.
"""

import math
from dataclasses import dataclass, field

from attribute_registry import (
    detect_attributes,
    detect_sizes,
    detect_sweeps,
    is_conceptual,
    mentions_all_macros,
)

PVT_FIELDS = ("process_corner", "temperature_c", "voltage_v")

LABELS = {
    "sram_words": "SRAM size",
    "process_corner": "process corner",
    "temperature_c": "temperature",
    "voltage_v": "voltage",
}

UNITS = {"temperature_c": " °C", "voltage_v": " V"}


@dataclass
class Classification:

    static: list = field(default_factory=list)
    dynamic: list = field(default_factory=list)
    sizes: list = field(default_factory=list)          # [(words, bits)]
    unsupported: list = field(default_factory=list)    # ["1024x8"]
    all_macros: bool = False
    sweeps: set = field(default_factory=set)
    conceptual: bool = False
    # "What is the unit of ...?": answered from the library header,
    # whatever attributes are named, and never needs a PVT condition.
    unit_question: bool = False

    @property
    def mixed(self):
        return bool(self.static and self.dynamic)

    @property
    def subjects(self):
        return [*self.static, *self.dynamic]


@dataclass
class DynamicCheck:

    missing: list = field(default_factory=list)   # field names
    hints: dict = field(default_factory=dict)     # field -> candidate values
    invalid: list = field(default_factory=list)   # explanation strings

    @property
    def ok(self):
        return not self.missing and not self.invalid


def _same(a, b):

    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, abs_tol=1e-9)

    return a == b


def _format(field_name, value):

    if isinstance(value, float):
        value = f"{value:g}"

    return f"{value}{UNITS.get(field_name, '')}"


class QueryPlanner:

    def __init__(self, store):
        self.store = store

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def classify(self, question):

        attributes = detect_attributes(question)

        result = Classification(
            static=[
                a for a in attributes
                if not a.pvt_dependent and a.key != "units"
            ],
            dynamic=[a for a in attributes if a.pvt_dependent],
            unit_question=any(a.key == "units" for a in attributes),
            sizes=detect_sizes(question),
            all_macros=mentions_all_macros(question),
            sweeps=detect_sweeps(question),
            conceptual=is_conceptual(question),
        )

        for words, bits in result.sizes:
            if not self.store.find(words, bits):
                result.unsupported.append(f"{words}x{bits}")

        return result

    def supported_sizes(self):
        return ", ".join(self.store.keys())

    # ------------------------------------------------------------------
    # Which macros does a static answer cover?
    # ------------------------------------------------------------------

    def macro_keys(self, classification, parsed=None):
        """Macro keys named by the question (or by the parsed query)."""

        keys = []

        for words, bits in classification.sizes:
            keys.extend(self.store.find(words, bits))

        if not keys and parsed is not None:

            targets = [parsed.filters, *parsed.comparison_targets]

            for target in targets:
                if target.sram_words is not None:
                    keys.extend(
                        self.store.find(
                            target.sram_words, target.sram_bits_per_word
                        )
                    )

        if not keys and classification.all_macros:
            keys = self.store.keys()

        return list(dict.fromkeys(keys))

    # ------------------------------------------------------------------
    # PVT requirements for the characterization-dependent part
    # ------------------------------------------------------------------

    def _targets(self, parsed):
        """(object to update, merged parameters) for each retrieval target."""

        common = parsed.filters.model_dump(exclude_none=True)

        if parsed.intent == "comparison":
            return [
                (target, {**common, **target.model_dump(exclude_none=True)})
                for target in parsed.comparison_targets
            ]

        return [(parsed.filters, common)]

    def check_dynamic(self, parsed, classification):
        """Work out which PVT values are still missing.

        Values that follow from the data are filled in (for example TT
        only has one temperature) and dimensions the user wants swept
        ("all corners") are left open.
        """

        check = DynamicCheck()

        # "across all corners" means all PVT corners: any condition the
        # user did not pin down is swept as well.
        swept = set(classification.sweeps)

        if "process_corner" in swept:
            swept.update(PVT_FIELDS)

        for target, params in self._targets(parsed):

            words = params.get("sram_words")

            if words is None and not classification.all_macros:
                check.missing.append("sram_words")

            conditions = self.store.conditions(words)

            given = {
                name: params[name]
                for name in PVT_FIELDS
                if params.get(name) is not None
            }

            def matches(condition):
                return all(
                    _same(condition[i], given[name])
                    for i, name in enumerate(PVT_FIELDS)
                    if name in given
                )

            candidates = [c for c in conditions if matches(c)]

            if given and not candidates:
                check.invalid.append(
                    "no characterization file matches "
                    + ", ".join(
                        f"{LABELS[name]} {_format(name, value)}"
                        for name, value in given.items()
                    )
                    + (f" for the {words}x8 macro" if words else "")
                )
                continue

            for index, name in enumerate(PVT_FIELDS):

                if name in given or name in swept:
                    continue

                values = sorted({c[index] for c in candidates})

                if len(values) == 1:
                    setattr(target, name, values[0])
                else:
                    check.missing.append(name)
                    check.hints[name] = values

        check.missing = [
            name
            for name in ("sram_words", *PVT_FIELDS)
            if name in dict.fromkeys(check.missing)
        ]

        return check

    def valid_conditions_text(self, words=None):

        return "; ".join(
            f"{corner}, {temperature:g} °C, {voltage:g} V"
            for corner, temperature, voltage in self.store.conditions(words)
        )

    def clarification_text(self, check, dynamic_attributes):
        """Ask only for what the dynamic attributes still need."""

        wanted = " and ".join(a.label for a in dynamic_attributes)
        requested = ", ".join(LABELS[name] for name in check.missing)

        text = (
            f"To answer the {wanted} part of your question, please specify "
            f"the following parameters: {requested}. "
            "This value depends on the Liberty characterization condition."
        )

        for name in check.missing:
            values = check.hints.get(name)
            if values:
                text += (
                    f" Available {LABELS[name]} values here: "
                    + ", ".join(_format(name, v) for v in values)
                    + "."
                )

        if "sram_words" in check.missing:
            text += f" Available SRAM sizes: {self.supported_sizes()}."

        return text

    # ------------------------------------------------------------------
    # Mixed questions
    # ------------------------------------------------------------------

    def align_chunk_type(self, parsed, dynamic_attributes):
        """Keep the retrieval on the chunks that hold the dynamic data.

        In a mixed question the model may label the whole query with the
        chunk type of the static part (for example ``cell_overview`` for
        "area and setup time"), which would hide the timing chunks.
        """

        wanted = {a.chunk_type for a in dynamic_attributes}

        for target in [parsed.filters, *parsed.comparison_targets]:

            if target.chunk_type in wanted:
                continue

            target.chunk_type = (
                next(iter(wanted)) if len(wanted) == 1 else None
            )
