"""PVT-independent ("static") attributes of each SRAM macro.

Area, memory organization and pin lists do not change with process
corner, temperature or voltage.  They are written in the text of every
``cell_overview`` chunk, one copy per characterization file, so this
module

  1. reads those sentences once from ``rag_json/all_chunks.jsonl``
     (the chunks and the ChromaDB index are never modified),
  2. groups the values per macro and remembers which file each value came
     from, so any disagreement between files is visible, and
  3. renders answers that cite the files they came from.

Build the derived file with:  python static_attributes.py
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_FILE = BASE_DIR / "rag_json" / "all_chunks.jsonl"
STATIC_FILE = BASE_DIR / "rag_json" / "static_attributes.json"

SCHEMA_VERSION = 1

# Sentences written by rag_chunker.py for cell_overview chunks.
TEXT_PATTERNS = {
    "area": re.compile(r"\bArea ([\d,]*\d(?:\.\d+)?)"),
    "words": re.compile(r"SRAM macro of (\d+) words x (\d+) bits"),
    "address_bits": re.compile(r"\((\d+) address bits"),
    "memory_type": re.compile(r"memory type (\w+)\)"),
    "input_pins": re.compile(r"Input pins: ([^.]*)\."),
    "output_pins": re.compile(r"Output pins: ([^.]*)\."),
    "inout_pins": re.compile(r"Inout pins: ([^.]*)\."),
    "power_pins": re.compile(r"Power pins: ([^.]*)\."),
}

ATTRIBUTE_KEYS = (
    "area",
    "words",
    "bits_per_word",
    "address_bits",
    "memory_type",
    "input_pins",
    "output_pins",
    "inout_pins",
    "power_pins",
)

PIN_NAME = re.compile(r"\b(CLK|CEN|GWEN|WEN|VDD|VSS)\b", re.IGNORECASE)
PIN_BUS = re.compile(r"\b([ADQ])\s*\[")

# Single-letter pins are only recognised in capitals ("Q pin", "pin A"),
# so the English article "a" is never mistaken for pin A.
PIN_LETTER = re.compile(r"\b([ADQ])\s+(?:pin|bus)\b|\bpin\s+([ADQ])\b")


def macro_key(words, bits):
    return f"{words}x{bits}"


# ----------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------

def extract_from_text(text):
    """Return {attribute: (canonical value, displayed value)} for one chunk."""

    found = {}

    match = TEXT_PATTERNS["area"].search(text)
    if match:
        found["area"] = (match.group(1).replace(",", ""), match.group(1))

    match = TEXT_PATTERNS["words"].search(text)
    if match:
        found["words"] = (match.group(1), match.group(1))
        found["bits_per_word"] = (match.group(2), match.group(2))

    for key in (
        "address_bits",
        "memory_type",
        "input_pins",
        "output_pins",
        "inout_pins",
        "power_pins",
    ):
        match = TEXT_PATTERNS[key].search(text)
        if match:
            value = match.group(1).strip()
            found[key] = (value, value)

    return found


def build_static_attributes(rows):
    """Build the derived structure from chunk dictionaries."""

    macros = {}

    for row in rows:

        metadata = row["metadata"]

        if metadata.get("chunk_type") != "cell_overview":
            continue

        key = macro_key(
            metadata["sram_words"], metadata["sram_bits_per_word"]
        )

        macro = macros.setdefault(
            key,
            {
                "words": metadata["sram_words"],
                "bits_per_word": metadata["sram_bits_per_word"],
                "cell": metadata.get("cell"),
                "sources": [],
                "conditions": [],
                "attributes": {},
            },
        )

        macro["sources"].append({
            "chunk_id": row["id"],
            "source_file": metadata["source_file"],
            "metadata": metadata,
        })

        condition = [
            metadata.get("process_corner"),
            metadata.get("temperature_c"),
            metadata.get("voltage_v"),
        ]

        if condition not in macro["conditions"]:
            macro["conditions"].append(condition)

        for attribute, (canonical, display) in extract_from_text(
            row["text"]
        ).items():

            entry = macro["attributes"].setdefault(
                attribute, {"values": {}, "display": {}}
            )

            entry["values"].setdefault(canonical, []).append(
                metadata["source_file"]
            )
            entry["display"].setdefault(canonical, display)

    for macro in macros.values():
        macro["sources"].sort(key=lambda s: s["source_file"])
        macro["conditions"].sort(key=str)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_from": CHUNKS_FILE.name,
        "macros": dict(sorted(macros.items(), key=lambda kv: kv[1]["words"])),
    }


def read_rows(path=CHUNKS_FILE):

    with open(path, encoding="utf-8") as file:
        return [
            json.loads(line) for line in file if line.strip()
        ]


# ----------------------------------------------------------------------
# Query
# ----------------------------------------------------------------------

class StaticValue:
    """All values seen for one attribute of one macro."""

    def __init__(self, values, display):
        self.values = values      # canonical -> [source files]
        self.display = display    # canonical -> text as written

    @property
    def missing(self):
        return not self.values

    @property
    def consistent(self):
        return len(self.values) == 1

    @property
    def canonical(self):
        return next(iter(self.values)) if self.consistent else None

    @property
    def shown(self):
        return self.display[self.canonical] if self.consistent else None

    @property
    def file_count(self):
        return sum(len(files) for files in self.values.values())


class StaticStore:

    def __init__(self, data):
        self.data = data
        self.macros = data["macros"]

    # -- loading ------------------------------------------------------

    @classmethod
    def from_rows(cls, rows):
        return cls(build_static_attributes(rows))

    @classmethod
    def load(cls, path=STATIC_FILE, chunks_file=CHUNKS_FILE):
        """Use the derived file; rebuild in memory if it is absent."""

        if Path(path).exists():
            with open(path, encoding="utf-8") as file:
                return cls(json.load(file))

        return cls.from_rows(read_rows(chunks_file))

    # -- lookup -------------------------------------------------------

    def keys(self):
        return list(self.macros)

    def find(self, words, bits=None):
        """Macro keys matching a word count (and bit width, if given)."""

        return [
            key
            for key, macro in self.macros.items()
            if macro["words"] == words
            and (bits is None or macro["bits_per_word"] == bits)
        ]

    def value(self, key, attribute):

        entry = self.macros[key]["attributes"].get(attribute)

        if entry is None:
            return StaticValue({}, {})

        return StaticValue(entry["values"], entry["display"])

    def conditions(self, words=None):
        """Characterization conditions, optionally for one word count."""

        found = []

        for macro in self.macros.values():

            if words is not None and macro["words"] != words:
                continue

            for condition in macro["conditions"]:
                if condition not in found:
                    found.append(condition)

        return found

    def verify(self):
        """Every attribute whose files disagree: [(macro, attribute, value)]."""

        return [
            (key, attribute, self.value(key, attribute))
            for key, macro in self.macros.items()
            for attribute in macro["attributes"]
            if not self.value(key, attribute).consistent
        ]

    # -- pins ---------------------------------------------------------

    def pin_groups(self, key):
        """(role, text) per pin group, only for consistent attributes."""

        groups = []

        for role, attribute in (
            ("input", "input_pins"),
            ("output", "output_pins"),
            ("inout", "inout_pins"),
            ("power/ground", "power_pins"),
        ):
            value = self.value(key, attribute)
            if value.consistent:
                groups.append((role, value.shown))

        return groups


# ----------------------------------------------------------------------
# Answers
# ----------------------------------------------------------------------

def named_pins(question):
    """Pin base names written in the question, upper case, in order."""

    names = []

    for match in PIN_NAME.finditer(question):
        names.append(match.group(1).upper())

    for match in PIN_BUS.finditer(question):
        names.append(match.group(1).upper())

    for match in PIN_LETTER.finditer(question):
        names.append((match.group(1) or match.group(2)).upper())

    return list(dict.fromkeys(names))


def split_pins(text):
    """'CLK, WEN[7:0], VDD (primary_power)' -> [(base, entry), ...]."""

    entries = []

    for part in re.split(r",\s*(?![^\[]*\])", text):
        part = part.strip()
        if part:
            base = re.match(r"[A-Za-z_]+", part).group(0).upper()
            entries.append((base, part))

    return entries


def _cite(first, count):
    if count == 1:
        return f"[S{first}]"
    return f"[S{first}–S{first + count - 1}]"


def _discrepancy(label, key, value):

    parts = []

    for canonical, files in value.values.items():
        shown = value.display[canonical]
        parts.append(
            f"{shown} ({len(files)} file(s), e.g. {files[0]})"
        )

    return (
        f"Discrepancy: the {label} of the {key} macro is not the same in "
        f"all characterization files: {'; '.join(parts)}. "
        "No value has been selected."
    )


def render_static(
    store, attributes, keys, question="", first_source=1, units=None
):
    """Answer PVT-independent attributes straight from the Liberty data.

    Returns (markdown, sources, discrepancies).  ``sources`` lists the
    cell_overview chunk of every characterization file that was compared,
    numbered from ``first_source``.  ``units`` (a LibertyUnits) supplies
    the verified area unit; without it the answer says no unit is stated.
    """

    wanted = {attribute.key for attribute in attributes}
    pins = named_pins(question)

    lines = []
    sources = []
    discrepancies = []
    capacities = {}
    areas = {}
    area_unit_keys = []

    for key in keys:

        macro = store.macros[key]
        first = first_source + len(sources)

        for source in macro["sources"]:
            sources.append({
                "source_id": f"S{first_source + len(sources)}",
                "chunk_id": source["chunk_id"],
                "source_file": source["source_file"],
                "metadata": source["metadata"],
            })

        cite = _cite(first, len(macro["sources"]))

        block = []

        def need(attribute, label):
            """Return the value if all files agree, else record why not."""

            value = store.value(key, attribute)

            if value.missing:
                block.append(
                    f"- {label}: not available in the Liberty data."
                )
                return None

            if not value.consistent:
                message = _discrepancy(label, key, value)
                discrepancies.append(message)
                block.append(f"- {message}")
                return None

            return value

        if "area" in wanted:
            value = need("area", "cell area")
            if value:
                areas[key] = float(value.canonical)
                unit = units.area_unit(key) if units else None
                if unit:
                    area_unit_keys.append(key)
                    block.append(
                        f"- **Cell area:** {value.shown} {unit} {cite}"
                    )
                else:
                    block.append(
                        f"- **Cell area:** {value.shown} (as written in "
                        "the Liberty file, which does not state an area "
                        f"unit) {cite}"
                    )

        if "word_depth" in wanted:
            value = need("words", "word depth")
            if value:
                block.append(
                    f"- **Word depth:** {value.shown} words {cite}"
                )

        if "data_width" in wanted:
            value = need("bits_per_word", "data width")
            if value:
                block.append(
                    f"- **Data width:** {value.shown} bits per word {cite}"
                )

        if "address_width" in wanted:
            value = need("address_bits", "address width")
            if value:
                block.append(
                    f"- **Address width:** {value.shown} bits {cite}"
                )

        if "organization" in wanted:
            words = need("words", "word depth")
            bits = need("bits_per_word", "data width")
            address = store.value(key, "address_bits")
            kind = store.value(key, "memory_type")
            if words and bits:
                extra = []
                if address.consistent:
                    extra.append(f"{address.shown} address bits")
                if kind.consistent:
                    extra.append(f"memory type {kind.shown}")
                suffix = f" ({', '.join(extra)})" if extra else ""
                block.append(
                    f"- **Organization:** {words.shown} words × "
                    f"{bits.shown} bits{suffix} {cite}"
                )

        if "capacity" in wanted:
            words = need("words", "word depth")
            bits = need("bits_per_word", "data width")
            if words and bits:
                total = int(words.canonical) * int(bits.canonical)
                capacities[key] = total
                block.append(
                    f"- **Storage capacity:** {total:,} bits "
                    f"({total // 8:,} bytes), derived as {words.shown} "
                    f"words × {bits.shown} bits {cite}"
                )

        if wanted & {"pin_names", "pin_directions"}:

            groups = store.pin_groups(key)

            if not groups:
                block.append("- Pin data: not available in the Liberty data.")
            else:
                detail = "pin_directions" in wanted or pins

                if pins:
                    found = []
                    for role, text in groups:
                        for base, entry in split_pins(text):
                            if base in pins:
                                found.append((entry, role))
                    if found:
                        for entry, role in found:
                            block.append(
                                f"- **Pin {entry}:** {role} {cite}"
                            )
                    else:
                        block.append(
                            "- The named pin(s) were not found in this "
                            "macro's pin list."
                        )
                elif detail:
                    for role, text in groups:
                        block.append(
                            f"- **{role.capitalize()} pins:** {text} {cite}"
                        )
                else:
                    names = ", ".join(
                        entry
                        for _, text in groups
                        for _, entry in split_pins(text)
                    )
                    block.append(f"- **Pins:** {names} {cite}")

        label = key.replace("x", "×", 1)
        lines.append(f"**{label} SRAM macro**")
        lines.extend(block)
        lines.append("")

    # Short comparison when exactly two macros were asked for.
    if len(keys) == 2:
        for name, values in (
            ("cell area", areas),
            ("storage capacity", capacities),
        ):
            if len(values) == 2:
                (a, x), (b, y) = values.items()
                if x and y:
                    big, small = (a, b) if x >= y else (b, a)
                    ratio = max(x, y) / min(x, y)
                    lines.append(
                        f"**Comparison of {name}:** {big} is "
                        f"{ratio:.2f}× the {name} of {small}."
                    )
                    lines.append("")

    if area_unit_keys:
        lines.append(f"Area unit: {units.area_note_for(area_unit_keys)}")

    return "\n".join(lines).strip(), sources, discrepancies


def main():

    rows = read_rows()
    data = build_static_attributes(rows)

    with open(STATIC_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    store = StaticStore(data)

    print("Written:", STATIC_FILE)
    print("Chunks read:", len(rows))

    for key, macro in store.macros.items():
        print(f"{key}: {len(macro['sources'])} files, "
              f"{len(macro['conditions'])} conditions")

    problems = store.verify()

    if problems:
        print("\nINCONSISTENT STATIC VALUES:")
        for key, attribute, value in problems:
            print(" ", key, attribute, dict(value.values))
        return 1

    print("\nAll static attributes are consistent across files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
