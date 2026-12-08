"""Units of the values stored in the Liberty chunks.

Where a unit comes from
-----------------------
* time, voltage, current, leakage power, capacitance
      Declared in the library header (``time_unit``, ``voltage_unit``,
      ``current_unit``, ``leakage_power_unit``, ``capacitive_load_unit``).
      The chunker already wrote them into every ``library_overview`` chunk;
      this module only reads them back, per source file.
* values of timing tables and their axes
      Inherit the header units: delays, transitions and constraints are
      times; the output-load axis is a capacitance.
* internal power (rise_power / fall_power tables)
      The Liberty Reference Manual defines these values as *energy per
      transition* but names no unit attribute for them.  The unit is
      therefore derived from the header and only reported when both usual
      derivations agree (leakage_power_unit x time_unit, and
      voltage_unit x current_unit x time_unit); it is labelled "derived".
* cell area
      Liberty declares no area unit ("No units are explicitly given for
      the value, but you should use the same unit for the area of all cells
      in a library" -- Liberty Reference Manual R-2020.09, ``area`` simple
      attribute).  The vendor's own documentation does: the GF180MCU SRAM IP
      spec lists Width(um), Height(um) and Area(um^2) for each macro.  The
      unit is accepted only after the spec area equals the area written in
      the .lib files (and Width x Height); otherwise no unit is reported.

Build the derived file with:  python liberty_units.py
It reads the existing chunks (nothing is regenerated) and, when the raw
.lib files are present, their exact ``area`` values.
"""

import json
import math
import re
import sys
from pathlib import Path

from static_attributes import (
    CHUNKS_FILE,
    extract_from_text,
    macro_key,
    read_rows,
)

BASE_DIR = Path(__file__).resolve().parent
UNITS_FILE = BASE_DIR / "rag_json" / "library_units.json"
RAW_LIB_DIR = (
    BASE_DIR / "gf180mcu-pdk" / "macros" / "gf180mcu_fd_ip_sram"
    / "latest" / "cells"
)

SCHEMA_VERSION = 1

UNITS_SENTENCE = re.compile(
    r"Units: time (\S+), voltage (\S+), current (\S+), "
    r"leakage power (\S+), capacitance (\S+?)\."
)

KINDS = ("time", "voltage", "current", "leakage_power", "capacitance")

# ----------------------------------------------------------------------
# Vendor documentation: GF180MCU SRAM IP, specs/6_Physical_Dimensions.csv
# (header "Width(um),Height(um),Area(um^2)"), read on 2026-12-08.
# ----------------------------------------------------------------------

SPEC_COMMIT = "894afa53abe42b2cad8ce9460dc7b4c0ec43fc44"
SPEC_URL = (
    "https://foss-eda-tools.googlesource.com/globalfoundries-pdk/ip/"
    "gf180mcu_fd_ip_sram/+/{commit}/cells/{cell}/specs/"
    "6_Physical_Dimensions.csv"
)

GF180MCU_SRAM_SPEC = {
    "64x8": ("gf180mcu_fd_ip_sram__sram64x8m8wm1",
             431.86, 232.88, 100571.5568),
    "128x8": ("gf180mcu_fd_ip_sram__sram128x8m8wm1",
              431.86, 268.88, 116118.5168),
    "256x8": ("gf180mcu_fd_ip_sram__sram256x8m8wm1",
              431.86, 340.88, 147212.4368),
    "512x8": ("gf180mcu_fd_ip_sram__sram512x8m8wm1",
              431.86, 484.88, 209400.2768),
}

LIBERTY_AREA_NOTE = (
    "No units are explicitly given for the value, but you should use the "
    "same unit for the area of all cells in a library. Typical area units "
    "include gate equivalents, square microns, and transistors."
)
LIBERTY_AREA_REF = (
    "Liberty Reference Manual, Version R-2020.09, cell group, "
    "'area Simple Attribute'"
)
LIBERTY_ENERGY_NOTE = (
    "Floating-point numbers that identify the amount of energy per "
    "transition, either rise or fall, the cell consumes internally."
)
LIBERTY_ENERGY_REF = (
    "Liberty Reference Manual, Version R-2020.09, pin group, "
    "'power Group' / 'rise_power Group'"
)

# What each table holds and what its axes are, by Liberty names.
TABLE_VALUE_KIND = {
    "cell_rise": "time",
    "cell_fall": "time",
    "rise_transition": "time",
    "fall_transition": "time",
    "rise_constraint": "time",
    "fall_constraint": "time",
    "rise_power": "energy",
    "fall_power": "energy",
    "power": "energy",
}

AXIS_KIND = {
    "input_net_transition": "time",
    "input_transition_time": "time",
    "related_pin_transition": "time",
    "constrained_pin_transition": "time",
    "total_output_net_capacitance": "capacitance",
}

AXIS_LABEL = {
    "input_net_transition": "input transition",
    "input_transition_time": "input transition",
    "related_pin_transition": "related-pin transition",
    "constrained_pin_transition": "constrained-pin transition",
    "total_output_net_capacitance": "output load",
}

_PREFIX = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3,
           "": 1.0, "k": 1e3}
_ENERGY_NAMES = {1e-15: "fJ", 1e-12: "pJ", 1e-9: "nJ", 1e-6: "uJ",
                 1e-3: "mJ", 1.0: "J"}


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------

def display(kind, unit):
    """'pf' -> 'pF' (the header writes the SI symbol in lower case)."""

    if unit and kind == "capacitance" and unit.lower().endswith("f"):
        return unit[:-1] + "F"

    return unit


def _scale(unit, base):
    """'mW','W' -> 1e-3;  returns None when the unit is not <prefix><base>."""

    if not unit:
        return None

    unit = unit.strip().lstrip("0123456789.")
    if not unit.lower().endswith(base.lower()):
        return None

    prefix = unit[: len(unit) - len(base)]

    return _PREFIX.get(prefix)


def derive_energy_unit(header):
    """Energy unit implied by the header, or None when it is not clear.

    Both routes must agree:
      leakage_power_unit x time_unit        (mW x ns)
      voltage_unit x current_unit x time_unit  (V x mA x ns)
    """

    power = _scale(header.get("leakage_power"), "W")
    time = _scale(header.get("time"), "s")
    volt = _scale(header.get("voltage"), "V")
    amp = _scale(header.get("current"), "A")

    if None in (power, time, volt, amp):
        return None

    first = power * time
    second = volt * amp * time

    if not math.isclose(first, second, rel_tol=1e-9):
        return None

    for scale, name in _ENERGY_NAMES.items():
        if math.isclose(first, scale, rel_tol=1e-9):
            return name

    return None


def compress_ids(ids):
    """['S1','S2','S3','S7'] -> '[S1–S3, S7]'"""

    numbers = sorted({int(i.lstrip("S")) for i in ids})
    parts = []
    start = previous = None

    for number in numbers:
        if start is None:
            start = previous = number
        elif number == previous + 1:
            previous = number
        else:
            parts.append((start, previous))
            start = previous = number

    if start is not None:
        parts.append((start, previous))

    text = ", ".join(
        f"S{a}" if a == b else f"S{a}–S{b}" for a, b in parts
    )

    return f"[{text}]"


# ----------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------

def build_units_data(rows, lib_areas=None):
    """Derive the units structure from the existing chunks.

    ``lib_areas`` maps macro key -> exact ``area`` read from the raw .lib
    files.  Without it the area written in the chunk text is used, which
    is rounded to two decimals.
    """

    libraries = {}
    areas_in_chunks = {}

    for row in rows:

        metadata = row["metadata"]

        if metadata.get("chunk_type") == "library_overview":

            match = UNITS_SENTENCE.search(row["text"])

            if match:
                libraries[metadata["source_file"]] = dict(
                    zip(KINDS, match.groups())
                )

        if metadata.get("chunk_type") == "cell_overview":

            key = macro_key(
                metadata["sram_words"], metadata["sram_bits_per_word"]
            )
            found = extract_from_text(row["text"]).get("area")

            if found:
                areas_in_chunks.setdefault(key, set()).add(
                    float(found[0])
                )

    macros = {}

    for key, (cell, width, height, spec_area) in GF180MCU_SRAM_SPEC.items():

        exact = (lib_areas or {}).get(key)
        seen = {exact} if exact is not None else areas_in_chunks.get(
            key, set()
        )
        tolerance = 1e-9 if exact is not None else 0.005

        verified = (
            len(seen) == 1
            and math.isclose(next(iter(seen)), spec_area, abs_tol=tolerance)
            and math.isclose(width * height, spec_area, abs_tol=1e-3)
        )

        macros[key] = {
            "unit": "µm²" if verified else None,
            "verified": verified,
            "basis": "vendor_spec",
            "lib_area": next(iter(seen)) if len(seen) == 1 else None,
            "lib_area_exact": exact is not None,
            "spec_area_um2": spec_area,
            "width_um": width,
            "height_um": height,
            "spec_file": f"cells/{cell}/specs/6_Physical_Dimensions.csv",
            "spec_url": SPEC_URL.format(commit=SPEC_COMMIT, cell=cell),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_from": CHUNKS_FILE.name,
        "libraries": dict(sorted(libraries.items())),
        "area": {
            "declared_in_lib": False,
            "liberty_manual_ref": LIBERTY_AREA_REF,
            "liberty_manual_note": LIBERTY_AREA_NOTE,
            "vendor_spec": "GF180MCU SRAM IP, specs/6_Physical_Dimensions.csv "
                           "(Width(um), Height(um), Area(um^2))",
            "macros": macros,
        },
        "internal_power": {
            "liberty_manual_ref": LIBERTY_ENERGY_REF,
            "liberty_manual_note": LIBERTY_ENERGY_NOTE,
        },
    }


def read_raw_areas(root=RAW_LIB_DIR):
    """Exact cell ``area`` from the raw .lib files, per macro (if present)."""

    areas = {}

    if not Path(root).exists():
        return areas

    pattern = re.compile(
        r"\bcell\s*\([^)]*\)\s*\{\s*area\s*:\s*([\d.]+)\s*;"
    )

    for key, (cell, *_rest) in GF180MCU_SRAM_SPEC.items():

        values = set()

        for path in (Path(root) / cell).glob("*.lib"):
            match = pattern.search(path.read_text(encoding="utf-8"))
            if match:
                values.add(float(match.group(1)))

        if len(values) == 1:
            areas[key] = next(iter(values))

    return areas


# ----------------------------------------------------------------------
# Query
# ----------------------------------------------------------------------

class LibertyUnits:

    def __init__(self, data):
        self.data = data
        self.libraries = data["libraries"]
        self.area = data["area"]

    @classmethod
    def from_rows(cls, rows, lib_areas=None):
        return cls(build_units_data(rows, lib_areas))

    @classmethod
    def load(cls, path=UNITS_FILE, chunks_file=CHUNKS_FILE):
        """Use the derived file; rebuild in memory if it is absent."""

        if Path(path).exists():
            with open(path, encoding="utf-8") as file:
                return cls(json.load(file))

        return cls.from_rows(read_rows(chunks_file))

    # -- header units ---------------------------------------------------

    def header(self, source_file):
        """Declared units of one library, display form, or {}."""

        raw = self.libraries.get(source_file, {})

        return {kind: display(kind, raw[kind]) for kind in raw}

    def common_header(self, source_files=None):
        """(units, disagreements) over the given libraries (default: all)."""

        files = source_files or list(self.libraries)
        units = {}
        conflicts = {}

        for kind in KINDS:
            values = {
                display(kind, self.libraries[f][kind])
                for f in files
                if f in self.libraries and kind in self.libraries[f]
            }
            if len(values) == 1:
                units[kind] = next(iter(values))
            elif values:
                conflicts[kind] = sorted(values)

        return units, conflicts

    def energy_unit(self, source_file=None, source_files=None):
        """Derived internal-power energy unit, or None."""

        if source_file is not None:
            return derive_energy_unit(self.header(source_file))

        units, conflicts = self.common_header(source_files)

        return None if conflicts else derive_energy_unit(units)

    # -- tables and axes -----------------------------------------------

    def kind_unit(self, kind, source_file):

        if kind == "energy":
            return self.energy_unit(source_file)

        return self.header(source_file).get(kind)

    def table_unit(self, table_name, source_file):
        """Unit of the values of a table, or None when not known."""

        kind = TABLE_VALUE_KIND.get(table_name)

        return self.kind_unit(kind, source_file) if kind else None

    def axis_unit(self, variable, source_file):
        """Unit of a table axis, or None when not known."""

        kind = AXIS_KIND.get(variable)

        return self.kind_unit(kind, source_file) if kind else None

    def table_units(self, source_file, table_name, table):
        """{'unit', 'index_1_unit', 'index_2_unit'} for one stored table."""

        variables = table.get("variables") or {}

        return {
            "unit": self.table_unit(table_name, source_file),
            "index_1_unit": self.axis_unit(
                variables.get("variable_1"), source_file
            ),
            "index_2_unit": self.axis_unit(
                variables.get("variable_2"), source_file
            ),
        }

    # -- area -----------------------------------------------------------

    def area_info(self, key):
        """Area unit record for a macro key, or None."""

        info = self.area["macros"].get(key)

        return info if info and info.get("verified") else None

    def area_unit(self, key):
        info = self.area_info(key)
        return info["unit"] if info else None

    def area_note(self, key):
        """One sentence explaining where the area unit comes from."""

        info = self.area_info(key)

        if info is None:
            return (
                "The .lib declares no area unit and it could not be "
                "verified against the GF180MCU specification."
            )

        return (
            "The .lib declares no area unit (Liberty leaves it to the "
            f"library); {info['unit']} is the unit of the GF180MCU SRAM "
            f"physical-dimensions spec, whose area for this macro "
            f"({info['width_um']:g} × {info['height_um']:g} µm = "
            f"{info['spec_area_um2']:,.4f} µm²) equals the area "
            "written in the .lib files "
            f"([spec]({info['spec_url']}))."
        )

    def area_note_for(self, keys):
        """Explanation of the area unit for one or several macros."""

        keys = [k for k in keys if k in self.area["macros"]]

        if len(keys) == 1:
            return self.area_note(keys[0])

        if not keys or not all(self.area_info(k) for k in keys):
            return (
                "The .lib declares no area unit and it could not be "
                "verified against the GF180MCU specification."
            )

        unit = self.area_unit(keys[0])
        links = ", ".join(
            f"[{k}]({self.area['macros'][k]['spec_url']})" for k in keys
        )

        return (
            "The .lib declares no area unit (Liberty leaves it to the "
            f"library); {unit} is the unit of the GF180MCU SRAM "
            "physical-dimensions spec, and its area equals the area "
            f"written in the .lib files for every macro shown ({links})."
        )

    # -- one record -----------------------------------------------------

    def record_units(self, metadata, tables=None):
        """Units that belong to one retrieved record (for the LLM context)."""

        source_file = metadata.get("source_file")
        units = {}

        header = self.header(source_file)

        if header:
            units["library_header"] = header

        chunk_type = metadata.get("chunk_type")

        if chunk_type == "cell_overview" and metadata.get("sram_words"):
            key = macro_key(
                metadata["sram_words"], metadata["sram_bits_per_word"]
            )
            area = self.area_info(key)
            units["area"] = {
                "unit": area["unit"] if area else None,
                "basis": (
                    "not declared in the .lib; taken from the GF180MCU "
                    "SRAM physical-dimensions spec and verified against "
                    "the .lib value" if area else "not available"
                ),
            }
            units["leakage_power"] = header.get("leakage_power")

        if chunk_type == "pin":
            units["capacitance"] = header.get("capacitance")
            units["transition_period_pulse_width"] = header.get("time")

        if chunk_type == "power_arc":
            energy = self.energy_unit(source_file)
            units["internal_power_table_values"] = {
                "unit": f"{energy} per transition" if energy else None,
                "basis": (
                    "energy per transition (Liberty manual); unit derived "
                    "from the header: leakage_power_unit x time_unit"
                    if energy else "not declared"
                ),
            }

        return units

    # -- answers --------------------------------------------------------

    def summary_for_records(self, records, wanted=None):
        """One line of units for retrieved records, with citations.

        ``records`` are dicts with source_id, metadata and data.  Built
        only from declared or derived units, never from the model.
        ``wanted`` limits chunk types that hold several quantities
        (cell overview, pin) to the unit kinds the question asked for.
        """

        def wants(kind):
            return wanted is None or kind in wanted

        items = {}

        def add(text, source_id):
            items.setdefault(text, []).append(source_id)

        for record in records:

            metadata = record["metadata"]
            source_file = metadata.get("source_file")
            sid = record["source_id"]
            kind = metadata.get("chunk_type")

            if kind in ("timing_arc", "power_arc"):

                for name, table in (record.get("data", {})
                                    .get("tables", {})).items():

                    units = self.table_units(source_file, name, table)

                    label = (
                        "internal power" if kind == "power_arc"
                        else "timing table values"
                    )

                    if units["unit"]:
                        suffix = (
                            " per transition" if kind == "power_arc" else ""
                        )
                        add(f"{label}: {units['unit']}{suffix}", sid)

                    variables = table.get("variables") or {}

                    for index, variable in enumerate(
                        (variables.get("variable_1"),
                         variables.get("variable_2"))
                    ):
                        unit = units[f"index_{index + 1}_unit"]
                        if unit:
                            add(
                                f"{AXIS_LABEL[variable]} axis: {unit}", sid
                            )

            elif kind == "pin":
                header = self.header(source_file)
                if header.get("capacitance") and wants("capacitance"):
                    add(f"pin capacitance: {header['capacitance']}", sid)
                if header.get("time") and wants("time"):
                    add(
                        "max transition, period and pulse width: "
                        f"{header['time']}", sid
                    )

            elif kind == "cell_overview":
                header = self.header(source_file)
                if header.get("leakage_power") and wants("leakage_power"):
                    add(f"leakage power: {header['leakage_power']}", sid)
                if metadata.get("sram_words") and wants("area"):
                    unit = self.area_unit(macro_key(
                        metadata["sram_words"],
                        metadata["sram_bits_per_word"],
                    ))
                    if unit:
                        add(f"cell area: {unit}", sid)

        return items

    def files_for(self, macro_keys=None):
        """Library files of the given macros (all libraries if none)."""

        if not macro_keys:
            return sorted(self.libraries)

        cells = [
            GF180MCU_SRAM_SPEC[key][0]
            for key in macro_keys
            if key in GF180MCU_SRAM_SPEC
        ]

        return sorted(
            f for f in self.libraries
            if any(cell + "__" in f for cell in cells)
        )

    def render_units(self, attributes, macro_keys=None, first_source=1):
        """Answer "what is the unit of ...?" from the library header.

        Returns (markdown, source_files); source ids are numbered from
        ``first_source`` in the order of ``source_files``.
        """

        files = self.files_for(macro_keys)

        if not files:
            return "No library header information is available.", []

        cite = compress_ids(
            [f"S{first_source + i}" for i in range(len(files))]
        )

        common, conflicts = self.common_header(files)
        energy = None if conflicts else derive_energy_unit(common)

        declared_as = {
            "time": "time_unit",
            "voltage": "voltage_unit",
            "current": "current_unit",
            "leakage_power": "leakage_power_unit",
            "capacitance": "capacitive_load_unit",
        }

        lines = []

        def header_line(label, kind):

            if kind in conflicts:
                lines.append(
                    f"- **{label}:** Discrepancy: the libraries declare "
                    f"different units ({', '.join(conflicts[kind])}). "
                    "No unit has been selected."
                )
            elif kind in common:
                lines.append(
                    f"- **{label}:** {common[kind]} "
                    f"(declared by `{declared_as[kind]}` in the library "
                    f"header) {cite}"
                )
            else:
                lines.append(f"- **{label}:** not declared in the library.")

        def area_line(label):

            keys = macro_keys or list(self.area["macros"])
            keys = [k for k in keys if k in self.area["macros"]]
            verified = [k for k in keys if self.area_info(k)]

            if not verified or len(verified) != len(keys):
                lines.append(
                    f"- **{label}:** the .lib declares no area unit and it "
                    "could not be verified against the GF180MCU "
                    "specification."
                )
            else:
                lines.append(
                    f"- **{label}:** {self.area_unit(keys[0])} — "
                    f"{self.area_note_for(keys)} {cite}"
                )

        def energy_line(label):

            if energy:
                lines.append(
                    f"- **{label}:** {energy} per transition — the "
                    "Liberty manual defines these table values as energy "
                    "per transition without naming a unit attribute; the "
                    f"unit is derived from the header ("
                    f"`leakage_power_unit` {common.get('leakage_power')} "
                    f"× `time_unit` {common.get('time')}, which also "
                    "equals `voltage_unit` × `current_unit` × "
                    f"`time_unit`) {cite}"
                )
            else:
                lines.append(
                    f"- **{label}:** energy per transition; the unit is "
                    "not declared and could not be derived unambiguously "
                    "from the header."
                )

        subjects = list(attributes)

        if not subjects:

            lines.append("**Units used by the Liberty data**")
            header_line("Time (delays, transitions, setup/hold)", "time")
            header_line("Voltage", "voltage")
            header_line("Current", "current")
            header_line("Leakage power", "leakage_power")
            header_line("Capacitance (pins, output-load axis)", "capacitance")
            energy_line("Internal power (rise_power / fall_power)")
            area_line("Cell area")

            return "\n".join(lines), files

        done = set()

        for attribute in subjects:

            kind = attribute.unit_kind
            label = attribute.label[:1].upper() + attribute.label[1:]

            if (kind, label) in done:
                continue
            done.add((kind, label))

            if kind in ("time", "capacitance", "leakage_power"):
                header_line(label, kind)
            elif kind == "energy":
                energy_line(label)
            elif kind == "area":
                area_line(label)
            elif kind in ("bits", "words"):
                lines.append(
                    f"- **{label}:** {kind} — a count, not a physical "
                    "unit; the .lib declares none."
                )
            else:
                lines.append(
                    f"- **{label}:** not a numerical quantity, so it has "
                    "no unit."
                )

        return "\n".join(lines), files

    def footer(self, records, wanted=None):
        """Markdown line listing the units behind an answer."""

        items = self.summary_for_records(records, wanted)

        if not items:
            return ""

        parts = [
            f"{text} {compress_ids(ids)}" for text, ids in items.items()
        ]

        text = "**Units:** " + "; ".join(parts) + "."

        energy = any(t.startswith("internal power") for t in items)
        area = any(t.startswith("cell area") for t in items)

        notes = []

        if energy:
            notes.append(
                "Internal power values are energy per transition; the "
                "unit is derived from the header (leakage_power_unit × "
                "time_unit)."
            )

        if area:
            notes.append(
                "Area: the .lib declares no unit; µm² is the "
                "unit of the GF180MCU SRAM physical-dimensions spec, which "
                "gives the same value."
            )

        if notes:
            text += " " + " ".join(notes)

        return text


def main():

    rows = read_rows()
    raw = read_raw_areas()

    data = build_units_data(rows, raw or None)

    with open(UNITS_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    units = LibertyUnits(data)
    common, conflicts = units.common_header()

    print("Written:", UNITS_FILE)
    print("Libraries read:", len(units.libraries))
    print("Header units common to all libraries:", common)
    print("Disagreements:", conflicts or "none")
    print("Derived internal-power energy unit:", units.energy_unit())

    for key, info in data["area"]["macros"].items():
        print(
            f"{key}: area unit {info['unit']!r} verified={info['verified']} "
            f"(lib {info['lib_area']} vs spec {info['spec_area_um2']}, "
            f"exact lib value used: {info['lib_area_exact']})"
        )

    if conflicts or not all(
        i["verified"] for i in data["area"]["macros"].values()
    ):
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
