"""
rag_chunker.py  -  turn Liberty (.lib) files into RAG-ready JSON chunks.

Usage (from the folder that holds this file and lib2json.py):
    python rag_chunker.py                 # searches the folder "gf180mcu-pdk"
    python rag_chunker.py some\\other\\folder

Output (in the folder "rag_json"):
    <library name>.chunks.json   one readable JSON list per .lib file
    all_chunks.jsonl             every chunk from every file, one JSON object per line
"""
import json
import re
import sys
from pathlib import Path

from lib2json import tokenize, parse       # the translator you saved earlier

OUT_DIR = Path("rag_json")

CORNER_NAMES = {"ff": "fast-fast", "ss": "slow-slow", "tt": "typical-typical"}

# The table groups that can appear inside a timing() or internal_power() group
TIMING_TABLES = ["cell_rise", "cell_fall", "rise_transition", "fall_transition",
                 "rise_constraint", "fall_constraint"]
POWER_TABLES = ["rise_power", "fall_power"]

# Plain-English meaning of timing types, so questions like
# "what is the setup time of CEN?" can match the right chunk.
TIMING_MEANING = {
    "rising_edge": "clock-to-output delay after the rising clock edge",
    "falling_edge": "clock-to-output delay after the falling clock edge",
    "setup_rising": "setup time: the signal must be stable this long BEFORE the rising clock edge",
    "hold_rising": "hold time: the signal must stay stable this long AFTER the rising clock edge",
    "setup_falling": "setup time: the signal must be stable this long BEFORE the falling clock edge",
    "hold_falling": "hold time: the signal must stay stable this long AFTER the falling clock edge",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def to_float(x):
    """'2.75' -> 2.75.  Anything that is not a number -> None."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def to_floats(strings):
    """['0.1, 0.2', '0.3'] -> [0.1, 0.2, 0.3]"""
    numbers = []
    for s in strings:
        for piece in s.split(","):
            if piece.strip() != "":
                numbers.append(float(piece))
    return numbers


def first(node, key, default=None):
    """Groups are stored as lists, e.g. node['cell'] = [ {...} ]. Return the first one."""
    items = node.get(key, [])
    return items[0] if items else default


def name_of(group):
    """The name in brackets, e.g. cell(INV) -> 'INV'."""
    args = group.get("_args", [])
    return args[0] if args else ""


def unit_label(value, default=""):
    """'1ns' -> 'ns'"""
    value = (value or default).strip()
    return value[1:] if value.startswith("1") else value


def clean(meta):
    """Vector databases accept only simple values, so drop the None ones."""
    return {k: v for k, v in meta.items() if v is not None}


def read_header_comment(text):
    """The comment at the top of SRAM files lists the pins and technology.
    Our parser throws comments away, so we read this one from the raw text."""
    notes = {}
    match = re.search(r"/\*(.*?)\*/", text, flags=re.S)
    if not match:
        return notes
    labels = ("Single Port SRAM cell name", "Technology", "Input Pins",
              "Inout Pins", "Output Pins", "Revision History")
    for line in match.group(1).splitlines():
        line = line.strip(" *\t")
        for label in labels:
            if line.startswith(label) and ":" in line:
                notes[label] = line.split(":", 1)[1].strip()
    return notes


def read_table(group, templates):
    """Turn a table group (cell_rise, rise_power, ...) into real numbers + min/max."""
    rows = [to_floats([row]) for row in group.get("values", [])]
    flat = [v for row in rows for v in row]
    if not flat:
        return None
    x = to_floats(group.get("index_1", []))
    y = to_floats(group.get("index_2", []))
    expected = (len(x), len(y)) if y else (1, len(x))
    if len(rows) != expected[0] or any(len(row) != expected[1] for row in rows):
        raise ValueError(f"Invalid table dimensions: {name_of(group)}")
    return {
        "template": name_of(group),
        "variables": templates.get(name_of(group), {}),
        "index_1": to_floats(group.get("index_1", [])),
        "index_2": to_floats(group.get("index_2", [])),
        "values": rows,
        "min": min(flat),
        "max": max(flat),
    }


def read_tables(group, keys, templates):
    tables = {}
    for key in keys:
        sub = first(group, key)
        if sub is not None:
            table = read_table(sub, templates)
            if table is not None:
                tables[key] = table
    return tables


def describe_tables(tables, unit):
    """'cell_rise ranges 10.1 to 12.2 ns; rise_transition ranges ...'"""
    parts = []
    for key, t in tables.items():
        parts.append(f"{key} ranges {t['min']:g} to {t['max']:g} {unit}".strip())
    return "; ".join(parts)


def power_mode(when):
    """Guess read / write / disabled from the 'when' condition.
    (These SRAM files label their power groups this way in comments.)"""
    w = (when or "").replace(" ", "")
    if w == "CEN":
        return "disabled"
    if w.startswith("!CEN&!GWEN"):
        return "write"
    if w.startswith("!CEN&GWEN"):
        return "read"
    return "other"


def pin_display_name(kind, group, types):
    """bus(WEN) with bus_type Q_BUS -> ('WEN[7:0]', 8)"""
    name = name_of(group)
    if kind == "bus":
        bus_type = types.get(group.get("bus_type", ""), {})
        high, low = bus_type.get("bit_from"), bus_type.get("bit_to")
        if high is not None and low is not None:
            return f"{name}[{high}:{low}]", int(to_float(bus_type.get("bit_width")) or 1)
    return name, 1


# ---------------------------------------------------------------------------
# The chunking itself
# ---------------------------------------------------------------------------

def build_chunks(lib, source_file, notes):
    lib_name = name_of(lib)
    types = {name_of(t): t for t in lib.get("type", [])}

    templates = {}
    for key in ("lu_table_template", "power_lut_template"):
        for t in lib.get(key, []):
            templates[name_of(t)] = {k: t[k] for k in ("variable_1", "variable_2") if k in t}

    t_unit = unit_label(lib.get("time_unit"), "1ns")
    c_unit = lib.get("capacitive_load_unit", ["1", "pf"])[-1]
    leak_unit = unit_label(lib.get("leakage_power_unit"), "1mW")

    match = re.search(r"__(ff|ss|tt)_", lib_name)
    corner = match.group(1) if match else "unknown"
    temperature = to_float(lib.get("nom_temperature"))
    voltage = to_float(lib.get("nom_voltage"))
    if temperature is None or voltage is None:
        raise ValueError("Missing nominal temperature or voltage")
    conditions = (f"{corner} ({CORNER_NAMES.get(corner, 'unknown')}) corner, "
                  f"{temperature:g} C, {voltage:g} V")

    base_meta = {
        "source_file": source_file,
        "library": lib_name,
        "process_corner": corner,
        "temperature_c": temperature,
        "voltage_v": voltage,
    }

    chunks = []

    def add(ctype, key, text, meta, data=None):
        meta = dict(meta)
        meta["chunk_type"] = ctype
        chunks.append({
            "id": f"{lib_name}::{ctype}::{key}",
            "text": text,                 # <- this is what gets embedded
            "metadata": clean(meta),      # <- used for filtering
            "data": data or {},           # <- exact numbers, NOT embedded
        })

    # ---- Chunk type 1: library overview (one per file) --------------------
    overview = (
        f"Library {lib_name}"
        + (f" ({notes['Technology']})" if "Technology" in notes else "")
        + f" is characterised at the {conditions}. "
        f"Units: time {t_unit}, voltage {unit_label(lib.get('voltage_unit'), '1V')}, "
        f"current {unit_label(lib.get('current_unit'), '1mA')}, "
        f"leakage power {leak_unit}, capacitance {c_unit}. "
        f"Delay model: {lib.get('delay_model', 'unknown')}. "
        f"Slew thresholds {lib.get('slew_lower_threshold_pct_fall', '?')}% to "
        f"{lib.get('slew_upper_threshold_pct_fall', '?')}%, "
        f"input threshold {lib.get('input_threshold_pct_fall', '?')}%, "
        f"output threshold {lib.get('output_threshold_pct_fall', '?')}%."
    )
    if "Revision History" in notes:
        overview += f" Revision: {notes['Revision History']}."
    add("library_overview", "all", overview, base_meta,
        {"units": {"time": t_unit, "capacitance": c_unit, "leakage_power": leak_unit}})

    if len(lib.get("cell", [])) != 1:
        raise ValueError("Expected exactly one SRAM cell")
    cell = first(lib, "cell")
    if cell is None:                       # header-only file: nothing more to chunk
        return chunks

    # ---- Cell-level facts --------------------------------------------------
    cell_name = name_of(cell)
    memory = first(cell, "memory", {})
    address_bits = int(to_float(memory.get("address_width")) or 0)
    word_bits = int(to_float(memory.get("word_width")) or 0)
    words = 2 ** address_bits if address_bits else None

    cell_meta = dict(base_meta)
    cell_meta["cell"] = cell_name
    cell_meta["sram_words"] = words
    cell_meta["sram_bits_per_word"] = word_bits or None

    # Collect pins and buses together
    all_pins = []
    for kind in ("pin", "bus"):
        for group in cell.get(kind, []):
            display, width = pin_display_name(kind, group, types)
            all_pins.append((kind, group, display, width))

    inputs = [d for k, g, d, w in all_pins if g.get("direction") == "input"]
    outputs = [d for k, g, d, w in all_pins if g.get("direction") == "output"]
    power_pins = [f"{name_of(g)} ({g.get('pg_type', '?')})" for g in cell.get("pg_pin", [])]

    # ---- Chunk type 2: cell overview (one per file) ------------------------
    area = to_float(cell.get("area"))
    leakage = to_float(cell.get("cell_leakage_power"))
    text = f"Cell {cell_name} ({conditions})"
    if words:
        text += (f" is an SRAM macro of {words} words x {word_bits} bits "
                 f"({address_bits} address bits, memory type {memory.get('type', '?')})")
    text += ". "
    if area is not None:
        text += f"Area {area:,.2f}. "
    if leakage is not None:
        text += f"Cell leakage power {leakage:g} {leak_unit}. "
    if inputs:
        text += f"Input pins: {', '.join(inputs)}. "
    if outputs:
        text += f"Output pins: {', '.join(outputs)}. "
    if power_pins:
        text += f"Power pins: {', '.join(power_pins)}. "
    if str(cell.get("dont_use", "")).upper() == "TRUE":
        text += "Marked dont_use in the library. "
    add("cell_overview", cell_name, text.strip(), cell_meta)

    # ---- Chunk types 3-5: one per pin, per timing arc, per power arc -------
    for kind, group, display, width in all_pins:
        pin_name = name_of(group)
        direction = group.get("direction", "unknown")
        timing_groups = group.get("timing", [])
        power_groups = group.get("internal_power", [])

        # Chunk type 3: pin / bus description
        facts = []
        if str(group.get("clock", "")).lower() == "true":
            facts.append("clock pin")
        if kind == "bus":
            facts.append(f"bus width {width} bits")
        for key, label, unit in (("capacitance", "capacitance", c_unit),
                                 ("max_capacitance", "max capacitance", c_unit),
                                 ("max_transition", "max transition", t_unit),
                                 ("min_pulse_width_high", "min pulse width high", t_unit),
                                 ("min_pulse_width_low", "min pulse width low", t_unit),
                                 ("min_period", "min period", t_unit)):
            value = to_float(group.get(key))
            if value is not None:
                facts.append(f"{label} {value:g} {unit}")
        read_g, write_g = first(group, "memory_read"), first(group, "memory_write")
        if read_g:
            facts.append(f"reads the memory word addressed by {read_g.get('address', '?')}")
        if write_g:
            facts.append(f"writes the memory word addressed by {write_g.get('address', '?')}, "
                         f"clocked on {write_g.get('clocked_on', '?')}")
        text = (f"{'Bus' if kind == 'bus' else 'Pin'} {display} of {cell_name} ({conditions}) "
                f"has direction {direction}. " + ("Properties: " + "; ".join(facts) + ". " if facts else "")
                + f"It has {len(timing_groups)} timing arc(s) and {len(power_groups)} power arc(s).")
        add("pin", pin_name, text,
            {**cell_meta, "pin": pin_name, "direction": direction})

        # Chunk type 4: timing arcs
        for i, tg in enumerate(timing_groups):
            ttype = tg.get("timing_type", "unknown")
            related = tg.get("related_pin", "?")
            tables = read_tables(tg, TIMING_TABLES, templates)
            text = (f"Timing arc of pin {display} of {cell_name} ({conditions}): "
                    f"{ttype} relative to pin {related}")
            if ttype in TIMING_MEANING:
                text += f" ({TIMING_MEANING[ttype]})"
            text += ". "
            if tg.get("timing_sense"):
                text += f"Timing sense {tg['timing_sense']}. "
            if tg.get("when"):
                text += f"Applies when {tg['when']}. "
            text += describe_tables(tables, t_unit) + "."
            add("timing_arc", f"{pin_name}::{ttype}::{i}", text,
                {**cell_meta, "pin": pin_name, "related_pin": related, "timing_type": ttype},
                {"when": tg.get("when"), "tables": tables})

        # Chunk type 5: power arcs
        for i, pg in enumerate(power_groups):
            when = pg.get("when", "")
            mode = power_mode(when)
            tables = read_tables(pg, POWER_TABLES, templates)
            text = (f"Internal power of pin {display} of {cell_name} ({conditions}) "
                    f"in {mode} mode (inferred). Applies when {when or 'always'}. "
                    + describe_tables(tables, "(library power units)") + ".")
            add("power_arc", f"{pin_name}::{mode}::{i}", text,
                {**cell_meta, "pin": pin_name, "power_mode": mode},
                {"when": when, "tables": tables})

    return chunks


# ---------------------------------------------------------------------------
# Reading files and writing results
# ---------------------------------------------------------------------------

def convert_file(path):
    text = path.read_text(encoding="utf-8")
    tree = parse(tokenize(text))
    lib = first(tree, "library")
    if lib is None:
        raise ValueError("no library(...) group found")
    notes = read_header_comment(text)
    parsed_dir = Path("outputs/sram_json_v2")
    parsed_dir.mkdir(parents=True, exist_ok=True)
    target = parsed_dir / (path.stem + ".json")
    target.write_text(json.dumps({"tree": tree, "notes": notes, "source_file": path.name}, indent=2), encoding="utf-8")
    saved = json.loads(target.read_text(encoding="utf-8"))
    return build_chunks(first(saved["tree"], "library"), saved["source_file"], saved["notes"])


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python rag_chunker.py <SRAM folder>")
    root = Path(sys.argv[1])
    if not root.is_dir() or not list(root.rglob("*.lib")):
        raise SystemExit("No Liberty files found")
    OUT_DIR.mkdir(exist_ok=True)

    all_chunks = []
    failed = []
    for path in sorted(root.rglob("*.lib")):
        try:
            chunks = convert_file(path)
        except Exception as e:             # one bad file must not stop the rest
            failed.append((path.name, str(e)))
            continue
        with open(OUT_DIR / (path.stem + ".chunks.json"), "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2)
        all_chunks.extend(chunks)

    with open(OUT_DIR / "all_chunks.jsonl", "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk) + "\n")

    counts = {}
    for chunk in all_chunks:
        ctype = chunk["metadata"]["chunk_type"]
        counts[ctype] = counts.get(ctype, 0) + 1

    print("Files successful:", len(list(root.rglob("*.lib"))) - len(failed))
    print("Total chunks:", len(all_chunks))
    for ctype, n in sorted(counts.items()):
        print(f"  {ctype}: {n}")
    print("Files failed:", len(failed))
    for name, err in failed:
        print("  ", name, "->", err)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()