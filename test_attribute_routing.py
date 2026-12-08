"""Regression tests for attribute-aware PVT clarification.

Run:  python -m unittest test_attribute_routing -v

They use the real Liberty-derived chunks and static attributes.  Only the
three network/model pieces are replaced by stubs, so no API key, ChromaDB
index or model download is needed:

  * the Groq query parser      (returns a prepared SRAMQuery)
  * the ChromaDB retriever     (filters the real JSONL chunks)
  * the answer-generating LLM  (returns a fixed string)
"""

import hashlib
import json
import unittest
from pathlib import Path

from attribute_registry import (
    detect_attributes,
    detect_sizes,
    detect_sweeps,
)
from numerical_lookup import NumericalLookup
from query_parser import SRAMQuery, SearchFilters
from query_planner import QueryPlanner
from rag_chain import LibertyRAG
from liberty_units import LibertyUnits
from static_attributes import StaticStore, read_rows

BASE_DIR = Path(__file__).resolve().parent

LOOKUP = NumericalLookup()
STORE = StaticStore.load()
UNITS = LibertyUnits.load()


# ----------------------------------------------------------------------
# Stubs and helpers
# ----------------------------------------------------------------------

class StubParser:

    def __init__(self):
        self.result = None
        self.calls = 0

    def parse(self, question):
        self.calls += 1
        if self.result is None:
            raise AssertionError("parser was not expected to be called")
        return self.result


class StubRetriever:
    """Filters the real chunks the way the Chroma metadata filter would."""

    lookup = LOOKUP

    FIELDS = (
        "sram_words", "process_corner", "temperature_c",
        "voltage_v", "chunk_type", "pin",
    )

    def __init__(self):
        self.calls = []

    def _search(self, filters, k):

        wanted = {
            name: value
            for name, value in filters.model_dump(exclude_none=True).items()
            if name in self.FIELDS
        }

        matches = [
            chunk for chunk in LOOKUP.chunks.values()
            if all(
                chunk["metadata"].get(name) == value
                for name, value in wanted.items()
            )
        ]

        return {
            "filters": wanted,
            "candidate_count": len(matches),
            "results": [
                {
                    "chunk_id": chunk["id"],
                    "distance": 0.0,
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "data": chunk.get("data", {}),
                    "selected_table": None,
                }
                for chunk in matches[:k]
            ],
        }

    def retrieve(self, question, parsed, k=5):

        self.calls.append({"parsed": parsed, "k": k})

        if parsed.intent == "comparison":
            groups = []
            for target in parsed.comparison_targets:
                merged = {
                    **parsed.filters.model_dump(exclude_none=True),
                    **target.model_dump(exclude_none=True),
                }
                groups.append(self._search(SearchFilters(**merged), k))
        else:
            groups = [self._search(parsed.filters, k)]

        return {
            "question": question,
            "intent": parsed.intent,
            "groups": groups,
        }


class StubChain:

    def __init__(self):
        self.calls = 0

    def invoke(self, values):
        self.calls += 1
        return "LLM ANSWER"


def make_rag(store=STORE):

    rag = LibertyRAG.__new__(LibertyRAG)
    rag.parser = StubParser()
    rag.retriever = StubRetriever()
    rag.chain = StubChain()
    rag.planner = QueryPlanner(store)
    rag.units = UNITS

    return rag


def query(intent="numerical", **filters):
    return SRAMQuery(intent=intent, filters=SearchFilters(**filters))


def comparison(common, *targets):

    return SRAMQuery(
        intent="comparison",
        filters=SearchFilters(**common),
        comparison_targets=[SearchFilters(**t) for t in targets],
    )


def ask(question, parsed=None, store=STORE):

    rag = make_rag(store)
    rag.parser.result = parsed

    return rag, rag.answer(question)


# ----------------------------------------------------------------------
# 1-4. Static attributes need no PVT
# ----------------------------------------------------------------------

class StaticAttributeTests(unittest.TestCase):

    def test_area_is_answered_without_asking_for_pvt(self):
        """The interviewer's case."""

        rag, result = ask("What is the area of the 128x8 SRAM?")

        self.assertEqual(result["status"], "success")
        self.assertIn("116,118.52", result["answer"])
        self.assertNotIn("Please specify", result["answer"])
        self.assertEqual(rag.parser.calls, 0)      # no language model
        self.assertEqual(rag.retriever.calls, [])  # no vector search
        self.assertFalse(
            result["parsed_query"]["attribute_routing"]["pvt_required"]
        )

    def test_each_macro_returns_its_own_area(self):

        expected = {
            "64x8": "100,571.56",
            "128x8": "116,118.52",
            "256x8": "147,212.44",
            "512x8": "209,400.28",
        }

        for macro, area in expected.items():
            with self.subTest(macro=macro):
                _, result = ask(f"What is the area of the {macro} SRAM?")
                self.assertIn(area, result["answer"])

    def test_synonyms_and_phrasings_map_to_the_same_attribute(self):

        cases = {
            "area": [
                "What is the area of 128x8?",
                "How much silicon area does the 128x8 macro take?",
                "Tell me the cell size of the 128x8 SRAM",
                "What is the footprint of the 128x8 SRAM?",
                "AREA of 128x8",
            ],
            "word_depth": [
                "What is the word depth of the 256x8 SRAM?",
                "How many words does the 256x8 SRAM have?",
                "What is the memory depth of the 256x8 SRAM?",
            ],
            "data_width": [
                "What is the data width of the 256x8 SRAM?",
                "How many bits per word in the 256x8 SRAM?",
                "What is the word width of the 256x8 macro?",
            ],
            "capacity": [
                "What is the storage capacity of the 128x8 SRAM?",
                "How many bits can the 128x8 SRAM store in total?",
                "What is the memory size of the 128x8 SRAM in bits?",
            ],
            "address_width": [
                "How many address bits does the 512x8 SRAM have?",
                "What is the address bus width of the 512x8 SRAM?",
            ],
            "organization": [
                "What is the memory organization of the 64x8 SRAM?",
                "Describe the memory structure of the 64x8 SRAM",
            ],
            "pin_names": [
                "What pins does the 64x8 SRAM have?",
                "List the pins of the 64x8 SRAM",
                "What are the power pins of the 64x8 SRAM?",
            ],
            "pin_directions": [
                "What is the direction of CEN in the 64x8 SRAM?",
                "Which are the input pins of the 64x8 SRAM?",
            ],
        }

        for expected, questions in cases.items():
            for question in questions:
                with self.subTest(question=question):
                    keys = [a.key for a in detect_attributes(question)]
                    self.assertIn(expected, keys)
                    self.assertFalse(
                        any(a.pvt_dependent
                            for a in detect_attributes(question))
                    )

    def test_storage_capacity_is_derived_from_depth_and_width(self):

        expected = {
            "64x8": "512 bits",
            "128x8": "1,024 bits",
            "256x8": "2,048 bits",
            "512x8": "4,096 bits",
        }

        for macro, text in expected.items():
            with self.subTest(macro=macro):
                _, result = ask(
                    f"What is the storage capacity of the {macro} SRAM?"
                )
                self.assertEqual(result["status"], "success")
                self.assertIn(text, result["answer"])

    def test_address_width(self):

        _, result = ask("How many address bits does the 512x8 SRAM have?")

        self.assertIn("9 bits", result["answer"])

    def test_organization(self):

        _, result = ask("What is the memory organization of the 128x8 SRAM?")

        self.assertIn("128 words × 8 bits", result["answer"])
        self.assertIn("7 address bits", result["answer"])

    def test_pin_names_and_directions(self):

        _, names = ask("What pins does the 64x8 SRAM have?")
        for pin in ("CLK", "CEN", "GWEN", "WEN[7:0]", "A[5:0]", "D[7:0]",
                    "Q[7:0]", "VDD", "VSS"):
            self.assertIn(pin, names["answer"])

        _, direction = ask("What is the direction of CEN in the 64x8 SRAM?")
        self.assertIn("CEN", direction["answer"])
        self.assertIn("input", direction["answer"])

        _, output = ask("What is the direction of the Q pin of the 64x8 SRAM?")
        self.assertIn("output", output["answer"])
        self.assertEqual(output["status"], "success")


# ----------------------------------------------------------------------
# 5-6. Static consistency across characterization files
# ----------------------------------------------------------------------

class StaticConsistencyTests(unittest.TestCase):

    def test_real_data_is_consistent_for_every_macro(self):

        self.assertEqual(STORE.verify(), [])

        for key in STORE.keys():
            self.assertEqual(len(STORE.macros[key]["sources"]), 15)
            for attribute in ("area", "words", "bits_per_word",
                              "address_bits", "input_pins", "output_pins"):
                value = STORE.value(key, attribute)
                self.assertTrue(value.consistent, (key, attribute))
                self.assertEqual(value.file_count, 15)

    def test_every_static_source_exists_in_the_chunks(self):

        for key in STORE.keys():
            for source in STORE.macros[key]["sources"]:
                self.assertIn(source["chunk_id"], LOOKUP.chunks)

    def test_conflicting_values_are_reported_not_chosen(self):

        rows = read_rows()

        changed = None
        for row in rows:
            meta = row["metadata"]
            if (meta["chunk_type"] == "cell_overview"
                    and meta["sram_words"] == 128
                    and meta["process_corner"] == "ss"
                    and meta["temperature_c"] == 125.0
                    and meta["voltage_v"] == 3.0):
                row["text"] = row["text"].replace("116,118.52", "116,119.00")
                changed = meta["source_file"]

        self.assertIsNotNone(changed)

        store = StaticStore.from_rows(rows)

        problems = store.verify()
        self.assertEqual([(k, a) for k, a, _ in problems],
                         [("128x8", "area")])

        _, result = ask("What is the area of the 128x8 SRAM?", store=store)

        answer = result["answer"]
        self.assertIn("Discrepancy", answer)
        self.assertIn("116,118.52", answer)
        self.assertIn("116,119.00", answer)
        self.assertIn(changed, answer)
        self.assertIn("No value has been selected", answer)
        self.assertNotIn("**Cell area:**", answer)

        # Other macros are unaffected.
        _, other = ask("What is the area of the 64x8 SRAM?", store=store)
        self.assertIn("100,571.56", other["answer"])
        self.assertNotIn("Discrepancy", other["answer"])


# ----------------------------------------------------------------------
# 7-9. Dynamic attributes
# ----------------------------------------------------------------------

class DynamicAttributeTests(unittest.TestCase):

    def test_leakage_without_conditions_asks_for_them(self):

        rag, result = ask(
            "What is the leakage power of the 128x8 SRAM?",
            query(sram_words=128, chunk_type="cell_overview"),
        )

        self.assertEqual(result["status"], "clarification")
        for needed in ("process corner", "temperature", "voltage"):
            self.assertIn(needed, result["answer"])
        self.assertNotIn("SRAM size", result["answer"])
        self.assertEqual(rag.retriever.calls, [])

    def test_setup_without_anything_asks_for_all(self):

        _, result = ask("What is the setup time of CEN?", query(pin="CEN"))

        self.assertEqual(result["status"], "clarification")
        for needed in ("SRAM size", "process corner",
                       "temperature", "voltage"):
            self.assertIn(needed, result["answer"])

    def test_partial_conditions_resolved_from_the_data(self):
        """TT at 1.8 V exists only at 25 C."""

        rag, result = ask(
            "What is the leakage power of the 128x8 SRAM at TT and 1.8 V?",
            query(sram_words=128, process_corner="tt", voltage_v=1.8,
                  chunk_type="cell_overview"),
        )

        self.assertEqual(result["status"], "success")
        sent = rag.retriever.calls[0]["parsed"].filters
        self.assertEqual(sent.temperature_c, 25.0)
        self.assertEqual(rag.chain.calls, 1)

    def test_only_the_missing_parameter_is_requested(self):
        """TT has one temperature (25 C) but three voltages."""

        _, result = ask(
            "What is the leakage power of the 128x8 SRAM at TT?",
            query(sram_words=128, process_corner="tt",
                  chunk_type="cell_overview"),
        )

        self.assertEqual(result["status"], "clarification")
        self.assertIn("voltage", result["answer"])
        self.assertNotIn("process corner", result["answer"])
        self.assertNotIn("temperature", result["answer"])
        for volts in ("1.8 V", "3.3 V", "5 V"):
            self.assertIn(volts, result["answer"])

    def test_fully_specified_query_keeps_existing_retrieval(self):

        rag, result = ask(
            "What is the setup time of CEN in the 64x8 SRAM at TT, 25 C "
            "and 1.8 V?",
            query(sram_words=64, process_corner="tt", temperature_c=25.0,
                  voltage_v=1.8, pin="CEN", chunk_type="timing_arc",
                  timing_type="setup"),
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(rag.retriever.calls[0]["k"], 5)
        self.assertEqual(rag.chain.calls, 1)
        self.assertTrue(result["answer"].startswith("LLM ANSWER"))

    def test_conceptual_question_about_a_dynamic_attribute_is_not_blocked(self):

        rag, result = ask(
            "Explain what setup time means for the CEN pin",
            query(intent="description", pin="CEN"),
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(len(rag.retriever.calls), 1)


# ----------------------------------------------------------------------
# 10. Mixed static + dynamic
# ----------------------------------------------------------------------

class MixedQueryTests(unittest.TestCase):

    def test_static_answered_and_only_dynamic_part_clarified(self):

        rag, result = ask(
            "What is the area and leakage power of the 128x8 SRAM?",
            query(sram_words=128, chunk_type="cell_overview"),
        )

        answer = result["answer"]

        self.assertEqual(result["status"], "clarification")
        self.assertIn("116,118.52", answer)            # static, immediately
        self.assertIn("leakage power part", answer)    # dynamic clarified
        for needed in ("process corner", "temperature", "voltage"):
            self.assertIn(needed, answer)
        self.assertNotIn("SRAM size", answer)
        self.assertLess(answer.index("116,118.52"),
                        answer.index("leakage power part"))
        self.assertEqual(rag.retriever.calls, [])

    def test_mixed_with_all_conditions_combines_both_answers(self):

        rag, result = ask(
            "What is the area and setup time of CEN in the 64x8 SRAM at "
            "TT, 25 C and 1.8 V?",
            query(sram_words=64, process_corner="tt", temperature_c=25.0,
                  voltage_v=1.8, pin="CEN",
                  chunk_type="cell_overview"),     # label of the static part
        )

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["answer"].startswith("**64×8"))
        self.assertIn("100,571.56", result["answer"])
        self.assertIn("LLM ANSWER", result["answer"])

        # The timing chunks must not be hidden by the static label.
        sent = rag.retriever.calls[0]["parsed"].filters
        self.assertEqual(sent.chunk_type, "timing_arc")

        # Dynamic sources keep S1.. and static sources follow them.
        ids = [s["source_id"] for s in result["sources"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_mixed_without_macro_asks_for_the_size_only_once(self):

        _, result = ask(
            "What is the area and leakage power?",
            query(),
        )

        self.assertEqual(result["status"], "clarification")
        self.assertIn("SRAM size", result["answer"])
        self.assertIn("cell area part also needs the SRAM size",
                      result["answer"])


# ----------------------------------------------------------------------
# 11-12. Comparisons
# ----------------------------------------------------------------------

class ComparisonTests(unittest.TestCase):

    def test_static_comparison_needs_no_pvt(self):

        rag, result = ask("Compare the areas of the 64x8 and 512x8 SRAM")

        self.assertEqual(result["status"], "success")
        self.assertIn("100,571.56", result["answer"])
        self.assertIn("209,400.28", result["answer"])
        self.assertIn("512x8 is 2.08× the cell area of 64x8",
                      result["answer"])
        self.assertEqual(rag.retriever.calls, [])

    def test_static_comparison_over_all_macros(self):

        _, result = ask("Compare the area of all SRAM macros")

        for macro in ("64", "128", "256", "512"):
            self.assertIn(f"**{macro}×8 SRAM macro**", result["answer"])

    def test_multi_corner_comparison_with_full_conditions(self):

        rag, result = ask(
            "Compare the leakage power of the 128x8 SRAM at SS 125 C 3.0 V "
            "and FF -40 C 3.6 V",
            comparison(
                {"sram_words": 128, "chunk_type": "cell_overview"},
                {"process_corner": "ss", "temperature_c": 125.0,
                 "voltage_v": 3.0},
                {"process_corner": "ff", "temperature_c": -40.0,
                 "voltage_v": 3.6},
            ),
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["retrieval"]["groups"]), 2)
        self.assertTrue(all(g["results"]
                            for g in result["retrieval"]["groups"]))

    def test_comparison_across_all_corners_needs_no_single_pvt(self):

        rag, result = ask(
            "Compare the leakage power of the 128x8 SRAM across all "
            "characterized corners",
            query(sram_words=128, chunk_type="cell_overview"),
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(rag.retriever.calls[0]["k"], 30)
        self.assertEqual(
            len(result["retrieval"]["groups"][0]["results"]), 15
        )

    def test_comparison_between_sizes_still_needs_one_condition(self):

        _, result = ask(
            "Compare the leakage power of 64x8 and 512x8 SRAM.",
            comparison(
                {"chunk_type": "cell_overview"},
                {"sram_words": 64},
                {"sram_words": 512},
            ),
        )

        self.assertEqual(result["status"], "clarification")
        self.assertIn("process corner", result["answer"])

    def test_swept_dimension_is_detected(self):

        self.assertEqual(
            detect_sweeps("leakage at all voltages"), {"voltage_v"}
        )
        self.assertEqual(
            detect_sweeps("across all corners"), {"process_corner"}
        )
        self.assertEqual(
            detect_sweeps("for all conditions"),
            {"process_corner", "temperature_c", "voltage_v"},
        )
        self.assertEqual(detect_sweeps("at tt 25 c 1.8 v"), set())


# ----------------------------------------------------------------------
# 13-15. Ambiguous, unsupported and invalid requests
# ----------------------------------------------------------------------

class EdgeCaseTests(unittest.TestCase):

    def test_ambiguous_macro_asks_for_configuration_only(self):

        rag, result = ask("What is the SRAM area?")

        self.assertEqual(result["status"], "clarification")
        self.assertIn("Which SRAM configuration", result["answer"])
        for size in ("64x8", "128x8", "256x8", "512x8"):
            self.assertIn(size, result["answer"])
        self.assertNotIn("Please specify", result["answer"])
        self.assertFalse(
            result["parsed_query"]["attribute_routing"]["pvt_required"]
        )
        self.assertEqual(rag.parser.calls, 0)

    def test_unsupported_macro_reports_unavailable_data(self):

        for question in (
            "What is the area of the 1024x8 SRAM?",
            "What is the area of the 128x16 SRAM?",
            "What is the leakage power of the 1024x8 SRAM at TT, 25 C, "
            "1.8 V?",
        ):
            with self.subTest(question=question):
                rag, result = ask(question)
                self.assertEqual(result["status"], "no_results")
                self.assertIn("No Liberty data is available", result["answer"])
                self.assertIn("64x8, 128x8, 256x8, 512x8", result["answer"])
                self.assertEqual(rag.chain.calls, 0)
                self.assertEqual(rag.retriever.calls, [])

    def test_invalid_pvt_combination_gets_no_fabricated_answer(self):

        rag, result = ask(
            "What is the leakage power of the 128x8 SRAM at TT, 125 C and "
            "1.8 V?",
            query(sram_words=128, process_corner="tt", temperature_c=125.0,
                  voltage_v=1.8, chunk_type="cell_overview"),
        )

        self.assertEqual(result["status"], "no_results")
        self.assertIn("No matching Liberty data exists", result["answer"])
        self.assertIn("tt, 25 °C, 1.8 V", result["answer"])
        self.assertEqual(rag.retriever.calls, [])
        self.assertEqual(rag.chain.calls, 0)

    def test_questions_without_a_known_attribute_keep_old_behaviour(self):

        # No registered attribute -> the original flow, unchanged.
        rag, result = ask(
            "Explain the function of the GWEN pin.",
            query(intent="description", pin="GWEN"),
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(rag.parser.calls, 1)
        self.assertEqual(len(rag.retriever.calls), 1)

        # The old guard still applies to a numerical question of that kind.
        _, result = ask(
            "Give me the numbers for CEN",
            query(intent="numerical", pin="CEN"),
        )
        self.assertEqual(result["status"], "clarification")
        self.assertIn("SRAM size", result["answer"])

    def test_size_detection(self):

        self.assertEqual(detect_sizes("the 128x8 sram"), [(128, 8)])
        self.assertEqual(detect_sizes("128 x 8 and 512×8"),
                         [(128, 8), (512, 8)])
        self.assertEqual(detect_sizes("128 by 8"), [(128, 8)])
        self.assertEqual(detect_sizes("at 1.8 V and 25 C"), [])


# ----------------------------------------------------------------------
# 16-17. Existing behaviour is preserved
# ----------------------------------------------------------------------

class PreservationTests(unittest.TestCase):

    def test_numerical_tables_and_axes_are_untouched(self):

        chunk = next(
            c for c in LOOKUP.chunks.values()
            if c["metadata"]["chunk_type"] == "timing_arc"
            and c["data"].get("tables")
        )

        retrieval = {"groups": [{"results": [{
            "chunk_id": chunk["id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "data": chunk["data"],
        }]}]}

        rag = make_rag()
        context, sources = rag.prepare_context(retrieval)
        record = json.loads(context)[0]

        for name, table in chunk["data"]["tables"].items():
            summary = record["table_summaries"][name]
            self.assertEqual(summary["index_1"], table.get("index_1"))
            self.assertEqual(summary["index_2"], table.get("index_2"))
            self.assertEqual(summary["min"], table.get("min"))
            self.assertEqual(summary["max"], table.get("max"))

        self.assertEqual(sources[0]["source_id"], "S1")

    def test_dataset_is_not_regenerated(self):

        self.assertEqual(len(LOOKUP.chunks), 1380)

        files = {c["metadata"]["source_file"]
                 for c in LOOKUP.chunks.values()}
        self.assertEqual(len(files), 60)

    def test_ui_files_are_unchanged(self):

        backup = BASE_DIR / "backups" / "before_attribute_routing"

        # app.py is excluded: its sidebar-scroll CSS was fixed afterwards.
        for name in ("retriever.py", "rag_graph.py", "query_parser.py"):
            current = hashlib.sha256((BASE_DIR / name).read_bytes())
            original = hashlib.sha256((backup / name).read_bytes())
            self.assertEqual(current.hexdigest(), original.hexdigest(), name)

    def test_static_result_is_renderable_by_the_existing_ui(self):
        """Mirror what app.py reads from a successful result."""

        _, result = ask("What is the area of the 128x8 SRAM?")

        self.assertEqual(result["status"], "success")
        self.assertIsInstance(result["answer"], str)

        # app.py: all_results(), record_chips(), the evidence/source tabs
        retrieval = result["retrieval"]
        records = [r for g in retrieval["groups"] for r in g["results"]]

        self.assertTrue(records)
        for record in records:
            self.assertIsInstance(record["text"], str)
            self.assertIn("cell", record["metadata"])
            self.assertIsInstance(record["data"].get("tables", {}), dict)

        for source in result["sources"]:
            self.assertIn("source_id", source)
            self.assertIn("source_file", source)
            self.assertIn(source["chunk_id"], LOOKUP.chunks)

        json.dumps(result["parsed_query"])            # query inspector tab

    def test_sources_are_real_and_never_fabricated(self):

        _, result = ask("What is the area of the 128x8 SRAM?")

        self.assertEqual(len(result["sources"]), 15)
        self.assertEqual(
            {s["source_file"] for s in result["sources"]},
            {c["metadata"]["source_file"]
             for c in LOOKUP.chunks.values()
             if c["metadata"].get("sram_words") == 128},
        )
        self.assertIn("[S1–S15]", result["answer"])


# ----------------------------------------------------------------------
# Units: inherited from the library header, never assumed by the LLM
# ----------------------------------------------------------------------

class UnitTests(unittest.TestCase):

    def test_header_units_are_uniform_across_all_libraries(self):

        self.assertEqual(len(UNITS.libraries), 60)
        common, disagreements = UNITS.common_header()
        self.assertEqual(
            common,
            {"time": "ns", "voltage": "V", "current": "mA",
             "leakage_power": "mW", "capacitance": "pF"},
        )
        self.assertEqual(disagreements, {})

    def test_area_has_a_verified_unit_and_a_source(self):

        _, result = ask("What is the area of the 128x8 SRAM?")
        answer = result["answer"]

        self.assertIn("116,118.52 µm²", answer)
        self.assertIn("Area unit:", answer)
        self.assertIn("gf180mcu_fd_ip_sram", answer)       # spec link
        self.assertNotIn("does not state an area unit", answer)
        self.assertIn("[S1–S15]", answer)

    def test_area_comparison_carries_the_unit(self):

        _, result = ask("Compare the areas of the 64x8 and 512x8 SRAM")

        self.assertIn("100,571.56 µm²", result["answer"])
        self.assertIn("209,400.28 µm²", result["answer"])

    def test_area_matches_vendor_spec_for_all_macros(self):

        for key in STORE.keys():
            self.assertEqual(UNITS.area_unit(key), "µm²", key)

    def test_unit_questions_need_no_pvt_and_no_llm(self):

        cases = {
            "What is the unit of area?": "µm²",
            "What is the unit of leakage power?": "mW",
            "In what units is the setup time of CEN reported?": "ns",
            "What is the unit of internal power?": "pJ",
            "What is the unit of pin capacitance?": "pF",
        }

        for question, unit in cases.items():
            rag, result = ask(question)
            self.assertEqual(result["status"], "success", question)
            self.assertIn(unit, result["answer"], question)
            self.assertNotIn("Please specify", result["answer"], question)
            self.assertEqual(rag.parser.calls, 0, question)
            self.assertEqual(rag.chain.calls, 0, question)

    def test_internal_power_unit_is_marked_as_derived(self):

        _, result = ask("What is the unit of internal power?")
        self.assertIn("derived", result["answer"])

    def test_library_units_summary(self):

        _, result = ask("What units does the 128x8 library use?")

        for unit in ("ns", "V", "mA", "mW", "pF", "pJ", "µm²"):
            self.assertIn(unit, result["answer"])

    def test_unit_attribute_detection(self):

        planner = QueryPlanner(STORE)

        self.assertTrue(planner.classify("What is the unit of area?").unit_question)
        self.assertFalse(planner.classify("What is the area of 128x8?").unit_question)

    def test_dynamic_answers_get_a_unit_footer_with_citations(self):

        parsed = query(
            sram_words=128, sram_bits_per_word=8, chunk_type="timing_arc",
            process_corner="TT", temperature_c=25, voltage_v=1.8,
        )
        rag, result = ask("What is the setup time of CEN for 128x8 at TT 25C 1.8V?", parsed)

        self.assertEqual(result["status"], "success")
        self.assertIn("Units:", result["answer"])
        self.assertIn("ns", result["answer"])
        self.assertRegex(result["answer"], r"\[S\d+")

    def test_chunks_were_not_regenerated(self):

        self.assertEqual(sum(1 for _ in open(BASE_DIR / "rag_json" / "all_chunks.jsonl", encoding="utf-8")), 1380)


if __name__ == "__main__":
    unittest.main()
