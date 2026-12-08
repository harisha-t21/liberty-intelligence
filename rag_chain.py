
import os
import json

from pathlib import Path
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from query_parser import QueryParser
from retriever import SRAMRetriever
from static_attributes import StaticStore, render_static
from query_planner import QueryPlanner, DynamicCheck, LABELS
from liberty_units import LibertyUnits


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)


SYSTEM_PROMPT = """
You are a GF180MCU Liberty file engineering assistant.

Your responsibility is to answer questions about SRAM
using the retrieved Liberty file context.

RULES:

1. Answer only using the supplied context.

2. Never invent numerical values, operating conditions,
   pin properties or timing tables.

3. Always identify the SRAM configuration and operating
   conditions when reporting condition-dependent values.

4. For timing questions, distinguish between:
   - setup time
   - hold time
   - propagation delay
   - rise and fall constraints

5. Timing tables contain multiple values.
   Do not present a single value as the universal
   setup time or delay.

6. 6. If no specific table coordinates are requested,
   report the minimum and maximum values of all
   relevant tables.

   For general setup or hold time questions, report
   both rise_constraint and fall_constraint separately
   whenever both are available.

   Do not confuse the rising clock edge with the
   rising transition of the constrained pin.

7. Do not interpolate or extrapolate numerical values.

8. For comparisons, keep the SRAM configurations and
   operating conditions clearly separated.

9. If information is unavailable, explicitly say that
   it is not available in the retrieved Liberty data.

10. Cite the supplied source identifiers, such as [S1],
    for factual and numerical claims.

11. Do not invent units. Internal power and leakage
    power are different quantities.

12. For cell and pin properties available only in text,
    use the displayed precision.

13. If a question requests a complete numerical table,
    explain the table and its axes. The original table
    will be displayed separately by the application.

14. Use clear, professional engineering language.

15. Every record carries its units: "units" (the units declared
    in the library header, the cell area unit and the internal
    power unit) and, for every table, "unit", "index_1_unit" and
    "index_2_unit". State every value with exactly these units.
    Never say a unit is unavailable when one is supplied, and
    never replace it with a unit from memory. If a unit field is
    null, say that the unit is not declared in the Liberty data.

ANSWER FORMAT:

- Direct answer
- Relevant numerical values or explanation
- Operating conditions, when applicable
- Source citations

Avoid unnecessary repetition.
"""


class LibertyRAG:

    def __init__(self):

        if not os.getenv("GROQ_API_KEY"):
            raise ValueError(
                "GROQ_API_KEY not found in .env"
            )

        self.parser = QueryParser()
        self.retriever = SRAMRetriever()
        self.planner = QueryPlanner(StaticStore.load())
        self.units = LibertyUnits.load()

        self.llm = ChatGroq(
            model=MODEL_NAME,
            temperature=0,
            max_retries=2,
        )

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            (
                "human",
                """
Question:
{question}

Retrieved Liberty context:
{context}

Answer the question using only this context.
"""
            ),
        ])

        self.chain = (
            self.prompt
            | self.llm
            | StrOutputParser()
        )


    def prepare_context(self, retrieval):

        units = getattr(self, "units", None)

        context = []
        sources = []

        for group_number, group in enumerate(
            retrieval["groups"], 1
        ):

            for result in group["results"]:

                source_id = f"S{len(sources) + 1}"

                metadata = result["metadata"]

                data = result["data"]

                # Send numerical summaries and axis
                # information rather than entire tables.

                summaries = {}

                for name, table in data.get(
                    "tables", {}
                ).items():

                    summaries[name] = {
                        "template": table.get("template"),
                        "variables": table.get("variables"),
                        "index_1": table.get("index_1"),
                        "index_2": table.get("index_2"),
                        "min": table.get("min"),
                        "max": table.get("max"),
                    }

                    # Units inherited from the library header.
                    if units is not None:
                        summaries[name].update(
                            units.table_units(
                                metadata["source_file"], name, table
                            )
                        )

                record = {
                    "source_id": source_id,
                    "comparison_group": group_number,
                    "text": result["text"],
                    "metadata": metadata,
                    "table_summaries": summaries,
                    "when": data.get("when"),
                }

                if units is not None:
                    record["units"] = units.record_units(metadata)

                context.append(record)

                sources.append({
                    "source_id": source_id,
                    "chunk_id": result["chunk_id"],
                    "source_file": metadata["source_file"],
                    "metadata": metadata,
                })

        return (
            json.dumps(context, indent=2),
            sources,
        )


    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _response(
        status, question, answer, parsed_query,
        sources=None, retrieval=None,
    ):

        return {
            "status": status,
            "question": question,
            "answer": answer,
            "parsed_query": parsed_query,
            "sources": sources or [],
            "retrieval": retrieval,
        }


    @staticmethod
    def _routing_info(classification, **extra):

        return {
            "static_attributes": [
                a.key for a in classification.static
            ],
            "dynamic_attributes": [
                a.key for a in classification.dynamic
            ],
            "pvt_required": (
                bool(classification.dynamic)
                and not classification.conceptual
                and not classification.unit_question
            ),
            "unit_question": classification.unit_question,
            "swept_conditions": sorted(classification.sweeps),
            **extra,
        }


    def _static_retrieval(self, question, sources):
        """Evidence records for a static answer, in the usual format."""

        groups = {}

        for source in sources:

            metadata = source["metadata"]

            key = (
                metadata["sram_words"],
                metadata["sram_bits_per_word"],
            )

            group = groups.setdefault(key, {
                "filters": {
                    "sram_words": key[0],
                    "sram_bits_per_word": key[1],
                    "chunk_type": "cell_overview",
                },
                "chroma_filter": None,
                "candidate_count": 0,
                "results": [],
            })

            group["candidate_count"] += 1

            if not group["results"]:

                chunk = self.retriever.lookup.get_chunk(
                    source["chunk_id"]
                )

                group["results"].append({
                    "chunk_id": source["chunk_id"],
                    "distance": None,
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "data": chunk.get("data", {}),
                    "selected_table": None,
                })

        return {
            "question": question,
            "intent": "static",
            "groups": list(groups.values()),
        }


    # ------------------------------------------------------------------
    # Questions about unsupported macros
    # ------------------------------------------------------------------

    def _unsupported(self, question, classification):

        return self._response(
            "no_results",
            question,
            (
                "No Liberty data is available for the requested SRAM "
                f"configuration: {', '.join(classification.unsupported)}. "
                "The dataset contains only: "
                f"{self.planner.supported_sizes()}."
            ),
            {
                "intent": "unsupported",
                "attribute_routing": self._routing_info(classification),
            },
        )


    # ------------------------------------------------------------------
    # "What is the unit of ...?": answered from the library header
    # ------------------------------------------------------------------

    def _answer_units(self, question, classification):

        routing = self._routing_info(classification)

        keys = self.planner.macro_keys(classification)

        text, files = self.units.render_units(
            classification.subjects, keys
        )

        lookup = self.retriever.lookup
        sources = []

        for number, source_file in enumerate(files, 1):

            chunk_id = source_file[:-len(".lib")] + "::library_overview::all"

            sources.append({
                "source_id": f"S{number}",
                "chunk_id": chunk_id,
                "source_file": source_file,
                "metadata": lookup.get_chunk(chunk_id)["metadata"],
            })

        evidence = []

        if sources:
            chunk = lookup.get_chunk(sources[0]["chunk_id"])
            evidence.append({
                "chunk_id": sources[0]["chunk_id"],
                "distance": None,
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "data": chunk.get("data", {}),
                "selected_table": None,
            })

        routing["macros"] = keys

        return self._response(
            "success",
            question,
            text,
            {
                "intent": "units",
                "filters": {},
                "comparison_targets": [],
                "attribute_routing": routing,
            },
            sources,
            {
                "question": question,
                "intent": "units",
                "groups": [{
                    "filters": {"chunk_type": "library_overview"},
                    "chroma_filter": None,
                    "candidate_count": len(sources),
                    "results": evidence,
                }],
            },
        )


    # ------------------------------------------------------------------
    # PVT-independent questions: answered straight from the Liberty data
    # ------------------------------------------------------------------

    def _answer_static(self, question, classification):

        routing = self._routing_info(classification)

        keys = self.planner.macro_keys(classification)

        if not keys:

            return self._response(
                "clarification",
                question,
                (
                    "Which SRAM configuration do you mean? Available "
                    f"sizes: {self.planner.supported_sizes()}. "
                    "No process corner, temperature or voltage is "
                    "needed for this question."
                ),
                {
                    "intent": "static",
                    "attribute_routing": routing,
                },
            )

        text, sources, discrepancies = render_static(
            self.planner.store,
            classification.static,
            keys,
            question,
            units=self.units,
        )

        routing["macros"] = keys
        routing["discrepancies"] = len(discrepancies)

        return self._response(
            "success",
            question,
            text,
            {
                "intent": "static",
                "filters": {},
                "comparison_targets": [],
                "attribute_routing": routing,
            },
            sources,
            self._static_retrieval(question, sources),
        )


    # ------------------------------------------------------------------
    # Questions that need a characterization condition (alone or mixed
    # with static attributes)
    # ------------------------------------------------------------------

    def _answer_dynamic(self, question, classification, parsed):

        if classification.mixed:
            self.planner.align_chunk_type(
                parsed, classification.dynamic
            )

        if classification.conceptual:
            check = DynamicCheck()
        else:
            check = self.planner.check_dynamic(parsed, classification)

        routing = self._routing_info(
            classification,
            resolved_filters=parsed.filters.model_dump(
                exclude_none=True
            ),
        )

        parsed_query = {
            **parsed.model_dump(),
            "attribute_routing": routing,
        }

        if not check.ok:

            prefix = ""
            sources = []

            if classification.mixed:

                keys = self.planner.macro_keys(classification, parsed)

                if keys:
                    text, sources, _ = render_static(
                        self.planner.store,
                        classification.static,
                        keys,
                        question,
                        units=self.units,
                    )
                    prefix = text + "\n\n"

            if check.invalid:

                message = (
                    "No matching Liberty data exists: "
                    + "; ".join(check.invalid)
                    + ". Characterized conditions (corner, temperature, "
                    f"voltage): {self.planner.valid_conditions_text()}."
                )

                return self._response(
                    "no_results", question, prefix + message,
                    parsed_query, sources,
                )

            message = self.planner.clarification_text(
                check, classification.dynamic
            )

            if classification.mixed and not prefix:

                labels = " and ".join(
                    a.label for a in classification.static
                )

                message += (
                    f" The {labels} part also needs the SRAM size, "
                    "but no process corner, temperature or voltage."
                )

            return self._response(
                "clarification", question, prefix + message,
                parsed_query, sources,
            )

        return self._retrieve_and_answer(
            question,
            parsed,
            parsed_query,
            k=30 if classification.sweeps else 5,
            classification=classification,
        )


    # ------------------------------------------------------------------
    # Original clarification guard, kept for questions that name none of
    # the registered attributes
    # ------------------------------------------------------------------

    def _legacy_clarification(self, question, parsed):

        if parsed.intent not in (
            "numerical", "table", "comparison"
        ):
            return None

        targets = (
            parsed.comparison_targets
            if parsed.intent == "comparison"
            else [parsed.filters]
        )

        common = parsed.filters.model_dump(
            exclude_none=True
        )

        missing = set()

        for target in targets:

            filters = {
                **common,
                **target.model_dump(exclude_none=True)
            }

            for field in (
                "sram_words",
                "process_corner",
                "temperature_c",
                "voltage_v",
            ):

                if filters.get(field) is None:
                    missing.add(field)

        if not missing:
            return None

        requested = ", ".join(
            LABELS[field]
            for field in (
                "sram_words",
                "process_corner",
                "temperature_c",
                "voltage_v",
            )
            if field in missing
        )

        return self._response(
            "clarification",
            question,
            (
                "Please specify the following "
                f"parameters: {requested}. "
                "This helps identify the correct "
                "Liberty characterization data."
            ),
            parsed.model_dump(),
        )


    # ------------------------------------------------------------------
    # Retrieval and generation (unchanged behaviour)
    # ------------------------------------------------------------------

    def _retrieve_and_answer(
        self, question, parsed, parsed_query,
        k=5, classification=None,
    ):

        retrieval = self.retriever.retrieve(
            question,
            parsed,
            k=k,
        )

        # Do not generate a numerical answer if any
        # requested comparison group is missing.

        if any(
            not group["results"]
            for group in retrieval["groups"]
        ):

            return {
                "status": "no_results",
                "question": question,
                "answer": (
                    "No matching Liberty data was found "
                    "for one or more requested conditions. "
                    "Please check the SRAM configuration "
                    "and operating conditions."
                ),
                "parsed_query": parsed_query,
                "sources": [],
                "retrieval": retrieval,
            }

        context, sources = self.prepare_context(
            retrieval
        )

        response = self.chain.invoke({
            "question": question,
            "context": context,
        })

        # The units behind the numbers come from the library header,
        # not from the model: state them explicitly, with sources.

        number = 0
        records = []

        for group in retrieval["groups"]:
            for result in group["results"]:
                number += 1
                records.append({
                    "source_id": f"S{number}",
                    "metadata": result["metadata"],
                    "data": result["data"],
                })

        wanted = (
            None if classification is None
            else {a.unit_kind for a in classification.dynamic}
        )

        footer = self.units.footer(records, wanted)

        if footer:
            response += "\n\n" + footer

        if classification is not None:

            # A sweep over conditions must not silently drop records.

            if classification.sweeps:

                for group in retrieval["groups"]:

                    found = group.get("candidate_count", 0)
                    used = len(group["results"])

                    if found > used:
                        response += (
                            f"\n\nNote: {found} matching Liberty records "
                            f"exist for this selection; the {used} most "
                            "relevant were used."
                        )
                        break

            # Static part of a mixed question, answered from the data.

            if classification.mixed:

                keys = self.planner.macro_keys(classification, parsed)

                if keys:

                    text, extra, _ = render_static(
                        self.planner.store,
                        classification.static,
                        keys,
                        question,
                        first_source=len(sources) + 1,
                        units=self.units,
                    )

                    response = text + "\n\n" + response
                    sources = sources + extra

        return {
            "status": "success",
            "question": question,
            "answer": response,
            "parsed_query": parsed_query,
            "sources": sources,
            "retrieval": retrieval,
        }


    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def answer(self, question):

        classification = self.planner.classify(question)

        if classification.unsupported:
            return self._unsupported(question, classification)

        # "What is the unit of ...?" is answered from the library
        # header and never needs a corner, voltage or temperature.

        if classification.unit_question:
            return self._answer_units(question, classification)

        # Area, organization, pins ... do not depend on the corner,
        # voltage or temperature: answer them without asking.

        if classification.static and not classification.dynamic:
            return self._answer_static(question, classification)

        parsed = self.parser.parse(question)

        if classification.dynamic:
            return self._answer_dynamic(
                question, classification, parsed
            )

        clarification = self._legacy_clarification(question, parsed)

        if clarification is not None:
            return clarification

        return self._retrieve_and_answer(
            question, parsed, parsed.model_dump()
        )
