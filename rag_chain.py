
import os
import json

from pathlib import Path
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from query_parser import QueryParser
from retriever import SRAMRetriever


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

                record = {
                    "source_id": source_id,
                    "comparison_group": group_number,
                    "text": result["text"],
                    "metadata": metadata,
                    "table_summaries": summaries,
                    "when": data.get("when"),
                }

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


    def answer(self, question):

        parsed = self.parser.parse(question)

        # Temporary clarification guard.
        # LangGraph will handle this in the next stage.

        if parsed.intent in (
            "numerical", "table", "comparison"
        ):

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

            if missing:

                labels = {
                    "sram_words": "SRAM size",
                    "process_corner": "process corner",
                    "temperature_c": "temperature",
                    "voltage_v": "voltage",
                }

                requested = ", ".join(
                    labels[field]
                    for field in sorted(missing)
                )

                return {
                    "status": "clarification",
                    "question": question,
                    "answer": (
                        "Please specify the following "
                        f"parameters: {requested}. "
                        "This helps identify the correct "
                        "Liberty characterization data."
                    ),
                    "parsed_query": parsed.model_dump(),
                    "sources": [],
                    "retrieval": None,
                }

        retrieval = self.retriever.retrieve(
            question,
            parsed,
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
                "parsed_query": parsed.model_dump(),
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

        return {
            "status": "success",
            "question": question,
            "answer": response,
            "parsed_query": parsed.model_dump(),
            "sources": sources,
            "retrieval": retrieval,
        }
