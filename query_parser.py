
import os
import re
import json

from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "rag_json" / "all_chunks.jsonl"

load_dotenv(BASE_DIR / ".env")

MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)


# ==========================================
# 2. SUPPORTED VALUES
# ==========================================

SRAMWords = Literal[64, 128, 256, 512]

ProcessCorner = Literal["ff", "ss", "tt"]

PinName = Literal[
    "CLK", "CEN", "GWEN",
    "WEN", "A", "D", "Q",
    "VDD", "VSS"
]

ChunkType = Literal[
    "library_overview",
    "cell_overview",
    "pin",
    "timing_arc",
    "power_arc"
]

TimingType = Literal[
    "setup",
    "hold",
    "delay",
    "setup_rising",
    "setup_falling",
    "hold_rising",
    "hold_falling",
    "rising_edge",
    "falling_edge"
]

TableName = Literal[
    "cell_rise",
    "cell_fall",
    "rise_transition",
    "fall_transition",
    "rise_constraint",
    "fall_constraint",
    "rise_power",
    "fall_power"
]


# ==========================================
# 3. PIN NORMALIZATION
# ==========================================

def normalize_pin(value):

    if value is None:
        return None

    if not isinstance(value, str):
        raise ValueError("Pin name must be a string.")

    value = value.strip().upper()

    aliases = {
        "CLOCK": "CLK",
        "ADDRESS": "A",
        "ADDRESS PIN": "A",
        "ADDRESS PINS": "A",
        "DATA INPUT": "D",
        "DATA OUTPUT": "Q",
        "CHIP ENABLE": "CEN",
        "GLOBAL WRITE ENABLE": "GWEN",
        "WRITE ENABLE": "WEN"
    }

    value = aliases.get(value, value)

    # Convert WEN[3], A[5], D[7:0], etc.
    # into their parent bus names.

    value = re.sub(
        r"\[\s*\d+(?:\s*:\s*\d+)?\s*\]$",
        "",
        value
    )

    return value


# ==========================================
# 4. FILTER SCHEMA
# ==========================================

class SearchFilters(BaseModel):

    sram_words: Optional[SRAMWords] = None

    sram_bits_per_word: Optional[Literal[8]] = None

    process_corner: Optional[ProcessCorner] = None

    temperature_c: Optional[float] = None

    voltage_v: Optional[float] = None

    pin: Optional[PinName] = None

    chunk_type: Optional[ChunkType] = None

    timing_type: Optional[TimingType] = None

    related_pin: Optional[PinName] = None

    power_mode: Optional[
        Literal["read", "write", "disabled"]
    ] = None

    table_name: Optional[TableName] = None

    @field_validator(
        "pin",
        "related_pin",
        mode="before"
    )
    @classmethod
    def clean_pin(cls, value):

        return normalize_pin(value)

    @field_validator(
        "process_corner",
        mode="before"
    )
    @classmethod
    def clean_corner(cls, value):

        if isinstance(value, str):
            return value.strip().lower()

        return value


# ==========================================
# 5. COMPLETE QUERY SCHEMA
# ==========================================

class SRAMQuery(BaseModel):

    intent: Literal[
        "description",
        "numerical",
        "comparison",
        "table",
        "unknown"
    ]

    filters: SearchFilters = Field(
        description="Common search parameters."
    )

    comparison_targets: list[SearchFilters] = Field(
        default_factory=list,
        description=(
            "One filter set per explicitly requested "
            "comparison target."
        )
    )


# ==========================================
# 6. INSPECT ACTUAL DATASET
# ==========================================

def load_dataset_values():

    fields = [
        "sram_words",
        "sram_bits_per_word",
        "process_corner",
        "temperature_c",
        "voltage_v",
        "pin",
        "chunk_type",
        "timing_type",
        "related_pin",
        "power_mode",
        "table_name"
    ]

    catalog = {
        field: set()
        for field in fields
    }

    with open(DATA_FILE, encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            chunk = json.loads(line)

            metadata = chunk["metadata"]

            for field in fields:

                value = metadata.get(field)

                if value is not None:
                    catalog[field].add(value)

            tables = (
                chunk.get("data", {})
                .get("tables", {})
            )

            catalog["table_name"].update(
                tables.keys()
            )

    return {
        field: sorted(values)
        for field, values in catalog.items()
    }


# ==========================================
# 7. VALIDATE AGAINST ACTUAL DATA
# ==========================================
# Deterministic routing for cell leakage questions



def validate_filters(filters, catalog):

    parameters = filters.model_dump(
        exclude_none=True
    )

    for field, value in parameters.items():

        # General timing categories will be
        # mapped during deterministic retrieval.

        if (
            field == "timing_type"
            and value in ["setup", "hold", "delay"]
        ):
            continue

        supported = catalog.get(field, [])

        if value not in supported:

            raise ValueError(
                f"Unsupported {field}: {value}. "
                f"Available values: {supported}"
            )


# ==========================================
# 8. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are a query parser for a GF180MCU SRAM
Liberty retrieval application.

Extract search parameters only.
Do not answer the engineering question.

Actual dataset values:
{catalog}

Rules:

1. Extract only explicitly requested operating
   conditions and SRAM configurations.

2. Missing parameters must remain null.

3. Cell area, memory organization and cell
   leakage power belong to cell_overview.

4. Internal read, write and disabled power
   belong to power_arc.

5. Pin function, direction and capacitance
   belong to pin.

6. Setup, hold and propagation delay belong
   to timing_arc.

7. Use timing_type setup, hold or delay for
   general timing requests.

8. Use specific rising or falling timing
   types only when the related clock edge
   is explicitly specified.

9. rise_constraint and fall_constraint are
   table names, not timing types.

10. A rise_constraint table may belong to
    either a setup or hold timing arc.
    Do not invent the timing type.

11. Normalize pin names to their parent bus.
    WEN[3] becomes WEN.
    Address pins become A.

12. For comparisons, place shared conditions
    in filters and each varying condition
    in comparison_targets.

13. For non-comparison questions, leave
    comparison_targets empty.

14. Never invent missing process corners,
    temperatures, voltages or SRAM sizes.

15. Do not silently replace unsupported
    user values with supported ones.

16. Return only the requested structured output.
"""


# ==========================================
# 9. REUSABLE QUERY PARSER
# ==========================================

class QueryParser:

    def __init__(self):

        if not os.getenv("GROQ_API_KEY"):
            raise ValueError(
                "GROQ_API_KEY not found."
            )

        self.catalog = load_dataset_values()

        self.llm = ChatGroq(
            model=MODEL_NAME,
            temperature=0,
            max_retries=2
        )

        self.structured_llm = (
            self.llm.with_structured_output(
                SRAMQuery
            )
        )

        self.prompt = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", SYSTEM_PROMPT),
                    ("human", "{question}")
                ]
            )
        )

        self.chain = (
            self.prompt | self.structured_llm
        )

    
    def parse(self, question):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        try:

            result = self.chain.invoke({
                "question": question,
                "catalog": json.dumps(self.catalog, indent=2)
            })

            if not isinstance(result, SRAMQuery):
                raise ValueError("Unexpected structured output.")

            # Deterministic routing for cell leakage questions
                        
            if "leakage" in question.lower():

                for filters in [
                    result.filters,
                    *result.comparison_targets
                ]:
                    filters.chunk_type = "cell_overview"
                    filters.power_mode = None

            validate_filters(result.filters, self.catalog)

            for target in result.comparison_targets:
                validate_filters(target, self.catalog)

            if result.intent == "comparison":
                if len(result.comparison_targets) < 2:
                    raise ValueError(
                        "At least two comparison targets are required."
                    )

            return result

        except Exception as error:
            raise ValueError(
                f"Query parsing failed: {error}"
            ) from error


# ==========================================
# 10. TEST QUERY PARSING
# ==========================================

def main():

    print("Initializing query parser...")
    print("Model:", MODEL_NAME)

    parser = QueryParser()

    print("\n--- ACTUAL DATASET VALUES ---")

    print(json.dumps(
        parser.catalog,
        indent=2
    ))

    questions = [

        "What is the setup time of CEN in "
        "64x8 SRAM at TT, 25 C and 1.8 V?",

        "What is the area of the 128x8 SRAM?",

        "Explain the function of the GWEN pin.",

        "Show the rise constraint table for CEN "
        "in 256x8 SRAM at FF, 125 C and 1.98 V.",

        "Compare the leakage power of 64x8 "
        "and 512x8 SRAM.",

        "What is the setup time of CEN?"
    ]

    for number, question in enumerate(
        questions, start=1
    ):

        print("\n" + "=" * 50)
        print(f"TEST {number}")
        print("=" * 50)

        print("Question:", question)

        try:

            result = parser.parse(question)

            print("\nParsed query:")

            print(json.dumps(
                result.model_dump(),
                indent=2
            ))

        except Exception as error:

            print("ERROR:", error)

    print("\nQuery parser tests completed.")


if __name__ == "__main__":
    main()
