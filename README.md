# Liberty Intelligence

### A Domain-Aware RAG System for Semiconductor Liberty Characterization Data

Liberty Intelligence is an AI-powered engineering assistant designed to retrieve, interpret and compare semiconductor characterization data from the GF180MCU Open Source PDK using natural language queries.

## Problem Statement

Liberty (.lib) files contain complex, hierarchical semiconductor characterization data, including timing constraints, power consumption, pin properties and operating conditions.

Manually navigating these files and extracting relevant numerical information can be time-consuming.

This project transforms raw Liberty files into structured, searchable knowledge and provides an interactive interface for querying semiconductor data.

## Dataset

| Parameter | Details |
|---|---|
| Technology | GF180MCU |
| Source | GF180MCU Open Source PDK |
| Domain | SRAM characterization |
| Liberty files | 60 |
| SRAM configurations | 64x8, 128x8, 256x8, 512x8 |
| Semantic chunks | 1,380 |
| Embedding dimensions | 384 |
| Vector database | ChromaDB |

## Key Features

- Custom Liberty file parser
- Hierarchical structured JSON extraction
- Domain-aware semantic chunking
- Metadata-filtered semantic retrieval
- Structured numerical table retrieval
- SRAM timing and power analysis
- Cross-configuration comparisons
- Source-grounded answer generation
- Query clarification and unavailable-data handling
- Attribute-aware clarification: fixed properties (area, memory organization, address width, pins) are answered without asking for process, voltage or temperature; only condition-dependent values (timing, power) ask for the conditions that are still missing
- Interactive Streamlit interface

## System Architecture

```mermaid
flowchart TD
    A[Raw Liberty Files] --> B[Custom Liberty Parser]
    B --> C[Structured JSON]
    C --> D[Domain-Aware Chunking]
    D --> E[Hugging Face Embeddings]
    E --> F[ChromaDB]
    D --> G[Structured Numerical Data]
    H[User Query] --> I[Structured Query Parser]
    I --> J[Metadata-Filtered Retrieval]
    F --> J
    G --> J
    J --> K[LLM Answer Generation]
    K --> L[Streamlit Interface]
```

LangGraph manages the application workflow and routes successful responses, clarification requests, unavailable-data responses and errors.

## Data Engineering Pipeline

The raw Liberty files are parsed into hierarchical JSON structures. Instead of relying on arbitrary fixed-length text splitting, the data is divided into meaningful semiconductor-specific entities.

| Chunk Type | Count |
|---|---:|
| Library overview | 60 |
| Cell overview | 60 |
| Pin | 420 |
| Timing arc | 660 |
| Power arc | 180 |
| **Total** | **1,380** |

Numerical lookup tables are retained separately from the embedded text within the structured chunk records to preserve their values and axis information.

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Data processing | Custom Liberty parser, NumPy, Pandas |
| Embeddings | Hugging Face all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| RAG framework | LangChain |
| Workflow orchestration | LangGraph |
| LLM inference | Groq |
| Query validation | Pydantic |
| Frontend | Streamlit |

## Example Queries

- What is the setup timing of CEN for 64x8 SRAM at TT, 25°C and 1.8V?
- Compare the leakage power of 64x8 and 512x8 SRAM at TT, 25°C and 1.8V.
- Show the rise constraint table for CEN in 256x8 SRAM at FF, 125°C and 1.98V.
- Explain the function of the CLK pin.

## Project Structure

```text
liberty-intelligence/
├── app.py
├── lib2json.py
├── rag_chunker.py
├── numerical_lookup.py
├── query_parser.py
├── retriever.py
├── rag_chain.py
├── rag_graph.py
├── attribute_registry.py
├── static_attributes.py
├── query_planner.py
├── test_attribute_routing.py
├── rag_json/
├── chroma_sram/
├── .streamlit/
├── requirements.txt
├── .env.example
└── README.md
```

## Local Installation

Python 3.11 is recommended.

```bash
git clone <repository-url>
cd liberty-intelligence
python -m venv .venv
```

Activate the virtual environment and install the dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file using `.env.example` as a template and configure your Groq API credentials.

Launch the application:

```bash
python -m streamlit run app.py
```

## Validation

- Successfully processed 60 Liberty files.
- Generated 1,380 semantic chunks.
- Verified chunk lengths against the embedding model's token limit.
- Tested metadata-filtered retrieval.
- Tested numerical table retrieval and SRAM leakage comparisons.
- Tested clarification and unavailable-data handling.

## Current Limitations

- Other Liberty files in the source repository contain no cell data and are not indexed.
- Numerical values are read from the stored tables. Retrieval and LLM-generated wording are not guaranteed to be error-free, so check important values against the source tables shown in the app.
- Educational prototype; not a replacement for production semiconductor sign-off tools.

## Future Scope

- Show plots of timing and power tables for quick visual comparison.
- Implement deterministic numerical interpolation.
- Develop a comprehensive RAG evaluation framework.
- Improve retrieval accuracy across larger semiconductor datasets.

## Dataset Attribution

The characterization data is derived from the GF180MCU Open Source PDK.

Copyright 2022 GlobalFoundries PDK Authors.

The original data is licensed under Apache License 2.0. See the accompanying licence and attribution files.

This is an independent educational project and is not affiliated with or endorsed by GlobalFoundries.