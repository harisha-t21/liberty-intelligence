
import json
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from query_parser import (
    SRAMQuery,
    SearchFilters,
    load_dataset_values,
    validate_filters,
)

from numerical_lookup import NumericalLookup


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_sram"

CONFIG_FILE = DB_PATH / "embedding_config.json"


# Map general timing requests to Liberty timing types

TIMING_MAPPING = {
    "setup": ["setup_rising", "setup_falling"],
    "hold": ["hold_rising", "hold_falling"],
    "delay": ["rising_edge", "falling_edge"],
}


def merge_filters(common, target):

    shared = common.model_dump(exclude_none=True)
    specific = target.model_dump(exclude_none=True)

    for key, value in specific.items():

        if key in shared and shared[key] != value:
            raise ValueError(
                f"Conflicting comparison filter: {key}"
            )

    return SearchFilters(**{**shared, **specific})


def build_filters(filters, catalog):

    validate_filters(filters, catalog)

    parameters = filters.model_dump(exclude_none=True)

    conditions = []

    for field, value in parameters.items():

        # Table names exist in structured JSON,
        # not in ChromaDB metadata.

        if field == "table_name":
            continue

        # Convert setup/hold/delay to actual timing types.

        if field == "timing_type" and value in TIMING_MAPPING:

            available = [
                t for t in TIMING_MAPPING[value]
                if t in catalog["timing_type"]
            ]

            if not available:
                raise ValueError(
                    f"No supported timing types for {value}"
                )

            if len(available) == 1:
                conditions.append({
                    field: {"$eq": available[0]}
                })
            else:
                conditions.append({
                    field: {"$in": available}
                })

        else:
            conditions.append({
                field: {"$eq": value}
            })

    if not conditions:
        return None

    if len(conditions) == 1:
        return conditions[0]

    return {"$and": conditions}


class SRAMRetriever:

    def __init__(self):

        if not CONFIG_FILE.exists():
            raise FileNotFoundError(
                f"Embedding configuration missing: {CONFIG_FILE}"
            )

        with open(CONFIG_FILE, encoding="utf-8") as f:
            config = json.load(f)

        self.catalog = load_dataset_values()

        self.embeddings = HuggingFaceEmbeddings(
            model_name=config["model_name"],
            model_kwargs={"device": "cpu"},
            encode_kwargs={
                "normalize_embeddings":
                    config["normalize_embeddings"]
            },
        )

        self.vectorstore = Chroma(
            collection_name=config["collection_name"],
            embedding_function=self.embeddings,
            persist_directory=str(DB_PATH),
            create_collection_if_not_exists=False,
        )

        self.lookup = NumericalLookup()


    def find_candidates(self, filters):

        where = build_filters(filters, self.catalog)

        records = self.vectorstore.get(
            where=where,
            include=[],
        )

        candidate_ids = records["ids"]

        # Apply exact table-name filtering using JSONL.

        if filters.table_name:

            candidate_ids = [
                chunk_id
                for chunk_id in candidate_ids
                if filters.table_name
                in self.lookup.list_tables(chunk_id)
            ]

        return candidate_ids, where


    def search(self, question, filters, k=5):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if k < 1:
            raise ValueError("k must be at least 1.")

        candidate_ids, where = self.find_candidates(
            filters
        )

        response = {
            "filters": filters.model_dump(
                exclude_none=True
            ),
            "chroma_filter": where,
            "candidate_count": len(candidate_ids),
            "results": [],
        }

        if not candidate_ids:
            return response

        matches = self.vectorstore.similarity_search_with_score(
            query=question,
            k=min(k, len(candidate_ids)),
            filter={
                "chunk_id": {"$in": candidate_ids}
            },
        )

        for document, distance in matches:

            chunk_id = document.metadata["chunk_id"]

            chunk = self.lookup.get_chunk(chunk_id)

            result = {
                "chunk_id": chunk_id,
                "distance": float(distance),
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "data": chunk["data"],
                "selected_table": None,
            }

            if filters.table_name:

                result["selected_table"] = (
                    self.lookup.get_table(
                        chunk_id,
                        filters.table_name,
                    )
                )

            response["results"].append(result)

        return response


    def retrieve(self, question, parsed, k=5):

        groups = []

        if parsed.intent == "comparison":

            for target in parsed.comparison_targets:

                filters = merge_filters(
                    parsed.filters,
                    target,
                )

                groups.append(
                    self.search(question, filters, k)
                )

        else:

            groups.append(
                self.search(
                    question,
                    parsed.filters,
                    k,
                )
            )

        return {
            "question": question,
            "intent": parsed.intent,
            "groups": groups,
        }
