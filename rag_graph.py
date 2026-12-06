
from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END

from rag_chain import LibertyRAG


# 1. Define the application state

class RAGState(TypedDict, total=False):

    question: str
    status: str
    answer: str
    parsed_query: dict
    sources: list
    retrieval: Any
    error: str


# 2. Define the graph

class LibertyRAGGraph:

    def __init__(self):

        self.rag = LibertyRAG()

        builder = StateGraph(RAGState)

        # Register nodes

        builder.add_node(
            "process_question",
            self.process_question
        )

        builder.add_node(
            "success",
            self.success_node
        )

        builder.add_node(
            "clarification",
            self.clarification_node
        )

        builder.add_node(
            "no_results",
            self.no_results_node
        )

        builder.add_node(
            "error",
            self.error_node
        )

        # Entry point

        builder.add_edge(
            START,
            "process_question"
        )

        # Conditional routing

        builder.add_conditional_edges(
            "process_question",
            self.route_response,
            {
                "success": "success",
                "clarification": "clarification",
                "no_results": "no_results",
                "error": "error",
            }
        )

        # Exit points

        for node in [
            "success",
            "clarification",
            "no_results",
            "error"
        ]:
            builder.add_edge(node, END)

        self.graph = builder.compile()


    # 3. Execute the existing RAG pipeline

    def process_question(self, state: RAGState):

        try:

            result = self.rag.answer(
                state["question"]
            )

            return result

        except Exception as error:

            return {
                "status": "error",
                "error": str(error),
                "answer": (
                    "Unable to process the question. "
                    "Please check the application logs."
                ),
                "sources": [],
                "retrieval": None,
            }


    # 4. Select the next node

    def route_response(self, state: RAGState):

        status = state.get("status", "error")

        if status in [
            "success",
            "clarification",
            "no_results"
        ]:
            return status

        return "error"


    # 5. Response nodes

    def success_node(self, state: RAGState):
        return {"status": "success"}


    def clarification_node(self, state: RAGState):
        return {"status": "clarification"}


    def no_results_node(self, state: RAGState):
        return {"status": "no_results"}


    def error_node(self, state: RAGState):
        return {"status": "error"}


    # 6. Public interface

    def ask(self, question: str):

        return self.graph.invoke({
            "question": question
        })
