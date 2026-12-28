"""Phase 7: the retrieval steps as a LangGraph graph, so a missed search can loop back and try again.

    START -> search -> check_chunks --answers / small_talk / failed / tries used up--> END
               ^          |
               |          not_found (and a retry left)
               |          v
               +----- reword       (a differently worded query; none possible -> END)

Nodes are the steps, edges decide what runs next, and the State below is passed from node to node.
Answering stays outside the graph (answer_worker.py): it streams to the page and is saved with the
queue's claim token, which a graph node shouldn't own.

Corrective RAG: check what was found, and search again when it missed, instead of answering
"I couldn't find this" on the first miss.
"""

import logging
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app import chunk_check, retrieval
from app.config import get_settings
from app.models import Message
from app.retrieval import Source

settings = get_settings()
logger = logging.getLogger("app.rag_graph")


class State(TypedDict, total=False):
    # inputs
    user_id: int
    question: str
    history: list[Message]
    # filled in by the nodes
    queries: list[str]  # every search query tried, first one first
    next_query: str | None  # set by reword: what the next search uses
    found: retrieval.Retrieval
    sources: list[Source]  # what the answer gets: all of the last search's chunks, or none
    reason: str  # the chunk checker's last reason
    retries: int


async def search(state: State) -> State:
    found = await retrieval.retrieve(state["user_id"], state["question"], state["history"], state.get("next_query"))
    return {"found": found, "queries": state.get("queries", []) + [found.question]}


async def check_chunks(state: State) -> State:
    if state["found"].ready_documents == 0:  # no PDFs: the worker answers with a fixed message
        return {"sources": [], "reason": "no_documents"}
    result = await chunk_check.check(state["found"].question, state["found"].sources)
    return {"sources": result.sources, "reason": result.reason}


async def reword(state: State) -> State:
    query = await retrieval.retry_query(state["question"], state["queries"])
    logger.info("search retry", extra={"retry": state.get("retries", 0) + 1, "reworded": query is not None})
    return {"next_query": query, "retries": state.get("retries", 0) + 1}


def after_check(state: State) -> str:
    if state["reason"] == "not_found" and state.get("retries", 0) < settings.search_retries:
        return "reword"
    return END


def after_reword(state: State) -> str:
    return "search" if state["next_query"] else END  # no new wording: keep the "not found" result


def build():
    graph = StateGraph(State)
    graph.add_node("search", search)
    graph.add_node("check_chunks", check_chunks)
    graph.add_node("reword", reword)
    graph.add_edge(START, "search")
    graph.add_edge("search", "check_chunks")
    graph.add_conditional_edges("check_chunks", after_check, ["reword", END])
    graph.add_conditional_edges("reword", after_reword, ["search", END])
    return graph.compile()


_graph = build()


async def run(user_id: int, question: str, history: list[Message]) -> State:
    """The final state: found (the last search), sources for the answer, reason, queries tried."""
    return await _graph.ainvoke({"user_id": user_id, "question": question, "history": history})
