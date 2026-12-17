from langgraph.graph import StateGraph, START, END
from src.schemas import QueryState
from src.nodes import guard, retrieve, grade, rewrite, rewrite_s, generate, check_grounded, fallback
import sys
from src.config import CONFIG

MAX_RETRIES = CONFIG["graph"]["max_retries"]

def is_relevant(state: QueryState):
    if state["relevant"] or state["retries"] >= MAX_RETRIES:
        return "generate"
    else:
        return "rewrite"

def is_rewrite_needed(state: QueryState):
    if not state["answer"]["found"] and state["retries"] < MAX_RETRIES:
        return "rewrite"
    else:
        return "check_grounded"

def is_grounded(state: QueryState):
    if state["grounded"]:
        return "end"
    else:
        return "fallback"

stateGraph = StateGraph(QueryState)

# Build and compile the graph
# create all graph nodes
for name, func in [("guard", guard), ("retrieve", retrieve), ("grade", grade),
                 ("rewrite", rewrite), ("rewrite_s", rewrite_s), ("generate", generate),
                 ("check_grounded", check_grounded), ("fallback", fallback)]:
    stateGraph.add_node(name, func)

# create all connections
stateGraph.add_edge(START, "guard")
stateGraph.add_edge("guard", "retrieve")
stateGraph.add_edge("retrieve", "grade")
stateGraph.add_conditional_edges("grade",
                                is_relevant,
                                {
                                    "generate" : "generate",
                                    "rewrite" : "rewrite"
                                }
                                )

stateGraph.add_edge("rewrite_s", "retrieve")

stateGraph.add_conditional_edges("generate",
                    is_rewrite_needed,
                    {
                        "rewrite" : "rewrite",
                        "check_grounded" : "check_grounded"
                    }
                    )

stateGraph.add_edge("rewrite", "retrieve")
stateGraph.add_conditional_edges("check_grounded",
                                 is_grounded,
                                 {
                                     "end" : END,
                                     "fallback" : "fallback"
                                 }
                                )

# small "fallback" node that sets the "Insufficient policy data" answer → END
stateGraph.add_edge("fallback", END)

app = stateGraph.compile()


if __name__ == "__main__":
    from src.log import setup_logging
    setup_logging()
    res = app.invoke({"query": "What is the 2025 premium rate for direct contributors?"})
    print(res['answer'])