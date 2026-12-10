
from typing_extensions import TypedDict
from langchain.schema import Document
from langgraph.graph import END, StateGraph
from pprint import pprint
from typing import List
from colorama import Fore
from query import retriever, assess_retrieved_docs, rewrite_query, search_web, generate_answer

# https://github.com/langchain-ai/langgraph/tree/main?ref=blog.langchain.dev

class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    question: str
    generation: str
    web_search: str
    documents: List[Document]


workflow = StateGraph(GraphState)


# NODES

def retrieve_documents(state):
    print(f"{Fore.MAGENTA}---RETRIEVE---{Fore.RESET}")

    question = state["question"]

    # Retrieval
    documents = retriever.invoke(question)

    return {"documents": documents}


def grade_documents(state):
    print(f"{Fore.CYAN}---ASSESS RELEVANCE TO QUESTION---{Fore.RESET}")

    question = state["question"]
    documents = state["documents"]

    # Score each doc
    binary_score, filtered_documents = assess_retrieved_docs(
        question, documents
    )

    web_search = "Yes" if binary_score == "no" else "No"

    return {
        "documents": filtered_documents,
        "web_search": web_search
    }


def rewrite_query(state):
    print(f"{Fore.BLUE}---REVISE QUERY---{Fore.RESET}")

    question = state["question"]

    # Re-write question
    better_question = rewrite_query(question)

    return {"question": better_question}


def web_search_node(state):
    print(f"{Fore.MAGENTA}---WEB SEARCH---{Fore.RESET}")

    question = state["question"]
    documents = state["documents"]

    # Web search
    web_results = search_web(question)

    documents.append(web_results)

    return {"documents": documents}


def generation_answer(state):
    print(f"{Fore.GREEN}---GENERATE---{Fore.RESET}")

    question = state["question"]
    documents = state["documents"]

    # RAG generation
    generation = generate_answer(documents, question)

    return {"generation": generation}


# EDGES

def decide_to_search_the_web(state):
    print("---ASSESS GRADED DOCUMENTS---")

    web_search = state["web_search"]

    if web_search == "Yes":
        print("---DECISION: SEARCH THE WEB ---")
        return "rewrite_query"

    else:
        print("---DECISION: GENERATE ANSWER---")
        return "generate"


def generate(state):
    return "generate"


# Define the nodes

workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("web_search", web_search_node)
workflow.add_node("generate", generation_answer)


# Build graph

workflow.set_entry_point("retrieve")

workflow.add_edge("retrieve", "grade_documents")

workflow.add_conditional_edges(
    "grade_documents",
    decide_to_search_the_web,
    {
        "rewrite_query": "rewrite_query",
        "generate": "generate"
    }
)

workflow.add_edge("rewrite_query", "web_search")
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)


# Compile

app = workflow.compile()


def query(query):
    # Run
    inputs = {
        "question": query,
        "generation": "",
        "web_search": "",
        "documents": []
    }

    final_state = app.invoke(inputs)

    # Final generation
    return final_state["generation"]


if __name__ == "__main__":
    response = query("What is RAG?")
    print(response)
