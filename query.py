
import os
import warnings

from dotenv import load_dotenv
from colorama import Fore

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field

warnings.filterwarnings("ignore")

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is missing from .env")

os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY
os.environ["USER_AGENT"] = os.getenv("USER_AGENT", "MyRAGProject/1.0")


# Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GEMINI_API_KEY,
    temperature=0
)


#### INDEXING ####

urls = [
    "https://blog.langchain.dev/deconstructing-rag/",
    "https://blog.langchain.dev/enhancing-rag-based-applications-accuracy-by-constructing-and-leveraging-knowledge-graphs/",
    "https://blog.langchain.dev/graph-based-metadata-filtering-for-improving-vector-search-in-rag-applications/",
]

docs = [WebBaseLoader(url).load() for url in urls]

# Flatten the nested list
docs_list = [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250,
    chunk_overlap=0
)

doc_splits = text_splitter.split_documents(docs_list)

if not doc_splits:
    raise ValueError("No document chunks created. Check the webpage URLs.")

# Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GEMINI_API_KEY
)

vectorstore = Chroma.from_documents(
    documents=doc_splits,
    collection_name="rag-chroma",
    embedding=embeddings,
)

retriever = vectorstore.as_retriever()


#### RETRIEVAL GRADER ####

class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question: 'yes' or 'no'"
    )


# Gemini structured output
structured_llm_grader = llm.with_structured_output(GradeDocuments)


# Grader prompt
grader_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an evaluator determining the relevance of a retrieved document
        to a user's question.

        If the document contains keywords or semantic meaning related to the
        question, mark it as relevant.

        Assign a binary score of 'yes' or 'no'."""
    ),
    (
        "human",
        "Question: {question}\n\nDocument: {documents}"
    )
])


def get_score(result: GradeDocuments) -> str:
    return result.binary_score


#### QUESTION REWRITER ####

re_write_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Given a user's question, rewrite or rephrase it to optimize
        the query for retrieving relevant information and generating
        a better answer."""
    ),
    (
        "human",
        "{question}"
    )
])


#### WEB SEARCH TOOL ####

web_search_tool = TavilySearchResults(k=3)


#### GENERATE ANSWER ####

# Local RAG prompt instead of hub.pull()
rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an assistant answering questions using the provided context.

        Use the context to answer the question.
        If the context does not contain enough information, say so.
        Do not make up information.

        Context:
        {context}"""
    ),
    (
        "human",
        "{question}"
    )
])


#### RETRIEVE AND ASSESS ####

def assess_retrieved_docs(query):
    """Retrieve and assess the relevance of documents."""

    retrieval_grader = (
        grader_prompt
        | structured_llm_grader
        | get_score
    )

    docs = retriever.invoke(query)

    if not docs:
        return "no", []

    # Grade the first retrieved document
    doc_txt = docs[0].page_content

    binary_score = retrieval_grader.invoke({
        "question": query,
        "documents": doc_txt
    })

    return binary_score, docs


#### REWRITE AND OPTIMIZE ####

def rewrite_query(query):
    """Rewrite and optimize the user query."""

    question_rewriter = (
        re_write_prompt
        | llm
        | StrOutputParser()
    )

    return question_rewriter.invoke({
        "question": query
    })


#### SEARCH THE WEB ####

def search_web(query):
    """Search the web for additional information."""

    search_results = web_search_tool.invoke({
        "query": query
    })

    print(search_results)

    web_results = "\n\n".join(
        [d["content"] for d in search_results]
    )

    return Document(page_content=web_results)


#### FORMAT DOCUMENTS ####

def format_docs(docs):

    if isinstance(docs, Document):
        docs = [docs]

    return "\n\n".join(
        doc.page_content for doc in docs
    )


#### GENERATE ANSWER ####

def generate_answer(docs, query):

    rag_chain = (
        rag_prompt
        | llm
        | StrOutputParser()
    )

    context = format_docs(docs)

    return rag_chain.invoke({
        "context": context,
        "question": query
    })


#### MAIN QUERY FUNCTION ####

def query(query):
    """Retrieve, grade, rewrite, and generate an answer."""

    binary_score, docs = assess_retrieved_docs(query)

    print(f"Relevance score: {binary_score}")

    print(
        f"{Fore.YELLOW}Rewriting the query for content generation."
        f"{Fore.RESET}"
    )

    optimized_query = rewrite_query(query)

    if binary_score == "no":

        print(
            f"{Fore.MAGENTA}Retrieved documents are irrelevant. "
            f"Searching the web for additional information."
            f"{Fore.RESET}"
        )

        docs = search_web(optimized_query)

    return generate_answer(docs, optimized_query)


# Run the program
if __name__ == "__main__":

    user_query = input("Enter your question: ")

    answer = query(user_query)

    print("\n===== FINAL ANSWER =====\n")
    print(answer)
