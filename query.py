
import os
import warnings

from dotenv import load_dotenv
from colorama import Fore

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.load import dumps, loads


warnings.filterwarnings("ignore")

load_dotenv()

# USER AGENT
os.environ["USER_AGENT"] = os.getenv(
    "USER_AGENT", "MyRAGProject/1.0"
)


# CHECK GEMINI API KEY

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Gemini API key not found. Check your .env file.")


# LLM

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GEMINI_API_KEY,
    temperature=0
)


# MULTI-QUERY GENERATION PROMPT

template = """You are a helpful assistant that generates multiple search
queries based on a single input query.

Generate multiple search queries related to: {question}

Output (4 queries):
"""

prompt_rag_fusion = ChatPromptTemplate.from_template(template)


# GENERATION PROMPT

prompt_template = """Answer the following question based on this context:

{context}

Question: {question}

Answer:
"""

prompt = ChatPromptTemplate.from_template(prompt_template)


# INDEXING

# Load blog

loader = WebBaseLoader(
    web_paths=("https://blog.langchain.dev/deconstructing-rag/",)
)

blog_docs = loader.load()

print("Documents loaded:", len(blog_docs))

if not blog_docs or not blog_docs[0].page_content.strip():
    raise ValueError("No webpage text extracted. Check the URL.")


# Split documents

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

splits = text_splitter.split_documents(blog_docs)

print("Number of chunks:", len(splits))

if not splits:
    raise ValueError("No document chunks created.")


# CREATE GEMINI EMBEDDINGS

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GEMINI_API_KEY
)


# CREATE VECTOR DATABASE

vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings
)

retriever = vectorstore.as_retriever()


# RETRIEVAL: GENERATE MULTIPLE QUERIES

generate_queries = (
    prompt_rag_fusion
    | llm
    | StrOutputParser()
    | (lambda x: [
        line.strip()
        for line in x.split("\n")
        if line.strip()
    ])
)


# RECIPROCAL RANK FUSION

def reciprocal_rank_fusion(results: list[list], k=60):
    """Combine multiple ranked document lists using RRF."""

    # Initialize dictionary to store fused scores
    fused_scores = {}

    # Iterate through each list of ranked documents
    for docs in results:

        # Iterate through each document and its rank
        for rank, doc in enumerate(docs):

            # Serialize document
            doc_str = dumps(doc)

            # Initialize score if document is new
            if doc_str not in fused_scores:
                fused_scores[doc_str] = 0

            # Calculate and accumulate RRF score
            fused_scores[doc_str] += 1 / (rank + k)

    # Sort documents by fused score
    reranked_results = [
        (loads(doc), score)
        for doc, score in sorted(
            fused_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
    ]

    return reranked_results


# FORMAT DOCUMENTS

def format_docs(docs):
    """Convert documents into a single text."""

    return "\n\n".join(
        doc.page_content
        for doc in docs
    )


# QUERY

def query(user_query):

    # RETRIEVAL AND RAG FUSION CHAIN

    retrieval_chain_rag_fusion = (
        generate_queries
        | retriever.map()
        | reciprocal_rank_fusion
    )

    # Retrieve and rerank documents

    docs_with_scores = retrieval_chain_rag_fusion.invoke(
        {"question": user_query}
    )

    print(
        f"{Fore.CYAN}{len(docs_with_scores)} documents retrieved{Fore.RESET}"
    )

    # Extract only Document objects from (Document, score) tuples

    docs = [
        doc
        for doc, score in docs_with_scores
    ]

    # GENERATION CHAIN

    final_rag_chain = (
        {
            "context": lambda x: format_docs(docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return final_rag_chain.invoke(user_query)
