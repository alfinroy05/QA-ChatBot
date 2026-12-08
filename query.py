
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

# CHECK GEMINI API KEY

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Gemini API key not found. Check your .env file.")

# USER AGENT

os.environ["USER_AGENT"] = os.getenv(
    "USER_AGENT", "MyRAGProject/1.0"
)


# LLM

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GEMINI_API_KEY,
    temperature=0
)


# MULTI-QUERY PROMPT

template = """You are an AI language model assistant. Your task is to generate five
different versions of the given user question to retrieve relevant documents from a vector
database. By generating multiple perspectives on the user question, your goal is to help
the user overcome some of the limitations of distance-based similarity search.

Provide these alternative questions separated by newlines.

Original question: {question}
"""

multi_query_prompt = ChatPromptTemplate.from_template(template)


# GENERATION PROMPT

rag_template = """Answer the following question based on this context:

{context}

Question: {question}

Answer:
"""

rag_prompt = ChatPromptTemplate.from_template(rag_template)


# INDEXING

# Load blog without restricting HTML classes

loader = WebBaseLoader(
    web_paths=("https://blog.langchain.dev/deconstructing-rag/",)
)

blog_docs = loader.load()

print("Documents loaded:", len(blog_docs))

# Check whether webpage content was extracted

if not blog_docs or not blog_docs[0].page_content.strip():
    raise ValueError("No webpage text extracted. Check the URL or webpage access.")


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

test_embedding = embeddings.embed_query("Hello Gemini")

print("Embedding length:", len(test_embedding))


# CREATE VECTOR DATABASE

vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings
)

retriever = vectorstore.as_retriever()


# RETRIEVAL: MULTI-QUERY

def generate_multi_queries():
    """Generate multiple queries given a user input."""

    return (
        multi_query_prompt
        | llm
        | StrOutputParser()
        | (lambda x: [
            line.strip()
            for line in x.split("\n")
            if line.strip()
        ])
    )


# REMOVE DUPLICATE DOCUMENTS

def get_unique_union(documents: list[list]):
    """Combine retrieved documents and remove duplicates."""

    flattened_docs = [
        dumps(doc)
        for sublist in documents
        for doc in sublist
    ]

    unique_docs = list(set(flattened_docs))

    return [
        loads(doc)
        for doc in unique_docs
    ]


# FORMAT DOCUMENTS

def format_docs(docs):
    """Convert retrieved documents into a single text."""

    return "\n\n".join(
        doc.page_content
        for doc in docs
    )


# QUERY

def query(user_query):

    # Retrieval Multi-Query Chain

    retrieval_chain = (
        generate_multi_queries()
        | retriever.map()
        | get_unique_union
    )

    docs = retrieval_chain.invoke(
        {"question": user_query}
    )

    print(
        f"{Fore.CYAN}{len(docs)} documents retrieved{Fore.RESET}"
    )

    # Generation Chain

    final_rag_chain = (
        {
            "context": lambda x: format_docs(docs),
            "question": RunnablePassthrough()
        }
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    return final_rag_chain.invoke(user_query)

