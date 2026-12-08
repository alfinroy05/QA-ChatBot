
import os
import warnings
import bs4

from dotenv import load_dotenv
from colorama import Fore


from operator import itemgetter

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langsmith import Client
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from utils import format_qa_pair, format_qa_pairs


warnings.filterwarnings("ignore")

load_dotenv()


# CHECK GEMINI API KEY

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "Gemini API key not found. Please check your .env file."
    )


# LLM

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GEMINI_API_KEY,
    temperature=0
)


# LOAD DOCUMENTS

loader = WebBaseLoader(
    "https://blog.langchain.dev/reflection-agents/"
)

blog_docs = loader.load()

print("Documents loaded:", len(blog_docs))

if not blog_docs or not any(doc.page_content.strip() for doc in blog_docs):
    raise ValueError(
        "No document content was loaded. Please check the webpage URL."
    )

print("Document length:", len(blog_docs[0].page_content))


# SPLIT DOCUMENTS

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

splits = text_splitter.split_documents(blog_docs)

print("Number of chunks:", len(splits))

if not splits:
    raise ValueError(
        "No text chunks were created. Check the loaded documents."
    )


# CREATE EMBEDDINGS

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


# CREATE RETRIEVER

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# HELPER FUNCTION TO FORMAT DOCUMENTS

def format_docs(docs):
    return "\n\n".join(
        document.page_content for document in docs
    )


# 1. DECOMPOSITION

template = """You are a helpful assistant trained to generate
multiple sub-questions related to an input question.

The goal is to break down the input into a set of sub-problems
or sub-questions that can be answered in isolation.

Generate multiple search queries related to: {question}

Output (3 queries):
"""

prompt_decomposition = ChatPromptTemplate.from_template(template)


def generate_sub_questions(user_query):
    """Generate sub-questions based on the user's query."""

    generate_queries_decomposition = (
        prompt_decomposition
        | llm
        | StrOutputParser()
        | (lambda x: [
            line.strip()
            for line in x.split("\n")
            if line.strip()
        ])
    )

    sub_questions = generate_queries_decomposition.invoke(
        {"question": user_query}
    )

    questions_str = "\n".join(sub_questions)

    print(
        Fore.MAGENTA
        + "===== SUBQUESTIONS: ====="
        + Fore.RESET
    )

    print(Fore.WHITE + questions_str + Fore.RESET + "\n")

    return sub_questions


# 2. ANSWER SUBQUESTIONS RECURSIVELY

template = """Here is the question you need to answer:

---
{sub_question}
---

Here are any available background question + answer pairs:

---
{q_a_pairs}
---

Here is additional context relevant to the question:

---
{context}
---

Use the above context and any background question + answer pairs
to answer the question:

{sub_question}
"""

prompt_qa = ChatPromptTemplate.from_template(template)


def generate_qa_pairs(sub_questions):
    """Generate Q&A pairs using previous answers as background."""

    q_a_pairs = ""

    for sub_question in sub_questions:

        generate_qa = (
            {
                "context": itemgetter("sub_question")
                | retriever
                | format_docs,

                "sub_question": itemgetter("sub_question"),

                "q_a_pairs": itemgetter("q_a_pairs")
            }
            | prompt_qa
            | llm
            | StrOutputParser()
        )

        answer = generate_qa.invoke(
            {
                "sub_question": sub_question,
                "q_a_pairs": q_a_pairs
            }
        )

        q_a_pair = format_qa_pair(sub_question, answer)

        q_a_pairs = q_a_pairs + "\n---\n" + q_a_pair

    return q_a_pairs


# 3. ANSWER EACH SUBQUESTION INDIVIDUALLY USING RAG

# RAG prompt from LangChain Hub

client = Client()

prompt_rag = client.pull_prompt(
    "rlm/rag-prompt",
    dangerously_pull_public_prompt=True
)


def retrieve_and_rag(prompt_rag, sub_questions):
    """Retrieve documents and generate answers for each sub-question."""

    rag_results = []

    for sub_question in sub_questions:

        retrieved_docs = retriever.invoke(sub_question)

        answer_chain = (
            prompt_rag
            | llm
            | StrOutputParser()
        )

        answer = answer_chain.invoke(
            {
                "question": sub_question,
                "context": format_docs(retrieved_docs)
            }
        )

        rag_results.append(answer)

    return rag_results, sub_questions


# 4. SUMMARIZE AND ANSWER THE ORIGINAL QUESTION

template = """Here is a set of question and answer pairs:

{context}

Use these to synthesize a complete answer to the original question:

{question}
"""

prompt = ChatPromptTemplate.from_template(template)


# MAIN QUERY FUNCTION

def query(user_query):
    """Generate a final answer using decomposition and RAG."""

    # Generate smaller questions
    sub_questions = generate_sub_questions(user_query)

    # Generate sequential Q&A pairs
    q_a_pairs = generate_qa_pairs(sub_questions)

    # Retrieve documents and answer each sub-question
    answers, questions = retrieve_and_rag(
        prompt_rag,
        sub_questions
    )

    # Format individual RAG answers
    rag_context = format_qa_pairs(questions, answers)

    # Combine both sets of Q&A information
    context = (
        "Sequential Q&A pairs:\n"
        + q_a_pairs
        + "\n\nIndividual RAG answers:\n"
        + rag_context
    )

    # Generate final answer
    final_rag_chain = (
        prompt
        | llm
        | StrOutputParser()
    )

    return final_rag_chain.invoke(
        {
            "question": user_query,
            "context": context
        }
    )
