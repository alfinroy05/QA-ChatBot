
import os
import warnings

from dotenv import load_dotenv
from colorama import Fore, init

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma

from langchain_text_splitters import CharacterTextSplitter

from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate
)

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


warnings.filterwarnings("ignore")
init(autoreset=True)


# LOAD ENVIRONMENT VARIABLES
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "Gemini API key not found. Please check your .env file."
    )


# MODEL CONFIGURATION
LANGUAGE_MODEL = "gemini-3.5-flash-lite"


# CREATE THE PROMPT TEMPLATE
template = """
You are a customer support specialist.

Answer the user's question based on the provided context.
Assist users with general inquiries and technical issues.

If the answer is not available in the context,
clearly say that you could not find the information
in the provided document.

Context:
{context}
"""

system_message_prompt = SystemMessagePromptTemplate.from_template(template)

human_message_prompt = HumanMessagePromptTemplate.from_template(
    template="{question}"
)

chat_prompt_template = ChatPromptTemplate.from_messages(
    [system_message_prompt, human_message_prompt]
)


# LOAD THE GEMINI MODEL
model = ChatGoogleGenerativeAI(
    model=LANGUAGE_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0
)


# FORMAT RETRIEVED DOCUMENTS
def format_docs(docs):
    return "\n\n".join(
        [document.page_content for document in docs]
    )


# LOAD AND SPLIT DOCUMENTS
def load_documents():
    """Load a text file and split it into smaller chunks."""

    raw_documents = TextLoader(
        "./docs/user-manual.txt",
        encoding="utf-8"
    ).load()

    text_splitter = CharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=0
    )

    documents = text_splitter.split_documents(raw_documents)

    return documents


# CREATE EMBEDDINGS AND VECTOR STORE
def load_embeddings(documents, user_query):

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=GEMINI_API_KEY
    )

    db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings
    )

    retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

    return retriever


# GENERATE RESPONSE USING GEMINI
def generate_response(retriever, query):

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | chat_prompt_template
        | model
        | StrOutputParser()
    )

    return chain.invoke(query)


# PROCESS THE USER QUERY
def query(user_query):

    documents = load_documents()

    retriever = load_embeddings(
        documents,
        user_query
    )

    response = generate_response(
        retriever,
        user_query
    )

    return response


# MAIN MENU
def start():

    instructions = (
        "Type your question and press ENTER. "
        "Type 'x' to go back to the MAIN menu.\n"
    )

    print(
        Fore.BLUE
        + "\n\x1B[3m"
        + instructions
        + "\x1B[0m"
    )

    print("MENU")
    print("====")
    print("[1]- Ask a question")
    print("[2]- Exit")

    choice = input("Enter your choice: ")

    if choice == "1":
        ask()

    elif choice == "2":
        print("Goodbye!")
        exit()

    else:
        print("Invalid choice")
        start()


# ACCEPT USER QUESTIONS
def ask():

    while True:

        user_input = input("\nQ: ")

        if user_input.lower() == "x":
            start()
            return

        else:
            response = query(user_input)

            print(
                Fore.BLUE
                + f"A: {response}"
            )

            print(
                Fore.WHITE
                + "\n-------------------------------------------------"
            )


# MAIN EXECUTION
if __name__ == "__main__":
    start()
