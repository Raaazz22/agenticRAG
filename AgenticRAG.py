from langchain_community.document_loaders import PyPDFLoader
from langgraph.graph import StateGraph,START,END,message
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool
from typing import Annotated,TypedDict
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()


# Create LLM CLIENT
import os
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

from langchain_groq import ChatGroq

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY
)

## PDF loader
input_pdf = "sample_pdf.pdf"
loader = PyPDFLoader(input_pdf)
docs = loader.load()
print("Doc Length : " ,len(docs))

#chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
chunks = text_splitter.create_documents([page.page_content for page in docs])
print("Total Chunks :",len(chunks))


## Embedding Generations
from langchain_huggingface import HuggingFaceEmbeddings

embedder = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

## Vector Store
vector_store = Chroma(
    collection_name="my_docs",
    persist_directory="./chroma_db",
    embedding_function=embedder,
)

vector_store.add_documents(docs)

retriever = vector_store.as_retriever(
        search_kwargs={"k": 1}
    )

@tool
def rag_tool(query: str):
    """
    Search the PDF and return relevant information.

    Args:
        query: User question about the PDF.
    """
    results = retriever.invoke(query)

    context = [doc.page_content for doc in results]
    metadata = [doc.metadata for doc in results]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
    }

tools = [rag_tool]

## Creat State
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]

llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    return {
        "messages": [
            llm_with_tools.invoke(
                state["messages"]
            )
        ]
    }

from langgraph.prebuilt import ToolNode, tools_condition

graph = StateGraph(State)

graph.add_node("chatbot", chatbot)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "chatbot")

graph.add_conditional_edges(
    "chatbot",
    tools_condition
)

graph.add_edge("tools", "chatbot")

agent = graph.compile()

while True:

    query = input("Enter your query : ")
    if query:
        result = agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        query 
                        
                        
                    )
                ]
            }
        )

        print(result["messages"][-1].content)
