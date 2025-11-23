import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# LangChain & Pinecone Imports
from langchain.chat_models import init_chat_model
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain.schema import StrOutputParser
from pinecone import Pinecone

# Load Env (For local testing only. On HF, use 'Secrets')
load_dotenv()

app = FastAPI(title="Pakistan Constitution RAG API")

# --- Pydantic Model for Input ---
class QueryRequest(BaseModel):
    question: str

# --- Global Variables for RAG Chain ---
rag_chain = None

# --- Startup Event ---
@app.on_event("startup")
async def startup_event():
    global rag_chain
    
    # 1. Validate Keys
    groq_api_key = os.getenv("GROQ_API_KEY")
    google_api_key = os.getenv("GOOGLE_API_KEY")
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    index_name = "constitution-index" # Must match your existing index name

    if not (groq_api_key and google_api_key and pinecone_api_key):
        raise RuntimeError("API Keys are missing in Environment Variables!")

    # 2. Initialize Models
    model = init_chat_model("groq:llama-3.1-8b-instant")
    
    embed_model = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=google_api_key,
        task_type="retrieval_document"
    )

    # 3. Connect to EXISTING Pinecone Index
    # We do NOT create index or load PDF here. That is done via 'ingestion.py' locally.
    pc = Pinecone(api_key=pinecone_api_key)
    
    vector_store = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embed_model
    )

    # 4. Setup Retriever
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 3})

    # 5. Setup Prompt
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a helpful and knowledgeable legal assistant well-versed in the Constitution of Pakistan.
Your job is to answer questions strictly based on the given context. If the context does not contain enough information, say "The context is insufficient to answer this question."

Always include the Article or Section number in your answer if available in the context.

Use a formal, yet simple and understandable legal tone suitable for a Pakistani legal audience.

--------------------
Context:
{context}

Question:
{question}

Answer:"""
    )

    # 6. Build Chain
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
        | prompt_template
        | model
        | StrOutputParser()
    )
    print("✅ RAG Chain Initialized Successfully")

# --- API Endpoints ---

@app.get("/")
def home():
    return {"status": "active", "message": "Constitution RAG API is running"}

@app.post("/ask")
async def ask_question(request: QueryRequest):
    global rag_chain
    if not rag_chain:
        raise HTTPException(status_code=500, detail="RAG Chain not initialized")
    
    try:
        response = rag_chain.invoke(request.question)
        return {"answer": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# To run locally: uvicorn app:app --reload