import os
import time
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.text_splitter import RecursiveCharacterTextSplitter
# CHANGED: Import Pinecone libraries
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.retrievers import MultiQueryRetriever
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain.schema import StrOutputParser

# Load environment variables
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
# Ensure Pinecone API Key is set
if not os.getenv("PINECONE_API_KEY"):
    raise ValueError("PINECONE_API_KEY is missing from environment variables")

# PDF loading function
def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents

# Text splitting function
def split_text(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=400)
    chunks = splitter.split_documents(documents)
    return chunks

# Combine retrieved docs into formatted string
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

if __name__ == "__main__":
    # CHANGED: Configuration for Pinecone
    index_name = "constitution-index"
    pdf_path = "D:\\GENERATIVE AI\\legal_end_to_end_chatbot\\constitution.pdf" # Ensure this path is correct

    # Load model and embeddings
    model = init_chat_model("groq:llama-3.1-8b-instant")
    embed_model = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    # CHANGED: Pinecone Initialization & Logic
    print("Initializing Pinecone...")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    # Check if index exists
    existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]

    if index_name not in existing_indexes:
        print(f"Index '{index_name}' does not exist. Creating it...")
        # Define dimension: Google 'embedding-001' uses 768 dimensions
        pc.create_index(
            name=index_name,
            dimension=768, 
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        # Wait for index to be ready
        while not pc.describe_index(index_name).status['ready']:
            time.sleep(1)
        
        print("Index created. Processing PDF and upserting vectors...")
        document = load_pdf(pdf_path)
        chunks = split_text(document)
        
        # Create Vector Store and Upload Documents
        vector_store = PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embed_model,
            index_name=index_name
        )
        print("Vectors uploaded to Pinecone successfully.")
        
    else:
        print(f"Index '{index_name}' exists. Connecting to it...")
        # Connect to existing index
        vector_store = PineconeVectorStore.from_existing_index(
            index_name=index_name,
            embedding=embed_model
        )

    # Setup retriever
    # Note: MMR is supported, but requires metadata fetching. If it's slow, switch to search_type="similarity"
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 3})
    
    # MultiQueryRetriever setup
    multi_retriever = MultiQueryRetriever.from_llm(retriever=retriever, llm=model)

    # Prompt Template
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

    # RAG Chain
    rag_chain = (
        {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
        | prompt_template
        | model
        | StrOutputParser()
    )

    # Example user query
    user_question = "What is the capital of pakistan and also how many the provinces of pakistan?"
    
    print(f"\nProcessing Question: {user_question}")
    answer = rag_chain.invoke(user_question)

    print("\nAnswer from Legal RAG system:")
    print(answer)