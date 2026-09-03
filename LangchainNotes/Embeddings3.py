#Embeddings
#OpenAI embeddings
#pip install langchain-openai python-dotenv

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# Initialize model
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 1. Embed a single query
query_vector = embeddings.embed_query("What is machine learning?")
print(f"Query Vector Length: {len(query_vector)}") # Output: 1536
print(f"Sample values: {query_vector[:3]}")

# 2. Embed a list of document chunks
documents = [
    "LangChain simplifies building LLM applications.",
    "Vector databases store high-dimensional embeddings."
]
doc_vectors = embeddings.embed_documents(documents)
print(f"Total Embedded Documents: {len(doc_vectors)}")


# Ollama Embeddings
#pip install langchain-ollama

from langchain_ollama import OllamaEmbeddings

# Initialize local embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"  # Default Ollama endpoint
)

# 1. Embed a search query
query_vector = embeddings.embed_query("What is vector search?")
print("Query vector length:", len(query_vector))
print("Sample values:", query_vector[:3])

# 2. Embed document chunks
docs = [
    "LangChain simplifies building LLM applications.",
    "Ollama runs open-source models completely locally."
]
doc_vectors = embeddings.embed_documents(docs)
print("Total embedded documents:", len(doc_vectors))


#HuggingFace Embeddings
#pip install langchain-huggingface sentence-transformers
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Initialize local embedding model
# Popular models: "all-MiniLM-L6-v2" (fast, lightweight) or "BAAI/bge-small-en-v1.5"
model_name = "sentence-transformers/all-MiniLM-L6-v2"
model_kwargs = {'device': 'cpu'}  # Use 'cuda' if you have an NVIDIA GPU
encode_kwargs = {'normalize_embeddings': True}

embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

# 2. Embed a single search query
query_vector = embeddings.embed_query("What is semantic search?")
print(f"Query Vector Dimensions: {len(query_vector)}")  # Output: 384

# 3. Embed document chunks
docs = [
    "LangChain integrates seamlessly with HuggingFace models.",
    "SentenceTransformers process embeddings locally."
]
doc_vectors = embeddings.embed_documents(docs)
print(f"Embedded {len(doc_vectors)} documents successfully.")
