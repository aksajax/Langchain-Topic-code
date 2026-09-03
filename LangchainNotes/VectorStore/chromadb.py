#Chroma is an open-source, developer-friendly vector database built specifically for AI and RAG applications.
#pip install langchain-chroma chromadb langchain-huggingface

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Initialize embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Sample texts and metadata
texts = [
    "LangChain handles orchestration for LLM applications.",
    "Chroma DB is an open-source vector database built for embeddings.",
    "Groq LPUs process LLaMA models at high inference speeds."
]
metadatas = [{"category": "framework"}, {"category": "database"}, {"category": "hardware"}]

# 3. Create Chroma vector store with local persistence
vector_store = Chroma.from_texts(
    texts=texts,
    metadatas=metadatas,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="tech_collection"
)

print("Database created and saved to './chroma_db'.")

#Loading an Existing Database
db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="tech_collection"
)

# Search loaded store
results = db.similarity_search("Tell me about databases", k=1)
print("Result:", results[0].page_content)

#Advanced Filtering & MMR (Maximal Marginal Relevance)
# A. Search with metadata filter
filtered_results = db.similarity_search(
    query="hardware acceleration",
    k=1,
    filter={"category": "hardware"}  # Filter by metadata field
)

# B. MMR Search (Balances similarity with diversity)
mmr_results = db.max_marginal_relevance_search(
    query="LLM tools",
    k=2,
    fetch_k=5  # Evaluates top 5 candidates, selects top 2 diverse results
)