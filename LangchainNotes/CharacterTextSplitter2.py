#RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Sample text with paragraphs and sentences
sample_text = """
LangChain is a framework for developing applications powered by LLMs.
It offers components for data ingestion, prompt management, and chains.

Retrieval-Augmented Generation (RAG) is a core use case for LangChain.
By connecting LLMs to custom documents, applications deliver accurate responses.
"""

# Initialize splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,       # Maximum characters per chunk
    chunk_overlap=20,     # Character overlap between adjacent chunks
    length_function=len,  # Function to measure chunk size (default is len)
    is_separator_regex=False
)

# Split raw text
chunks = text_splitter.split_text(sample_text)

for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i+1} ({len(chunk)} chars) ---")
    print(chunk)


# With Load Documnents
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load document
loader = TextLoader("sample.txt")
raw_docs = loader.load()

# 2. Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunked_docs = text_splitter.split_documents(raw_docs)

print(f"Original Docs: {len(raw_docs)}")
print(f"Total Chunks: {len(chunked_docs)}")
print("Chunk 1 Metadata:", chunked_docs[0].metadata)


#CharacterTextSplitter will forced-split it purely by character length, regardless of word 
# boundaries.
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

# 1. Load document
loader = TextLoader("notes.txt")
raw_docs = loader.load()

# 2. Configure splitter using single line break separator
text_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=300,
    chunk_overlap=30
)

# 3. Create document chunks
chunked_docs = text_splitter.split_documents(raw_docs)

print(f"Original documents: {len(raw_docs)}")
print(f"Total chunks created: {len(chunked_docs)}")
print("Chunk 1 Metadata:", chunked_docs[0].metadata)


# HTML Header Text Splitter
from langchain_text_splitters import HTMLHeaderTextSplitter

# 1. Define the HTML content
html_string = """
<!DOCTYPE html>
<html>
<body>
    <h1>LangChain Overview</h1>
    <p>LangChain is a framework for building LLM applications.</p>
    <h2>Core Components</h2>
    <p>It includes prompt templates, chains, and vector stores.</p>
    <h3>Vector Stores</h3>
    <p>Vector stores save numerical embeddings for similarity search.</p>
    <h2>Agents</h2>
    <p>Agents use tools dynamically to fulfill user tasks.</p>
</body>
</html>
"""

# 2. Specify which HTML headers to split on and map them to metadata keys
headers_to_split_on = [
    ("h1", "Header 1"),
    ("h2", "Header 2"),
    ("h3", "Header 3"),
]

# 3. Initialize and split
html_splitter = HTMLHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
html_header_splits = html_splitter.split_text(html_string)

# 4. Inspect results
for doc in html_header_splits:
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}\n" + "-"*40)


# Recursive Json Text Splitter
import json
from langchain_text_splitters import RecursiveJsonSplitter

# 1. Sample complex JSON object
json_data = {
    "store": {
        "name": "Tech Hub",
        "inventory": [
            {
                "id": 101,
                "name": "Wireless Mouse",
                "price": 29.99,
                "specs": {"color": "black", "battery": "AA", "dpi": 1600}
            },
            {
                "id": 102,
                "name": "Mechanical Keyboard",
                "price": 89.99,
                "specs": {"switches": "Red", "backlight": "RGB", "layout": "ANSI"}
            }
        ],
        "location": {"city": "Bengaluru", "country": "India"}
    }
}

# 2. Initialize the JSON splitter
splitter = RecursiveJsonSplitter(max_chunk_size=150)

# 3. Method A: Split into Python dictionaries
json_chunks = splitter.split_json(json_data)

print(f"Total Dicer Chunks: {len(json_chunks)}")
for i, chunk in enumerate(json_chunks):
    print(f"\n--- Chunk {i+1} ---")
    print(json.dumps(chunk, indent=2))