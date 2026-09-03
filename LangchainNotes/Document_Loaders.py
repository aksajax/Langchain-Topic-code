from langchain_community.document_loaders import TextLoader

loader = TextLoader("sample.txt")
docs = loader.load()

print(docs[0].page_content)
print(docs[0].metadata)  # Output: {'source': 'sample.txt'}

# PDF Loaders

from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("manual.pdf")
docs = loader.load()

# Each element in `docs` corresponds to a single page
print(f"Total Pages: {len(docs)}")
print(f"Page 1 Metadata: {docs[0].metadata}")


#Web Pages (WebBaseLoader)
from langchain_community.document_loaders import WebBaseLoader
loader = WebBaseLoader("https://www.example.com")
docs = loader.load()
print(docs[0].page_content[:200]) 


#Directory / Folder (DirectoryLoader)
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# Loads all .txt files from the specified folder
loader = DirectoryLoader("./data_folder", glob="**/*.txt", loader_cls=TextLoader)
docs = loader.load()

print(f"Loaded {len(docs)} documents.")