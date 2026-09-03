#FAISS (Facebook AI Similarity Search)
#pip install faiss-cpu langchain-community langchain-huggingface

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Initialize local embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Sample texts
texts = [
    "LangChain simplifies LLM application development.",
    "FAISS is an open-source library for fast similarity search developed by Meta.",
    "Groq LPUs deliver high-speed inference for LLaMA models."
]

# 3. Create FAISS vector store
vectorstore = FAISS.from_texts(texts=texts, embedding=embeddings)

# 4. Perform Similarity Search
query = "What is FAISS?"
results = vectorstore.similarity_search(query, k=1)

print("Top Match:", results[0].page_content)


# Basic Prompt-LLM-Parser Chain

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert AI Engineer."),
    ("user", "{input}")
])
output_parser = StrOutputParser()

# Construct LCEL Chain
chain = prompt | llm | output_parser
response = chain.invoke({"input": "Can you tell me about LangSmith?"})



from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load & Chunk Document
loader = WebBaseLoader("https://docs.smith.langchain.com/tutorials/Administrators/manage_spend")
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
documents = text_splitter.split_documents(docs)

# Vector Store Initialization & Retrieval
embeddings = OpenAIEmbeddings()
vectorstoredb = FAISS.from_documents(documents, embeddings)
retriever = vectorstoredb.as_retriever()


from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# Combine Retriever and Document Chain into a single execution pipeline
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

response = retrieval_chain.invoke({"input": "LangSmith has two usage limits: total traces and extended"})
print(response['answer'])
