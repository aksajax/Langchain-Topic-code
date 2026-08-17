import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

load_dotenv()

# Initialize the ChatGroq model with your API key
# grok_llm = ChatGroq(model="llama-3.3-70B", api_key=os.getenv("GROQ_API_KEY"),temperature=0.2)
# print("Grok LLM Initialllization ",grok_llm.invoke("Hello, how are you?").content)

prompt = ChatPromptTemplate.from_template("You are an expert chef. Write a 2-sentence recipe idea for {ingredient}.")

model = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"), temperature=0.2)

output_parser = StrOutputParser()

chain = prompt | model | output_parser

result = chain.invoke({"ingredient": "avocado"})
print(result)