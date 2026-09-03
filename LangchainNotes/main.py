import os 
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


# .env 
load_dotenv()

# Initialize the ChatGroq Model 
llm= ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3
)

# Build Conversation list
messages = [
    SystemMessage(content="You are the expert in AI and Techanalogy. You will answer questions about the latest news in AI and Technology."),
    HumanMessage(content="what is the Latest news about AI?"),
    AIMessage(content="The Latest news about Ai is that openAI has released a new version of ChatGPT, which is now more Powerful and can understed ."),
    HumanMessage(content="what is the latest news about AI?")
]

#test Prompt
response = llm.invoke(messages=messages)
print(response.content)
