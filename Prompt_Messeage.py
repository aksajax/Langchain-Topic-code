from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

prompt = ChatPromptTemplate.from_template("Tell me a {adjective} Joke about {topic}")

messages = prompt.format_messages(adjective="funny",topic="chickens")

print(messages)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "you are a helpful assistent that translates {input_language} to {output_language}"
        ),
        ("human","Translate the following text :{text}"),
    ]
)

message = prompt.format_messages(
    input_language="English",
    output_language="French",
    text="I Love programming."
)

model = init_chat_model(ChatGroq, temperature=0)
response = model.invoke(messages)
print(response.content)


from langchain_core.messages import (
    AIMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage
)

messages =[
    HumanMessage(content="Hello!"),
    AIMessage(content="Hi there! How can I assist you today?"),
    SystemMessage(content="This is a system Message "),
    ToolMessage(content="Tool Excuteded Succesfully"),
    ChatMessage(content="This is genral chat message")
]

#few shot example 
from langchin_core.prompts import FewShotChatMessagePromptTemplate

examples=[
    {
        "input":"happy","output":"sad"
    },
    {"input":"tall", "output":" short"}
]

example_prompt = ChatPromptTemplate.from_message([
    ("human","{input}"),
    ("ai","{output}")

])

fewshot_prompt =  FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples
)  

final_prompt = ChatPromptTemplate.from_messages(
    [
        ("system","Give the opposite of each word."),
        fewshot_prompt,
        ("human","{input}")
    ]
)  

model = init_chat_model(model="",temperature=0)
response = model.invoke(final_prompt.format_messages(input="happy"))

print(response.content)

system_prompt=ChatPromptTemplate.from_messages([
    ("system","You are a {role}.")
])

user_prompt = ChatPromptTemplate.from_messages([
    ("human","{question}")
])

full_prompt = system_prompt + user_prompt

fin = full_prompt.formate_messages(role="helpful assistant ",question="what is AI?")
print(fin)