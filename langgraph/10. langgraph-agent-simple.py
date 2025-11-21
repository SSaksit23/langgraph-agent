import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph.message import add_messages, AnyMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()
openai_key = os.getenv("OPENAI_API_KEY")

llm_name = "gpt-4o-mini"
model = ChatOpenAI(model=llm_name, api_key=openai_key)


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def bot(state: State):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

graph_builder= StateGraph(State)

# Assign to node 
graph_builder.add_node("bot",bot)

# Add entry point 
graph_builder.set_entry_point("bot")

# Add the end point to graph 
graph_builder.set_finish_point("bot")

# Compile the graph 
graph = graph_builder.compile()

#res = graph.invoke({"messages":["Hello how are you?"]})
#print(res["messages"])

while True:
    user_input = input("User: ")
    if user_input.lower() in ["quit", "exit", "q"]:
        print("Goodbye")
        break
    for event in graph.stream({"messages": [HumanMessage(content=user_input)]}):
        for value in event.values():
            print("Assistant:", value["messages"][-1].content)

