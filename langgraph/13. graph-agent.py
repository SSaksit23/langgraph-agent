import os
import json
from typing import Annotated, TypedDict, Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages, AnyMessage
from langchain_tavily import TavilySearch

# Load environment

load_dotenv()  # Load environment variables from .env file
openai_key = os.getenv("OPENAI_API_KEY")

llm_name = "gpt-4o-mini"
model = ChatOpenAI(model=llm_name, api_key=openai_key)



class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

# Creatool 

tool = TavilySearch(max_results=2)
tools = [tool]

model_with_tools = model.bind_tools(tools)

# Create tool node 
class BasicToolNode:
    """ A node that run tools request in the last AI Message """
    def __init__(self, tools:list) -> None:
        self.tool_by_name = {tool.name: tool for tool in tools}

    def __call__(self, inputs: dict):
        if messages := inputs.get("messages", []):
            message = messages[-1]
        else:
            raise ValueError("No message found in input")
        outputs = []
        for tool_call in message.tool_calls:
            tool_result = self.tool_by_name[tool_call["name"]].invoke(
                tool_call["args"]
            )
            outputs.append(
                ToolMessage(
                    content=json.dumps(tool_result),
                    name=tool_call["name"],
                    tool_call_id=tool_call["id"],
                )
            )
        return {"messages": outputs}

def bot(state: State):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def execute_tools(state: State):
    messages = state["messages"]
    last_message = messages[-1]
    
    # Execute each tool call
    tool_messages = []
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]
        
        # Find the tool and execute it
        for tool in tools:
            if tool.name == tool_name:
                result = tool.invoke(tool_args)
                tool_messages.append(
                    ToolMessage(content=str(result), tool_call_id=tool_call_id)
                )
                break
    
    return {"messages": tool_messages}



def should_continue(state: State):
    messages = state["messages"]
    last_message = messages[-1]
    
    # If there are tool calls, continue to tools node
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    # Otherwise, end
    return END

# Create state
graph_builder = StateGraph(State)

# instantiate basicnode with tools 
tool_node = BasicToolNode(tools=[tool])
graph_builder.add_node("tools",tool_node)

# Define edge between user and bot 
def route_tools(
    state: State,
) -> Literal["tools", "__end__"]:
    """Use in conditional edge to route to tool node if the last action has tool calls, otherwise route to the end"""
    if messages := state.get("messages", []):
        ai_message = messages[-1]
        if hasattr(ai_message, "tool_calls") and ai_message.tool_calls:
            return "tools"
    return "__end__"


# Assign nodes
graph_builder.add_node("bot", bot)

# Add conditional edges
graph_builder.add_conditional_edges(
    "bot",
    route_tools,
    {
        "tools": "tools",
        "__end__": END
    }
)

# Add edge from tools back to bot
graph_builder.add_edge("tools", "bot")

# Add entry point
graph_builder.set_entry_point("bot") 

# Add memory node 
# Import checkpoint package first to ensure namespace package is initialized
import langgraph.checkpoint  # noqa: F401
from langgraph.checkpoint.sqlite import SqliteSaver  # type: ignore

# Use SqliteSaver as a context manager to get a proper checkpointer
with SqliteSaver.from_conn_string(":memory:") as memory:
    # Compile the graph 
    graph = graph_builder.compile(
        checkpointer=memory,
        interrupt_before = ["tools"])

# Memories code ocntinue 
# Run chatbot and see how it behave 
# Pick a thread first 
    config = {
        "configurable":{"thread_id":1}
    }
    user_input = "My name is Mechanicus, from novel's Warhammer 40k"

    # Create second positional argument to stream()
    events = graph.stream(
        {"messages":[("user", user_input)]}, config, stream_mode = "values"
    )

    for event in events:
        event["messages"][-1].pretty_print()
    
    user_input = "Do you remember my name?"

    # Create second positional argument to stream()
    events = graph.stream(
        {"messages":[("user", user_input)]}, config, stream_mode = "values"
        )


    # Inspect the state
    snapshot = graph.get_state(config)
    next_step = (
        snapshot.next
    )
    # This will show the action 
    print(
        "===>", next_step
    ) # This will show the next action 

    existing_message = snapshot.values["messages"][-1]
    all_tools = existing_message.tool_calls

    print("Tool to be call:", all_tools)

    for event in events:
        if "messages" in event : 
            event["messages"][-1].pretty_print()
    

    
# from langchain_core.messages import BaseMessage 

# Run the graph
# while True:
#     user_input = input("user: ")
#     if user_input.lower() in ["quit", "exit", "q"]:
#         print("tschuss!")
#         break
#     for event in graph.stream({"messages": [HumanMessage(content=user_input)]}):
#         for value in event.values():
#             if value.get("messages") and isinstance(value["messages"][-1], BaseMessage):
#                 print("Assistant:", value["messages"][-1].content)


