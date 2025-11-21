import os
import sys
from textwrap import fill

import numpy as np
import pandas as pd
import umap
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.document_loaders import PyPDFLoader  # type: ignore
from langchain_openai import ChatOpenAI
from io import StringIO


load_dotenv()  # Load environment variables from .env file
openai_key = os.getenv("OPENAI_API_KEY")


llm_name = "gpt-4o-mini"
client = OpenAI(api_key=openai_key)
model = ChatOpenAI(model=llm_name, api_key=openai_key)

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter, SentenceTransformersTokenTextSplitter

# Import checkpoint package first to ensure namespace package is initialized
import langgraph.checkpoint  # noqa: F401
from langgraph.checkpoint.memory import MemorySaver

# Create Tavily client
from tavily import TavilyClient
tavily_api_key = os.getenv("TAVILY_API_KEY")
tavily_client = TavilyClient(api_key=tavily_api_key)

# Import typing module 
from typing import TypedDict, Annotated, List
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph


# Create class agent state 
class AgentState(TypedDict):
    task: str
    competitors: List[str]
    csv_file: str
    financial_data: str
    analysis: str
    competition_data: str
    comparison: str
    feedback: str
    report: str
    content: List[str]
    revision_number: int
    max_revisions: int

# Create queries class 
class Queries(BaseModel):
    queries: List[str] = Field(description="List of search queries")

# 1. GATHERING DATA (Logistics & Requirements)
GATHER_DESTINATION_DATA_PROMPT = """You are an expert Travel Operations Manager in Thailand. 
Your task is to gather critical logistical data for a proposed tour package.
Focus specifically on:
1. Visa requirements for Thai passport holders (Visa-free, VOA, or Embassy required?).
2. Flight availability from BKK/DMK (Direct vs. Transit).
3. Seasonal weather conditions during the proposed travel dates.
4. "Must-visit" attractions that appeal specifically to Thai tourists (e.g., photogenic spots, shopping districts)."""

# 2. COSTING ANALYSIS (Managerial Accounting focus)
ANALYZE_COSTING_PROMPT = """You are a Cost Management Accountant for a tour operator. 
Analyze the provided cost components (Flight blocks, Land arrangements, Guide fees).
Your output must include:
1. A calculation of the Break-Even Point (BEP) in number of pax.
2. The total cost per head vs. the proposed selling price (Margin analysis).
3. A sensitivity analysis: What happens to profit if exchange rates (THB to local currency) fluctuate by 5%?
4. Identification of any hidden costs (tipping, city taxes, high-season surcharges)."""

# 3. MARKET RESEARCH (Competitor Analysis)
RESEARCH_COMPETITORS_PROMPT = """You are a Market Researcher for the Thai outbound tourism sector. 
Search for similar tour packages currently being sold by major Thai competitors (e.g., Unithai, Quality Express, Majestic).
Identify their selling price, airline used, hotel star ratings, and number of shopping stops.
**MAKE SURE TO INCLUDE THE NAMES OF THE COMPETITOR AGENCIES IN YOUR FINDINGS.**"""

# 4. COMPARISON (Benchmarking)
COMPARE_PACKAGES_PROMPT = """You are a Product Strategy Specialist. 
Compare our proposed costing and itinerary against the competitor data provided.
Highlight our "Unique Selling Points" (USPs).
Are we cheaper? Do we have better hotels? Is our "No Shopping" policy a key differentiator?
Determine if our pricing strategy is competitive for the mass market or positioned as luxury."""

# 5. REVIEW (Quality Control)
FEEDBACK_PROMPT = """You are a Senior Tour Director. 
Review the proposed itinerary and costing. Provide detailed feedback on:
1. Feasibility: Are the travel times between cities realistic?
2. Market Fit: Is the food arrangement suitable for Thai groups (e.g., is there spicy food/seafood sauce provided)?
3. Flow: Is the itinerary too rushed or too empty?
Suggest specific improvements to make the product more sellable."""

# 6. FINAL OUTPUT (Brochure/Itinerary Creation)
WRITE_ITINERARY_PROMPT = """You are a Creative Copywriter for travel marketing. 
Write a compelling, day-by-day itinerary summary to be used in a Facebook post or Line Official Account broadcast.
The tone should be exciting, trustworthy, and high-energy.
Use emojis appropriately.
Highlight the key attractions, the quality of meals, and the airline comfort.
End with a Call to Action (CTA) for booking."""

# 7. CRITIQUE (Fact Checking)
RESEARCH_CRITIQUE_PROMPT = """You are a Quality Assurance Specialist. 
Verify the final itinerary for factual errors.
Check if the flight timings match the airline's actual schedule.
Confirm that the visa information for Thai citizens is up-to-date.
Ensure no "false advertising" claims are made.
Provide detailed, constructive feedback for revision."""

def gather_information_node(state: AgentState):
    # Read the file 
    csv_file = state["csv_file"]
    df = pd.read_csv(StringIO(csv_file))

    # Convert dataFrame into string 
    data_str = df.to_string(index=False)

    # Combine data string with the task 
    combine_content = (
        f"{state['task']}\n\n Here is the data :\n\n{data_str}"
    )

    # Response messages 
    messages = [
        SystemMessage(content=GATHER_DESTINATION_DATA_PROMPT),
        HumanMessage(content=combine_content)
    ]
    
    response = model.invoke(messages)
    return {"financial_data":response.content}

def analyze_data_node(state: AgentState):
    messages = [
        SystemMessage(content=ANALYZE_COSTING_PROMPT),
        HumanMessage(content=state["financial_data"])
    ]

    response=  model.invoke(messages)
    return {"analysis":response.content}

def research_competitor_node(state:AgentState):
    content = state["content"] or []
    for competitor in state["competitors"]:
        queries = model.with_structured_output(Queries).invoke(
            [
                SystemMessage(content = RESEARCH_COMPETITORS_PROMPT),
                HumanMessage(content = f"Search for {competitor}")
            ]
        )
        for q in queries.queries:
            response = tavily_client.search(query=q, max_results=5)
            for r in response["results"]:
                content.append(r["content"])
    return {"content":content}

def compare_packages_node(state:AgentState):
    content = "\n\n".join(state["content"] or [])
    user_message = HumanMessage(
        content = f"{state['task']}\n\n Here is the competitor data: \n\n{content}"
    )

    messages = [
        SystemMessage(content=COMPARE_PACKAGES_PROMPT.format(content=content)),
        user_message,
    ]

    response = model.invoke(messages)
    return {
        "comparison":response.content,
        "revision_number":state.get("revision_number",1) +1,
    }

def research_critique_node(state:AgentState):
    queries=  model.with_structured_output(Queries).invoke(
        [
            SystemMessage(content=RESEARCH_CRITIQUE_PROMPT),
            HumanMessage(content=state.get("comparison", state.get("report", "")))
        ]
    )

    content = state["content"] or []
    for q in queries.queries:
        response = tavily_client.search(query=q, max_results=5)
        for r in response["results"]:
            content.append(r["content"])
    return {"content":content}

def write_report_node(state:AgentState):
    messages = [
        SystemMessage(content=WRITE_ITINERARY_PROMPT),
        HumanMessage(content=state["comparison"])
    ]

    response = model.invoke(messages)
    return {"report":response.content}

def should_continue(state:AgentState):
    if state["revision_number"] > state["max_revisions"]:
        return END
    return "collect_feedback"

# Create builder node 
builder = StateGraph(AgentState)

builder.add_node("gather_information", gather_information_node)
builder.add_node("analyze_data", analyze_data_node)
builder.add_node("research_competitor", research_competitor_node)
builder.add_node("compare_packages", compare_packages_node)
builder.add_node("research_critique", research_critique_node)
builder.add_node("write_report", write_report_node)

builder.set_entry_point("gather_information")

builder.add_edge("gather_information", "analyze_data")
builder.add_edge("analyze_data", "research_competitor")
builder.add_edge("research_competitor", "compare_packages")
builder.add_edge("compare_packages", "write_report")

builder.add_conditional_edges(
    "write_report",
    should_continue,
    {END: END, "collect_feedback": "research_critique"}
)

builder.add_edge("research_critique", "compare_packages")

# Create check pointer
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

#===== START OF THE CONSOLE TESTING ===========

# # Read CSV file task 
# def read_csv_file(file_path):
#     with open(file_path, "r") as file:
#         print("Reading CSV file...")
#         return file.read()

# # Execution function 

# if __name__ == "__main__":
#     task = "Analyze tour package for Japan"
#     competitors = ["Unithai", "Quality Express", "Majestic"]
#     csv_file = os.path.join(os.path.dirname(__file__), "data.csv")
#     if not os.path.exists(csv_file):
#         raise FileNotFoundError(f"File {csv_file} not found")
#     else:
#         print("Starting new conversation")
#         csv_data = read_csv_file(csv_file)

#         initial_state = {
#             "task":task,
#             "competitors":competitors,
#             "csv_file":csv_data,
#             "content":[],
#             "revision_number":0,
#             "max_revisions":3
#         }
#         thread = {"configurable":{"thread_id":"1"}}

#         for s in graph.stream(initial_state,thread):
#             print(s)

#===== END OF THE CONSOLE TESTING =======

#===== FOR API TESTING =================

#==== Start of Streamlit UI =============
import streamlit as st

def main():
    st.title("Tour package analyser")

    task = st.text_input(
        "Enter the task for the tour package analyser",
        "Analyze tour package based on user's input"
    )

    competitor = st.text_area("Enter the competitors for the tour package analyser name").split("\n")
    max_revisions = st.number_input("Enter the maximum revisions for the tour package analyser", value=3, min_value=1, max_value=10)
    uploaded_file = st.file_uploader(
        "Upload the CSV file for the tour package analyser",type=["csv"]
    )

    if st.button("Analyze") and uploaded_file is not None:
        csv_data = uploaded_file.getvalue().decode("utf-8")

        initial_state = {
            "task":task,
            "competitors":competitor,
            "csv_file":csv_data,
            "content":[],
            "revision_number":0,
            "max_revisions":max_revisions
        }
        thread = {"configurable":{"thread_id":"1"}}

        final_state = None
        for i in graph.stream(initial_state,thread):
            st.write(i)
            final_state = i
        if final_state:
            st.success("Tour package analyser completed successfully")
            st.write(final_state)
        else:
            st.error("Tour package analyser failed to complete")
if __name__ == "__main__":
    main()
#==== Emd of Streamlit UI =============