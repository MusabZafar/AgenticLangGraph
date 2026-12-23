import os
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Load .env from the parent AgenticLangGraph folder
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "TestProject"

# Initialize Groq model
llm = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
)

# Define State
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Build Graph
def make_tool_graph():
    @tool
    def add(a: float, b: float) -> float:
        """Add two numbers"""
        return a + b

    tools = [add]
    llm_with_tools = llm.bind_tools(tools)

    def call_llm_model(state: State):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    builder = StateGraph(State)
    builder.add_node("tool_calling_llm", call_llm_model)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "tool_calling_llm")
    builder.add_conditional_edges("tool_calling_llm", tools_condition)
    builder.add_edge("tools", "tool_calling_llm")

    return builder.compile()

tool_agent = make_tool_graph()
