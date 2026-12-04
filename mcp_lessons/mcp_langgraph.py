
"""
LESSON 20 - PART 4
MCP + LangGraph + Qwen2

User -> Qwen2 -> MCP Tools -> Qwen2 -> Answer

Features:
- Real stdio MCP connection
- Dynamic tool discovery
- LangGraph agent/tool loop
- MCP argument validation
- Allowlist enforcement
- Maximum 4 tool-call attempts
- ToolMessage linked to each tool call

RUN:
python -m mcp_lessons.mcp_langgraph
"""

import asyncio
import json
import sys

from pathlib import Path

from jsonschema import validate, ValidationError

from mcp import Client, StdioServerParameters

from langchain_ollama import ChatOllama

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END,
)


# -------------------------------------------
# 1. CONFIGURATION
# -------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_TOOLS = {
    "get_claim_details",
    "calculate_approved_exposure",
}

MAX_TOOL_CALLS = 4


# -------------------------------------------
# 2. GRAPH STATE
# -------------------------------------------

class AgentState(MessagesState):
    tool_calls_used: int


# -------------------------------------------
# 3. MCP TOOL SCHEMA CONVERSION
# -------------------------------------------

def to_model_tool(tool):

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema,
        },
    }


# -------------------------------------------
# 4. EXTRACT MCP TOOL RESULTS
# -------------------------------------------

def extract_mcp_result(result):

    if result.is_error:
        return json.dumps({
            "error": "MCP server returned a tool error",
            "details": [
                block.text
                for block in result.content
                if block.type == "text"
            ],
        })

    if result.structured_content is not None:
        return json.dumps(result.structured_content)

    text_blocks = [
        block.text
        for block in result.content
        if block.type == "text"
    ]

    if not text_blocks:
        return json.dumps({
            "error": "Tool returned no usable text"
        })

    return "\n".join(text_blocks)


# -------------------------------------------
# 5. BUILD THE LANGGRAPH APPLICATION
# -------------------------------------------

def build_graph(client, available_tools):

    # A model bound to MCP-discovered schemas.
    model = ChatOllama(
        model="qwen2:7b",
        temperature=0,
    )

    model_tools = [
        to_model_tool(tool)
        for tool in available_tools.values()
    ]

    model_with_tools = model.bind_tools(model_tools)

    system_message = SystemMessage(
        content=(
            "You are an insurance assistant. "
            "Use MCP tools for claim facts. "
            "Never invent claim statuses or amounts. "
            "You may request multiple tools when needed. "
            "When enough information is available, "
            "provide a concise final answer. "
            "If a required tool is unavailable, "
            "explain that limitation."
        )
    )

    # =======================================
    # NODE 1 - QWEN2 AGENT
    # =======================================

    async def agent(state: AgentState) -> dict:

        used = state["tool_calls_used"]

        print("\n[AGENT] Qwen2 running")
        print("Tool calls used:", used)

        messages = [
            system_message,
            *state["messages"],
        ]

        # Once the budget is exhausted,
        # ask the model to answer without
        # requesting additional tools.
        if used >= MAX_TOOL_CALLS:

            print("[AGENT] Tool budget exhausted")

            final_model = model

            messages.insert(
                1,
                SystemMessage(
                    content=(
                        "No more tools may be called. "
                        "Answer using existing verified "
                        "tool results only. "
                        "If insufficient information "
                        "was retrieved, say so."
                    )
                ),
            )

        else:
            final_model = model_with_tools

        response = await final_model.ainvoke(messages)

        print("[AGENT] Tool calls:", response.tool_calls)

        return {
            "messages": [response]
        }

    # =======================================
    # ROUTER - WHAT HAPPENS NEXT?
    # =======================================

    def route_after_agent(state: AgentState) -> str:

        last_message = state["messages"][-1]

        if last_message.tool_calls:
            return "mcp_tools"

        return "end"

    # =======================================
    # NODE 2 - MCP TOOL EXECUTOR
    # =======================================

    async def mcp_tools(state: AgentState) -> dict:

        print("\n[MCP NODE] Executing tool requests")

        last_message = state["messages"][-1]

        used = state["tool_calls_used"]

        responses = []

        for index, call in enumerate(
            last_message.tool_calls
        ):

            tool_name = call["name"]
            arguments = call["args"]

            call_id = (
                call.get("id")
                or f"call_{used + index + 1}"
            )

            print(
                "\nRequested:",
                tool_name,
                arguments
            )

            try:

                # Count every attempted tool call,
                # including rejected requests.
                if used >= MAX_TOOL_CALLS:
                    raise ValueError(
                        "MCP tool-call budget exhausted"
                    )

                used += 1

                # Only allow discovered, authorized tools.
                if tool_name not in available_tools:
                    raise ValueError(
                        "Unauthorized or unknown MCP tool"
                    )

                tool = available_tools[tool_name]

                # Validate model-proposed arguments.
                validate(
                    instance=arguments,
                    schema=tool.input_schema,
                )

                # Actual MCP request.
                result = await client.call_tool(
                    tool_name,
                    arguments=arguments,
                )

                output = extract_mcp_result(result)

                print("[MCP RESULT]", output)

            except (
                ValidationError,
                ValueError,
                RuntimeError,
            ) as exc:

                output = json.dumps({
                    "error": str(exc)
                })

                print("[MCP REJECTED]", output)

            # Every tool request receives a
            # corresponding ToolMessage.
            responses.append(
                ToolMessage(
                    content=output,
                    tool_call_id=call_id,
                )
            )

        return {
            "messages": responses,
            "tool_calls_used": used,
        }

    # =======================================
    # BUILD GRAPH
    # =======================================

    builder = StateGraph(AgentState)

    builder.add_node("agent", agent)
    builder.add_node("mcp_tools", mcp_tools)

    builder.add_edge(START, "agent")

    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "mcp_tools": "mcp_tools",
            "end": END,
        },
    )

    builder.add_edge(
        "mcp_tools",
        "agent",
    )

    return builder.compile()


# -------------------------------------------
# 6. RUN ONE USER QUESTION
# -------------------------------------------

async def run_question(graph, question):

    print("\n" + "=" * 60)
    print("USER:", question)

    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content=question)
            ],
            "tool_calls_used": 0,
        },
        config={
            "recursion_limit": 20,
        },
    )

    print("\n========== FINAL ANSWER ==========")

    final_message = result["messages"][-1]

    print(final_message.content)

    print(
        "\nTotal tool calls attempted:",
        result["tool_calls_used"]
    )


# -------------------------------------------
# 7. CONNECT TO MCP SERVER
# -------------------------------------------

async def main():

    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "mcp_lessons.first_server",
        ],
        cwd=str(PROJECT_ROOT),
    )

    async with Client(params) as client:

        discovery = await client.list_tools()

        available_tools = {
            tool.name: tool
            for tool in discovery.tools
            if tool.name in ALLOWED_TOOLS
        }

        print("\nAVAILABLE MCP TOOLS:")

        for name in available_tools:
            print("-", name)

        if not available_tools:
            raise RuntimeError(
                "No authorized tools available"
            )

        # The graph captures this live MCP client.
        graph = build_graph(
            client,
            available_tools,
        )

        await run_question(
            graph,
            "What is the status and amount "
            "of claim CLM1004?"
        )

        await run_question(
            graph,
            "What is the total amount "
            "of approved claims?"
        )

        await run_question(
            graph,
            "What is the status of CLM1004, "
            "and what is the combined value "
            "of all approved claims?"
        )


if __name__ == "__main__":
    asyncio.run(main())
