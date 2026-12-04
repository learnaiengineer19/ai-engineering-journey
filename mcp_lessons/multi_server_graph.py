
"""
LESSON 20 - PART 5
Multiple MCP Servers with LangGraph

Flow:
1. Connect to two MCP servers.
2. Discover their allowed tools.
3. Prefix tool names to avoid collisions.
4. Ask Qwen2 to select a tool.
5. Route it to the correct MCP server.
6. Return results through LangGraph state.

RUN:
python -m mcp_lessons.multi_server_graph
"""

import asyncio
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from jsonschema import validate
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAX_TOOL_CALLS = 4

# Trusted server configurations and allowed tools.
SERVER_CONFIG = {
    "claims": {
        "module": "mcp_lessons.first_server",
        "allowed_tools": {
            "get_claim_details",
            "calculate_approved_exposure",
        },
    },
    "reports": {
        "module": "mcp_lessons.reporting_server",
        "allowed_tools": {
            "get_claim_details",
            "get_portfolio_summary",
        },
    },
}


class AgentState(MessagesState):
    tool_calls_used: int


def extract_result(result) -> str:
    """Convert MCP tool output into model-readable text."""

    if result.is_error:
        return json.dumps({
            "error": "MCP server returned an error",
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

    return "\n".join(text_blocks) or json.dumps({
        "error": "Empty tool response"
    })


# ----------------------------------------
# STEP 1: DISCOVER TOOLS ACROSS SERVERS
# ----------------------------------------

async def discover_tools(clients):
    registry = {}

    for server_name, client in clients.items():

        discovered = await client.list_tools()

        allowlist = SERVER_CONFIG[
            server_name
        ]["allowed_tools"]

        for tool in discovered.tools:

            if tool.name not in allowlist:
                continue

            # Unique model-facing name.
            public_name = (
                f"{server_name}__{tool.name}"
            )

            if public_name in registry:
                raise ValueError(
                    f"Duplicate tool: {public_name}"
                )

            # Store the information needed
            # for routing and validation.
            registry[public_name] = {
                "server_name": server_name,
                "original_name": tool.name,
                "description": tool.description or "",
                "input_schema": tool.input_schema,
            }

    return registry


# ----------------------------------------
# STEP 2: MODEL TOOL DEFINITIONS
# ----------------------------------------

def build_model_tools(registry):

    return [
        {
            "type": "function",
            "function": {
                "name": public_name,
                "description": (
                    f"Server: {entry['server_name']}. "
                    f"{entry['description']}"
                ),
                "parameters": entry["input_schema"],
            }
        }
        for public_name, entry in registry.items()
    ]


# ----------------------------------------
# STEP 3: BUILD THE LANGGRAPH
# ----------------------------------------

def build_graph(clients, registry):

    model = ChatOllama(
        model="qwen2:7b",
        temperature=0,
    )

    model_with_tools = model.bind_tools(
        build_model_tools(registry)
    )

    system_message = SystemMessage(
        content=(
            "You are an insurance assistant. "
            "Select tools based on their specific "
            "descriptions. "
            "Use claims tools for claim statuses, "
            "amounts and approved financial exposure. "
            "Use reports tools for audit reviews and "
            "portfolio breakdowns. "
            "Never invent claim or audit information. "
            "Answer every part of the user question. "
            "When sufficient tool evidence is available, "
            "produce a final answer."
        )
    )

    # ------------------------------------
    # NODE 1: QWEN2
    # ------------------------------------

    async def agent(state: AgentState):

        used = state["tool_calls_used"]

        print("\n[AGENT] Used calls:", used)

        messages = [
            system_message,
            *state["messages"],
        ]

        if used >= MAX_TOOL_CALLS:
            selected_model = model
            messages.insert(
                1,
                SystemMessage(
                    content=(
                        "Tool budget exhausted. "
                        "Do not request more tools. "
                        "Use existing verified results "
                        "and state any missing information."
                    )
                ),
            )
        else:
            selected_model = model_with_tools

        response = await selected_model.ainvoke(
            messages
        )

        print("[AGENT] Requested:", response.tool_calls)

        return {"messages": [response]}

    # ------------------------------------
    # ROUTE AFTER AGENT
    # ------------------------------------

    def route_agent(state: AgentState):

        last = state["messages"][-1]

        if last.tool_calls:
            return "execute_tools"

        return "end"

    # ------------------------------------
    # NODE 2: MCP TOOL ROUTER/EXECUTOR
    # ------------------------------------

    async def execute_tools(state: AgentState):

        last = state["messages"][-1]

        used = state["tool_calls_used"]

        tool_messages = []

        for index, call in enumerate(last.tool_calls):

            public_name = call["name"]
            args = call["args"]
            call_id = call.get("id") or (
                f"call_{used + index + 1}"
            )

            # Count even rejected tool proposals.
            used += 1

            try:
                if used > MAX_TOOL_CALLS:
                    raise ValueError(
                        "Tool-call budget exceeded"
                    )

                if public_name not in registry:
                    raise ValueError(
                        "Tool is not in the authorized registry"
                    )

                entry = registry[public_name]

                # Validate the arguments against
                # the discovered MCP input schema.
                validate(
                    instance=args,
                    schema=entry["input_schema"],
                )

                server_name = entry["server_name"]
                original_name = entry["original_name"]

                print(
                    f"[ROUTER] {public_name}"
                    f" -> server={server_name}"
                    f" -> tool={original_name}"
                )

                # This is the actual MCP call.
                result = await clients[
                    server_name
                ].call_tool(
                    original_name,
                    arguments=args,
                )

                output = extract_result(result)

            except Exception as exc:
                output = json.dumps({
                    "error": str(exc),
                })

            print("[TOOL RESULT]", output)

            tool_messages.append(
                ToolMessage(
                    content=output,
                    tool_call_id=call_id,
                )
            )

        return {
            "messages": tool_messages,
            "tool_calls_used": used,
        }

    # ------------------------------------
    # GRAPH CONSTRUCTION
    # ------------------------------------

    builder = StateGraph(AgentState)

    builder.add_node("agent", agent)
    builder.add_node("execute_tools", execute_tools)

    builder.add_edge(START, "agent")

    builder.add_conditional_edges(
        "agent",
        route_agent,
        {
            "execute_tools": "execute_tools",
            "end": END,
        }
    )

    builder.add_edge(
        "execute_tools",
        "agent"
    )

    return builder.compile()


# ----------------------------------------
# STEP 4: EXECUTE A USER QUESTION
# ----------------------------------------

async def ask(graph, question):

    print("\n" + "=" * 60)
    print("USER:", question)

    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content=question)
            ],
            "tool_calls_used": 0,
        },
        config={"recursion_limit": 20},
    )

    print("\nFINAL ANSWER:")
    print(result["messages"][-1].content)

    print(
        "Total tool requests:",
        result["tool_calls_used"]
    )


# ----------------------------------------
# STEP 5: START BOTH SERVER PROCESSES
# ----------------------------------------

async def main():

    # One context manager controls the lifetime
    # of both MCP client connections.
    async with AsyncExitStack() as stack:

        clients = {}

        for server_name, settings in SERVER_CONFIG.items():

            params = StdioServerParameters(
                command=sys.executable,
                args=[
                    "-m",
                    settings["module"],
                ],
                cwd=str(PROJECT_ROOT),
            )

            client = await stack.enter_async_context(
                Client(params)
            )

            clients[server_name] = client

            print(
                f"[CONNECTED] {server_name}: "
                f"{settings['module']}"
            )

        # Discover all authorized tools.
        registry = await discover_tools(clients)

        print("\n========== TOOL REGISTRY ==========")

        for public_name, entry in registry.items():
            print(
                public_name,
                "->",
                entry["server_name"],
                "/",
                entry["original_name"]
            )

        # Build graph with open MCP connections.
        graph = build_graph(clients, registry)

        await ask(
            graph,
            "What is the claim status and amount "
            "of CLM1004?"
        )

        await ask(
            graph,
            "Has claim CLM1004 completed its "
            "audit review?"
        )

        await ask(
            graph,
            "What is the portfolio breakdown "
            "by claim status?"
        )

        await ask(
            graph,
            "What is the financial claim status "
            "and audit review status of CLM1004?"
        )


if __name__ == "__main__":
    asyncio.run(main())
