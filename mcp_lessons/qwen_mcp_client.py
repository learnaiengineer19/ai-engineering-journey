
"""
LESSON 20 - PART 3
Qwen2 + MCP Tool Calling

1. Connect to MCP server over stdio
2. Discover tools dynamically
3. Convert MCP schemas for LangChain
4. Let Qwen2 propose tool calls
5. Validate and execute approved MCP calls
6. Give tool results back to Qwen2

RUN:
python -m mcp_lessons.qwen_mcp_client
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_TOOLS = {
    "get_claim_details",
    "calculate_approved_exposure",
}

MAX_TOOL_CALLS = 2


# -----------------------------------------
# 1. CONVERT MCP TOOL TO MODEL TOOL SCHEMA
# -----------------------------------------

def convert_mcp_tool(tool):

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema,
        }
    }


# -----------------------------------------
# 2. CONVERT MCP RESULT TO TEXT
# -----------------------------------------

def extract_result(result):

    if result.is_error:
        raise RuntimeError(
            "MCP tool returned an error: "
            + str(result.content)
        )

    # Some MCP servers return structured_content.
    if result.structured_content is not None:
        return json.dumps(
            result.structured_content
        )

    # Our existing server returns TextContent.
    text_blocks = [
        block.text
        for block in result.content
        if block.type == "text"
    ]

    return "\n".join(text_blocks)


# -----------------------------------------
# 3. ASK QWEN2 TO SELECT AN MCP TOOL
# -----------------------------------------

async def ask_question(client, question):

    print("\nUSER:", question)

    # Discover currently available server tools.
    discovery = await client.list_tools()

    available_tools = {
        tool.name: tool
        for tool in discovery.tools
        if tool.name in ALLOWED_TOOLS
    }

    if not available_tools:
        raise RuntimeError(
            "No authorized MCP tools discovered"
        )

    print("\nAVAILABLE MCP TOOLS:")

    for name in available_tools:
        print("-", name)

    # Convert discovered MCP schemas to schemas
    # that LangChain can pass to Qwen2.
    model_tools = [
        convert_mcp_tool(tool)
        for tool in available_tools.values()
    ]

    llm = ChatOllama(
        model="qwen2:7b",
        temperature=0,
    )

    llm_with_tools = llm.bind_tools(model_tools)

    messages = [
        SystemMessage(
            content=(
                "You are an insurance assistant. "
                "Use available tools when claim data "
                "is needed. Never invent claim amounts "
                "or statuses. Only answer from supplied "
                "tool results. If unable to obtain data, "
                "explain that clearly."
            )
        ),
        HumanMessage(content=question),
    ]

    # Model proposes which tool to use.
    response = await llm_with_tools.ainvoke(
        messages
    )

    messages.append(response)

    print("\nQWEN2 TOOL REQUESTS:")
    print(response.tool_calls)

    # Tool choice belongs to the model;
    # tool execution belongs to our application.
    if not response.tool_calls:

        print(
            "\nQwen2 did not request an MCP tool."
        )

        print("MODEL RESPONSE:")
        print(response.content)

        return

    # -----------------------------------------
    # 4. VALIDATE AND EXECUTE TOOL CALLS
    # -----------------------------------------

    for index, tool_call in enumerate(
        response.tool_calls
    ):

        name = tool_call["name"]
        arguments = tool_call["args"]

        call_id = (
            tool_call.get("id")
            or f"call_{index + 1}"
        )

        print("\nTOOL:", name)
        print("ARGUMENTS:", arguments)

        try:

            # Limit total tool operations.
            if index >= MAX_TOOL_CALLS:
                raise ValueError(
                    "Tool-call limit exceeded"
                )

            # Reject names not in our allowlist.
            if name not in available_tools:
                raise ValueError(
                    "Unauthorized or unknown MCP tool"
                )

            # Validate against server-advertised
            # JSON Schema.
            validate(
                instance=arguments,
                schema=available_tools[name].input_schema
            )

            # Actual MCP operation.
            result = await client.call_tool(
                name,
                arguments=arguments,
            )

            tool_output = extract_result(result)

            print("MCP RESULT:", tool_output)

        except (
            ValidationError,
            ValueError,
            RuntimeError,
        ) as exc:

            tool_output = json.dumps({
                "error": str(exc)
            })

            print("TOOL REJECTED:", tool_output)

        # ToolMessage links result to the
        # particular model-proposed call.
        messages.append(
            ToolMessage(
                content=tool_output,
                tool_call_id=call_id,
            )
        )

    # -----------------------------------------
    # 5. QWEN2 PRODUCES FINAL ANSWER
    # -----------------------------------------

    final = await llm.ainvoke(messages)

    print("\nFINAL ANSWER:")
    print(final.content)


# -----------------------------------------
# 6. CONNECT TO SERVER OVER STDIO
# -----------------------------------------

async def main():

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "mcp_lessons.first_server",
        ],
        cwd=str(PROJECT_ROOT),
    )

    # Server subprocess is started automatically.
    async with Client(server_params) as client:

        await ask_question(
            client,
            "What is the status and amount "
            "of insurance claim CLM1004?"
        )

        print("\n" + "=" * 55)

        await ask_question(
            client,
            "What is the total amount "
            "of approved insurance claims?"
        )


if __name__ == "__main__":
    asyncio.run(main())
