
"""
LESSON 20 - PART 2
Standalone MCP client using stdio.

This program:
1. Starts first_server.py as a subprocess.
2. Connects over stdin/stdout.
3. Discovers available MCP tools.
4. Calls two tools.
5. Reads a resource.
6. Retrieves a reusable prompt.
7. Shuts down the server subprocess.
"""

import asyncio
import json
import os
import sys

from pathlib import Path

from mcp import Client, StdioServerParameters


# Project root: parent of mcp_lessons/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def display_tool_result(result):
    """Display the response returned by an MCP tool."""

    print("Tool error:", result.is_error)

    if result.structured_content is not None:
        print(
            json.dumps(
                result.structured_content,
                indent=2,
            )
        )
    else:
        for block in result.content:
            if block.type == "text":
                try:
                    data = json.loads(block.text)
                    print(json.dumps(data, indent=2))
                except json.JSONDecodeError:
                    print(block.text)
            else:
                print(
                    "Other content type:",
                    block.type
                )


async def main():

    print("CLIENT PROCESS PID:", os.getpid())

    # These are the instructions for launching
    # the separate MCP server process.
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "mcp_lessons.first_server",
        ],
        cwd=str(PROJECT_ROOT),
    )

    print("\nStarting server subprocess...")

    # Client starts the server and opens
    # an MCP connection over stdio.
    async with Client(server_params) as client:

        print("\nCONNECTED TO MCP SERVER")

        print(
            "Protocol version:",
            client.protocol_version
        )

        if client.server_info is not None:
            print(
                "Server name:",
                client.server_info.name
            )

        # ----------------------------------
        # 1. Discover MCP tools
        # ----------------------------------

        tools_response = await client.list_tools()

        print("\n========== AVAILABLE TOOLS ==========")

        for tool in tools_response.tools:
            print("\nName:", tool.name)
            print("Description:", tool.description)
            print(
                "Input schema:",
                json.dumps(tool.input_schema, indent=2)
            )

        # ----------------------------------
        # 2. Call get_claim_details
        # ----------------------------------

        print("\n========== CLAIM LOOKUP ==========")

        claim_result = await client.call_tool(
            "get_claim_details",
            arguments={
                "claim_id": "CLM1004"
            }
        )

        display_tool_result(claim_result)

        # ----------------------------------
        # 3. Calculate approved exposure
        # ----------------------------------

        print("\n========== EXPOSURE ==========")

        exposure_result = await client.call_tool(
            "calculate_approved_exposure",
            arguments={}
        )

        display_tool_result(exposure_result)

        process_result = await client.call_tool(
            "get_server_process_info",
            arguments={}
            )

        print("\n=x========= PROCESS COMPARISON ==========")
        print("Client PID:", os.getpid())
        display_tool_result(process_result)

        # ----------------------------------
        # 4. Read an MCP resource
        # ----------------------------------

        print("\n========== RESOURCES ==========")

        resources = await client.list_resources()

        for resource in resources.resources:
            print("Available URI:", resource.uri)

        guide = await client.read_resource(
            "insurance://claim-status-guide"
        )

        for item in guide.contents:
                print(item.text)

        # ----------------------------------
        # 5. Retrieve an MCP prompt
        # ----------------------------------

        print("\n========== PROMPTS ==========")

        prompts = await client.list_prompts()

        for prompt in prompts.prompts:
            print("Available prompt:", prompt.name)

        rendered = await client.get_prompt(
            "review_claim_prompt",
            arguments={
                "claim_id": "CLM1004"
            }
        )

        for message in rendered.messages:
            if message.content.type == "text":
                print(
                    f"{message.role}:",
                    message.content.text
                )

    # Exiting the context closes the connection
    # and shuts down the spawned server process.
    print("\nMCP connection closed.")


if __name__ == "__main__":
    asyncio.run(main())
