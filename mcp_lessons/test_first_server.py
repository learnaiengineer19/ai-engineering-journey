
import asyncio

from mcp import Client

from mcp_lessons.first_server import mcp


async def main():

    # Direct in-process connection for learning.
    async with Client(mcp) as client:

        # -----------------------------------
        # 1. Discover available tools
        # -----------------------------------

        tools_response = await client.list_tools()

        print("\nAVAILABLE TOOLS:")

        for tool in tools_response.tools:
            print("Name:", tool.name)
            print("Description:", tool.description)
            print("Input schema:", tool.input_schema)
            print()

        # -----------------------------------
        # 2. Call an MCP tool
        # -----------------------------------

        result = await client.call_tool(
            "get_claim_details",
            arguments={
                "claim_id": "CLM1004"
            }
        )

        print("\nCLAIM DETAILS:")
        print("Error:", result.is_error)
        print("Result:", result.content)
        print("Structured content:", result.structured_content)

        for block in result.content:
            if block.type == "text":
                print("Tool response:", block.text)

        # -----------------------------------
        # 3. Call our second tool
        # -----------------------------------

        exposure = await client.call_tool(
            "calculate_approved_exposure",
            arguments={}
        )

        print("\nAPPROVED EXPOSURE:")
        print("Error:", exposure.is_error)
        print("Result:", exposure.content)
        print("Structured content:", exposure.structured_content)

        for block in exposure.content:
            if block.type == "text":
                print("Tool response:", block.text)


if __name__ == "__main__":
    asyncio.run(main())
