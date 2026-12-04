
import asyncio
import json

from mcp import Client


async def main():

    url = "http://127.0.0.1:8000/mcp"

    async with Client(url) as client:

        print("\nCONNECTED TO HTTP MCP SERVER")

        # Discover tools
        tools = await client.list_tools()

        print("\nAVAILABLE TOOLS:")

        for tool in tools.tools:
            print("-", tool.name)

        # Execute an MCP tool
        result = await client.call_tool(
            "get_claim_details",
            arguments={"claim_id": "CLM1004"},
        )

        print("\nCLAIM RESULT:")

        if result.structured_content is not None:
            print(json.dumps(
                result.structured_content,
                indent=2
            ))
        else:
            for block in result.content:
                if block.type == "text":
                    print(block.text)


if __name__ == "__main__":
    asyncio.run(main())
