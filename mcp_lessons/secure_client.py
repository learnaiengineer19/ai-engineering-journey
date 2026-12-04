
import asyncio
import json

import httpx2

from mcp import Client
from mcp.client.streamable_http import (
    streamable_http_client,
)


URL = "http://127.0.0.1:8001/mcp"


async def test_role(role_name, token):

    print(f"\n{'=' * 50}")
    print("ROLE:", role_name)

    async with httpx2.AsyncClient(
        headers={
            "Authorization": f"Bearer {token}"
        },
        timeout=httpx2.Timeout(
            30.0,
            read=300.0,
        ),
    ) as http_client:

        transport = streamable_http_client(
            URL,
            http_client=http_client,
        )

        async with Client(transport) as client:

            for tool_name, arguments in [
                ("whoami", {}),
                (
                    "get_claim_details",
                    {"claim_id": "CLM1004"},
                ),
                ("calculate_approved_exposure", {}),
            ]:

                print("\nCalling:", tool_name)

                try:
                    result = await client.call_tool(
                        tool_name,
                        arguments=arguments,
                    )

                    print("MCP error:", result.is_error)

                    if result.structured_content is not None:
                        print(json.dumps(
                            result.structured_content,
                            indent=2,
                        ))
                    else:
                        for block in result.content:
                            if block.type == "text":
                                print(block.text)

                except Exception as exc:
                    print("Request failed:", exc)


async def main():

    await test_role(
        "Claims Analyst",
        "analyst-demo-token",
    )

    await test_role(
        "Finance Manager",
        "finance-demo-token",
    )

    try:
        await test_role(
            "Invalid Token",
            "invalid-token",
        )
    except Exception as exc:
        print("\nInvalid token rejected:", exc)


if __name__ == "__main__":
    asyncio.run(main())
