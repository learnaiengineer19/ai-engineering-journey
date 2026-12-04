
from pydantic import AnyHttpUrl

from mcp.server import MCPServer
from mcp.server.auth.provider import (
    AccessToken,
    TokenVerifier,
)
from mcp.server.auth.settings import AuthSettings
from mcp.server.auth.middleware.auth_context import (
    get_access_token,
)


RESOURCE = "http://127.0.0.1:8001/mcp"

# DEMONSTRATION ONLY.
# These are fixed test tokens, not real credentials.
TOKENS = {
    "analyst-demo-token": AccessToken(
        token="analyst-demo-token",
        client_id="claims-analyst",
        scopes=["claims:read"],
        resource=RESOURCE,
    ),
    "finance-demo-token": AccessToken(
        token="finance-demo-token",
        client_id="finance-manager",
        scopes=["claims:read", "finance:read"],
        resource=RESOURCE,
    ),
}


class DemoTokenVerifier(TokenVerifier):

    async def verify_token(
        self,
        token: str,
    ) -> AccessToken | None:

        return TOKENS.get(token)


mcp = MCPServer(
    "Secure Insurance MCP Server",
    token_verifier=DemoTokenVerifier(),
    auth=AuthSettings(
        # Placeholder issuer for our local demo.
        issuer_url=AnyHttpUrl(
            "https://auth.example.com"
        ),
        resource_server_url=AnyHttpUrl(RESOURCE),
        required_scopes=["claims:read"],
        validate_token_resource=True,
    ),
)


def require_scope(required_scope: str):
    """Check authorization inside the MCP server."""

    token = get_access_token()

    if token is None:
        raise PermissionError(
            "No authenticated caller"
        )

    if required_scope not in token.scopes:
        raise PermissionError(
            f"Permission denied: {required_scope} required"
        )

    return token


@mcp.tool()
def get_claim_details(claim_id: str) -> dict:
    """Read claim status and amount."""

    require_scope("claims:read")

    claims = {
        "CLM1004": {
            "status": "Approved",
            "amount": 3200.0,
        }
    }

    claim = claims.get(claim_id)

    return {
        "claim_id": claim_id,
        "found": claim is not None,
        **(claim or {}),
    }


@mcp.tool()
def calculate_approved_exposure() -> dict:
    """Read approved insurance financial exposure."""

    require_scope("finance:read")

    return {
        "claim_count": 2,
        "total_amount": 4050.0,
    }


@mcp.tool()
def whoami() -> dict:
    """Show the authenticated caller."""

    token = require_scope("claims:read")

    return {
        "client_id": token.client_id,
        "scopes": token.scopes,
    }


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="127.0.0.1",
        port=8001,
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
    )
