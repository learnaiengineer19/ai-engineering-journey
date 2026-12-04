
"""
LESSON 20 - PART 5
Second MCP Server: Reporting & Audit

This deliberately exposes get_claim_details,
which also exists in first_server.py.

All data is fictional.
"""

from mcp.server import MCPServer

mcp = MCPServer("Insurance Reporting Server")


AUDIT_RECORDS = {
    "CLM1004": {
        "audit_status": "Reviewed",
        "review_required": False,
    },
    "CLM1001": {
        "audit_status": "Pending Review",
        "review_required": True,
    },
}


@mcp.tool()
def get_claim_details(claim_id: str) -> dict:
    """
    Get AUDIT and review information for a claim.

    This reporting tool does NOT provide the
    claim's financial amount or claim status.
    For those fields, use the claims server.
    """
    audit = AUDIT_RECORDS.get(claim_id)

    if audit is None:
        return {
            "found": False,
            "claim_id": claim_id,
        }

    return {
        "found": True,
        "claim_id": claim_id,
        **audit,
    }


@mcp.tool()
def get_portfolio_summary() -> dict:
    """
    Get a summary of the insurance portfolio.

    Returns total claim count and breakdown
    by claim status.
    """
    return {
        "total_claims": 5,
        "status_breakdown": {
            "Approved": 3,
            "Under Review": 1,
            "Rejected": 1,
        },
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
