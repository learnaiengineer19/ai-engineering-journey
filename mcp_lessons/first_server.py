
"""
LESSON 20 - PART 1
Our first MCP server.

This server exposes:
1. A tool to retrieve insurance claim details.
2. A tool to calculate approved claim exposure.
3. A resource with information about claim statuses.
4. A reusable prompt for claim review.

All data is fictional.
"""

from mcp.server import MCPServer
import os


# --------------------------------------------
# STEP 1: CREATE MCP SERVER
# --------------------------------------------

mcp = MCPServer("Insurance MCP Server")


# --------------------------------------------
# STEP 2: SAMPLE CLAIM DATA
# --------------------------------------------

CLAIMS = {
    "CLM1001": {
        "status": "Under Review",
        "amount": 4500.0,
    },
    "CLM1002": {
        "status": "Approved",
        "amount": 850.0,
    },
    "CLM1004": {
        "status": "Approved",
        "amount": 3200.0,
    },
}


# --------------------------------------------
# STEP 3: REGISTER TOOL 1
# --------------------------------------------

@mcp.tool()
def get_claim_details(claim_id: str) -> dict:
    """
    Look up a fictional insurance claim by ID.

    Args:
        claim_id: The claim identifier,
                  such as CLM1004.

    Returns:
        Claim ID, status and amount,
        or a not-found error.
    """

    claim = CLAIMS.get(claim_id)

    if claim is None:
        return {
            "found": False,
            "claim_id": claim_id,
            "message": "Claim not found",
        }

    return {
        "found": True,
        "claim_id": claim_id,
        "status": claim["status"],
        "amount": claim["amount"],
    }


# --------------------------------------------
# STEP 4: REGISTER TOOL 2
# --------------------------------------------

@mcp.tool()
def calculate_approved_exposure() -> dict:
    """
    Calculate the total value of approved claims.

    Uses only the fictional claims dataset.
    """

    approved_claims = [
        claim
        for claim in CLAIMS.values()
        if claim["status"] == "Approved"
    ]

    return {
        "claim_count": len(approved_claims),
        "total_amount": sum(
            claim["amount"]
            for claim in approved_claims
        ),
    }


# --------------------------------------------
# STEP 5: REGISTER A RESOURCE
# --------------------------------------------

@mcp.resource("insurance://claim-status-guide")
def claim_status_guide() -> str:
    """
    Reference information about claim statuses.
    """

    return (
        "Approved: Claim has been approved.\n"
        "Under Review: Claim is being assessed.\n"
        "Rejected: Claim has been declined."
    )


# --------------------------------------------
# STEP 6: REGISTER A PROMPT
# --------------------------------------------

@mcp.prompt()
def review_claim_prompt(claim_id: str) -> str:
    """
    Reusable prompt for reviewing a claim.
    """

    return (
        f"Review insurance claim {claim_id}. "
        "Retrieve the claim details using an "
        "authorized tool. Explain the status "
        "and amount. Do not invent missing data."
    )



@mcp.tool()
def get_server_process_info() -> dict:
    """Return the server's operating-system process ID."""

    return {
        "server_pid": os.getpid(),
        "parent_pid": os.getppid(),
    }
# --------------------------------------------
# STEP 7: START THE SERVER
# --------------------------------------------

if __name__ == "__main__":

    mcp.run(transport="stdio")
