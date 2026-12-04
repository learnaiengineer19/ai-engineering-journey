
"""
LESSON 21 - PART 6
Persistent Workflow Recovery

Commands:
  python -m memory_lessons.lesson_21_part_6 start
  python -m memory_lessons.lesson_21_part_6 inspect
  python -m memory_lessons.lesson_21_part_6 resume approve
  python -m memory_lessons.lesson_21_part_6 resume reject

Run each command in a NEW Python process.

No LLM is needed: this isolates checkpointing behaviour.
"""

import argparse
import asyncio

from pathlib import Path
from typing import Literal

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END,
)
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


DB_PATH = (
    Path(__file__).resolve().parent
    / "lesson_21_workflows.sqlite"
)

THREAD_ID = "claim-review-CLM1004"

CONFIG = {
    "configurable": {
        "thread_id": THREAD_ID
    }
}


# ------------------------------------
# 1. GRAPH STATE
# ------------------------------------

class ClaimState(MessagesState):
    claim_id: str
    amount: float
    status: str
    reviewer: str | None


# ------------------------------------
# 2. NODE: VALIDATE CLAIM
# ------------------------------------

def validate_claim(state: ClaimState):

    print("\n[NODE] validate_claim EXECUTED")

    if not state["claim_id"].startswith("CLM"):
        raise ValueError("Invalid claim ID")

    if state["amount"] <= 0:
        raise ValueError("Invalid claim amount")

    print("Claim validated successfully")

    return {
        "status": "validated"
    }


# ------------------------------------
# 3. NODE: HUMAN APPROVAL
# ------------------------------------

def request_approval(state: ClaimState):

    print("\n[NODE] request_approval EXECUTED")

    decision = interrupt({
        "claim_id": state["claim_id"],
        "amount": state["amount"],
        "question": "Approve this claim?",
    })

    print("[RESUMED] Decision:", decision)

    approved = decision["approved"]

    return {
        "status": (
            "approved" if approved else "rejected"
        ),
        "reviewer": decision["reviewer"],
    }


# ------------------------------------
# 4. NODE: FINALIZE
# ------------------------------------

def finalize(state: ClaimState):

    print("\n[NODE] finalize EXECUTED")

    response = (
        f"Claim {state['claim_id']} "
        f"for ${state['amount']:,.2f} "
        f"was {state['status']} "
        f"by {state['reviewer']}."
    )

    return {
        "messages": [
            AIMessage(content=response)
        ]
    }


# ------------------------------------
# 5. BUILD GRAPH
# ------------------------------------

def build_graph(checkpointer):

    builder = StateGraph(ClaimState)

    builder.add_node(
        "validate_claim",
        validate_claim,
    )

    builder.add_node(
        "request_approval",
        request_approval,
    )

    builder.add_node(
        "finalize",
        finalize,
    )

    builder.add_edge(
        START,
        "validate_claim",
    )

    builder.add_edge(
        "validate_claim",
        "request_approval",
    )

    builder.add_edge(
        "request_approval",
        "finalize",
    )

    builder.add_edge(
        "finalize",
        END,
    )

    return builder.compile(
        checkpointer=checkpointer
    )


# ------------------------------------
# 6. INSPECT SAVED STATE
# ------------------------------------

async def inspect(graph):

    snapshot = await graph.aget_state(CONFIG)

    print("\n===== SAVED STATE =====")
    print("Values:", snapshot.values)
    print("Next nodes:", snapshot.next)

    if snapshot.tasks:
        for task in snapshot.tasks:
            print("Task:", task.name)
            print("Interrupts:", task.interrupts)

    print(
        "Messages:",
        len(snapshot.values.get("messages", []))
    )

    for message in snapshot.values.get(
        "messages", []
    ):
        print(
            type(message).__name__,
            ":",
            message.content,
        )


# ------------------------------------
# 7. START THE WORKFLOW
# ------------------------------------

async def start(graph):

    existing = await graph.aget_state(CONFIG)

    if existing.values:
        print(
            "This thread already exists. "
            "Use inspect or resume. "
            "Use a fresh thread ID for a new run."
        )
        return

    result = await graph.ainvoke(
        {
            "claim_id": "CLM1004",
            "amount": 3200.0,
            "status": "new",
            "reviewer": None,
            "messages": [
                HumanMessage(
                    content=(
                        "Please review insurance "
                        "claim CLM1004."
                    )
                )
            ],
        },
        config=CONFIG,
        durability="sync",
    )

    print("\n===== FIRST RUN RESULT =====")

    if "__interrupt__" in result:
        print("Graph paused for human approval")

    await inspect(graph)


# ------------------------------------
# 8. RESUME THE WORKFLOW
# ------------------------------------

async def resume(graph, decision: str):

    snapshot = await graph.aget_state(CONFIG)

    if "request_approval" not in snapshot.next:
        print(
            "No pending approval for this thread."
        )
        return

    print("\n===== RESUMING WORKFLOW =====")

    result = await graph.ainvoke(
        Command(
            resume={
                "approved": decision == "approve",
                "reviewer": "manager-demo",
            }
        ),
        config=CONFIG,
        durability="sync",
    )

    print("\nFINAL STATUS:", result["status"])
    print(
        "FINAL MESSAGE:",
        result["messages"][-1].content,
    )

    await inspect(graph)


# ------------------------------------
# 9. COMMAND-LINE ENTRY POINT
# ------------------------------------

async def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["start", "inspect", "resume"],
    )

    parser.add_argument(
        "decision",
        nargs="?",
        choices=["approve", "reject"],
    )

    args = parser.parse_args()

    if args.action == "resume" and not args.decision:
        parser.error(
            "resume requires approve or reject"
        )

    async with AsyncSqliteSaver.from_conn_string(
        str(DB_PATH)
    ) as saver:

        graph = build_graph(saver)

        if args.action == "start":
            await start(graph)

        elif args.action == "inspect":
            await inspect(graph)

        elif args.action == "resume":
            await resume(
                graph,
                args.decision,
            )


if __name__ == "__main__":
    asyncio.run(main())
