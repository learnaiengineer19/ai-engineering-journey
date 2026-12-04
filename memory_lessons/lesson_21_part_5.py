
"""
LESSON 21 - PART 5
Automatic Memory Extraction, Updates & Deletion

Run:
python -m memory_lessons.lesson_21_part_5
"""

import asyncio
import re

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END,
)
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import InMemorySaver


# -----------------------------------
# 1. STRUCTURED MEMORY CANDIDATES
# -----------------------------------

MemoryKey = Literal["diet", "work_style"]


class MemoryCandidate(BaseModel):
    key: MemoryKey
    value: str
    evidence_quote: str = Field(
        description=(
            "Exact words copied from the user's "
            "current message supporting this fact."
        )
    )


class ExtractionResult(BaseModel):
    candidates: list[MemoryCandidate] = Field(
        default_factory=list
    )


# -----------------------------------
# 2. RUNTIME CONTEXT
# -----------------------------------

@dataclass
class Context:
    user_id: str


class AgentState(MessagesState):
    candidates: list[dict]
    delete_key: str | None
    operation_log: list[str]


# -----------------------------------
# 3. MODEL AND STORE
# -----------------------------------

model = ChatOllama(
    model="qwen2:7b",
    temperature=0,
)

extractor = model.with_structured_output(
    ExtractionResult,
    method="json_schema",
)

store = InMemoryStore()
checkpointer = InMemorySaver()


# -----------------------------------
# 4. TRUSTED VALIDATION RULES
# -----------------------------------

ALLOWED_VALUES = {
    "diet": {"vegetarian", "vegan"},
    "work_style": {"remote", "hybrid", "on-site"},
}


def normalize(value: str) -> str:
    return value.strip().lower()


def explicitly_supported(
    message: str,
    candidate: MemoryCandidate,
) -> bool:
    """
    This demo accepts only first-person
    preferences using known vocabulary.

    It rejects unsupported or ambiguous
    values rather than guessing.
    """

    text = message.lower()

    if not re.search(r"\b(i|my)\b", text):
        return False

    value = normalize(candidate.value)

    if value not in ALLOWED_VALUES[candidate.key]:
        return False

    if candidate.evidence_quote.lower() not in text:
        return False

    if not candidate.evidence_quote.strip():
        return False

    # Conservative: skip common negated claims.
    if re.search(
        r"\b(not|don't|do not|no longer)\b",
        text
    ):
        return False

    if candidate.key == "diet":
        return bool(
            re.search(
                rf"\b{re.escape(value)}\b",
                text
            )
        )

    if candidate.key == "work_style":
        return bool(
            re.search(
                rf"\b{re.escape(value)}\b",
                text
            )
        )

    return False


def explicit_deletion(message: str) -> str | None:
    """
    Delete only for recognized explicit
    commands. This is deliberately narrow.
    """

    normalized = " ".join(
        message.lower().strip().split()
    ).rstrip(".")

    commands = {
        "forget my diet preference": "diet",
        "delete my diet preference": "diet",
        "forget my work preference": "work_style",
        "delete my work preference": "work_style",
    }

    return commands.get(normalized)


# -----------------------------------
# 5. NODE: EXTRACT MEMORY CANDIDATES
# -----------------------------------

async def extract_memory(
    state: AgentState,
    runtime: Runtime[Context],
):

    # The current invocation's newest message.
    message = state["messages"][-1].content

    delete_key = explicit_deletion(message)

    if delete_key:
        print("[EXTRACT] Explicit deletion request")

        return {
            "candidates": [],
            "delete_key": delete_key,
        }

    print("\n[EXTRACT] Asking Qwen2")

    try:
        result = await extractor.ainvoke(
            [
                (
                    "system",
                    "Extract only explicit, durable "
                    "personal preferences stated by "
                    "the user in the CURRENT message. "
                    "Supported categories: "
                    "diet and work_style. "
                    "Diet values: vegetarian, vegan. "
                    "Work values: remote, hybrid, on-site. "
                    "Use canonical lowercase values. "
                    "Copy the exact supporting phrase "
                    "into evidence_quote. "
                    "If there is no supported personal "
                    "preference, return an empty list. "
                    "Do not infer or invent facts."
                ),
                ("human", message),
            ]
        )

    except Exception as exc:
        print("[EXTRACT ERROR]", exc)

        # Fail closed: no memory write.
        return {
            "candidates": [],
            "delete_key": None,
        }

    candidates = []

    for candidate in result.candidates:

        if explicitly_supported(message, candidate):
            candidates.append(
                candidate.model_dump()
            )
        else:
            print(
                "[REJECTED CANDIDATE]",
                candidate.model_dump()
            )

    print("[ACCEPTED CANDIDATES]", candidates)

    return {
        "candidates": candidates,
        "delete_key": None,
    }


# -----------------------------------
# 6. NODE: APPLY MEMORY OPERATIONS
# -----------------------------------

async def apply_memory(
    state: AgentState,
    runtime: Runtime[Context],
):

    user_id = runtime.context.user_id

    namespace = (
        "users",
        user_id,
        "preferences",
    )

    operations = []

    # Deletions are handled explicitly.
    delete_key = state.get("delete_key")

    if delete_key:
        previous = await runtime.store.aget(
            namespace,
            delete_key,
        )

        await runtime.store.adelete(
            namespace,
            delete_key,
        )

        operation = (
            f"DELETE {delete_key}"
            if previous is not None
            else f"NOT FOUND {delete_key}"
        )

        operations.append(operation)
        print("[MEMORY]", operation)

        return {
            "operation_log": operations,
        }

    # Process validated memory proposals.
    for candidate in state.get("candidates", []):

        key = candidate["key"]
        value = normalize(candidate["value"])

        previous = await runtime.store.aget(
            namespace,
            key,
        )

        if previous is None:
            operation = "CREATE"

        elif previous.value["value"] == value:
            operation = "UNCHANGED"

        else:
            operation = "UPDATE"

        if operation != "UNCHANGED":
            await runtime.store.aput(
                namespace,
                key,
                {
                    "value": value,
                },
            )

        message = f"{operation} {key}={value}"

        operations.append(message)
        print("[MEMORY]", message)

    if not operations:
        operations.append("SKIP: no memory changes")

    return {
        "operation_log": operations,
    }


# -----------------------------------
# 7. BUILD THE GRAPH
# -----------------------------------

builder = StateGraph(
    AgentState,
    context_schema=Context,
)

builder.add_node(
    "extract_memory",
    extract_memory,
)

builder.add_node(
    "apply_memory",
    apply_memory,
)

builder.add_edge(START, "extract_memory")
builder.add_edge(
    "extract_memory",
    "apply_memory",
)
builder.add_edge("apply_memory", END)

graph = builder.compile(
    store=store,
    checkpointer=checkpointer,
)


# -----------------------------------
# 8. RUN A CONVERSATION
# -----------------------------------

async def process(
    user_id: str,
    thread_id: str,
    message: str,
):

    print("\n" + "=" * 55)
    print("USER:", user_id)
    print("THREAD:", thread_id)
    print("MESSAGE:", message)

    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content=message)
            ],
            "candidates": [],
            "delete_key": None,
            "operation_log": [],
        },
        config={
            "configurable": {
                "thread_id": thread_id
            }
        },
        context=Context(user_id=user_id),
    )

    print(
        "OPERATIONS:",
        result["operation_log"]
    )


async def inspect_memory(user_id: str):

    namespace = (
        "users",
        user_id,
        "preferences",
    )

    items = await store.asearch(
        namespace,
        limit=20,
    )

    print(f"\nSAVED MEMORY FOR {user_id}:")

    for item in items:
        print(item.key, "=", item.value)

    if not items:
        print("(empty)")


# -----------------------------------
# 9. TEST SCENARIOS
# -----------------------------------

async def main():

    await process(
        "user-001",
        "thread-A",
        "I prefer vegetarian food.",
    )

    await process(
        "user-001",
        "thread-B",
        "I now prefer vegan food.",
    )

    await process(
        "user-001",
        "thread-C",
        "I prefer hybrid working.",
    )

    await process(
        "user-001",
        "thread-D",
        "What's the weather like?",
    )

    await inspect_memory("user-001")

    await process(
        "user-001",
        "thread-E",
        "Forget my diet preference.",
    )

    await inspect_memory("user-001")

    await inspect_memory("user-002")


if __name__ == "__main__":
    asyncio.run(main())
