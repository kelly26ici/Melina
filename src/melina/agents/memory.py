from __future__ import annotations

from functools import lru_cache
from typing import Any

from warnings import filterwarnings
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, tool
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from mem0 import AsyncMemory

from melina.config.settings import get_settings

filterwarnings("ignore", category=UserWarning)

# ====================================================================================
# Memory Instance (Lazy Mem0 OSS Setup)
# ====================================================================================

@lru_cache(maxsize=1)
def get_memory() -> AsyncMemory:
    settings = get_settings()

    llm_model = ChatNVIDIA(
            model=settings.nvidia.fast_model,
            temperature = 0.1,
            )

    embedding_model = NVIDIAEmbeddings(
            model = "nvidia/nemotron-3.5-embed-1b",
            dimensions = 2048,
            )

    config: dict[str, Any] = {
            "llm": {
                "provider": "langchain",
                "config": {
                    "model": llm_model,
                    },
                },
            "embedder": {
                "provider": "langchain",
                "config": {
                    "model": embedding_model,
                    },
                },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "melina_mem0",
                    "path": "./qdrant_data",
                    },
                },
            }
            return AsyncMemory.from_config(config)


# =================================================================================
# Helpers
#==================================================================================

def _extract_results(res: Any) -> list[dict[str, Any]]:
    """Normalize mem0 responses across dict and list  return shapes."""
    if isinstance(res, dict):
        return res.get("results", []) or []
    return res or []

def _format_memories(items: list[dict[str, Any]], empty_message: str) -> str:
    if not items:
        return empty_message
    return "\n".join(f"-[{m['id']}] {m['memory']}" for m in items)


# ===================================================================================
# Langchain Tools (Scoped per Whatsapp user)
# ===================================================================================

def create_memory_tools(user_id: str) -> list[BaseTool]:
    """Return mem0 OSS tools strictly scoped to a single user_id."""
    cleaned_user_id = user_id.strip()
    if not cleaned_user_id:
        raise ValueError("User id must be a non empty string")
    memory = get_memory()

    @tool
    async def save_memory(fact: str) -> str:
        """Save an important, lasting user preference or fact to long-term memory."""
        user_id = _require_user_id()
        cleaned = fact.strip
        if not cleaned:
            return "Nothing saved: memory fact was empty."
        await get_memory().add([HumanMessage(content=cleaned), user_id=user_id])
        return f"Saved memory: {cleaned}"

    @tool
    async def search_memories(query: str, top_k: int = 5) -> str:
        """Search long term memory for facts relevant to the query."""
        cleaned = query.strip()
        if not cleaned:
            return "Please provide a non empty search query."

        limit = max(1, min(top_k, 20))
        res = await memory.search(
            cleaned,
            filters={"user_id": cleaned_user_id},
            top_k = limit,
        )
        return _format_memories(_extract_results(res), "No relevant memories found.")

    @tool
    async def list_memories() -> str:
        """List all sorted long term memories for the current user."""
        res = await memory.get_all(filters={"user_id": cleaned_user_id})
        return _format_memories(_extract_results(res), "No memories stored yet.")

    @tool
    async def delete_memory(memory_id: str) -> str:
        """Delete a specific memory by its ID after verifying it belongs to this user."""
        cleaned_id = memory_id.strip()
        if not cleaned_id:
            return "Please provide  a valid memory ID."

        existing = _extract_results(
                await memory.get_all(filters={"user_id": user_id})
        )

        if cleaned_id not in {m["id"] for m in existing}:
            return "Memory ID not found for this user."

        await memory.delete(memory_id=cleaned_id)
        return f"Deleted memory {cleaned_id}"
    return [save_memory, search_memories, list_memories, delete_memory]
