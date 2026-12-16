import asyncio

from composio import Composio
from langchain_mcp_adapters.client import MultiServerMCPClient

from melina.config.settings import get_settings


# =============================================================================
# Composio Setup
# =============================================================================

settings = get_settings()
api_key = settings.composio.api_key.get_secret_value()

composio = Composio(api_key=api_key)
session = composio.create(
    user_id=settings.composio.user_id,
    toolkits=["whatsapp"],
    mcp=True,
)


# =============================================================================
# MCP Client
# =============================================================================

client = MultiServerMCPClient(
    {
        "whatsapp-agent": {
            "transport": "streamable_http",
            "url": session.mcp.url,
            "headers": {"x-api-key": api_key},
        }
    }
)


# -----------------------------------------------------------------------------
# Tool Loader
# -----------------------------------------------------------------------------

async def get_tools():
    return await client.get_tools()


if __name__ == "__main__":
    tools = asyncio.run(get_tools())
    print(tools)