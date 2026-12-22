# src/melina/main.py

# =============================================================================
# Imports
# =============================================================================

# --- Built-in ----------------------------------------------------------------
import sys

# --- Third-Party -------------------------------------------------------------
from fastapi import FastAPI
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from loguru import logger
from pywa_async import WhatsApp, filters, types

# --- Local -------------------------------------------------------------------
from melina.agents.memory import create_memory_tools
from melina.config.prompts import SYSTEM_PROMPT
from melina.config.settings import get_settings

# =============================================================================
# App Setup
# =============================================================================

WA_MAX_TEXT_LEN = 4096

settings = get_settings()

logger.remove()
logger.add(sys.stderr, level="DEBUG" if settings.debug else "INFO")

is_prod = settings.environment == "production"

app = FastAPI(
    title=settings.app_name,
    debug=settings.debug,
    docs_url=None if is_prod else "/docs",
    redoc_url=None,
    openapi_url=None if is_prod else "/openapi.json",
)

wa = WhatsApp(
    phone_id=settings.meta.phone_number_id,
    waba_id=settings.meta.waba_id,
    token=settings.meta.access_token.get_secret_value(),
    app_secret=settings.meta.app_secret.get_secret_value(),
    verify_token=settings.meta.verify_token.get_secret_value(),
    api_version=settings.meta.graph_api_version.lstrip("v"),
    server=app,
    webhook_endpoint="/webhooks/whatsapp",
    validate_updates=True,
)

llm = ChatNVIDIA(
    model=settings.nvidia.fast_model,
    nvidia_api_key=settings.nvidia.api_key.get_secret_value(),
    timeout=30,
)


# =============================================================================
# Helpers
# =============================================================================


def _chunk_text(text: str, max_len: int = WA_MAX_TEXT_LEN) -> list[str]:
    """Split long replies to stay within WhatsApp's 4,096-char limit."""
    return [text[i : i + max_len] for i in range(0, len(text), max_len)]


# =============================================================================
# WhatsApp Handlers
# =============================================================================


@wa.on_message(filters.text)
async def receive_message(_: WhatsApp, msg: types.Message) -> None:

    user_id = msg.from_user.wa_id
    logger.info("Incoming text | id={} from={}", msg.id, user_id)

    try:
        await msg.indicate_typing()

        tools = create_memory_tools(user_id=user_id)
        agent = create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT)

        response = await agent.ainvoke({"messages": [HumanMessage(content=msg.text)]})
        reply_text = response["messages"][-1].text.strip()

        if not reply_text:
            raise ValueError(f"Agent returned empty reply for message {msg.id}")

        for chunk in _chunk_text(reply_text):
            await msg.reply(chunk)
    except Exception:
        logger.exception("Failed handling message | id={} from {}", msg.id, user_id)
        await msg.reply(
            "Something went wrong on our end. Please try again. If the error persists, our maintainers are working on it."
        )
        if settings.debug:
            raise


# =============================================================================
# Routes
# =============================================================================


@app.get("/healthz", tags=["Health"], include_in_schema=False)
async def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "application": settings.app_name,
    }
