# src/melina/main.py

# =============================================================================
# Imports
# =============================================================================

# --- Third-Party -------------------------------------------------------------
from fastapi import FastAPI
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from loguru import logger
from pywa_async import WhatsApp, filters, types

# --- Local -------------------------------------------------------------------
from melina.config.logger import configure_logging
from melina.config.settings import get_settings

# =============================================================================
# App Setup
# =============================================================================

settings = get_settings()
configure_logging(debug=settings.debug)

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

# Replies use the fast model: the default model was measured at ~63s per reply
# (2s+ under webhook retry), while this one answers in ~2s.
llm = ChatNVIDIA(
    model=settings.nvidia.fast_model,
    nvidia_api_key=settings.nvidia.api_key.get_secret_value(),
    timeout=30,
)

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=SystemMessage(
        content=(
            "You are Melina, a helpful Whatsapp assistant. "
            "Answer a customer's message clearly and concisely."
        )
    ),
)

# =============================================================================
# WhatsApp Handlers
# =============================================================================


@wa.on_message(filters.text)
async def receive_message(_: WhatsApp, msg: types.Message) -> None:
    logger.info("Incoming text | id={} from={}", msg.id, msg.from_user.wa_id)

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=msg.text)]}
    )
    ai_message: AIMessage = result["messages"][-1]

    await msg.reply(ai_message.text)


# =============================================================================
# Routes
# =============================================================================


@app.get("/healthz", tags=["Health"], include_in_schema=False)
async def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "application": settings.app_name,
    }
