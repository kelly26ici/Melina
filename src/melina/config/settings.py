# src/melina/config/settings.py

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# =============================================================================
# Integration Sub-Settings
# =============================================================================


class MetaSettings(BaseModel):

    access_token: SecretStr
    app_id: str | None = None
    phone_number_id: str = Field(min_length=1)
    waba_id: str = Field(min_length=1)
    verify_token: SecretStr
    app_secret: SecretStr
    base_url: HttpUrl = HttpUrl("https://graph.facebook.com")
    graph_api_version: str = Field(default="v27.0", pattern=r"^v\d+\.\d+$")

    # -------------------------------------------------------------------------
    # Computed Endpoints
    # -------------------------------------------------------------------------
    @property
    def whatsapp_api_url(self) -> str:
        base = str(self.base_url).rstrip("/")
        return f"{base}/{self.graph_api_version}/{self.phone_number_id}"

    @property
    def whatsapp_messages_url(self) -> str:
        return f"{self.whatsapp_api_url}/messages"


class ComposioSettings(BaseModel):
    api_key: SecretStr
    user_id: str = "melina"


class Mem0Settings(BaseModel):
    api_key: SecretStr


class NvidiaSettings(BaseModel):
    api_key: SecretStr
    default_model: str = "stepfun-ai/step-5-preview"
    fast_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    embedding_model: str = "nvidia/nemotron-3.5-embed-1b"
    rerank_model: str = "nvidia/nemotron-3.5-rerank-1b"


# =============================================================================
# Root Application Settings
# =============================================================================


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_nested_delimiter="__",
        extra="ignore",
    )

    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------
    app_name: str = "melina"
    environment: Literal["development", "staging", "production"] = "production"
    debug: bool = False

    # -------------------------------------------------------------------------
    # Integrations
    # -------------------------------------------------------------------------
    meta: MetaSettings
    composio: ComposioSettings
    mem0: Mem0Settings
    nvidia: NvidiaSettings

    # -------------------------------------------------------------------------
    # Convenience Properties
    # -------------------------------------------------------------------------
    @property
    def whatsapp_api_url(self) -> str:
        return self.meta.whatsapp_api_url


# =============================================================================
# Settings Loader
# =============================================================================


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
