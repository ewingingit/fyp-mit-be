"""Centralized application configuration.

All runtime settings are sourced from environment variables (with sensible
defaults) through a single :class:`Config` instance.  ``load_dotenv`` at the
top of the module ensures a local ``backend/.env`` file is picked up before
settings are read.
"""

from __future__ import annotations

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()


class Config(BaseSettings):
    """Typed, environment-driven configuration for the FastAPI backend."""

    app_name: str = "MIT Prototype API"
    debug: bool = False

    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_service_role_key: str = ""
    app_environment: str = "development"

    cors_allowed_origins: str = (
        "http://localhost:8081,"
        "http://127.0.0.1:8081,"
        "http://localhost:19006,"
        "http://127.0.0.1:19006"
    )
    api_v1_prefix: str = "/api/v1"

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse ``cors_allowed_origins`` into a list of stripped origins."""
        return [
            origin.strip()
            for origin in self.cors_allowed_origins.split(",")
            if origin.strip()
        ]


config = Config()
