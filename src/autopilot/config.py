from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_prefix="AUTOPILOT_", env_file=".env", extra="ignore"
    )

    env: str = "dev"
    log_level: str = "INFO"
    admin_key: str = ""