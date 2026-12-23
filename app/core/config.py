from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AICTE Compliance & Audit Engine"
    environment: str = "development"
    database_url: str
    redis_url: str
    gemini_api_key: str = ""
    api_access_key: str = "change-me-in-env"
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
