"""Settings loaded from the environment (.env in development)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    fred_api_key: str
    sec_user_agent: str
    finnhub_api_key: str
    gemini_api_key: str
    database_url: str


def get_settings() -> Settings:
    return Settings(
        fred_api_key=os.environ.get("FRED_API_KEY", ""),
        sec_user_agent=os.environ.get("SEC_USER_AGENT", ""),
        finnhub_api_key=os.environ.get("FINNHUB_API_KEY", ""),
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        database_url=os.environ.get(
            "DATABASE_URL", "postgresql://marksights:marksights@localhost:5432/marksights"
        ),
    )
