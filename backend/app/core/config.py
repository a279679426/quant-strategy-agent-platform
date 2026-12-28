from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(default="量化策略研发辅助系统", alias="APP_NAME")
    app_env: str = Field(default="dev", alias="APP_ENV")
    api_prefix: str = Field(default="/api/v1", alias="API_PREFIX")
    deepseek_api_key: str | None = Field(default=None, alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL")
    deepseek_model: str = Field(default="deepseek-v4-pro", alias="DEEPSEEK_MODEL")
    frontend_origin: str = Field(default="http://127.0.0.1:8301", alias="FRONTEND_ORIGIN")
    data_source: str = Field(default="baostock", alias="DATA_SOURCE")
    market_cache_dir: Path = Field(default=BASE_DIR / "data" / "cache", alias="MARKET_CACHE_DIR")
    experiment_dir: Path = Field(default=BASE_DIR / "data" / "experiments", alias="EXPERIMENT_DIR")
    default_start_date: str = Field(default="2024-01-01", alias="DEFAULT_START_DATE")
    default_end_date: str = Field(default="2026-06-30", alias="DEFAULT_END_DATE")
    default_benchmark_code: str = Field(default="000300", alias="DEFAULT_BENCHMARK_CODE")
    backtest_initial_cash: float = Field(default=1_000_000, alias="BACKTEST_INITIAL_CASH")
    backtest_commission: float = Field(default=0.0003, alias="BACKTEST_COMMISSION")
    backtest_slippage: float = Field(default=0.0005, alias="BACKTEST_SLIPPAGE")
    max_optimization_rounds: int = Field(default=2, alias="MAX_OPTIMIZATION_ROUNDS")
    strategy_template_file: Path = BASE_DIR / "data" / "strategy_templates.yaml"
    knowledge_corpus_file: Path = BASE_DIR / "data" / "knowledge_corpus.json"
    fundamental_feature_file: Path = BASE_DIR / "data" / "fundamental_features.csv"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
