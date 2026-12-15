from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM serving (llama-server / ollama / vllm / sglang OpenAI-compatible)
    llm_provider: Literal["auto", "api", "llama_server", "llama_cpp"] = "auto"
    llm_base_url: str = "Empty"
    llm_api_key: str = "Empty"

    # Direct local GGUF via llama-cpp-python (tuy chon)
    llama_model_path: Path | None = None
    llama_n_ctx: int = 4096
    llama_n_gpu_layers: int = 0
    llama_chat_format: str | None = None

    # FastAPI server
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    

    small_model_name: str= "command-r7b-12-2024"
    large_model_name: str= "gemini-3.8-flash"
    judge_model_name: str|None=None # opensource jev 


    small_model_api_key: str |None=None
    large_model_api_key: str|None=None 
    #Agent_Middleware

    max_budget: int= 8


    weather_timeout_sec: float = 10.0
    weather_cache_ttl_sec: int=600 # lo 10 phut la xoa
    weather_cache_maxsize: int = 128

     
    guardrail_model_dir: Path = Path("models/guardrail_onnx")
    #Database nay tam thoi dung local (chroma)

    data_dir: Path = Path("data")
    sqlite_db_path: Path = Path("data/checkpoints.sqlite")
    chroma_persist_dir: Path = Path("data/chroma_db")
    chroma_collection_name: str = "weather_user_memory"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)

@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
