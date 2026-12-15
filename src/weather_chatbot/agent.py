from langchain.agents import create_agent
from langchain_cohere import ChatCohere
from langchain_google_genai import ChatGoogleGenerativeAI as CG
from langgraph.checkpoint.memory import MemorySaver

from weather_chatbot.config import Settings, get_settings
from weather_chatbot.middleware import (
    DynamicRoutingMiddleware,
    GuardrailMiddleware,
    MemoryMiddleware,
    TelemetryMiddleware,
)
from weather_chatbot.tools import WEATHER_TOOLS


def _is_configured(value: str | None) -> bool:
    return bool(value and value.strip() and value.strip().lower() != "empty")


def _build_models(settings: Settings):
    provider = settings.llm_provider
    if provider == "auto":
        if settings.llama_model_path is not None:
            provider = "llama_cpp"
        elif _is_configured(settings.llm_base_url):
            provider = "llama_server"
        else:
            provider = "api"

    if provider == "llama_cpp":
        if settings.llama_model_path is None:
            raise ValueError("llama_model_path must be set when llm_provider='llama_cpp'.")
        from langchain_community.chat_models import ChatLlamaCpp

        kwargs: dict = {
            "model_path": str(settings.llama_model_path),
            "n_ctx": settings.llama_n_ctx,
            "n_gpu_layers": settings.llama_n_gpu_layers,
            "verbose": False,
        }
        if settings.llama_chat_format:
            kwargs["chat_format"] = settings.llama_chat_format
        local_model = ChatLlamaCpp(**kwargs)
        return local_model, local_model

    if provider == "llama_server":
        if not _is_configured(settings.llm_base_url):
            raise ValueError("llm_base_url must be set when llm_provider='llama_server'.")
        from langchain_openai import ChatOpenAI

        api_key = settings.llm_api_key if _is_configured(settings.llm_api_key) else "sk-no-key-required"
        small_model = ChatOpenAI(
            model=settings.small_model_name,
            base_url=settings.llm_base_url,
            api_key=api_key,
        )
        large_model = ChatOpenAI(
            model=settings.large_model_name,
            base_url=settings.llm_base_url,
            api_key=api_key,
        )
        return small_model, large_model

    small_model = ChatCohere(
        model=settings.small_model_name,
        cohere_api_key=settings.small_model_api_key,
    )
    large_model = CG(
        model=settings.large_model_name,
        google_api_key=settings.large_model_api_key,
    )
    return small_model, large_model


def build_weather_agent(checkpointer=None):
    settings = get_settings()
    small_model, large_model = _build_models(settings)

    return create_agent(
        model=small_model,
        tools=WEATHER_TOOLS,
        checkpointer=checkpointer or MemorySaver(),
        middleware=[
            TelemetryMiddleware(max_budget=settings.max_budget),
            GuardrailMiddleware(model_dir=settings.guardrail_model_dir),
            MemoryMiddleware(
                persist_dir=str(settings.chroma_persist_dir),
                collection_name=settings.chroma_collection_name,
            ),
            DynamicRoutingMiddleware(
                small_model=small_model,
                large_model=large_model,
                max_budget=settings.max_budget,
            ),
        ],
    )