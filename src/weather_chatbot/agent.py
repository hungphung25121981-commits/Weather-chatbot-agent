from langchain_cohere import ChatCohere
from langchain_google_genai import ChatGoogleGenerativeAI as CG
from langchain.agents import create_agent
from weather_chatbot.config import get_settings
from weather_chatbot.middleware import (
    DynamicRoutingMiddleware,
    TelemetryMiddleware,
    GuardrailMiddleware,
    MemoryMiddleware
       )
from weather_chatbot.tools import WEATHER_TOOLS
from langgraph.checkpoint.memory import MemorySaver



def build_weather_agent(checkpointer=None):
    settings = get_settings()

    small_model = ChatCohere(
        model=settings.small_model_name,
        cohere_api_key=settings.small_model_api_key,
    )
    large_model = CG(
        model=settings.large_model_name,
        google_api_key=settings.large_model_api_key,
    )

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