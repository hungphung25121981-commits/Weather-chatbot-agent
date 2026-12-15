import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from weather_chatbot.agent import build_weather_agent
from weather_chatbot.config import get_settings
from weather_chatbot.utils import extract_content_text


_UI_PATH = Path(__file__).with_name("ui.html")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User query text")
    user_id: str = Field(default="default", description="User identifier for Chroma memory")
    thread_id: str | None = Field(default=None, description="Conversation thread ID")


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    user_id: str


class OpenAIMessage(BaseModel):
    role: str
    content: Any


class OpenAIChatCompletionRequest(BaseModel):
    model: str = "weather-chatbot"
    messages: list[OpenAIMessage]
    stream: bool = False
    user: str | None = None
    thread_id: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = build_weather_agent()
    yield


app = FastAPI(
    title="Weather Chatbot API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_agent_and_config(user_id: str, thread_id: str | None) -> tuple[Any, str, str, dict[str, Any]]:
    agent = getattr(app.state, "agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="Weather agent is not initialized.")
    resolved_user = user_id.strip() or "default"
    resolved_thread = thread_id or f"{resolved_user}-{uuid.uuid4().hex[:6]}"
    config = {"configurable": {"thread_id": resolved_thread, "user_id": resolved_user}}
    return agent, resolved_user, resolved_thread, config


async def _invoke_agent(message: str, user_id: str, thread_id: str | None) -> tuple[str, str]:
    agent, _, resolved_thread, config = _resolve_agent_and_config(user_id, thread_id)
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=message)]},
        config=config,
    )
    reply = extract_content_text(result["messages"][-1].content)
    return reply, resolved_thread


async def _stream_agent_tokens(
    agent: Any, message: str, config: dict[str, Any]
) -> AsyncIterator[str]:
    async for msg, _ in agent.astream(
        {"messages": [HumanMessage(content=message)]},
        config=config,
        stream_mode="messages",
    ):
        if isinstance(msg, AIMessage):
            text = extract_content_text(msg.content)
            if text:
                yield text


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return _UI_PATH.read_text(encoding="utf-8")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    reply, thread_id = await _invoke_agent(req.message, req.user_id, req.thread_id)
    return ChatResponse(reply=reply, thread_id=thread_id, user_id=req.user_id)


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    agent, resolved_user, resolved_thread, config = _resolve_agent_and_config(
        req.user_id, req.thread_id
    )

    async def _event_stream() -> AsyncIterator[str]:
        meta = {"type": "meta", "thread_id": resolved_thread, "user_id": resolved_user}
        yield f"data: {json.dumps(meta, ensure_ascii=False)}\n\n"
        try:
            async for token in _stream_agent_tokens(agent, req.message, config):
                payload = {"type": "token", "content": token}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as exc:
            err = {"type": "error", "detail": f"{type(exc).__name__}: {exc}"}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": "weather-chatbot",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(req: OpenAIChatCompletionRequest):
    user_text = ""
    for msg in reversed(req.messages):
        if msg.role == "user":
            user_text = extract_content_text(msg.content).strip()
            break
    if not user_text:
        raise HTTPException(status_code=400, detail="No user message found in messages.")

    user_id = (req.user or "default").strip() or "default"
    thread_id = req.thread_id or f"{user_id}-openai"
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if req.stream:
        agent, _, _, config = _resolve_agent_and_config(user_id, thread_id)

        async def _event_stream() -> AsyncIterator[str]:
            role_sent = False
            async for token in _stream_agent_tokens(agent, user_text, config):
                delta: dict[str, str] = {"content": token}
                if not role_sent:
                    delta["role"] = "assistant"
                    role_sent = True
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            done_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    reply, _ = await _invoke_agent(user_text, user_id, thread_id)
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
    }


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "weather_chatbot.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
