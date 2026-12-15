import asyncio
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, NotRequired

import chromadb
import numpy as np
import onnxruntime as ort
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
    hook_config,
)
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.channels.untracked_value import UntrackedValue
from langgraph.config import get_config
from langgraph.runtime import Runtime
from langgraph.types import Command
from transformers import AutoTokenizer

from weather_chatbot.config import get_settings
from weather_chatbot.utils import extract_message_text


class WeatherAgentState(AgentState):
    start_time: NotRequired[Annotated[float, UntrackedValue, PrivateStateAttr]]
    budget_used: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]
    call_count: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]
    blocked: NotRequired[Annotated[bool, UntrackedValue, PrivateStateAttr]]
    memory_context: NotRequired[Annotated[str, UntrackedValue, PrivateStateAttr]]


def _get_last_user_text(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return extract_message_text(msg)
    if messages:
        return extract_message_text(messages[-1])
    return ""


def _get_user_id(runtime: Runtime) -> str:
    ctx = getattr(runtime, "context", None)
    if isinstance(ctx, dict) and ctx.get("user_id"):
        return str(ctx["user_id"])
    if ctx is not None and getattr(ctx, "user_id", None):
        return str(ctx.user_id)
    try:
        cfg = get_config()
        return str((cfg or {}).get("configurable", {}).get("user_id", "default"))
    except RuntimeError:
        return "default"


class GuardrailMiddleware(AgentMiddleware):
    state_schema = WeatherAgentState

    def __init__(self, model_dir: str | Path, min_valid_prob: float = 0.6):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.session = ort.InferenceSession(
            str(Path(model_dir) / "model.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.min_valid_prob = min_valid_prob

    def _predict_sync(self, text: str) -> tuple[int, float]:
        encoded = self.tokenizer(text, return_tensors="np", truncation=True, max_length=256)
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": encoded["input_ids"].astype(np.int64),
                "attention_mask": encoded["attention_mask"].astype(np.int64),
            },
        )[0][0]
        exp = np.exp(logits - np.max(logits))
        probs = exp / exp.sum()
        return int(np.argmax(probs)), float(probs[0])  # 0: weather, 1: off-topic, 2: injection

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(
        self, state: WeatherAgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        user_text = _get_last_user_text(state["messages"])
        label, valid_prob = await asyncio.to_thread(self._predict_sync, user_text)
        if label == 2:
            return {
                "messages": [AIMessage(content="Request has been blocked.")],
                "blocked": True,
                "jump_to": "end",
            }
        if label == 1 or valid_prob < self.min_valid_prob:
            return {
                "messages": [AIMessage(content="Tôi chỉ hỗ trợ hỏi đáp về thời tiết và địa điểm.")],
                "blocked": True,
                "jump_to": "end",
            }
        return {"blocked": False}


class DynamicRoutingMiddleware(AgentMiddleware):
    state_schema = WeatherAgentState

    def __init__(self, small_model, large_model, max_budget: int | None = None):
        super().__init__()
        self.small_model = small_model
        self.large_model = large_model
        self.max_budget = max_budget if max_budget is not None else get_settings().max_budget

    async def awrap_model_call(
        self, request: ModelRequest, handler
    ) -> ExtendedModelResponse | ModelResponse:
        user_text = _get_last_user_text(request.state["messages"])
        is_complex = len(user_text) > 120 or any(
            k in user_text.lower() for k in ["so sánh", "lịch trình", "phân tích"]
        )

        cost = 2 if is_complex else 1
        used = request.state.get("budget_used", 0)
        call_count = request.state.get("call_count", 0)
        if used + cost > self.max_budget and is_complex and (used + 1 <= self.max_budget):
            is_complex = False
            cost = 1

        if is_complex:
            role_prompt = (
                "Bạn là chuyên gia khí tượng. Phân tích từng bước chi tiết cho người dùng, "
                "không tự thuật tên tool hay quá trình gọi tool."
            )
            selected_model = self.large_model
        else:
            role_prompt = (
                "Bạn là trợ lý thời tiết. Dùng các tool được cung cấp khi cần số liệu thực tế, "
                "chỉ trả lời kết quả rõ ràng và súc tích cho người dùng (không nhắc tên tool hay kế hoạch gọi tool)."
            )
            selected_model = self.small_model

        existing_system = request.system_prompt
        full_prompt = f"{role_prompt}\n\n{existing_system}" if existing_system else role_prompt
        request = request.override(
            model=selected_model,
            system_message=SystemMessage(content=full_prompt),
        )
        response = await handler(request)
        return ExtendedModelResponse(
            model_response=response,
            command=Command(
                update={
                    "budget_used": used + cost,
                    "call_count": call_count + 1,
                }
            ),
        )


class TelemetryMiddleware(AgentMiddleware):
    state_schema = WeatherAgentState

    def __init__(self, max_budget: int | None = None) -> None:
        super().__init__()
        self.max_budget = max_budget if max_budget is not None else get_settings().max_budget

    async def abefore_agent(
        self, state: WeatherAgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        return {
            "start_time": time.perf_counter(),
            "budget_used": 0,
            "call_count": 0,
            "blocked": False,
            "memory_context": "",
        }

    @hook_config(can_jump_to=["end"])
    async def abefore_model(
        self, state: WeatherAgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        if state.get("budget_used", 0) >= self.max_budget:
            return {
                "messages": [AIMessage(content="Agent has reached its limit at this session.")],
                "blocked": True,
                "jump_to": "end",
            }
        return None

    async def aafter_agent(
        self, state: WeatherAgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        start_time = state.get("start_time")
        elap = round(time.perf_counter() - start_time, 3) if start_time else 0.0
        call_count = state.get("call_count", 0)
        print(
            f"[Agent_log] latency={elap}s | total_msg={len(state['messages'])} | call_count={call_count}"
        )
        return None


class MemoryMiddleware(AgentMiddleware):
    state_schema = WeatherAgentState

    def __init__(
        self,
        persist_dir: str,
        collection_name: str = "weather_user_memory",
        warmup: bool = True,
    ):
        super().__init__()
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self.col = chromadb.PersistentClient(path=persist_dir).get_or_create_collection(
            name=collection_name
        )
        if warmup:
            self._warmup_embedding()

    def _warmup_embedding(self) -> None:
        embed_fn = getattr(self.col, "_embedding_function", None)
        if callable(embed_fn):
            try:
                embed_fn(["warmup"])
            except Exception as exc:
                print(f"[MemoryMiddleware] Embedding warmup skipped: {exc}")

    def _on_bg_task_done(self, task: asyncio.Task[Any]) -> None:
        self._bg_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                print(f"[MemoryMiddleware] Background memory save failed: {exc}")

    async def abefore_agent(
        self, state: WeatherAgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        user_id = _get_user_id(runtime)
        query = _get_last_user_text(state["messages"])
        if not query:
            return {"memory_context": ""}

        count = await asyncio.to_thread(self.col.count)
        if count == 0:
            return {"memory_context": ""}

        res = await asyncio.to_thread(
            self.col.query,
            query_texts=[query],
            n_results=min(3, count),
            where={"user_id": user_id},
        )

        docs = (res.get("documents") or [[]])[0]
        if not docs:
            return {"memory_context": ""}

        return {"memory_context": "Ngữ cảnh cũ:\n" + "\n".join(docs)}

    async def awrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        memory_context = request.state.get("memory_context", "")
        if memory_context:
            existing_system = request.system_prompt
            merged = (
                f"{existing_system}\n\n{memory_context}" if existing_system else memory_context
            )
            request = request.override(system_message=SystemMessage(content=merged))
        return await handler(request)

    async def aafter_agent(
        self, state: WeatherAgentState, runtime: Runtime
    ) -> dict[str, Any] | None:
        if state.get("blocked", False):
            return None

        user_id = _get_user_id(runtime)
        user_text = ""
        ai_text = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage) and not ai_text:
                ai_text = extract_message_text(msg)
            elif isinstance(msg, HumanMessage):
                user_text = extract_message_text(msg)
                break

        if user_text and ai_text:
            doc = f"User: {user_text}\nAssistant: {ai_text}"
        else:
            doc = user_text or ai_text

        if doc:
            doc_id = f"{user_id}_{uuid.uuid4().hex[:8]}"
            task = asyncio.create_task(
                asyncio.to_thread(
                    self.col.add,
                    ids=[doc_id],
                    documents=[doc],
                    metadatas=[{"user_id": user_id}],
                )
            )
            self._bg_tasks.add(task)
            task.add_done_callback(self._on_bg_task_done)
        return None