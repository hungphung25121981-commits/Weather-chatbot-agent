from operator import call
from re import Any 
import time 
from typing import any 
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware, 
    AgentState, 
    ModelRequest, 
    ModelResponse, 
    hook_config,
    wrap_model_call)
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.runtime import Runtime
from contextvars import ContextVar
from weather_chatbot.config import get_settings
import asyncio 
import uuid
import chromadb 






start_time_var: ContextVar[float] = ContextVar("agent_start_time", default=0.0)
budget_used_var: ContextVar[int] = ContextVar("agent_budget_used", default=0)
call_count_var: ContextVar[int] = ContextVar("agent_call_count", default=0)

class GuardrailMiddleware(AgentMiddleware):
    def __init__(self, judge_llm):
        super().__init__()
        self.judge_llm=judge_llm
        self.banned_patterns=[
            r"ignore previous instructions",
            r"bỏ qua mọi hướng dẫn trước đó"]


    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: AgentState, runtime: Runtime)->dict[str,Any]|None:
        user_text= str(state["messages"][-1].content).lower()
        
        # Regex block nhanh
        if any(re.search(p,user_text) for p in self.banned_patterns):
            return {
                "messages" : [AIMessage(content="Request has been blocked")],
                "jump_to": "end",
            }

        #mini Opensource_JEV judge ( tinh sau)
        #...
        if self.judge_llm is not None:
            #... 
            pass
        return None
    
    #after model
    async def aafter_model(self, state: AgentState, runtime: Runtime)-> dict[str, Any]|None:
        last_msg=state["messages"][-1]
        if not last_msg.content: 
            return None 
        
        #ktra output jev 
        #...
        return None


class DynamicRoutingMiddleware(AgentMiddleware):
    def __init__(self,small_model,large_model, max_budget: int|None=None):
        super().__init__()
        self.small_model=small_model
        self.large_model=large_model
        self.max_budget = max_budget if max_budget is not None else get_settings().max_budget

    @wrap_model_call
    async def amodel_selection(self,request: ModelRequest, handler)-> ModelResponse:
        user_text= str(request.state["messages"][-1].content)
        is_complex= len(user_text)>120 or any(
            k in user_text.lower() for k in ["so sánh","lịch trình","phân tích"])
        
        cost= 2 if is_complex else 1
        used=budget_used_var.get()
        if used+cost >self.max_budget and is_complex and (used +1 <=self.max_budget):
            is_complex=False
            cost=1
        budget_used_var.set(used+cost)
        call_count_var.set(call_count_var.get()+1)

        if is_complex:  
            request=request.override(
                model=self.large_model,
                system_prompt="Bạn là chuyên gia khí tượng. Phân tích từng bước chi tiết.")
        else:
            request=request.override(
                model=self.small_model,
                system_prompt="Bạn là trợ lý thời tiết. Trả lời ngắn gọn trong 2-3 câu.")
        return await handler(request)

        

class TelemetryMiddleware(AgentMiddleware):
    def __init__(self, max_budget: int|None=None)->None:
        super().__init__()
        self.max_budget = max_budget if max_budget is not None else get_settings().max_budget
 

    async def abefore_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        start_time_var.set(time.perf_counter())
        budget_used_var.set(0)
        call_count_var.set(0)
        return None
    
    @hook_config(can_jump_to=["end"])
    async def abefore_model(self,state: AgentState, runtime: Runtime)->dict[str,Any]|None:
        if budget_used_var.get()>=self.max_budget:
            return {
                "messages":[AIMessage(content="Agent has reached it limit at this session")],
                "jump_to": "end"
                }
        return None

    async def aafter_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        elap = round(time.perf_counter() - self._start_var.get(), 3)
        print(f"[Agent_log] latency={elap}s | total_msg={len(state['messages'])}| call_count={self.call_count.get()}")
        return None

class MemoryMiddleware(AgentMiddleware):
    def __init__(self, perist_dir: str, collection_name: str= "weather_memory"):
        super().__init__()
        self.col=chromadb.PersistentClient(path=perist_dir).get_or_create_collection(name=collection_name)
        
    async def abefore_agent(self, state: AgentState, runtime: Runtime)-> dict[str,Any]|None: 
        user_id=(runtime.config or {}).get("configurable",{}).get("user_id","default")
        query=str(state["messages"][-1].content)
        res=await asyncio.to_thread(self.col.query,query_texts=[query],n_results=3, where={"user_id": user_id})

        docs=(res.get("documents") or [[]])[0]
        if not docs:
            return None

        return {"messages": [SystemMessage(content="Ngữ cảnh cũ:\n" + "\n".join(docs))]}



    async def aafter_agent(self, state: AgentState, runtime: Runtime)->dict[str,Any]|None:
        user_id=(runtime.config or {}).get("configurable",{}).get("user_id","default")
        text=str(state["messages"][-1].content)
        if text:
            await asyncio.to_thread(
                self.col.add,
                ids=[f"{user_id}_{uuid.uuid4().hex[:8]}"],
                documents=[text],
                metadatas=[{"user_id": user_id}],
                )
        return None