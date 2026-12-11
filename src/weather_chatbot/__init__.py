import asyncio
import uuid
from typing import Any

from langchain_core.messages import HumanMessage

from weather_chatbot.agent import build_weather_agent


def _format_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "\n".join(p for p in parts if p)
    return str(content)


async def _chat_loop() -> None:
    print("Đang khởi tạo Weather Chatbot...")
    agent = build_weather_agent()

    try:
        user_id = (await asyncio.to_thread(input, "User ID (Enter = default): ")).strip() or "default"
    except (EOFError, KeyboardInterrupt):
        print("\nTạm biệt!")
        return

    thread_id = f"{user_id}-{uuid.uuid4().hex[:6]}"
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    print("Sẵn sàng! Nhập câu hỏi về thời tiết (gõ 'exit' hoặc 'quit' để thoát).")

    while True:
        try:
            user_input = (await asyncio.to_thread(input, "\nBạn: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Tạm biệt!")
            break

        try:
            result = await agent.ainvoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
            )
            reply = _format_content(result["messages"][-1].content)
            print(f"\nBot: {reply}")
        except Exception as exc:
            print(f"\n[Lỗi] {type(exc).__name__}: {exc}")


def main() -> None:
    asyncio.run(_chat_loop())


if __name__ == "__main__":
    main()
