from typing import Any


def extract_content_text(content: Any) -> str:
    """Normalize string or multimodal block content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "\n".join(p for p in parts if p)
    return str(content)


def extract_message_text(message: Any) -> str:
    """Extract plain text content from a LangChain message object."""
    return extract_content_text(getattr(message, "content", ""))
