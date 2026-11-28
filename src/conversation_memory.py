
from collections import defaultdict, deque
from uuid import uuid4
from threading import RLock

# Maximum 10 conversation pairs per session
conversation_memory = defaultdict(
    lambda: deque(maxlen=10)
)

memory_lock = RLock()


def create_session_id():
    """Generate a unique session ID."""
    return str(uuid4())


def add_message(
    session_id: str,
    user_query: str,
    ai_response: str
):
    """Save user and assistant messages."""

    if not session_id:
        raise ValueError("Session ID is required")

    with memory_lock:
        conversation_memory[session_id].append({
            "user": str(user_query),
            "assistant": str(ai_response)
        })


def get_context(session_id: str):
    """Return conversation history."""

    if not session_id:
        return []

    with memory_lock:
        return list(
            conversation_memory.get(session_id, [])
        )


def format_context(session_id: str):
    """Format previous conversation for chatbot."""

    history = get_context(session_id)

    if not history:
        return ""

    lines = []

    for message in history:
        lines.append(
            "Customer: " + message["user"]
        )

        lines.append(
            "Assistant: " + message["assistant"]
        )

    return "\n".join(lines)


def clear_session(session_id: str):
    """Clear a session."""

    with memory_lock:
        conversation_memory.pop(session_id, None)
