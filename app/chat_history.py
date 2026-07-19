"""
chat_history.py - Session-Based Conversation History Manager

This module manages conversation memory for each chat session.
It stores the history of messages (user + assistant) in an in-memory
Python dictionary, keyed by a unique session ID.

WHY IS THIS NEEDED?
───────────────────
LLMs are *stateless* — they have no memory between API calls.
Every time you call the Groq API, it has zero knowledge of any
previous conversation. To make the AI "remember" what was said
earlier, we must send the FULL conversation history with every
single request.

This module provides that storage layer.

HOW IT WORKS
────────────
1. When a user starts chatting, we generate a UUID (session_id).
2. Each user message and AI reply is appended to that session's list.
3. On the next request, we retrieve the full history and send it
   alongside the new message to the LLM.
4. If the history grows too long, we trim the oldest messages
   to stay within the configured MAX_HISTORY_LENGTH.

DATA STRUCTURE
──────────────
    _sessions = {
        "abc-123-uuid": [
            {"role": "user",      "content": "My name is Goutham"},
            {"role": "assistant", "content": "Nice to meet you, Goutham!"},
            {"role": "user",      "content": "What is my name?"},
            {"role": "assistant", "content": "Your name is Goutham!"},
        ],
        "def-456-uuid": [ ... ],
    }

NOTE: This is an in-memory store. All history is lost when the
server restarts. For production apps, you would use a database
(PostgreSQL, Redis, etc.) instead.
"""

import uuid
from app.config import MAX_HISTORY_LENGTH, logger


# ---------------------------------------------------------------------------
# In-Memory Session Store
# ---------------------------------------------------------------------------
# What: A module-level dictionary that maps session IDs to message lists.
# Why: Provides fast O(1) lookup for any session's conversation history.
# How: Each key is a UUID string, each value is a list of message dicts.
#
# IMPORTANT: This dictionary lives in server memory. If you restart
# the server (or run multiple server workers), sessions will be lost.
# For a production app, replace this with Redis or a database.
# ---------------------------------------------------------------------------
_sessions: dict[str, list[dict[str, str]]] = {}


def create_session() -> str:
    """
    Create a new conversation session and return its unique ID.

    What: Generates a UUID4 string and initializes an empty message list.
    Why: Each browser tab / user needs its own conversation thread.
    How: Uses Python's uuid.uuid4() for a universally unique identifier.

    Returns
    -------
    str
        The newly created session ID (UUID4 string).
    """
    session_id: str = str(uuid.uuid4())
    _sessions[session_id] = []
    logger.info("📝 New session created: %s", session_id)
    return session_id


def get_history(session_id: str) -> list[dict[str, str]]:
    """
    Retrieve the conversation history for a given session.

    What: Returns the list of previous messages for this session.
    Why: The LLM needs the full conversation context to "remember"
         what was discussed earlier.
    How: Looks up the session_id in the _sessions dictionary.
         Returns an empty list if the session doesn't exist.

    Parameters
    ----------
    session_id : str
        The unique session identifier.

    Returns
    -------
    list[dict[str, str]]
        A list of message dictionaries with "role" and "content" keys.
    """
    return _sessions.get(session_id, [])


def add_message(session_id: str, role: str, content: str, metadata: dict | None = None) -> None:
    """
    Append a single message to a session's conversation history.

    What: Adds a {"role": ..., "content": ...} dict to the session list.
    Why: After the user sends a message and the AI replies, both messages
         must be stored so they can be included in future API calls.
    How: Appends to the list, then checks if trimming is needed.

    Parameters
    ----------
    session_id : str
        The unique session identifier.
    role : str
        The message role — either "user" or "assistant".
    content : str
        The text content of the message.
    metadata : dict | None
        Optional dictionary containing performance metadata.
    """
    if session_id not in _sessions:
        _sessions[session_id] = []

    msg = {
        "role": role,
        "content": content,
    }
    if metadata:
        msg["metadata"] = metadata

    _sessions[session_id].append(msg)

    # Trim history if it exceeds the configured maximum
    _trim_history(session_id)


def clear_history(session_id: str) -> bool:
    """
    Clear all conversation history for a given session.

    What: Resets the session's message list to empty.
    Why: Allows users to start a fresh conversation ("New Chat" button).
    How: Replaces the session's list with an empty list.

    Parameters
    ----------
    session_id : str
        The unique session identifier.

    Returns
    -------
    bool
        True if the session existed and was cleared, False otherwise.
    """
    if session_id in _sessions:
        _sessions[session_id] = []
        logger.info("🗑️ Session history cleared: %s", session_id)
        return True

    logger.warning("⚠️ Attempted to clear unknown session: %s", session_id)
    return False


def _trim_history(session_id: str) -> None:
    """
    Trim the oldest messages if history exceeds MAX_HISTORY_LENGTH.

    What: Removes the oldest user+assistant message pairs from the front.
    Why: Unbounded history leads to:
         1. Memory exhaustion on the server.
         2. Exceeding the LLM's context window (token limit).
         3. Slower API calls (more tokens = more latency and cost).
    How: MAX_HISTORY_LENGTH defines the max number of message pairs.
         Each pair = 2 list items (user + assistant). So the max list
         length is MAX_HISTORY_LENGTH * 2. We slice from the end to
         keep the most recent messages.

    Parameters
    ----------
    session_id : str
        The unique session identifier.
    """
    max_items: int = MAX_HISTORY_LENGTH * 2  # pairs → individual messages
    history: list[dict[str, str]] = _sessions.get(session_id, [])

    if len(history) > max_items:
        # Keep only the most recent messages
        _sessions[session_id] = history[-max_items:]
        logger.info(
            "✂️ Trimmed session %s history from %d to %d messages",
            session_id,
            len(history),
            max_items,
        )