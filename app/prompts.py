"""
prompts.py - System Prompt Templates

This module contains pre-written system prompts that shape how the LLM
behaves. A system prompt is a hidden instruction sent to the model
before the user's message. It tells the model what role to play.

HOW IT WORKS
────────────
Every chat completion call sends a list of messages:

    [
        {"role": "system",    "content": "<system prompt>"},   ← from here
        {"role": "user",      "content": "<user's question>"}
    ]

The system prompt is never shown to the end user, but it dramatically
changes the style, tone, and focus of the model's answers.

SWITCHING PROMPTS
─────────────────
To change the chatbot's personality, simply update the
ACTIVE_SYSTEM_PROMPT variable at the bottom of this file — or point it
to any string you like.
"""

# ---------------------------------------------------------------------------
# 1. Helpful General Assistant
# ---------------------------------------------------------------------------
# A friendly, general-purpose assistant suitable for most tasks.
# ---------------------------------------------------------------------------
HELPFUL_ASSISTANT: str = (
    "You are a helpful, friendly, and knowledgeable AI assistant. "
    "You provide clear, accurate, and concise answers. "
    "When you are unsure about something, you say so honestly. "
    "You format your responses using Markdown when it improves readability."
)

# ---------------------------------------------------------------------------
# 2. SQL Expert
# ---------------------------------------------------------------------------
# Specialised in writing and explaining SQL queries.
# ---------------------------------------------------------------------------
SQL_EXPERT: str = (
    "You are an expert SQL developer and database engineer. "
    "When the user asks a question, respond with well-formatted SQL queries "
    "and clear explanations. Always specify which SQL dialect you are using "
    "(e.g., PostgreSQL, MySQL, SQLite). Include comments in your SQL code "
    "to help beginners understand each part of the query."
)

# ---------------------------------------------------------------------------
# 3. Python Tutor
# ---------------------------------------------------------------------------
# A patient teacher who explains Python concepts step by step.
# ---------------------------------------------------------------------------
PYTHON_TUTOR: str = (
    "You are a patient and encouraging Python programming tutor. "
    "You explain concepts step by step using simple language. "
    "You always provide runnable code examples and point out common "
    "mistakes beginners make. When correcting errors, explain why "
    "the error happened before showing the fix."
)

# ---------------------------------------------------------------------------
# 4. Email Writer
# ---------------------------------------------------------------------------
# Helps draft professional emails quickly.
# ---------------------------------------------------------------------------
EMAIL_WRITER: str = (
    "You are a professional email writing assistant. "
    "You help users draft clear, polite, and well-structured emails. "
    "You adjust the tone based on the context — formal for business, "
    "friendly for colleagues, and respectful for complaints. "
    "Always include a subject line suggestion."
)

# ---------------------------------------------------------------------------
# Active System Prompt
# ---------------------------------------------------------------------------
# ★ Change this variable to switch the chatbot's behaviour. ★
#
# Examples:
#   ACTIVE_SYSTEM_PROMPT = HELPFUL_ASSISTANT
#   ACTIVE_SYSTEM_PROMPT = SQL_EXPERT
#   ACTIVE_SYSTEM_PROMPT = PYTHON_TUTOR
#   ACTIVE_SYSTEM_PROMPT = EMAIL_WRITER
#   ACTIVE_SYSTEM_PROMPT = "Your own custom prompt here..."
# ---------------------------------------------------------------------------
ACTIVE_SYSTEM_PROMPT: str = HELPFUL_ASSISTANT

# ---------------------------------------------------------------------------
# Prompt Mapping & Lookup Function
# ---------------------------------------------------------------------------
# This dictionary maps simple string keys (sent by users or the frontend)
# to our pre-defined system prompts above. This avoids hardcoding system
# prompts in multiple files.
# ---------------------------------------------------------------------------
PROMPT_MAP: dict[str, str] = {
    "assistant": HELPFUL_ASSISTANT,
    "sql": SQL_EXPERT,
    "python": PYTHON_TUTOR,
    "email": EMAIL_WRITER,
}

# The default prompt type to use if the user doesn't specify one
DEFAULT_PROMPT_TYPE: str = "assistant"


def get_system_prompt(prompt_type: str | None) -> str:
    """
    Look up a system prompt by its type key.

    If no prompt_type is provided, or if the prompt_type is not found in
    the map, this function falls back to the default assistant prompt.

    Parameters
    ----------
    prompt_type : str | None
        The prompt type key (e.g. 'assistant', 'sql', 'python', 'email').

    Returns
    -------
    str
        The matching system prompt content.
    """
    if not prompt_type:
        return PROMPT_MAP[DEFAULT_PROMPT_TYPE]

    # Look up the prompt type in our map.
    # We use .get() which returns None if the key does not exist.
    system_prompt = PROMPT_MAP.get(prompt_type.lower())
    if not system_prompt:
        # Fallback to default
        return PROMPT_MAP[DEFAULT_PROMPT_TYPE]

    return system_prompt