"""
config.py - Application Configuration

This module loads environment variables and provides
configuration settings for the entire application.

Environment variables are loaded from a .env file using python-dotenv.
This keeps sensitive data like API keys out of source code.
"""

import os
import logging
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env file
# ---------------------------------------------------------------------------
# load_dotenv() reads key-value pairs from a .env file and sets them as
# environment variables. This must be called before accessing any env vars.
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Ensure outgoing HTTPS connections work reliably
# ---------------------------------------------------------------------------
# Some Windows environments set an SSL debug variable pointing to a path
# that Python cannot write to, which breaks ALL outgoing HTTPS requests.
# Removing it here prevents cryptic "PermissionError" connection failures.
# ---------------------------------------------------------------------------
os.environ.pop("SSLKEYLOGFILE", None)

# ---------------------------------------------------------------------------
# Groq API Key
# ---------------------------------------------------------------------------
# The API key used to authenticate with the Groq API.
# You can get one for free at https://console.groq.com
# NEVER hardcode this value — always read it from the environment.
# ---------------------------------------------------------------------------
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# ---------------------------------------------------------------------------
# Model Name
# ---------------------------------------------------------------------------
# The LLM model to use for chat completions.
# Groq supports several models. Popular choices include:
#   - llama-3.3-70b-versatile   (good balance of speed and quality)
#   - llama-3.1-8b-instant      (fastest, lighter model)
#   - mixtral-8x7b-32768        (Mixtral MOE model)
# Defaults to "llama-3.3-70b-versatile" if not set.
# ---------------------------------------------------------------------------
MODEL_NAME: str = os.getenv("MODEL_NAME", "tinyllama")
# ---------------------------------------------------------------------------
# LLM Generation Parameters
# ---------------------------------------------------------------------------

# temperature (float, 0.0 – 2.0)
# Controls the randomness of the output.
#   - 0.0  → deterministic, always picks the most likely next token
#   - 1.0  → balanced creativity
#   - 2.0  → very creative / unpredictable
# Lower values are better for factual Q&A; higher for creative writing.
# Now loaded from environment with a default of 0.7.
TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.7"))

# top_p (float, 0.0 – 1.0)  — also called "nucleus sampling"
# Instead of considering ALL possible next tokens, the model only
# considers the smallest set of tokens whose cumulative probability
# exceeds top_p.
#   - 1.0  → consider all tokens (no filtering)
#   - 0.1  → only consider the top 10 % probability mass
# Usually you adjust EITHER temperature OR top_p, not both.
# Now loaded from environment with a default of 1.0.
TOP_P: float = float(os.getenv("TOP_P", "1.0"))

# max_tokens (int)
# The maximum number of tokens (roughly words/word-pieces) the model
# is allowed to generate in its response.
# Setting this prevents unexpectedly long (and expensive) responses.
# Now loaded from environment with a default of 1024.
MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "1024"))

# ---------------------------------------------------------------------------
# Conversation History Settings
# ---------------------------------------------------------------------------
# max_history_length (int)
# The maximum number of message pairs (user + assistant) to keep in
# a session's conversation history. Once this limit is reached, the
# oldest messages are trimmed to stay within the budget.
# This prevents unbounded memory growth on long-running sessions.
# Each "pair" = 1 user message + 1 assistant reply = 2 items in the list.
# Default: 50 pairs = up to 100 messages in the list (excluding system).
# ---------------------------------------------------------------------------
MAX_HISTORY_LENGTH: int = int(os.getenv("MAX_HISTORY_LENGTH", "50"))

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
# Set up a project-wide logger so every module can import and use it.
# Logs are written to the console (stdout) with timestamps.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger: logging.Logger = logging.getLogger("simple-chatbot")