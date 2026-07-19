import json
from urllib import error, request
from app.config import OLLAMA_HOST, MODEL_NAME, TEMPERATURE, TOP_P, MAX_TOKENS, logger
from app.prompts import get_system_prompt

def get_chat_response(user_prompt: str, prompt_type: str | None = None, 
                     conversation_history: list[dict[str, str]] | None = None) -> str:
    system_prompt_content = get_system_prompt(prompt_type)
    
    if isinstance(user_prompt, list):
        conversation_history = user_prompt
        user_prompt = conversation_history.pop()["content"] if conversation_history else ""

    messages = [{"role": "system", "content": system_prompt_content}]
    if conversation_history:
        messages.extend(conversation_history)
    messages.append({"role": "user", "content": user_prompt})
    
    logger.info("Sending request to Ollama model '%s'", MODEL_NAME)
    
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "num_predict": MAX_TOKENS,
        },
    }

    endpoint = f"{OLLAMA_HOST.rstrip('/')}/api/chat"

    req = request.Request(endpoint, data=json.dumps(payload).encode("utf-8"))
    with request.urlopen(req, timeout=120) as response:
     result = json.loads(response.read().decode("utf-8"))
    response_text = result.get("message", {}).get("content", "")
    
    try:
        with request.urlopen(req, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except error.URLError as exc:
        raise ConnectionError(f"Could not reach Ollama at {endpoint}: {exc.reason}") from exc
    
    response_text = result.get("message", {}).get("content", "")
    logger.info("Received response (%d chars)", len(response_text))
    return response_text
