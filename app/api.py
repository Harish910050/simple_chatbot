import time
import re
import html
from pathlib import Path
from fastapi import APIRouter, HTTPException, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from groq import APIError, RateLimitError, AuthenticationError

from app.models import ChatRequest, ChatResponse
from app.llm import get_chat_response
from app.config import logger, MODEL_NAME
from app.chat_history import create_session, get_history, add_message, clear_history

# Setup router
router = APIRouter()

# Setup Jinja2 template rendering
TEMPLATE_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=TEMPLATE_DIR)


def render_markdown(text: str) -> str:
    """
    A simple Python regex-based markdown to HTML converter.
    Enables bold, italic, code blocks, lists, headers, and preformatted spacing.
    """
    def inline_format(value: str) -> str:
        value = html.escape(value)
        value = re.sub(r'`([^`]+)`', r'<code>\1</code>', value)
        value = re.sub(r'\*\*([^*]+)\*\*|__([^_]+)__', r'<strong>\1\2</strong>', value)
        value = re.sub(r'\*([^*]+)\*|_([^_]+)_', r'<em>\1\2</em>', value)
        return value

    lines = text.splitlines()
    blocks: list[str] = []
    list_items: list[str] = []
    paragraph: list[str] = []
    code_lines: list[str] = []
    in_code = False

    def close_paragraph() -> None:
        if paragraph:
            blocks.append(f"<p>{'<br>'.join(paragraph)}</p>")
            paragraph.clear()

    def close_list() -> None:
        if list_items:
            blocks.append(f"<ul>{''.join(list_items)}</ul>")
            list_items.clear()

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                blocks.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
                code_lines.clear()
                in_code = False
            else:
                close_paragraph()
                close_list()
                in_code = True
            continue

        if in_code:
            code_lines.append(line)
            continue

        if not stripped:
            close_paragraph()
            close_list()
            continue

        heading = re.match(r'^(#{1,3})\s+(.+)$', stripped)
        if heading:
            close_paragraph()
            close_list()
            level = len(heading.group(1))
            blocks.append(f"<h{level}>{inline_format(heading.group(2))}</h{level}>")
            continue

        quote = re.match(r'^>\s+(.+)$', stripped)
        if quote:
            close_paragraph()
            close_list()
            blocks.append(f"<blockquote>{inline_format(quote.group(1))}</blockquote>")
            continue

        bullet = re.match(r'^(?:[-*]|\d+\.)\s+(.+)$', stripped)
        if bullet:
            close_paragraph()
            list_items.append(f"<li>{inline_format(bullet.group(1))}</li>")
            continue

        close_list()
        paragraph.append(inline_format(stripped))

    if in_code:
        blocks.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
    close_paragraph()
    close_list()

    return "".join(blocks)


@router.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    """Serve the main chatbot page template."""
    session_id = create_session()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "history": [],
            "session_id": session_id,
            "prompt_type": "assistant",
        }
    )


@router.post("/", response_class=HTMLResponse)
async def chat_form(
    request: Request,
    prompt: str = Form(...),
    prompt_type: str = Form("assistant"),
    session_id: str = Form(None)
) -> HTMLResponse:
    """
    Process form submissions from the browser Chat UI.
    Calls Groq LLaMA, runs custom Markdown conversion, updates logs,
    and re-renders the complete index.html page.
    """
    session_id = session_id or create_session()
    prompt_type = prompt_type or "assistant"

    if not prompt or not prompt.strip():
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "history": get_history(session_id),
                "session_id": session_id,
                "prompt_type": prompt_type,
            }
        )

    logger.info(
        "Incoming Form Submission | Session: %s | Prompt Type: %s | Prompt: %s",
        session_id,
        prompt_type,
        prompt[:80],
    )
    try:
        history = get_history(session_id)

        start_time = time.perf_counter()
        try:
            raw_answer = get_chat_response(
                user_prompt=prompt,
                prompt_type=prompt_type,
                conversation_history=history,
            )
            duration = round(time.perf_counter() - start_time, 2)
        except (ValueError, ConnectionError, RuntimeError):
            raw_answer = (
                f"🤖 *[MOCK MODE (Auth Failure)]* I received your message: *\"{prompt}\"* using style *{prompt_type}*.\n\n"
                "⚠️ Note: Your Ollama server is unavailable. Running in offline mock mode.\n"
                "Please make sure Ollama is running."
            )
            duration = 0.01

        rendered_answer = render_markdown(raw_answer)

        add_message(session_id, "user", prompt)

        metadata = {
            "model": MODEL_NAME,
            "response_time": duration,
            "prompt_type": prompt_type,
        }
        add_message(session_id, "assistant", rendered_answer, metadata)

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "history": get_history(session_id),
                "session_id": session_id,
                "prompt_type": prompt_type,
            }
        )

    except Exception as exc:
        logger.exception("Error during form chat processing")
        error_msg = "⚠️ "
        if isinstance(exc, ValueError):
            error_msg += f"Configuration error: {exc}"
        elif isinstance(exc, RateLimitError):
            error_msg += "Rate limit exceeded. Please wait a moment and try again."
        elif isinstance(exc, AuthenticationError):
            error_msg += "Authentication failed. Please verify your GROQ_API_KEY."
        elif isinstance(exc, APIError):
            error_msg += f"LLM provider error: {exc.message}"
        else:
            error_msg += "An unexpected error occurred. Please try again later."

        add_message(session_id, "user", prompt)
        add_message(session_id, "assistant", error_msg)
        
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "history": get_history(session_id),
                "session_id": session_id,
                "prompt_type": prompt_type,
            }
        )


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Chat with the AI (JSON REST API)",
    description=(
        "Send a JSON prompt and receive a JSON response containing clean Markdown. "
        "Include a session_id to maintain conversation history."
    ),
)
async def chat_api(request: ChatRequest) -> ChatResponse:
    """
    Standard REST API endpoint.
    """
    session_id = request.session_id or create_session()
    prompt_type_label = request.prompt_type or "assistant"

    logger.info(
        "Incoming REST Request | Session: %s | Prompt Type: %s | Prompt: %s",
        session_id,
        prompt_type_label,
        request.prompt[:80],
    )

    try:
        history = get_history(session_id)
        start_time = time.perf_counter()

        try:
            answer = get_chat_response(
                user_prompt=request.prompt,
                prompt_type=request.prompt_type,
                conversation_history=history,
            )
            duration = round(time.perf_counter() - start_time, 2)
        except (ValueError, ConnectionError, RuntimeError):
            answer = (
                f"[MOCK MODE] I received your message: \"{request.prompt}\" using style {prompt_type_label}.\n\n"
                "To see real AI responses, please configure a valid Ollama inside your .env file."
            )
            duration = 0.01
        except AuthenticationError:
            answer = (
                f"[MOCK MODE (Auth Failure)] I received your message: \"{request.prompt}\" using style {prompt_type_label}.\n\n"
                "Note: Your GROQ_API_KEY appears to be invalid or expired. Please check your .env file."
            )
            duration = 0.01

        add_message(session_id, "user", request.prompt)
        add_message(session_id, "assistant", answer)

        return ChatResponse(
            response=answer,
            model=MODEL_NAME,
            prompt_type=prompt_type_label,
            response_time=round(duration, 2),
            session_id=session_id,
        )

    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except AuthenticationError:
        raise HTTPException(status_code=401, detail="Authentication failed. Invalid API Key.")
    except RateLimitError:
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")
    except APIError as exc:
        raise HTTPException(status_code=502, detail=f"LLM service error: {exc.message}")
    except Exception:
        logger.exception("Unexpected error inside JSON API")
        raise HTTPException(status_code=500, detail="An unexpected error occurred.")


@router.get("/clear")
async def clear_chat(session_id: str = None) -> RedirectResponse:
    """Clear session logs and redirect back to the root page."""
    if session_id:
        clear_history(session_id)
    return RedirectResponse(url="/", status_code=303)