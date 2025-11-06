"""OpenAI-compatible API clients."""

from .base import BaseClient
from .completion import (
    CompletionClient,
    init_completion,
    close_completion,
    get_completion,
)
from .responses import (
    ResponsesClient,
    init_responses,
    close_responses,
    get_responses,
    stream_response_text,
    create_text_input,
    create_message_input,
    create_function_tool,
    create_web_plugin,
    extract_text_from_response,
    extract_reasoning_from_response,
    extract_function_calls_from_response,
    extract_citations_from_response,
)

__all__ = [
    # Base client
    "BaseClient",
    # Chat completions API
    "CompletionClient",
    "init_completion",
    "close_completion",
    "get_completion",
    # Responses API
    "ResponsesClient",
    "init_responses",
    "close_responses",
    "get_responses",
    # Helpers
    "stream_response_text",
    "create_text_input",
    "create_message_input",
    "create_function_tool",
    "create_web_plugin",
    "extract_text_from_response",
    "extract_reasoning_from_response",
    "extract_function_calls_from_response",
    "extract_citations_from_response",
]

