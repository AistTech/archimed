import os
import ujson as json
import asyncio
import httpx
from typing import Any, AsyncIterator, Dict, List, Optional, Union

from .base import BaseClient, _RETRYABLE_STATUSES


class ResponsesClient(BaseClient):
    """
    OpenAI-compatible Responses API (Beta) client.
    
    This is a stateless API that provides:
    - Basic text and structured message input
    - Advanced reasoning capabilities
    - Tool/function calling
    - Web search integration
    - Streaming responses
    """

    # --- Public APIs -------------------------------------------------------------------------
    
    async def response(
        self,
        *,
        model: str,
        input: Union[str, List[Dict[str, Any]]],
        stream: bool = False,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        reasoning: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        plugins: Optional[List[Dict[str, Any]]] = None,
        **params: Any
    ) -> Dict[str, Any]:
        """
        Non-streaming response from the Responses API.
        
        Args:
            model: Model ID (e.g., "openai/o4-mini")
            input: String or structured message array
            stream: Enable streaming (handled by response_stream instead)
            max_output_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0-2)
            top_p: Nucleus sampling parameter (0-1)
            reasoning: Reasoning configuration {"effort": "low|medium|high|minimal"}
            tools: List of tool definitions for function calling
            tool_choice: "auto", "none", or specific tool selector
            plugins: List of plugins (e.g., [{"id": "web", "max_results": 3}])
            **params: Additional parameters
        """
        body: Dict[str, Any] = {"model": model, "input": input}
        
        if max_output_tokens is not None:
            body["max_output_tokens"] = max_output_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if reasoning is not None:
            body["reasoning"] = reasoning
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if plugins is not None:
            body["plugins"] = plugins
            
        body.update(params)
        
        resp = await self._request("POST", "/responses", json_body=body)
        return resp.json()

    async def response_stream(
        self,
        *,
        model: str,
        input: Union[str, List[Dict[str, Any]]],
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        reasoning: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        plugins: Optional[List[Dict[str, Any]]] = None,
        **params: Any
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        Streaming response from the Responses API.
        
        Yields SSE events of various types:
        - response.created: Initial response created
        - response.in_progress: Response is being generated
        - response.output_item.added: New output item (reasoning/message/function_call)
        
        **Reasoning events (o4-mini style - summary only):**
        - response.reasoning_summary_part.added: Reasoning summary part added
        - response.reasoning_summary_text.delta: Reasoning summary chunk (check 'delta' field)
        - response.reasoning_summary_text.done: Reasoning summary complete
        
        **Reasoning events (DeepSeek R1 style - full reasoning):**
        - response.content_part.added: Reasoning content part added (type='reasoning_text')
        - response.reasoning_text.delta: Full reasoning chunk (check 'delta' field)
        - response.reasoning_text.done: Full reasoning complete
        
        **Message content events:**
        - response.content_part.added: Message content part added (type='output_text')
        - response.output_text.delta: Message text chunk (check 'delta' field)
        - response.output_text.done: Message text complete
        - response.content_part.done: Content part complete
        - response.output_item.done: Output item complete
        
        **Tool calling events:**
        - response.function_call_arguments.delta: Tool call argument chunk
        - response.function_call_arguments.done: Tool call complete
        
        **Final event:**
        - response.completed: Entire response complete (contains full response object)
        
        Key fields to check:
        - chunk['type']: Event type
        - chunk['delta']: Text delta for delta events
        - chunk['response']: Full response object in completed event
        """
        body: Dict[str, Any] = {
            "model": model,
            "input": input,
            "stream": True,
        }
        
        if max_output_tokens is not None:
            body["max_output_tokens"] = max_output_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if reasoning is not None:
            body["reasoning"] = reasoning
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if plugins is not None:
            body["plugins"] = plugins
            
        body.update(params)
        
        async with self._client.stream(
            "POST",
            "/responses",
            json=body,
            headers={"Accept": "text/event-stream"},
        ) as resp:
            if resp.status_code in _RETRYABLE_STATUSES:
                # Simple single retry for stream
                await resp.aclose()
                await asyncio.sleep(self._retry_delay_ms(resp, 0) / 1000.0)
                async with self._client.stream(
                    "POST",
                    "/responses",
                    json=body,
                    headers={"Accept": "text/event-stream"},
                ) as resp2:
                    resp2.raise_for_status()
                    async for chunk in _iter_sse(resp2):
                        yield chunk
                return
            resp.raise_for_status()
            async for chunk in _iter_sse(resp):
                yield chunk


async def _iter_sse(resp: httpx.Response) -> AsyncIterator[Dict[str, Any]]:
    """Parse Server-Sent Events (SSE) from response stream."""
    async for line in resp.aiter_lines():
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data:
            continue
        if data == "[DONE]":
            break
        try:
            yield json.loads(data)
        except Exception:
            continue


# Module-level lifecycle helpers --------------------------------------------------------------
_client_singleton: Optional[ResponsesClient] = None


def init_responses() -> None:
    """Initialize the global Responses API client."""
    global _client_singleton
    if _client_singleton is not None:
        return
    api_key = (
        os.getenv("OPENROUTER_API_KEY", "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")
        or os.getenv("OPENROUTER_KEY", "")
    )
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    _client_singleton = ResponsesClient(api_key=api_key)


async def close_responses() -> None:
    """Close the global Responses API client."""
    global _client_singleton
    if _client_singleton is None:
        return
    try:
        await _client_singleton.close()
    finally:
        _client_singleton = None


def get_responses() -> ResponsesClient:
    """Get the global Responses API client."""
    if _client_singleton is None:
        raise RuntimeError("Responses client not initialized. Call init_responses() at startup.")
    return _client_singleton


# --- Helper functions for common use cases ---------------------------------------------------

async def stream_response_text(
    chunks: AsyncIterator[Dict[str, Any]],
    *,
    include_reasoning: bool = True,
    on_reasoning_delta=None,
    on_content_delta=None,
) -> Dict[str, Any]:
    """
    Helper to process streaming responses and extract text in real-time.
    
    Handles both reasoning styles:
    - OpenAI o4-mini: reasoning_summary_text.delta (summary only)
    - DeepSeek R1: reasoning_text.delta (full reasoning)
    
    Args:
        chunks: Async iterator of streaming chunks
        include_reasoning: Whether to yield reasoning deltas
        on_reasoning_delta: Optional callback(delta: str) for reasoning text
        on_content_delta: Optional callback(delta: str) for content text
    
    Returns:
        Dict with reasoning_text, content_text, and final response
    """
    reasoning_text = ""
    content_text = ""
    final_response = None
    
    async for chunk in chunks:
        event_type = chunk.get("type")
        
        # Handle o4-mini style reasoning summary
        if event_type == "response.reasoning_summary_text.delta" and include_reasoning:
            delta = chunk.get("delta", "")
            reasoning_text += delta
            if on_reasoning_delta:
                on_reasoning_delta(delta)
        
        # Handle DeepSeek style full reasoning
        elif event_type == "response.reasoning_text.delta" and include_reasoning:
            delta = chunk.get("delta", "")
            reasoning_text += delta
            if on_reasoning_delta:
                on_reasoning_delta(delta)
        
        # Handle message content
        elif event_type == "response.output_text.delta":
            delta = chunk.get("delta", "")
            content_text += delta
            if on_content_delta:
                on_content_delta(delta)
        
        elif event_type == "response.completed":
            final_response = chunk.get("response", {})
    
    return {
        "reasoning_text": reasoning_text,
        "content_text": content_text,
        "response": final_response,
    }


def create_text_input(text: str) -> str:
    """Create simple string input for basic queries."""
    return text


def create_message_input(messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    Convert simple message list to structured Responses API format.
    
    Args:
        messages: List of {"role": "user|assistant", "content": "text"}
    
    Returns:
        Structured input array for Responses API
    """
    return [
        {
            "type": "message",
            "role": msg["role"],
            "content": [
                {
                    "type": "input_text" if msg["role"] == "user" else "output_text",
                    "text": msg["content"],
                }
            ],
        }
        if msg["role"] == "user"
        else {
            "type": "message",
            "role": "assistant",
            "id": msg.get("id", f"msg_{hash(msg['content'])}"),
            "status": msg.get("status", "completed"),
            "content": [
                {
                    "type": "output_text",
                    "text": msg["content"],
                    "annotations": msg.get("annotations", []),
                }
            ],
        }
        for msg in messages
    ]



def create_function_tool(
    name: str,
    description: str,
    parameters: Dict[str, Any],
    strict: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Create a function tool definition.
    
    Args:
        name: Function name
        description: Function description
        parameters: JSON Schema for function parameters
        strict: Enable strict schema validation
    
    Returns:
        Tool definition dict
    """
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": strict,
        "parameters": parameters,
    }


def create_web_plugin(max_results: int = 3) -> Dict[str, Any]:
    """
    Create web search plugin configuration.
    
    Args:
        max_results: Maximum number of search results (1-10)
    
    Returns:
        Plugin configuration dict
    """
    return {"id": "web", "max_results": max_results}


def extract_text_from_response(response: Dict[str, Any]) -> str:
    """
    Extract the main text content from a response.
    
    Args:
        response: Response dict from the API
    
    Returns:
        Extracted text content
    """
    output = response.get("output", [])
    for item in output:
        if item.get("type") == "message":
            content = item.get("content", [])
            for part in content:
                if part.get("type") == "output_text":
                    return part.get("text", "")
    return ""


def extract_reasoning_from_response(response: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Extract reasoning information from a response.
    
    Args:
        response: Response dict from the API
    
    Returns:
        Reasoning dict or None if not present
    """
    output = response.get("output", [])
    for item in output:
        if item.get("type") == "reasoning":
            return item
    return None

def extract_reasoning_text_from_response(response: Dict[str, Any]) -> Optional[str]:
    """
    Extract reasoning text from a response. If no text return the summary.
    
    Args:
        response: Response dict from the API
    
    Returns:
        Reasoning text or None if not present
    """
    output = response.get("output", [])
    for item in output:
        if item.get("type") == "reasoning": 
            content = item.get("content", None)
            if content and isinstance(content, list):
                for item in content:
                    if item.get("type") == "reasoning_text":
                        return item.get("text", None)
            summary = item.get("summary", None)
            if summary and isinstance(summary, list):
                for item in summary:
                    if item.get("type") == "summary_text":
                        return item.get("text", None)
            return None
    return None

def extract_function_calls_from_response(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract function calls from a response.
    
    Args:
        response: Response dict from the API
    
    Returns:
        List of function call dicts
    """
    output = response.get("output", [])
    return [item for item in output if item.get("type") == "function_call"]


def extract_citations_from_response(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract URL citations from web search annotations.
    
    Args:
        response: Response dict from the API
    
    Returns:
        List of citation dicts with url, text, start_index, end_index
    """
    citations = []
    output = response.get("output", [])
    
    for item in output:
        if item.get("type") == "message":
            content = item.get("content", [])
            for part in content:
                if part.get("type") == "output_text":
                    text = part.get("text", "")
                    annotations = part.get("annotations", [])
                    for annotation in annotations:
                        if annotation.get("type") == "url_citation":
                            start = annotation.get("start_index", 0)
                            end = annotation.get("end_index", 0)
                            citations.append({
                                "url": annotation.get("url"),
                                "text": text[start:end],
                                "start_index": start,
                                "end_index": end,
                            })
    return citations


def check_error(response: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Check if a response contains an error.
    
    Args:
        response: Response dict from the API
    
    Returns:
        Error dict with 'code' and 'message' if present, None otherwise
    
    Example error response:
        {
          "error": {
            "code": "invalid_prompt",
            "message": "Detailed error description"
          },
          "metadata": null
        }
    """
    if "error" in response and isinstance(response["error"], dict):
        error_data = response["error"]
        return {
            "code": error_data.get("code"),
            "message": error_data.get("message", "Unknown error"),
        }
    return None

# --- Example usage ---------------------------------------------------------------------------

async def main():
    """Example usage of the Responses API client."""
    init_responses()
    client = get_responses()
    
    # Example 1: Simple text input
    print("\n=== Example 1: Simple Text Input ===")
    result = await client.response(
        model="openai/o4-mini",
        input="What is the meaning of life?",
        max_output_tokens=500,
    )
    print(f"Response: {extract_text_from_response(result)}")
    
    # Example 2: Structured messages with reasoning
    print("\n=== Example 2: Reasoning ===")
    result = await client.response(
        model="openai/o4-mini",
        input=create_message_input([
            {"role": "user", "content": "Was 1995 30 years ago?"}
        ]),
        reasoning={"effort": "high"},
        max_output_tokens=1000,
    )
    print(result)
    reasoning = extract_reasoning_from_response(result)
    if reasoning:
        print(f"Reasoning summary: {reasoning.get('summary')}")
    print(f"Response: {extract_text_from_response(result)}")
    exit()
    # Example 3: Web search
    print("\n=== Example 3: Web Search ===")
    result = await client.response(
        model="openai/o4-mini",
        input="What is OpenRouter?",
        plugins=[create_web_plugin(max_results=3)],
        max_output_tokens=1000,
    )
    print(f"Response: {extract_text_from_response(result)}")
    citations = extract_citations_from_response(result)
    print(f"Citations: {[c['url'] for c in citations]}")
    
    # Example 4: Streaming with reasoning (OpenAI o4-mini style - summary)
    print("\n=== Example 4: Streaming (o4-mini with reasoning summary) ===")
    print("Reasoning: ", end="", flush=True)
    reasoning_done = False
    async for chunk in client.response_stream(
        model="openai/o4-mini",
        input="Write a short haiku about AI",
        reasoning={"effort": "medium"},
        max_output_tokens=1000,
    ):
        event_type = chunk.get("type")
        
        # Handle o4-mini style reasoning summary deltas
        if event_type == "response.reasoning_summary_text.delta":
            delta = chunk.get("delta", "")
            print(delta, end="", flush=True)

        # Handle DeepSeek style full reasoning text deltas
        elif event_type == "response.reasoning_text.delta":
            delta = chunk.get("delta", "")
            print(delta, end="", flush=True)
        
        # Handle transition from reasoning to content
        elif event_type == "response.output_item.added" and not reasoning_done:
            item = chunk.get("item", {})
            if item.get("type") == "message":
                print("\n\nResponse: ", end="", flush=True)
                reasoning_done = True
        
        # Handle actual content deltas (response.output_text.delta)
        elif event_type == "response.output_text.delta":
            delta = chunk.get("delta", "")
            print(delta, end="", flush=True)
    
    print("\n")
    
    # Example 5: Streaming without reasoning (faster)
    print("\n=== Example 5: Streaming (no reasoning) ===")
    async for chunk in client.response_stream(
        model="openai/gpt-4o-mini",  # Use a non-reasoning model
        input="Write a haiku about programming",
        max_output_tokens=200,
    ):
        event_type = chunk.get("type")
        if event_type == "response.output_text.delta":
            delta = chunk.get("delta", "")
            print(delta, end="", flush=True)
    print("\n")
    
    # Example 6: Tool calling
    print("\n=== Example 6: Tool Calling ===")
    weather_tool = create_function_tool(
        name="get_weather",
        description="Get the current weather in a location",
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city and state, e.g. San Francisco, CA",
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                },
            },
            "required": ["location"],
        },
    )
    
    result = await client.response(
        model="openai/o4-mini",
        input="What's the weather in Tokyo?",
        tools=[weather_tool],
        tool_choice="auto",
        max_output_tokens=500,
    )
    function_calls = extract_function_calls_from_response(result)
    if function_calls:
        for fc in function_calls:
            print(f"Function call: {fc['name']}")
            print(f"Arguments: {fc['arguments']}")
    
    await close_responses()


if __name__ == "__main__":
    print("Starting OpenRouter Responses API client")
    asyncio.run(main())

