from abc import ABC, abstractmethod
from enum import Enum
from functools import wraps
import traceback
from typing import Any, Callable, Optional
from dataclasses import dataclass

import httpx

from clients import ResponsesClient
from clients.responses import (
    create_message_input,
    extract_text_from_response,
    extract_reasoning_text_from_response,
    check_error,
)

CallbackFunc = Callable[[dict], Any]

def with_scallbacks(func: Callable):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        self._trigger_callbacks("call_start", {"args": args, "kwargs": kwargs})
        response = func(self, *args, **kwargs)
        self._trigger_callbacks("call_end", {"args": args, "kwargs": kwargs, "response": response})
        return response
    return wrapper

def with_acallbacks(func: Callable):
    @wraps(func)
    async def wrapper(self, *args, **kwargs):
        self._trigger_callbacks("call_start", {"args": args, "kwargs": kwargs})
        response = await func(self, *args, **kwargs)
        self._trigger_callbacks("call_end", {"args": args, "kwargs": kwargs, "response": response})
        return response
    return wrapper


@dataclass
class LLMResponse:
    text: str
    reasoning: str


class LLMErrorType(Enum):
    INVALID_REQUEST = "invalid_request"
    INVALID_RESPONSE = "invalid_response"
    INVALID_CREDENTIALS = "invalid_credentials"
    INVALID_API_KEY = "invalid_api_key"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"

@dataclass
class LLMError:
    type: Optional[LLMErrorType] = None
    status_code: Optional[int] = None
    error: Optional[str] = None
    error_code: Optional[str] = None  # API error code (e.g., "invalid_prompt", "rate_limit_exceeded")
    response: Optional[dict] = None
    traceback: Optional[str] = None

    def __init__(self, type: Optional[LLMErrorType] = None, status_code: Optional[int] = None, error: Optional[str] = None, error_code: Optional[str] = None, response: Optional[dict] = None, traceback: Optional[str] = None):
        self.type = type or LLMErrorType.UNKNOWN
        self.status_code = status_code
        self.error = error
        self.error_code = error_code
        self.response = response or {}
        self.traceback = traceback or ""


class BaseLLM(ABC):
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 1000, cache: bool = True, callbacks: list[CallbackFunc] = None, **kwargs):
        self.model: str = model
        self.cache = cache
        self.kwargs: dict = dict(temperature=temperature, max_tokens=max_tokens, **kwargs)
        self.callbacks: list[CallbackFunc] = callbacks or []

    def _process_lm_response(self, response, prompt, messages, **kwargs):
        merged_kwargs = {**self.kwargs, **kwargs}
        outputs = self._process_completion(response, merged_kwargs)
        return outputs

    @with_acallbacks
    async def __call__(self, prompt=None, messages=None, **kwargs):
        response = await self.forward(prompt=prompt, messages=messages, **kwargs)
        outputs = self._process_lm_response(response, prompt, messages, **kwargs)
        return outputs
    
    @with_scallbacks
    def scal(self, prompt=None, messages=None, **kwargs):
        response = self.sforward(prompt=prompt, messages=messages, **kwargs)
        outputs = self._process_lm_response(response, prompt, messages, **kwargs)
        return outputs

    def _trigger_callbacks(self, event_type: str, data: dict):
        event = {"type": event_type, **data}
        return [cb(event) for cb in self.callbacks]

    @abstractmethod
    def sforward(self, prompt=None, messages=None, **kwargs): ...

    @abstractmethod
    async def forward(self, prompt=None, messages=None, **kwargs): ...

    @abstractmethod
    def _process_completion(self, response, merged_kwargs): ...

    @abstractmethod
    def _extract_citations(self, choice): ...

    def copy(self, **kwargs):
        import copy

        new_instance = copy.deepcopy(self)
        new_instance.history = self.history.copy()

        # update attributes and LLM kwargs
        for key, value in kwargs.items():
            is_attr = hasattr(self, key)
            is_attr and setattr(new_instance, key, value)
            (not is_attr or key in self.kwargs) and (new_instance.kwargs.pop(key, None) if value is None else new_instance.kwargs.update({key: value}))
        
        return new_instance

class LLM(BaseLLM):
    model_type = "responses"
    
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 1000, cache: bool = True, callbacks: list[CallbackFunc] = None, api_key: str = None, **kwargs):
        super().__init__(model, temperature, max_tokens, cache, callbacks, **kwargs)
        self.llm_client = ResponsesClient(api_key=api_key)

    async def forward(self, prompt=None, messages=None, **kwargs):
        if prompt is None and messages is None: 
            raise ValueError("Either prompt or messages must be provided")
        
        merged_kwargs = {**self.kwargs, **kwargs}
        
        input_data = create_message_input([{"role": "user", "content": prompt}]) if prompt else create_message_input(messages)
        
        api_params = {
            "model": self.model,
            "input": input_data,
            "temperature": merged_kwargs.get("temperature"),
            "max_output_tokens": merged_kwargs.get("max_tokens"),
            "top_p": merged_kwargs.get("top_p"),
            "reasoning": merged_kwargs.get("reasoning"),
            "tools": merged_kwargs.get("tools"),
            "tool_choice": merged_kwargs.get("tool_choice"),
            "plugins": merged_kwargs.get("plugins"),
        }
        
        api_params = {k: v for k, v in api_params.items() if v is not None}
        
        for k, v in merged_kwargs.items():
            if k not in ["temperature", "max_tokens", "top_p", "reasoning", "tools", "tool_choice", "plugins"]:
                api_params[k] = v
        
        response = None
        try:
            response = await self.llm_client.response(**api_params)
            
            # Check for structured errors in the response body (some APIs return 200 with error)
            error_info = check_error(response)
            if error_info:
                return self._create_error_from_response(error_info, response)
            
        except httpx.RequestError as e:
            return LLMError(
                type=LLMErrorType.INVALID_REQUEST,
                error=str(e),
                traceback=traceback.format_exc()
            )
        except httpx.HTTPStatusError as e:
            # Extract structured error from response body
            error_response = {}
            try:
                error_response = e.response.json()
            except Exception:
                pass
            
            error_info = check_error(error_response)
            if error_info:
                return self._create_error_from_response(
                    error_info,
                    error_response,
                    status_code=e.response.status_code
                )
            
            # fallback if no structured error found
            return LLMError(
                type=LLMErrorType.INVALID_RESPONSE,
                status_code=e.response.status_code,
                error=str(e),
                response=error_response,
                traceback=traceback.format_exc()
            )
        except Exception as e:
            return LLMError(
                type=LLMErrorType.UNKNOWN,
                error=str(e),
                traceback=traceback.format_exc()
            )
        
        return response
        
    
    def sforward(self, prompt=None, messages=None, **kwargs):
        raise NotImplementedError("Synchronous forward not supported for async responses client. Use async version.")
    
    def _create_error_from_response(
        self,
        error_info: dict,
        response: dict,
        status_code: Optional[int] = None
    ) -> LLMError:
        """
        Create an LLMError from structured API error response.
        
        Maps API error codes to LLMErrorType:
        - invalid_prompt -> INVALID_REQUEST
        - rate_limit_exceeded -> Maps to status 429
        - server_error -> Maps to status 500+
        """
        error_code = error_info.get("code")
        error_message = error_info.get("message", "Unknown error")
        
        error_type_map = {
            "invalid_prompt": LLMErrorType.INVALID_REQUEST,
            "rate_limit_exceeded": LLMErrorType.RATE_LIMIT,
            "server_error": LLMErrorType.INVALID_RESPONSE,
            "invalid_api_key": LLMErrorType.INVALID_API_KEY,
            "invalid_credentials": LLMErrorType.INVALID_CREDENTIALS,
        }
        
        error_type = error_type_map.get(error_code, LLMErrorType.UNKNOWN)
        
        # infer status code from error code if not provided
        if status_code is None:
            status_code_map = {
                "invalid_prompt": 400,
                "rate_limit_exceeded": 429,
                "server_error": 500,
                "invalid_api_key": 401,
                "invalid_credentials": 401,
            }
            status_code = status_code_map.get(error_code)
        
        return LLMError(
            type=error_type,
            status_code=status_code,
            error=error_message,
            error_code=error_code,
            response=response,
        )
    
    def _process_completion(self, response, merged_kwargs):
        """Extract outputs from the response."""
        if isinstance(response, LLMError): return response
        return LLMResponse(text=extract_text_from_response(response), reasoning=extract_reasoning_text_from_response(response))

    
    
    def _extract_citations(self, choice):
        """Extract citations from response if available."""
        from clients import extract_citations_from_response
        
        # check if we have the raw response stored
        if hasattr(choice, '_raw_response'):
            return extract_citations_from_response(choice._raw_response)
        return None

async def main():
    # model="openai/o4-mini", input="Write a short haiku about AI", reasoning={"effort": "medium"},
    llm = LLM(model="openai/o4-mini", api_key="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")
    response = await llm("Was 1995 30 years ago?")
    print(response.text)
    print(response.reasoning)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())