# Error Handling Guide

## Overview

This guide explains how to properly detect and handle errors from the Responses API. The implementation follows the structured error format provided by the API.

## Error Response Format

All API errors follow this structure:

```json
{
  "error": {
    "code": "invalid_prompt",
    "message": "Detailed error description"
  },
  "metadata": null
}
```

## Error Codes and HTTP Status Mapping

| Error Code | Description | HTTP Status |
|------------|-------------|-------------|
| `invalid_prompt` | Request validation failed | 400 |
| `rate_limit_exceeded` | Too many requests | 429 |
| `server_error` | Internal server error | 500+ |
| `invalid_api_key` | Invalid API credentials | 401 |
| `invalid_credentials` | Invalid credentials | 401 |

## Implementation

### 1. `check_error()` Function

Located in `clients/responses.py`, this function checks if a response contains a structured error:

```python
from clients.responses import check_error

response = await client.response(...)
error_info = check_error(response)

if error_info:
    print(f"Error code: {error_info['code']}")
    print(f"Error message: {error_info['message']}")
```

### 2. `LLMError` Class

Enhanced to include the API error code:

```python
@dataclass
class LLMError:
    type: LLMErrorType           # Mapped error type
    status_code: int             # HTTP status code
    error: str                   # Error message
    error_code: str              # API error code (e.g., "invalid_prompt")
    response: dict               # Full response body
    traceback: str               # Python traceback if applicable
```

### 3. `LLMErrorType` Enum

Enhanced with `RATE_LIMIT` type:

```python
class LLMErrorType(Enum):
    INVALID_REQUEST = "invalid_request"
    INVALID_RESPONSE = "invalid_response"
    INVALID_CREDENTIALS = "invalid_credentials"
    INVALID_API_KEY = "invalid_api_key"
    RATE_LIMIT = "rate_limit"        # New!
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"
```

### 4. Error Code Mapping

The `LLM.forward()` method automatically maps API error codes to `LLMErrorType`:

| API Error Code | LLMErrorType | HTTP Status |
|----------------|--------------|-------------|
| `invalid_prompt` | `INVALID_REQUEST` | 400 |
| `rate_limit_exceeded` | `RATE_LIMIT` | 429 |
| `server_error` | `INVALID_RESPONSE` | 500 |
| `invalid_api_key` | `INVALID_API_KEY` | 401 |
| `invalid_credentials` | `INVALID_CREDENTIALS` | 401 |

## Usage Examples

### Basic Error Handling

```python
from llm import LLM, LLMError, LLMErrorType

llm = LLM(model="openai/o4-mini", api_key="...")
response = await llm("Your prompt here")

if isinstance(response, LLMError):
    print(f"Error: {response.error}")
    print(f"Error code: {response.error_code}")
    print(f"Status: {response.status_code}")
else:
    print(f"Success: {response.text}")
```

### Handling Specific Error Types

```python
response = await llm("Your prompt")

if isinstance(response, LLMError):
    if response.type == LLMErrorType.RATE_LIMIT:
        print("Rate limit exceeded - retry later")
    elif response.type == LLMErrorType.INVALID_REQUEST:
        print("Invalid request - check parameters")
    elif response.type == LLMErrorType.INVALID_API_KEY:
        print("API key is invalid")
    else:
        print(f"Unknown error: {response.error}")
```

### Retry Logic with Exponential Backoff

```python
import asyncio

async def call_with_retry(llm, prompt, max_retries=3):
    retry_delay = 1.0
    
    for attempt in range(max_retries):
        response = await llm(prompt)
        
        if isinstance(response, LLMError):
            if response.type == LLMErrorType.RATE_LIMIT and attempt < max_retries - 1:
                print(f"Rate limit - retrying in {retry_delay}s...")
                await asyncio.sleep(retry_delay)
                retry_delay *= 2  # Exponential backoff
                continue
            return response
        
        return response  # Success
    
    return None
```

### Low-Level API Error Checking

```python
from clients.responses import ResponsesClient, check_error

client = ResponsesClient(api_key="...")

try:
    response = await client.response(model="...", input="...")
    
    # Check for structured error
    error_info = check_error(response)
    if error_info:
        print(f"API error: {error_info['code']} - {error_info['message']}")
    else:
        # Process successful response
        ...
        
except Exception as e:
    print(f"Request failed: {e}")
```

## Error Handling Flow

1. **HTTP Request Made**: The client makes a request to the API
2. **HTTP Exception Caught**: If httpx raises an exception (network error, HTTP error), it's caught
3. **Extract Error Response**: The response body is parsed for structured error
4. **Check for Structured Error**: `check_error()` looks for `{"error": {"code": "...", "message": "..."}}`
5. **Map Error Code**: API error code is mapped to `LLMErrorType`
6. **Return LLMError**: A structured `LLMError` object is returned with all error details
7. **User Handles Error**: User code can check error type and take appropriate action

## Key Features

✅ **Automatic Error Detection**: Structured errors are automatically detected in both successful and failed HTTP responses

✅ **Consistent Error Format**: All errors are returned as `LLMError` objects with consistent fields

✅ **Error Code Mapping**: API error codes are automatically mapped to semantic error types

✅ **Full Context Preserved**: Original response body and traceback are preserved for debugging

✅ **Type-Safe Checking**: Use `isinstance(response, LLMError)` to check for errors

✅ **Retry-Friendly**: Error types like `RATE_LIMIT` make it easy to implement retry logic

## Notes

- The error handling works for both streaming and non-streaming responses
- Errors in streaming responses are caught during the stream initialization
- The `check_error()` function is safe to call on any dict - it returns `None` if no error is present
- Always check `isinstance(response, LLMError)` before accessing response fields

