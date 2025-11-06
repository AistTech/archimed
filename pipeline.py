from typing import Any, Protocol
from dataclasses import dataclass
import copy

from llm import BaseLLM, LLMResponse, LLMError
from interface import Interface, format_field_value, get_field_description_string
import textwrap

from parametric import ListParam, PromptableParam

@dataclass
class PipelineState:
    """State that flows through pipeline steps.
    
    Each step reads and writes to this state dict.
    """
    interface: type[Interface]
    params: dict[str, Any]
    inputs: dict[str, Any]
    lm: 'BaseLLM'
    lm_kwargs: dict[str, Any]
    
    # Built up by pipeline
    messages: list[dict[str, str]] = None
    completion: str = None
    reasoning: str = None
    outputs: dict[str, Any] = None
    
    def __post_init__(self):
        if self.messages is None: self.messages = []
        if self.lm_kwargs is None: self.lm_kwargs = {}
    
    def copy(self) -> 'PipelineState':
        """Deep copy of state."""
        return PipelineState(
            interface=self.interface,
            params=copy.deepcopy(self.params),
            inputs=copy.deepcopy(self.inputs),
            lm=self.lm,
            lm_kwargs=copy.deepcopy(self.lm_kwargs),
            messages=copy.deepcopy(self.messages),
            completion=self.completion,
            reasoning=self.reasoning,
            outputs=copy.deepcopy(self.outputs) if self.outputs else None,
        )


class PipelineStep(Protocol):
    """A single transformation step in the pipeline.
    
    Steps are pure functions: state_out = step(state_in)
    """
    
    def __call__(self, state: PipelineState) -> PipelineState:
        """Transform state.
        
        Args:
            state: Current pipeline state
            
        Returns:
            New state (may be mutated or copied)
        """
        ...

class Pipeline:
    """Composable pipeline of transformation steps.
    
    Like Unix pipes: step1 | step2 | step3
    """
    
    def __init__(self, steps: list[PipelineStep]):
        self.steps = steps
    
    def __call__(self, state: PipelineState) -> PipelineState:
        """Execute pipeline.
        
        Args:
            state: Initial state
            
        Returns:
            Final state after all transformations
        """
        current = state
        for step in self.steps:
            current = step(current)
        return current
    
    async def acall(self, state: PipelineState) -> PipelineState:
        """Async execution."""
        current = state
        for step in self.steps:
            if hasattr(step, '__acall__'):
                current = await step.__acall__(current)
            else:
                current = step(current)
        return current
    
    def __or__(self, other: 'Pipeline | PipelineStep') -> 'Pipeline':
        """Compose pipelines: pipeline1 | pipeline2."""
        if isinstance(other, Pipeline): return Pipeline(self.steps + other.steps)
        else: return Pipeline(self.steps + [other])
    
    def insert(self, index: int, step: PipelineStep) -> 'Pipeline':
        """Insert step at index."""
        new_steps = self.steps.copy()
        new_steps.insert(index, step)
        return Pipeline(new_steps)
    
    def replace(self, old_type: type, new_step: PipelineStep) -> 'Pipeline':
        """Replace all steps of given type."""
        new_steps = [
            new_step if isinstance(step, old_type) else step
            for step in self.steps
        ]
        return Pipeline(new_steps)
    
    def debug(self, state: PipelineState) -> list[tuple[str, PipelineState]]:
        """Execute with intermediate states for debugging.
        
        Returns:
            List of (step_name, state_after_step)
        """
        states = []
        current = state
        
        for step in self.steps:
            current = step(current)
            states.append((step.__class__.__name__, current.copy()))
        
        return states


class ValidateInputs(PipelineStep):
    """Validate inputs against the interface."""
    
    def __call__(self, state: PipelineState) -> PipelineState:
        # Validate and coerce inputs
        validated = state.interface.validate_inputs(state.inputs, strict=False)
        state.inputs = validated
        return state


class FormatSystemMessage(PipelineStep):
    """Format system message with field descriptions and instructions."""
    
    def __call__(self, state: PipelineState) -> PipelineState:
        parts = []
        
        # Field descriptions
        parts.append(
            f"Your input fields are:\n{get_field_description_string(state.interface.input_fields)}\n"
            f"Your output fields are:\n{get_field_description_string(state.interface.output_fields)}"
        )
        
        # Field structure
        parts.append(self._format_field_structure(state))
        
        # Instructions
        instructions = state.params.get("instructions", PromptableParam("")).get_value()
        parts.append(f"Your objective: {textwrap.dedent(instructions)}")
        
        system_message = "\n\n".join(parts)
        state.messages.append({"role": "system", "content": system_message})
        
        return state
    
    def _format_field_structure(self, state: PipelineState) -> str:
        """Format expected input/output structure."""
        parts = ["All interactions will be structured as follows:"]
        
        # Input format
        parts.append("User provides:")
        for field_name in state.interface.input_fields:
            parts.append(f"[[ ## {field_name} ## ]]")
            parts.append("<value>")
        
        # Output format
        parts.append("\nYou respond with:")
        for field_name in state.interface.output_fields:
            parts.append(f"[[ ## {field_name} ## ]]")
            parts.append("<value>")
        
        parts.append("\n[[ ## completed ## ]]")
        
        return "\n".join(parts)


class FormatDemos(PipelineStep):
    """Format few-shot demonstrations as user/assistant pairs."""
    
    def __call__(self, state: PipelineState) -> PipelineState:
        demos = state.params.get("demos", ListParam([])).get_value()
        
        for demo in demos:
            # user message with inputs
            user_content = self._format_fields(state.interface.input_fields, demo)
            if user_content: state.messages.append({"role": "user", "content": user_content})
            
            # assistant message with outputs
            assistant_content = self._format_fields(state.interface.output_fields, demo)
            assistant_content += "\n\n[[ ## completed ## ]]"
            state.messages.append({"role": "assistant", "content": assistant_content})
        
        return state
    
    def _format_fields(self, fields: dict, values: dict) -> str:
        """Format fields with [[## field ##]] markers."""
        parts = []
        for field_name, field_info in fields.items():
            if field_name in values and values[field_name] is not None:
                value = format_field_value(field_info, values[field_name])
                parts.append(f"[[ ## {field_name} ## ]]\n{value}")
        return "\n\n".join(parts)


class FormatInputs(PipelineStep):
    """Format current inputs as user message."""
    
    def __call__(self, state: PipelineState) -> PipelineState:
        parts = []
        
        for field_name, field_info in state.interface.input_fields.items():
            if field_name in state.inputs:
                value = format_field_value(field_info, state.inputs[field_name])
                parts.append(f"[[ ## {field_name} ## ]]\n{value}")
        
        # Add output reminder
        output_fields = ", ".join(f"`[[ ## {f} ## ]]`" for f in state.interface.output_fields)
        parts.append(
            f"\nRespond with {output_fields}, then end with `[[ ## completed ## ]]`."
        )
        
        user_content = "\n\n".join(parts)
        state.messages.append({"role": "user", "content": user_content})
        
        return state

class CallLM(PipelineStep):
    """Call the language model synchronously."""
    
    def __call__(self, state: PipelineState) -> PipelineState:
        # merge params lm_kwargs with state lm_kwargs
        merged_kwargs = {**state.lm_kwargs, **state.params.get("lm_kwargs", {})}
        
        # Call LM synchronously using scal method
        response = state.lm.scal(messages=state.messages, **merged_kwargs)
        
        # handle LLMError
        if isinstance(response, LLMError):
            raise RuntimeError(f"LLM Error ({response.type.value}): {response.error}")
        
        # handle LLMResponse
        if isinstance(response, LLMResponse):
            state.completion = response.text
            state.reasoning = response.reasoning
        else:
            # fallback for other response types
            state.completion = str(response)
            state.reasoning = ""

        return state


class AsyncCallLM(PipelineStep):
    """Call the language model asynchronously."""
    
    async def __acall__(self, state: PipelineState) -> PipelineState:
        # merge params lm_kwargs with state lm_kwargs
        merged_kwargs = {**state.lm_kwargs, **state.params.get("lm_kwargs", {})}
        
        # call LM asynchronously
        response = await state.lm(messages=state.messages, **merged_kwargs)
        
        # handle LLMError
        if isinstance(response, LLMError):
            raise RuntimeError(
                f"LLM Error ({response.type.value}): {response.error}\n"
                f"Status Code: {response.status_code}\n"
                f"Error Code: {response.error_code}\n"
                f"Traceback: {response.traceback}"
            )
        
        # handle LLMResponse
        if isinstance(response, LLMResponse):
            state.completion = response.text
            state.reasoning = response.reasoning if hasattr(response, 'reasoning') else ""
        else:
            # fallback for other response types
            state.completion = str(response)
            state.reasoning = ""
        
        return state
    
    def __call__(self, state: PipelineState) -> PipelineState:
        """Sync fallback raises error."""
        raise NotImplementedError("AsyncCallLM requires async execution. Use Pipeline.acall() instead.")


class ParseOutputs(PipelineStep):
    """Parse outputs from LM completion using field markers.
    
    optimistic parsing strategy:
    - Extracts raw string values from [[ ## field ## ]] markers
    - Robust to malformed markers and duplicate fields (takes first occurrence)
    - Returns None for missing fields (validation happens in ValidateOutputs)
    - Fast regex-based extraction with DOTALL for multiline content
    """
    
    def __call__(self, state: PipelineState) -> PipelineState:
        import re
        
        completion = state.completion or ""
        outputs = {}
        
        # parse each output field from the completion
        for field_name in state.interface.output_fields:
            # match [[ ## field_name ## ]] followed by content until next marker or end
            # flexible whitespace handling, case-insensitive for robustness
            pattern = rf'\[\[\s*##\s*{re.escape(field_name)}\s*##\s*\]\]\s*\n?(.*?)(?=\[\[\s*##|\Z)'
            match = re.search(pattern, completion, re.DOTALL | re.IGNORECASE)
            
            if match:
                # take first occurrence if duplicates exist
                value = match.group(1).strip()
                # treat empty strings as None for cleaner validation downstream
                outputs[field_name] = value if value else None
            else:
                # optimistic: missing fields are None, let validation handle it
                outputs[field_name] = None
        
        state.outputs = outputs
        return state


class ValidateOutputs(PipelineStep):
    """Validate and type-convert outputs against the interface.
    
    - Checks all required fields are present
    - Type-converts string values to expected types (int, bool, list, etc.)
    - Applies defaults for missing optional fields
    - Raises clear errors with context
    """
    
    def __call__(self, state: PipelineState) -> PipelineState:
        if state.outputs is None:
            state.outputs = {}
        
        try:
            # validate and coerce outputs using Interface validation logic
            validated = state.interface.validate_outputs(state.outputs, strict=False)
            state.outputs = validated
        except Exception as e:
            # provide context about what went wrong
            raise ValueError(
                f"Output validation failed: {e}\n"
                f"Parsed outputs: {state.outputs}\n"
                f"Completion excerpt: {(state.completion or '')[:300]}..."
            ) from e
        
        return state

class ChatPipeline(Pipeline):
    """Standard chat-based pipeline with field markers (synchronous)."""
    
    def __init__(self):
        super().__init__([
            ValidateInputs(),
            FormatSystemMessage(),
            FormatDemos(),
            FormatInputs(),
            CallLM(),
            ParseOutputs(),
            ValidateOutputs(),
        ])

class AsyncChatPipeline(Pipeline):
    """Standard chat-based pipeline with field markers (asynchronous)."""
    
    def __init__(self):
        super().__init__([
            ValidateInputs(),
            FormatSystemMessage(),
            FormatDemos(),
            FormatInputs(),
            AsyncCallLM(),
            ParseOutputs(),
            ValidateOutputs(),
        ])

if __name__ == "__main__":
    from interface import Interface, In, Out
    from typing import Annotated
    from extra.dummy import DummyLLM
    from blocks import Predictor

    lm = DummyLLM(model="gpt-4o-mini")

    class TestInterface(Interface):
        """Answer questions concisely."""
        question: Annotated[str, In("The question to answer")]
        answer: Annotated[str, Out("The answer to the question")]
    
    # create predictor with default pipeline (includes validation)
    predictor = Predictor(TestInterface, pipeline=ChatPipeline(), lm=lm)
    params = predictor.init_params()
    print("Params:", params)
    
    # test with valid input
    print("Test 1: Basic usage")
    outputs = predictor.scall(params, question="What is the capital of France?")
    print(f"Outputs: {outputs}")
    print(f"Answer: {outputs['answer']}")
    
    # test with type coercion (passing int instead of str)
    print("\nTest 2: Type coercion")
    outputs = predictor.scall(params, question=12345)  # Will be coerced to string
    print(f"Outputs: {outputs}")
    
    # test with demos
    print("\nTest 3: With demonstrations")
    params['demos'] = ListParam([
        {"question": "What is 2+2?", "answer": "4"},
        {"question": "Who wrote Hamlet?", "answer": "William Shakespeare"},
    ])
    outputs = predictor.scall(params, question="What is the speed of light?")
    print(f"Outputs: {outputs}")



    