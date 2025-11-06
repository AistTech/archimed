from abc import ABC, abstractmethod
from typing import Generic, TypeVar, Callable, Any

from llm import BaseLLM

T = TypeVar('T')

class Parametric:
    """Base class for Parametric Blocks. Parametric Block = stateless computation."""
    
    def init_params(self) -> dict[str, Any]:
        """Initialize parameter tree for this Parametric Block.
        
        Returns nested dict matching Parametric Block structure.
        """
        raise NotImplementedError
    
    def __call__(self, params: dict, **inputs) -> dict:
        """Execute with explicit parameters.
        
        Args:
            params: Parameter dict (from init_params)
            **inputs: Runtime inputs
        
        Returns:
            Outputs dict
        """
        raise NotImplementedError

def flatten_params(params: dict, prefix: str = "") -> dict[str, Any]:
    """Flatten nested param tree to flat dict.
    
    Example:
        {"react_step": {"demos": [...]}} 
        → {"react_step.demos": [...]}
    """
    flat = {}
    for key, value in params.items():
        full_key = f"{prefix}{key}" if prefix else key
        if isinstance(value, dict) and any(isinstance(v, (dict, list)) for v in value.values()):
            flat.update(flatten_params(value, f"{full_key}."))
        else:
            flat[full_key] = value
    return flat


def count_params(params: dict) -> int:
    """Count total parameters (e.g., total demos across all modules)."""
    count = 0
    for value in params.values():
        if isinstance(value, list):
            count += len(value)
        elif isinstance(value, dict):
            count += count_params(value)
    return count


def param_tree_map(fn: Callable, params: dict) -> dict:
    """Apply function to all leaf values in param tree."""
    return {
        k: param_tree_map(fn, v) if isinstance(v, dict) else fn(v)
        for k, v in params.items()
    }

class OptimizableParam(ABC, Generic[T]):
    """Base class for parameters that can be optimized."""
    
    def __init__(self, value: T, name: str = "", frozen: bool = False):
        self.value = value
        self.name = name
        self.frozen = frozen
        self.history: list[tuple[T, float]] = []  # (value, score) pairs
    
    @abstractmethod
    def propose_update(self, score: float, context: dict) -> T:
        """Propose new value based on current score and context."""
        ...
    
    @abstractmethod
    def validate(self, value: T) -> bool:
        """Check if proposed value is valid."""
        ...
    
    def update(self, value: T, score: float):
        """Accept a new value."""
        self.history.append((self.value, score))
        self.value = value

    # get value
    def get_value(self) -> T: return self.value
    def set_value(self, value: T): self.value = value
    def is_frozen(self) -> bool: return self.frozen
    def get_history(self) -> list[tuple[T, float]]: return self.history

class PromptableParam(OptimizableParam[str]):
    """Optimizable text (instructions, system prompts)."""
    
    def __init__(self, value: str, mutator: Callable = None, lm: BaseLLM = None, threshold: float = 0.8):
        super().__init__(value)
        self.mutator = mutator or self._default_mutator
        self.lm = lm
        self.threshold = threshold
    
    async def propose_update(self, score: float, context: dict) -> str:
        """Propose improved prompt based on performance."""
        if score > self.threshold: return self.value
        return await self.mutator(self.value, score, context, self.lm)
    
    async def _default_mutator(self, current: str, score: float, context: dict, lm: BaseLLM) -> str:
        """Default LLM-based prompt improvement."""
        if lm is None:
            return current  # can't mutate without LLM
        
        # extract context
        failures = context.get('failures', [])
        worst = context.get('worst_examples', [])
        best = context.get('best_examples', [])
        avg_score = context.get('avg_score', score)
        
        # build prompt for LLM to improve instructions
        improvement_prompt = self._build_improvement_prompt(
            current, avg_score, failures, worst, best
        )
        
        try:
            # call LLM asynchronously
            response = await lm(prompt=improvement_prompt, max_tokens=500, temperature=0.7)
            
            if hasattr(response, 'text'):
                new_instructions = response.text.strip()
                # Basic validation
                if len(new_instructions) > 10 and new_instructions != current:
                    return new_instructions
        except Exception as e:
            # Silent fallback on error
            pass
        
        return current  # fallback to current if anything fails
    
    def _build_improvement_prompt(
        self, 
        current: str, 
        score: float, 
        failures: list, 
        worst: list, 
        best: list
    ) -> str:
        """Build prompt for LLM to propose improved instructions."""
        parts = [
            "You are helping optimize an AI system's instructions to improve its performance.",
            f"\nCurrent instructions:\n```\n{current}\n```",
            f"\nCurrent average score: {score:.2f} (0.0 = worst, 1.0 = perfect)",
        ]
        
        if failures:
            parts.append(f"\nThe system is failing on {len(failures)} examples.")
        
        if worst:
            parts.append("\nWorst performing examples:")
            for i, ex in enumerate(worst[:2], 1):
                parts.append(f"\n{i}. Input: {ex['inputs']}")
                parts.append(f"   Expected: {ex['expected']}")
                parts.append(f"   Got: {ex['predicted']}")
                parts.append(f"   Score: {ex['score']:.2f}")
        
        if best:
            parts.append("\nBest performing examples:")
            for i, ex in enumerate(best[:2], 1):
                parts.append(f"\n{i}. Input: {ex['inputs']}")
                parts.append(f"   Output: {ex['predicted']}")
                parts.append(f"   Score: {ex['score']:.2f}")
        
        parts.append(
            "\nAnalyze the failures and propose IMPROVED instructions that would help the system "
            "perform better. Keep the same general task but add clarifications, constraints, or "
            "guidance based on the failure patterns you observe."
            "\n\nProvide ONLY the improved instructions, nothing else:"
        )
        
        return "\n".join(parts)
    
    def validate(self, value: str) -> bool:
        return isinstance(value, str) and len(value) > 0

    # overload print
    def __repr__(self) -> str:
        return f"PromptableParam(value={self.value}, name={self.name}, frozen={self.frozen})"
    def __str__(self) -> str:
        return f"PromptableParam(value={self.value}, name={self.name}, frozen={self.frozen})"
    def __format__(self, format_spec: str) -> str:
        return f"PromptableParam(value={self.value}, name={self.name}, frozen={self.frozen})"
    def __hash__(self) -> int:
        return hash((self.value, self.name, self.frozen))
    def __eq__(self, other: object) -> bool:
        return isinstance(other, PromptableParam) and self.value == other.value and self.name == other.name and self.frozen == other.frozen

class ListParam(OptimizableParam[list]):
    """Optimizable list (e.g., demos, examples)."""
    
    def __init__(self, value: list, max_size: int = 10):
        super().__init__(value)
        self.max_size = max_size
    
    def propose_update(self, score: float, context: dict) -> list:
        """Add/remove/reorder items based on score."""
        if self.frozen: return self.value
        if score < 0.5 and len(self.value) < self.max_size:
            new_item = context.get('new_example')
            return self.value + [new_item] if new_item else self.value
        elif score < 0.3 and len(self.value) > 1:
            return self.value[:-1]
        return self.value
    
    def validate(self, value: list) -> bool:
        return isinstance(value, list) and len(value) <= self.max_size