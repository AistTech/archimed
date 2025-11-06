# Archimedes 🏛️

**Give me a lever long enough and a fulcrum on which to place it, and I shall move the world.**

Archimedes is a framework for building and **automatically optimizing** LLM applications through composable pipelines and self-improving parameters.

## What Makes Archimedes Different

Most LLM frameworks focus on *execution*. Archimedes is designed for **optimization**.

- 🔧 **Self-Optimizing Parameters** - Parameters that use LLMs to improve themselves
- 🧪 **LLM-as-Judge** - Use one LLM to evaluate and improve another's outputs
- 🔄 **Iterative Refinement** - Automatically refine prompts based on failure analysis
- 🧩 **Composable Primitives** - Everything is a composable, swappable component

Unlike DSPy's black-box optimization, Archimedes gives you full control over:
- How parameters are optimized (custom mutators)
- What gets optimized (flexible parameter types)
- When optimization happens (explicit compile step)

## Quick Example: Self-Optimizing QA System

```python
from interface import Interface, In, Out
from blocks import Predictor
from optimizer import PromptOptimizer, Example
from llm import LLM
from parametric import PromptableParam
from typing import Annotated
import asyncio

# Define what you want
class QA(Interface):
    """Answer questions concisely."""
    question: Annotated[str, In("Question")]
    answer: Annotated[str, Out("Brief answer")]

# Create LLM
lm = LLM(model="openai/gpt-4o-mini", api_key="...")

# Create predictor
predictor = Predictor(QA, lm=lm)

# Make instructions self-optimizing
params = predictor.init_params()
params['instructions'] = PromptableParam(
    value="Answer the question.",  # Vague initial prompt
    lm=lm,
    threshold=0.85  # Optimize if score < 0.85
)

# Define training data
trainset = [
    Example(
        inputs={"question": "What is the capital of France?"},
        outputs={"answer": "Paris"}
    ),
    # ... more examples
]

# Create optimizer with LLM-as-judge
optimizer = PromptOptimizer(
    metric=llm_judge_metric,  # LLM evaluates answer quality
    num_candidates=2,
    max_steps=4
)

# Optimize!
optimized_params = await optimizer.compile(predictor, trainset)

# Instructions are now refined:
# "Answer the question." 
#   → "Provide only the direct answer without explanation or elaboration."
```

The optimizer:
1. Evaluates current prompt on training data
2. Identifies failure patterns (verbose answers, wrong format, etc.)
3. Uses an LLM to propose improved instructions
4. Tests candidates and keeps the best
5. Repeats until performance plateaus

## Core Concepts

### 1. Interfaces - Type-Safe Contracts

Define inputs and outputs with full type checking:

```python
from interface import Interface, In, Out
from typing import Annotated

class Summarize(Interface):
    """Given text, produce a concise summary."""
    text: Annotated[str, In("The text to summarize")]
    max_words: Annotated[int, In("Max words", default=100)]
    summary: Annotated[str, Out("Generated summary")]
    key_points: Annotated[list[str], Out("Main points")]

# Automatic validation and coercion
inputs = Summarize.validate_inputs({
    "text": "Long article...",
    "max_words": "50"  # "50" → 50 (coerced to int)
})
```

Features:
- Full Python type support (primitives, lists, dicts, unions)
- Smart type coercion (`"123"` → `123`, `"true"` → `True`)
- Required vs optional with defaults
- Auto-generated field descriptions for prompts

### 2. Pipelines - Composable Transformations

Pipelines are sequences of pure functions that transform state:

```python
from pipeline import ChatPipeline, AsyncChatPipeline

# Standard async pipeline
pipeline = AsyncChatPipeline()
# Steps: ValidateInputs → FormatSystemMessage → FormatDemos 
#        → FormatInputs → AsyncCallLM → ParseOutputs → ValidateOutputs

# Compose with |
custom_pipeline = MyStep() | ChatPipeline() | MyPostProcess()

# Swap components
json_pipeline = pipeline.replace(
    ParseOutputs,         # Replace marker-based parser
    JSONParseOutputs()    # with JSON parser
)

# Debug execution
states = pipeline.debug(initial_state)
for step_name, state in states:
    print(f"{step_name}: {state.completion}")
```

Everything is **swappable**:
- Different LLM call strategies (sync/async/streaming)
- Different parsing strategies (markers/JSON/XML)
- Different validation rules
- Custom pre/post-processing steps

### 3. Self-Optimizing Parameters

Parameters that know how to improve themselves:

```python
from parametric import PromptableParam, ListParam

# Text that optimizes itself
instructions = PromptableParam(
    value="Initial instructions",
    lm=optimizer_lm,
    threshold=0.8,  # Optimize if score < 0.8
    mutator=custom_mutator_fn  # Optional: custom optimization logic
)

# List that grows/shrinks
demos = ListParam(
    value=[example1, example2],
    max_size=10
)

# Use in parameters
params = {
    'instructions': instructions,
    'demos': demos,
    'temperature': 0.7  # Regular params too
}
```

**PromptableParam** uses an LLM to analyze failures and propose improvements:
- Sees which examples failed
- Gets context about failure patterns
- Generates refined instructions
- Validates improvements

**ListParam** manages example lists:
- Add successful examples as demos
- Remove poorly performing examples
- Enforce size limits

### 4. Optimizers - Automated Improvement

Optimizers compile Parametric modules into improved versions:

```python
from optimizer import PromptOptimizer, Example

# Define metric (can be rule-based or LLM-as-judge)
def my_metric(example: Example, prediction: dict) -> float:
    """Return score 0.0-1.0"""
    return score

# Create optimizer
optimizer = PromptOptimizer(
    metric=my_metric,
    num_candidates=3,      # Generate 3 variants per step
    max_steps=5,           # Run 5 optimization iterations
    failure_threshold=0.7, # Score < 0.7 = failure
    min_improvement=0.02   # Accept if improves by 2%+
)

# Compile student module
trainset = [Example(...), Example(...), ...]
optimized_params = await optimizer.compile(student, trainset)
```

The optimizer:
- Evaluates on training data
- Identifies failure patterns
- Generates improved candidates
- Tests and selects best
- Returns optimized parameters

## Architecture

```
┌──────────────────────────────────────────────────────┐
│ Interface (Type-Safe Contract)                       │
│  • Validates inputs/outputs                          │
│  • Generates field descriptions                      │
│  • Handles type coercion                             │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│ Pipeline (Composable Steps)                          │
│  • ValidateInputs → FormatSystemMessage              │
│  • FormatDemos → FormatInputs → CallLM               │
│  • ParseOutputs → ValidateOutputs                    │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│ Predictor (Parametric Module)                        │
│  • Combines Interface + Pipeline + LM                │
│  • Exposes optimizable parameters                    │
│  • Self-optimizing via PromptableParam               │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│ Optimizer (Automated Improvement)                    │
│  • Evaluates on training data                        │
│  • Identifies failure patterns                       │
│  • Generates improved variants                       │
│  • Selects best performer                            │
└──────────────────────────────────────────────────────┘
```

## Advanced Features

### LLM-as-Judge Evaluation

Use an LLM to evaluate output quality:

```python
class AnswerJudge(Interface):
    """Evaluate answer quality."""
    question: Annotated[str, In("Question")]
    expected_answer: Annotated[str, In("Expected")]
    actual_answer: Annotated[str, In("Actual")]
    score: Annotated[float, Out("Score 0-1")]
    reasoning: Annotated[str, Out("Why this score?")]

judge = Predictor(AnswerJudge, lm=judge_lm)

async def llm_judge_metric(example, prediction):
    result = await judge(
        judge.init_params(),
        question=example.inputs['question'],
        expected_answer=example.outputs['answer'],
        actual_answer=prediction['answer']
    )
    return result['score']
```

Benefits:
- Nuanced evaluation (not just exact match)
- Penalize verbose/incorrect answers appropriately
- Adaptable to any task
- Provides reasoning for debugging

### Custom Mutators

Define how parameters should be optimized:

```python
async def domain_specific_mutator(current, score, context, lm):
    """Custom logic for improving prompts."""
    failures = context['failures']
    worst = context['worst_examples']
    
    # Analyze failure patterns
    if any('missing' in f['error'] for f in failures):
        prompt = f"Add instructions about {missing_aspect}"
    else:
        prompt = f"Refine instructions given failures: {worst}"
    
    response = await lm(prompt=prompt)
    return response.text

params['instructions'] = PromptableParam(
    value="Initial",
    lm=lm,
    mutator=domain_specific_mutator  # Custom logic
)
```

### Async Throughout

Full async support for efficient parallel evaluation:

```python
# Async predictor
result = await predictor(params, **inputs)

# Async optimizer (evaluates examples in parallel internally)
optimized = await optimizer.compile(student, trainset)

# Async LLM calls
response = await lm(prompt="...", temperature=0.7)
```

### Field Marker Format

Structured text format that works with any LLM:

```
[[ ## field_name ## ]]
<value>

[[ ## another_field ## ]]
<value>

[[ ## completed ## ]]
```

Features:
- No special API requirements
- Robust to formatting variations
- Easy regex parsing
- Swappable with JSON mode

## Real-World Example

See `main.py` for a complete working example that:
1. Defines a QA interface
2. Creates a predictor with vague instructions
3. Sets up LLM-as-judge evaluation
4. Runs optimization over 8 training examples
5. Automatically refines instructions to improve scores

Run it:
```bash
uv run python main.py
```

## Installation

```bash
# Clone repo
git clone https://github.com/yourusername/archimedes.git
cd archimedes

# Setup with uv
uv venv
source .venv/bin/activate  # or `.venv\Scripts\activate` on Windows
uv pip install -e .

# Run examples
uv run python main.py
```

## Development Status

### ✅ Implemented (v0.2)
- [x] Type-safe interfaces with validation
- [x] Composable async pipeline architecture
- [x] Field marker parsing
- [x] Parametric module pattern
- [x] Real LLM integration (OpenAI via OpenRouter)
- [x] Self-optimizing parameters (PromptableParam, ListParam)
- [x] LLM-as-judge evaluation
- [x] Iterative prompt optimizer
- [x] Async support throughout
- [x] Working end-to-end example

### 🚧 In Progress (v0.3)
- [ ] More LLM providers (Anthropic, Gemini, local models)
- [ ] Demo selection optimizer (bootstrap few-shot)
- [ ] JSON output mode as alternative to markers
- [ ] Streaming support
- [ ] Caching layer
- [ ] Better error handling and retries

### 🔮 Future (v0.4+)
- [ ] Multi-stage pipelines (ReAct, Chain-of-Thought)
- [ ] Computation graphs for multi-module workflows
- [ ] Cross-module optimization
- [ ] More optimizer strategies (evolutionary, Bayesian)
- [ ] Built-in evaluation metrics library
- [ ] Observability/tracing integrations
- [ ] Distributed evaluation

## Design Principles

1. **Optimization-First** - Everything designed to be tunable automatically
2. **Composability over Inheritance** - Build with `|`, not class hierarchies  
3. **Explicit over Implicit** - Parameters passed in, not hidden in state
4. **Functional where Possible** - Pure functions, immutable transformations
5. **Swappable Components** - Replace any step in the pipeline
6. **Type Safety** - Catch errors at definition time, not runtime

## Why Archimedes?

**vs DSPy:**
- More flexible parameter system (not just demos)
- Cleaner separation of execution and optimization
- Full control over optimization logic (custom mutators)
- Simpler mental model (explicit parameters)
- Easier to add custom pipeline steps

**vs LangChain:**
- Focused on optimization, not just execution
- Type-safe interfaces with validation
- Functional pipeline composition
- No hidden state or complex chains
- Designed for automated tuning

**vs Raw LLM APIs:**
- Structured prompting with field markers
- Type validation and coercion
- Reusable parametric modules
- Automated optimization
- LLM-as-judge evaluation

## Comparison: Manual vs Archimedes

**Manual approach:**
```python
# Iterate manually
instructions = "Answer questions."
for attempt in range(10):
    scores = test(instructions)
    if scores < 0.8:
        # Manually analyze failures
        # Manually rewrite prompt
        instructions = input("New prompt: ")
```

**With Archimedes:**
```python
# Optimize automatically
params['instructions'] = PromptableParam("Answer questions.", lm=lm)
optimized = await optimizer.compile(predictor, trainset)
# Instructions refined automatically based on failure analysis
```

## Contributing

Archimedes is in active development. Contributions welcome!

Priority areas:
- Additional LLM providers
- More optimizer strategies
- Example use cases
- Documentation and tutorials
- Benchmarks

## License

MIT

---

*"Give me a place to stand, and I shall move the world."* - Archimedes of Syracuse

The framework is named after the ancient mathematician who understood the power of leverage. In the same way, Archimedes gives you the leverage to move beyond manual prompt engineering toward automated optimization.
