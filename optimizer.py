from typing import Any, Callable
from dataclasses import dataclass
import copy
import logging

from parametric import Parametric, PromptableParam
from llm import BaseLLM

logger = logging.getLogger(__name__)

@dataclass
class Example:
    """Training example with inputs and expected outputs."""
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    metadata: dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None: self.metadata = {}

@dataclass
class EvaluationResult:
    """Result of evaluating a program on an example."""
    example: Example
    prediction: dict[str, Any]
    score: float
    error: str = None

class Optimizer:
    """Base class for optimizing Parametric blocks."""
    
    def __init__(
        self,
        metric: Callable[[Example, dict], float],
        **config
    ):
        """
        Args:
            metric: Function (example, prediction) -> score (higher is better)
            **config: Optimizer-specific configuration
        """
        self.metric = metric
        self.config = config
    
    def compile(
        self,
        student: Parametric,
        trainset: list[Example],
        **kwargs
    ) -> dict[str, Any]:
        """
        Optimize the student and return best parameters.
        
        Args:
            student: Parametric block to optimize
            trainset: List of training examples
            
        Returns:
            Optimized parameter dict
        """
        raise NotImplementedError

class PromptOptimizer(Optimizer):
    """
    Simple iterative optimizer for PromptableParam.
    
    Strategy:
    1. Evaluate current prompt on trainset
    2. Collect failures (low-scoring examples) and traces
    3. Use LLM to propose N improved variants via propose_update
    4. Evaluate each variant
    5. Keep the best if it improves
    6. Repeat for max_steps
    
    This is a simple hill-climbing approach with multiple candidates per step.
    """
    
    def __init__(
        self,
        metric: Callable[[Example, dict], float],
        num_candidates: int = 3,
        max_steps: int = 5,
        failure_threshold: float = 0.5,
        min_improvement: float = 0.01,
        verbose: bool = True,
    ):
        """
        Args:
            metric: Scoring function (example, prediction) -> float
            num_candidates: Number of prompt variants to generate per step
            max_steps: Maximum optimization iterations
            failure_threshold: Examples scoring below this are "failures"
            min_improvement: Minimum score improvement to accept new variant
            verbose: Whether to log progress
        """
        super().__init__(metric)
        self.num_candidates = num_candidates
        self.max_steps = max_steps
        self.failure_threshold = failure_threshold
        self.min_improvement = min_improvement
        self.verbose = verbose
    
    async def compile(
        self,
        student: Parametric,
        trainset: list[Example],
        **kwargs
    ) -> dict[str, Any]:
        """
        Optimize PromptableParams in the student.
        
        Returns:
            Best parameters found
        """
        # Initialize parameters
        current_params = student.init_params()
        best_params = copy.deepcopy(current_params)
        best_score = await self._evaluate(student, current_params, trainset)
        
        if self.verbose:
            logger.info(f"Initial score: {best_score:.3f}")
            print(f"\n=== Initial Evaluation ===")
            print(f"Score: {best_score:.3f}")
        
        history = [(0, best_score, current_params)]
        
        for step in range(1, self.max_steps + 1):
            if self.verbose:
                print(f"\n=== Step {step}/{self.max_steps} ===")
            
            # Evaluate current params and collect traces
            results = await self._evaluate_detailed(student, current_params, trainset)
            current_score = sum(r.score for r in results) / len(results)
            
            # Collect context for propose_update
            context = self._build_context(results)
            
            if self.verbose:
                print(f"Current score: {current_score:.3f}")
                print(f"Failures: {len(context['failures'])}/{len(results)}")
            
            # Generate candidate variants for each PromptableParam
            candidates = await self._generate_candidates(
                current_params, 
                current_score, 
                context
            )
            
            if not candidates:
                if self.verbose:
                    print("No candidates generated, stopping.")
                break
            
            # Evaluate all candidates
            candidate_scores = []
            for i, candidate_params in enumerate(candidates):
                score = await self._evaluate(student, candidate_params, trainset)
                candidate_scores.append(score)
                if self.verbose:
                    print(f"  Candidate {i+1}: {score:.3f}")
            
            # Select best candidate
            best_candidate_idx = max(range(len(candidates)), key=lambda i: candidate_scores[i])
            best_candidate_score = candidate_scores[best_candidate_idx]
            best_candidate_params = candidates[best_candidate_idx]
            
            # Accept if improvement
            if best_candidate_score > best_score + self.min_improvement:
                improvement = best_candidate_score - best_score
                if self.verbose:
                    print(f"✓ Accepting candidate {best_candidate_idx+1} (Δ={improvement:+.3f})")
                best_score = best_candidate_score
                best_params = copy.deepcopy(best_candidate_params)
                current_params = best_candidate_params
                history.append((step, best_score, best_params))
            else:
                if self.verbose:
                    print(f"✗ No improvement (best candidate: {best_candidate_score:.3f})")
                # Still try the best candidate as starting point for next iteration
                current_params = best_candidate_params
        
        if self.verbose:
            print(f"\n=== Optimization Complete ===")
            print(f"Final score: {best_score:.3f}")
            print(f"History: {[(s, f'{sc:.3f}') for s, sc, _ in history]}")
        
        # Attach history to params for analysis
        if isinstance(best_params, dict):
            best_params['_optimization_history'] = history
        
        return best_params
    
    async def _evaluate(
        self, 
        student: Parametric, 
        params: dict, 
        examples: list[Example]
    ) -> float:
        """Evaluate params on examples and return average score."""
        results = await self._evaluate_detailed(student, params, examples)
        return sum(r.score for r in results) / len(results) if results else 0.0
    
    async def _evaluate_detailed(
        self,
        student: Parametric,
        params: dict,
        examples: list[Example]
    ) -> list[EvaluationResult]:
        """Evaluate and return detailed results for each example."""
        results = []
        
        for example in examples:
            try:
                prediction = await student(params, **example.inputs)
                score = await self.metric(example, prediction)
                results.append(EvaluationResult(
                    example=example,
                    prediction=prediction,
                    score=score
                ))
            except Exception as e:
                # Record failed predictions
                results.append(EvaluationResult(
                    example=example,
                    prediction={},
                    score=0.0,
                    error=str(e)
                ))
        
        return results
    
    def _build_context(self, results: list[EvaluationResult]) -> dict:
        """Build context dict for propose_update from evaluation results."""
        failures = [
            {
                'inputs': r.example.inputs,
                'expected': r.example.outputs,
                'predicted': r.prediction,
                'score': r.score,
                'error': r.error
            }
            for r in results 
            if r.score < self.failure_threshold
        ]
        
        traces = [
            (r.example.inputs, r.prediction, r.score)
            for r in results
        ]
        
        # Sort by score to identify patterns
        sorted_results = sorted(results, key=lambda r: r.score)
        worst_examples = [
            {
                'inputs': r.example.inputs,
                'expected': r.example.outputs,
                'predicted': r.prediction,
                'score': r.score
            }
            for r in sorted_results[:3]  # top 3 worst
        ]
        
        best_examples = [
            {
                'inputs': r.example.inputs,
                'expected': r.example.outputs,
                'predicted': r.prediction,
                'score': r.score
            }
            for r in sorted_results[-3:]  # top 3 best
        ]
        
        return {
            'failures': failures,
            'traces': traces,
            'worst_examples': worst_examples,
            'best_examples': best_examples,
            'avg_score': sum(r.score for r in results) / len(results),
            'min_score': min(r.score for r in results),
            'max_score': max(r.score for r in results),
        }
    
    async def _generate_candidates(
        self,
        params: dict,
        score: float,
        context: dict
    ) -> list[dict]:
        """Generate candidate parameter variants by calling propose_update."""
        candidates = []
        
        # For each PromptableParam, generate variants
        for key, value in params.items():
            if isinstance(value, PromptableParam):
                if self.verbose:
                    print(f"Generating {self.num_candidates} candidate(s) for '{key}'...")
                
                # Generate multiple candidates from this param
                for i in range(self.num_candidates):
                    new_params = copy.deepcopy(params)
                    
                    # Call propose_update to get new value
                    new_value = await value.propose_update(score, context)
                    
                    # Only add if actually different
                    if new_value != value.get_value():
                        new_params[key] = PromptableParam(
                            new_value,
                            mutator=value.mutator,
                            lm=value.lm,
                            threshold=value.threshold
                        )
                        candidates.append(new_params)
                        if self.verbose:
                            print(f"  ✓ Candidate {len(candidates)}: '{new_value[:60]}...'")
        
        if self.verbose and len(candidates) == 0:
            print("  ✗ No new candidates (all same as current)")
        
        return candidates

