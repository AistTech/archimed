from typing import Annotated
import asyncio

from interface import Interface, In, Out
from blocks import Predictor
from pipeline import AsyncChatPipeline
from parametric import PromptableParam, ListParam
from optimizer import Example, PromptOptimizer
from llm import LLM

# llm judge interface
class AnswerJudge(Interface):
    """Evaluate the quality of an answer to a question."""
    question: Annotated[str, In("The question that was asked")]
    expected_answer: Annotated[str, In("The correct/expected answer")]
    actual_answer: Annotated[str, In("The answer provided by the system")]
    score: Annotated[float, Out("Quality score from 0.0 (completely wrong) to 1.0 (perfect). Give 1.0 only for concise, direct answers that exactly match the expected answer. Give 0.5-0.8 for correct but verbose answers. Give 0.0-0.3 for wrong or incomplete answers.")]
    reasoning: Annotated[str, Out("Brief explanation of the score")]

# create global judge (will be initialized in main)
judge_predictor = None

async def llm_judge_metric(example: Example, prediction: dict) -> float:
    """Use LLM to judge answer quality."""
    if judge_predictor is None:
        return 0.0
        
    try:
        # call the judge
        judge_result = await judge_predictor(
            judge_predictor.init_params(),
            question=example.inputs['question'],
            expected_answer=example.outputs['answer'],
            actual_answer=prediction.get('answer', '')
        )
        
        # extract score
        score = judge_result.get('score', 0.0)
        # ensure it's a float between 0 and 1
        score = max(0.0, min(1.0, float(score)))
        return score
    except Exception as e:
        print(f"Judge error: {e}")
        return 0.0

async def main():
    """optimize a QA system using LLM-as-judge evaluation."""
    
    global judge_predictor
    
    # define interface
    class QA(Interface):
        """Answer questions concisely and accurately."""
        question: Annotated[str, In("Question to answer")]
        answer: Annotated[str, Out("Brief, direct answer")]
    
    # create LLM (you'll need to set your API key)
    lm = LLM(
        model="openai/gpt-4o-mini", 
        api_key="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",
        temperature=0.0,
        max_tokens=200
    )
    
    # create judge (same LLM, different temperature for more consistent grading)
    judge_lm = LLM(
        model="openai/gpt-4o-mini",
        api_key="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",
        temperature=0.1,
        max_tokens=150
    )
    
    # initialize judge
    judge_predictor = Predictor(AnswerJudge, pipeline=AsyncChatPipeline(), lm=judge_lm)
    
    # Create predictor
    predictor = Predictor(QA, pipeline=AsyncChatPipeline(), lm=lm)
    
    # create trainset with HARDER questions where verbosity matters
    trainset = [
        Example(
            inputs={"question": "What is the capital of France?"},
            outputs={"answer": "Paris"}
        ),
        Example(
            inputs={"question": "Who wrote Romeo and Juliet?"},
            outputs={"answer": "William Shakespeare"}
        ),
        Example(
            inputs={"question": "What is the chemical symbol for gold?"},
            outputs={"answer": "Au"}
        ),
        Example(
            inputs={"question": "What year did World War 2 end?"},
            outputs={"answer": "1945"}
        ),
        Example(
            inputs={"question": "What is the largest planet in our solar system?"},
            outputs={"answer": "Jupiter"}
        ),
        Example(
            inputs={"question": "What is the speed of light in vacuum (in km/s)?"},
            outputs={"answer": "299,792 km/s"}
        ),
        Example(
            inputs={"question": "Who painted the Mona Lisa?"},
            outputs={"answer": "Leonardo da Vinci"}
        ),
        Example(
            inputs={"question": "What is the boiling point of water at sea level in Celsius?"},
            outputs={"answer": "100°C"}
        ),
    ]
    
    # initialize params with a poor/verbose instruction
    params = predictor.init_params()
    
    # Make the instructions optimizable with an LLM mutator
    params['instructions'] = PromptableParam(
        value="Please answer the question that is asked.",  # Deliberately vague
        lm=lm,
        threshold=0.85  # lower threshold so it will try to optimize
    )
    
    print("=" * 60)
    print("BEFORE OPTIMIZATION")
    print("=" * 60)
    print(f"Initial instructions: {params['instructions'].get_value()}")
    print()
    
    # test on a few examples before optimization
    total_score_before = 0
    for i, ex in enumerate(trainset[:3]):
        result = await predictor(params, **ex.inputs)
        score = await llm_judge_metric(ex, result)
        total_score_before += score
        print(f"Example {i+1}: {ex.inputs['question']}")
        print(f"  Expected: {ex.outputs['answer']}")
        print(f"  Got: {result['answer']}")
        print(f"  Score: {score:.2f}")
        print()
    
    avg_before_preview = total_score_before / 3
    print(f"Preview score (first 3): {avg_before_preview:.2f}\n")
    
    # create optimizer with LLM judge
    optimizer = PromptOptimizer(
        metric=llm_judge_metric,
        num_candidates=2,
        max_steps=4,
        failure_threshold=0.8,  # Anything below 0.8 is a "failure"
        min_improvement=0.03,
        verbose=True
    )
    
    print("=" * 60)
    print("OPTIMIZING")
    print("=" * 60)
    
    # Optimize!
    optimized_params = await optimizer.compile(predictor, trainset)
    
    print("\n" + "=" * 60)
    print("AFTER OPTIMIZATION")
    print("=" * 60)
    print(f"Optimized instructions: {optimized_params['instructions'].get_value()}")
    print()
    
    # Test on all examples after optimization
    total_before = 0
    total_after = 0
    
    print("Detailed comparison:")
    for i, ex in enumerate(trainset):
        result_before = await predictor(params, **ex.inputs)
        result_after = await predictor(optimized_params, **ex.inputs)
        
        score_before = await llm_judge_metric(ex, result_before)
        score_after = await llm_judge_metric(ex, result_after)
        
        total_before += score_before
        total_after += score_after
        
        improvement = "✓" if score_after > score_before else ("=" if score_after == score_before else "✗")
        
        print(f"\n{improvement} Example {i+1}: {ex.inputs['question']}")
        print(f"  Expected: {ex.outputs['answer']}")
        print(f"  Before: {result_before['answer'][:60]}... (score: {score_before:.2f})")
        print(f"  After:  {result_after['answer'][:60]}... (score: {score_after:.2f})")
    
    avg_before = total_before / len(trainset)
    avg_after = total_after / len(trainset)
    improvement = avg_after - avg_before
    
    print("\n" + "=" * 60)
    print(f"Average score before: {avg_before:.3f}")
    print(f"Average score after:  {avg_after:.3f}")
    print(f"Improvement: {improvement:+.3f} ({improvement/avg_before*100:+.1f}%)")
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(main())
