"""Example of using real LLM with AsyncChatPipeline."""

import asyncio
from typing import Annotated

from interface import Interface, In, Out
from llm import LLM
from blocks import Predictor
from pipeline import AsyncChatPipeline

class QAInterface(Interface):
    """Answer questions concisely."""
    question: Annotated[str, In("The question to answer")]
    answer: Annotated[str, Out("The answer to the question")]

async def main():
    # Initialize real LLM
    llm = LLM(
        model="openai/o4-mini",
        api_key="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",
        temperature=0.7,
        max_tokens=500
    )
    
    # Create predictor with async pipeline
    predictor = Predictor(
        QAInterface,
        pipeline=AsyncChatPipeline(),
        lm=llm
    )
    
    # Initialize params
    params = predictor.init_params()
    
    # Test basic usage
    print("Test 1: Basic question")
    print("-" * 50)
    outputs = await predictor.acall(params, question="What is the capital of France?")
    print(f"Question: What is the capital of France?")
    print(f"Answer: {outputs['answer']}")
    print()
    
    # Test with reasoning
    print("Test 2: Math question")
    print("-" * 50)
    outputs = await predictor.acall(params, question="Was 1995 30 years ago?")
    print(f"Question: Was 1995 30 years ago?")
    print(f"Answer: {outputs['answer']}")
    print()
    
    # Test with custom instructions
    print("Test 3: With custom instructions")
    print("-" * 50)
    # params['instructions'].set_value("Answer in a very concise way, using no more than 5 words.")
    outputs = await predictor.acall(params, question="What is the largest planet in our solar system?")
    print(f"Question: What is the largest planet in our solar system?")
    print(f"Answer: {outputs['answer']}")

if __name__ == "__main__":
    asyncio.run(main())

