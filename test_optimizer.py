"""Simple test of optimizer structure without requiring LLM calls."""

from typing import Annotated

from interface import Interface, In, Out
from blocks import Predictor
from pipeline import ChatPipeline
from parametric import PromptableParam
from optimizer import Example, PromptOptimizer
from extra.dummy import DummyLLM

def simple_metric(example: Example, prediction: dict) -> float:
    """Simple mock metric for testing."""
    # Just return a fixed score for testing structure
    return 0.5

def test_optimizer_structure():
    """Test that the optimizer runs without errors."""
    
    print("Testing optimizer structure...")
    
    # Define interface
    class TestInterface(Interface):
        """Test interface."""
        input_text: Annotated[str, In("Input")]
        output_text: Annotated[str, Out("Output")]
    
    # Create dummy LLM
    lm = DummyLLM(model="test")
    
    # Create predictor
    predictor = Predictor(TestInterface, pipeline=ChatPipeline(), lm=lm)
    
    # Create tiny trainset
    trainset = [
        Example(
            inputs={"input_text": "test1"},
            outputs={"output_text": "output1"}
        ),
        Example(
            inputs={"input_text": "test2"},
            outputs={"output_text": "output2"}
        ),
    ]
    
    # Initialize params
    params = predictor.init_params()
    params['instructions'] = PromptableParam(
        value="Process the input.",
        lm=lm,
        threshold=0.9
    )
    
    print("✓ Created predictor and params")
    
    # Create optimizer
    optimizer = PromptOptimizer(
        metric=simple_metric,
        num_candidates=1,
        max_steps=1,
        verbose=True
    )
    
    print("✓ Created optimizer")
    
    # Run optimization
    try:
        optimized_params = optimizer.compile(predictor, trainset)
        print("✓ Optimization completed")
        print(f"✓ Final params type: {type(optimized_params)}")
        print(f"✓ Has instructions: {'instructions' in optimized_params}")
        return True
    except Exception as e:
        print(f"✗ Optimization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_optimizer_structure()
    print("\n" + "="*60)
    if success:
        print("SUCCESS: Optimizer structure is working!")
        print("\nNext steps:")
        print("1. Run with real LLM to test prompt optimization")
        print("2. Use: python main.py (update API key first)")
    else:
        print("FAILED: See errors above")
    print("="*60)

