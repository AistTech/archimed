from typing import Any
from interface import Interface
from pipeline import AsyncChatPipeline, Pipeline, PipelineState
from llm import BaseLLM
from parametric import ListParam, Parametric, PromptableParam

class Predictor(Parametric):
    """LM prediction using composable pipeline."""

    def __init__(
        self,
        interface: type[Interface] | str,
        *,
        pipeline: Pipeline = None,
        lm: BaseLLM = None,
        **default_lm_kwargs
    ):
        if isinstance(interface, str): interface = Interface.from_string(interface)
        self.interface = interface
        if pipeline is None: pipeline = AsyncChatPipeline()
        self.pipeline = pipeline
        self.lm = lm
        self.default_lm_kwargs = default_lm_kwargs
    
    def init_params(self) -> dict[str, Any]:
        return {
            "demos": ListParam([], max_size=10),
            "instructions": PromptableParam(self.interface.instructions or ""),
        }
    
    def scall(self, params: dict, **inputs) -> dict[str, Any]:
        lm = self.lm
        if not lm: raise ValueError("No LM configured")
        state = PipelineState(interface=self.interface, params=params, inputs=inputs, lm=lm, lm_kwargs=self.default_lm_kwargs)
        return self.pipeline(state).outputs
    
    async def __call__(self, params: dict, **inputs) -> dict[str, Any]:
        """Async call for async LLMs."""
        lm = self.lm
        if not lm: raise ValueError("No LM configured")
        state = PipelineState(interface=self.interface, params=params, inputs=inputs, lm=lm, lm_kwargs=self.default_lm_kwargs)
        final_state = await self.pipeline.acall(state)
        return final_state.outputs