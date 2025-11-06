from llm import BaseLLM


class DummyLLM(BaseLLM):
    """Dummy LLM for testing that returns properly formatted responses."""
    
    model_type = "dummy"
    
    def _create_mock_response(self, prompt=None, messages=None, **kwargs):
        """Create a mock response that matches expected structure."""
        from types import SimpleNamespace
        
        # Create a minimal mock response structure
        choice = SimpleNamespace(
            message=SimpleNamespace(content="[[ ## answer ## ]]\nDummy response\n\n[[ ## completed ## ]]"),
            text="[[ ## answer ## ]]\nDummy response\n\n[[ ## completed ## ]]"
        )
        
        # Usage as a dict-like object that can be converted to dict
        usage = type('Usage', (), {
            'prompt_tokens': 0, 
            'completion_tokens': 0, 
            'total_tokens': 0,
            '__iter__': lambda self: iter(['prompt_tokens', 'completion_tokens', 'total_tokens']),
            '__getitem__': lambda self, key: getattr(self, key)
        })()
        
        response = SimpleNamespace(
            choices=[choice],
            model=self.model,
            usage=usage
        )
        
        return response
    
    def sforward(self, prompt=None, messages=None, **kwargs):
        return self._create_mock_response(prompt, messages, **kwargs)
    
    async def forward(self, prompt=None, messages=None, **kwargs):
        return self._create_mock_response(prompt, messages, **kwargs)

    def _process_completion(self, response, merged_kwargs):
        return response
    
    def _extract_citations(self, choice):
        return None
