from .base_tool import BaseTool
KNOWLEDGE={'capital of Egypt':'Cairo','largest planet':'Jupiter','water formula':'H2O'}
class Retriever(BaseTool):
    name='retriever'
    def compute(self,data): return KNOWLEDGE.get(data['query'])
