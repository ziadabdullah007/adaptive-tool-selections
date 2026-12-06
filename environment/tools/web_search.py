from .base_tool import BaseTool
WEB_FIXTURES={'capital of Egypt':'Cairo','largest planet':'Jupiter','water formula':'H2O','demo weather':'Sunny','demo exchange rate':50}
class WebSearch(BaseTool):
    name='web_search'
    def compute(self,data): return WEB_FIXTURES.get(data['query'])
