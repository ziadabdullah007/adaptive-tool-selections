import time,requests
from app.core.config import TAVILY_API_KEY

def search_web(query: str):
    started=time.perf_counter(); key=TAVILY_API_KEY
    if not key: raise RuntimeError('Web Search requires TAVILY_API_KEY in backend/.env or environment')
    r=requests.post('https://api.tavily.com/search',json={"api_key":key,"query":query,"max_results":5,"search_depth":"basic"},timeout=45); r.raise_for_status()
    results=[{"title":x.get('title'),"url":x.get('url'),"content":x.get('content','')[:1200]} for x in r.json().get('results',[])]
    return {"tool":"web_search","success":bool(results),"output":results,"execution_time":time.perf_counter()-started,"execution_cost":0.0}
