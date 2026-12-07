import time
from pathlib import Path
from pypdf import PdfReader
from docx import Document

def _read(path):
    p=Path(path); ext=p.suffix.lower()
    if ext=='.pdf': return '\n'.join(page.extract_text() or '' for page in PdfReader(str(p)).pages)
    if ext=='.docx': return '\n'.join(x.text for x in Document(str(p)).paragraphs)
    if ext in ('.txt','.md'): return p.read_text(encoding='utf-8',errors='replace')
    raise ValueError('Supported documents: PDF, DOCX, TXT, MD')
def answer_document(path: str, question: str):
    started=time.perf_counter(); text=_read(path); chunks=[x.strip() for x in text.splitlines() if x.strip()]
    terms={x.lower().strip('.,?!:;()[]{}') for x in question.split() if len(x)>2}
    ranked=sorted(((sum(t in line.lower() for t in terms),i,line) for i,line in enumerate(chunks)),reverse=True)[:5]
    passages=[{"section":i+1,"text":line,"overlap_score":score} for score,i,line in ranked if score>0]
    return {"tool":"document_qa","success":bool(text.strip()),"output":{"file":Path(path).name,"question":question,"retrieved_passages":passages,"answer_note":"Evidence passages are shown; configure an LLM if a generated answer is required."},"execution_time":time.perf_counter()-started,"execution_cost":0.0}
