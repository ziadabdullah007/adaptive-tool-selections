from .base_tool import BaseTool
RECORDS={'A':12,'B':20,'C':8}
class Database(BaseTool):
    name='database'
    def compute(self,data):
        if data['operation']=='get': return RECORDS.get(data['key'])
        if data['operation']=='sum': return sum(RECORDS.values())
        if data['operation']=='count': return len(RECORDS)
        raise ValueError('Unknown operation')
