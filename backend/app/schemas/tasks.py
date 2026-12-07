from pydantic import BaseModel, Field

class TaskRequest(BaseModel):
    task: str = Field(min_length=1, max_length=10000)
    algorithm: str = Field(default='q_learning', pattern='^(q_learning|sarsa)$')
