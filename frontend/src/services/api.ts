import type {TaskResult} from '../types'
const API_URL=import.meta.env.VITE_API_URL || 'http://localhost:8000'
export async function runTask(task:string,algorithm:string,files:File[]):Promise<TaskResult>{
  const body=new FormData(); body.append('task',task); body.append('algorithm',algorithm); files.forEach(file=>body.append('files',file))
  const response=await fetch(`${API_URL}/api/tasks/run`,{method:'POST',body})
  if(!response.ok){const payload=await response.json().catch(()=>({detail:'Request failed'}));throw new Error(payload.detail||'Request failed')}
  return response.json()
}
export async function checkHealth(){const r=await fetch(`${API_URL}/health`);return r.ok}

export type EvaluationDashboardData = {
  comparison: {
    experiment?: string
    seed?: number
    training_episodes?: number
    evaluation_episodes?: number
    algorithms: Record<string, Record<string, number>>
  }
  training_history: Record<string, Array<Record<string, number | boolean>>>
}
export async function getEvaluationDashboard(): Promise<EvaluationDashboardData> {
  const response = await fetch(`${API_URL}/api/analytics/evaluation`)
  if (!response.ok) {
    const payload = await response.json().catch(() => ({detail:'Could not load evaluation metrics'}))
    throw new Error(payload.detail || 'Could not load evaluation metrics')
  }
  return response.json()
}
