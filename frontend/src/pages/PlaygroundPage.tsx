import {useEffect,useState} from 'react'
import {CheckCircle2} from 'lucide-react'
import {runTask,checkHealth} from '../services/api'
import {Trace} from '../components/Trace'
import {Sidebar} from '../components/Sidebar'
import {TaskComposer} from '../components/TaskComposer'
import {AgentCards} from '../components/AgentCards'
import {SystemOverview} from '../components/SystemOverview'
import type {TaskResult} from '../types'
import {PlanPanel} from '../components/PlanPanel'

export default function PlaygroundPage(){
 const [task,setTask]=useState('');const [algorithm,setAlgorithm]=useState('q_learning');const [files,setFiles]=useState<File[]>([]);const [result,setResult]=useState<TaskResult|null>(null);const [loading,setLoading]=useState(false);const [error,setError]=useState('');const [apiOnline,setApiOnline]=useState(false)
 useEffect(()=>{checkHealth().then(setApiOnline).catch(()=>setApiOnline(false));const id=setInterval(()=>checkHealth().then(setApiOnline).catch(()=>setApiOnline(false)),10000);return()=>clearInterval(id)},[])
 const submit=async()=>{if(!task.trim())return;setLoading(true);setError('');setResult(null);try{setResult(await runTask(task,algorithm,files))}catch(e){setError(e instanceof Error?e.message:'Unexpected error')}finally{setLoading(false)}}
 return <div className="app-shell"><Sidebar apiOnline={apiOnline}/><main className="main" id="playground"><header className="topbar"><div><span className="breadcrumb">WORKSPACE <b>/</b> AGENT PLAYGROUND</span><h1>Adaptive Agent Playground</h1><p>Give the system a task. The RL agent decides which tool to use based on the evolving execution state.</p></div><div className="top-meta"><span className="status-pill neutral">3 AGENTS</span><span className="status-pill neutral">5 TOOLS</span></div></header><div className="content-grid"><section className="left-column"><TaskComposer task={task} setTask={setTask} algorithm={algorithm} setAlgorithm={setAlgorithm} files={files} setFiles={setFiles} loading={loading} onSubmit={submit} error={error}/><AgentCards/>{result&&<><div className="result-banner"><div className="result-icon"><CheckCircle2 size={20}/></div><div><b>{result.completed?'Task completed':'Task needs attention'}</b><p>{result.final_answer}</p></div></div><PlanPanel plan={result.plan}/><Trace result={result}/></>}</section><aside className="right-column"><SystemOverview/></aside></div><footer>ADAPTIVE TOOL SELECTION FOR INTELLIGENT AI AGENTS <span>ACADEMIC RESEARCH PROTOTYPE</span></footer></main></div>
}
