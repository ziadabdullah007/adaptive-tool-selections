import {useEffect,useState} from 'react'
import {CheckCircle2} from 'lucide-react'
import {runTask,checkHealth} from '../services/api'
import {Trace} from '../components/Trace'
import {Sidebar, type WorkspaceView} from '../components/Sidebar'
import {TaskComposer} from '../components/TaskComposer'
import {AgentCards} from '../components/AgentCards'
import {SystemOverview} from '../components/SystemOverview'
import type {TaskResult} from '../types'
import {PlanPanel} from '../components/PlanPanel'
import {AnalyticsDashboard} from '../components/AnalyticsDashboard'

export default function PlaygroundPage(){
 const [task,setTask]=useState('');const [algorithm,setAlgorithm]=useState('q_learning');const [files,setFiles]=useState<File[]>([]);const [result,setResult]=useState<TaskResult|null>(null);const [loading,setLoading]=useState(false);const [error,setError]=useState('');const [apiOnline,setApiOnline]=useState(false);const [activeView,setActiveView]=useState<WorkspaceView>('playground')
 useEffect(()=>{checkHealth().then(setApiOnline).catch(()=>setApiOnline(false));const id=setInterval(()=>checkHealth().then(setApiOnline).catch(()=>setApiOnline(false)),10000);return()=>clearInterval(id)},[])
 const submit=async()=>{if(!task.trim())return;setLoading(true);setError('');setResult(null);try{setResult(await runTask(task,algorithm,files))}catch(e){setError(e instanceof Error?e.message:'Unexpected error')}finally{setLoading(false)}}
 return <div className="app-shell"><Sidebar apiOnline={apiOnline} activeView={activeView} onNavigate={setActiveView}/><main className="main" id={activeView}><header className="topbar"><div><span className="breadcrumb">WORKSPACE <b>/</b> {activeView.toUpperCase()}</span><h1>{activeView==='playground'?'Adaptive Agent Playground':activeView==='evaluation'?'Evaluation Dashboard':activeView==='xai'?'SHAP Explainability Dashboard':'Rule-Based Audit Dashboard'}</h1><p>{activeView==='playground'?'Give the system a task. The RL agent decides which tool to use based on the evolving execution state.':activeView==='evaluation'?'Quantitative evaluation of Q-Learning and SARSA on held-out simulation episodes.':activeView==='xai'?'Inspect SHAP attributions for actual RL decisions made during the latest task.':'Inspect rule-based verification evidence from the latest task execution.'}</p></div><div className="top-meta"><span className="status-pill neutral">3 AGENTS</span><span className="status-pill neutral">5 TOOLS</span></div></header>{activeView==='playground'?<div className="content-grid"><section className="left-column"><TaskComposer task={task} setTask={setTask} algorithm={algorithm} setAlgorithm={setAlgorithm} files={files} setFiles={setFiles} loading={loading} onSubmit={submit} error={error}/><AgentCards/>{result&&<><div className="result-banner"><div className="result-icon"><CheckCircle2 size={20}/></div><div><b>{result.completed?'Task completed':'Task needs attention'}</b><p>{result.final_answer}</p></div></div><PlanPanel plan={result.plan}/><Trace result={result}/></>}</section><aside className="right-column"><SystemOverview/></aside></div>:<AnalyticsDashboard result={result} view={activeView}/> }<footer>ADAPTIVE TOOL SELECTION FOR INTELLIGENT AI AGENTS <span>ACADEMIC RESEARCH PROTOTYPE</span></footer></main></div>
}
