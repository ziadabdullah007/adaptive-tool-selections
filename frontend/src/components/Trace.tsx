import type {TaskResult} from '../types'
import {CheckCircle2, XCircle, CircleHelp, ChevronRight, BrainCircuit, ShieldCheck} from 'lucide-react'
export function Trace({result}:{result:TaskResult}){
 if(!result)return null
 return <section className="panel trace-panel"><div className="section-heading"><div><span className="eyebrow">EXECUTION TRACE</span><h2>Agent decisions</h2></div><span className={`status-pill ${result.completed?'success':'warning'}`}>{result.completed?'Completed':'Incomplete'}</span></div>
 <div className="timeline">{result.execution_trace.map((step)=><article className="trace-step" key={step.step}><div className="step-index">{String(step.step).padStart(2,'0')}</div><div className="step-body"><div className="step-top"><strong>{step.selected_tool.replaceAll('_',' ')}</strong><span className={`verify ${step.verification.status.toLowerCase()}`}>{step.verification.status==='VERIFIED'?<CheckCircle2 size={14}/>:step.verification.status==='FAILED'?<XCircle size={14}/>:<CircleHelp size={14}/>} {step.verification.status}</span></div><p>{step.subtask.goal}</p><div className="output-preview">{JSON.stringify(step.tool_result.output ?? step.tool_result.error ?? {},null,2)}</div><details><summary><BrainCircuit size={14}/> Decision explanation</summary><pre>{JSON.stringify(step.decision_explanation,null,2)}</pre></details><details><summary><ShieldCheck size={14}/> Verification evidence</summary><pre>{JSON.stringify(step.verification_explanation,null,2)}</pre></details></div><ChevronRight className="step-chevron" size={16}/></article>)}</div>
 </section>
}
