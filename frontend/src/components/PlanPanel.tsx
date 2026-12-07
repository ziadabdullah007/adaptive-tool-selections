import type {ExecutionPlan} from '../types'
export function PlanPanel({plan}:{plan:ExecutionPlan}){
 return <section className="panel plan-panel">
  <div className="section-heading"><div><span className="eyebrow">LLM PLANNER OUTPUT</span><h2>Execution plan</h2></div><span className="status-pill neutral">{plan.subtasks?.length ?? 0} SUBTASKS</span></div>
  <p className="plan-goal">{plan.goal}</p>
  <div className="plan-list">{(plan.subtasks||[]).map((item,index)=><article className="plan-item" key={item.id||index}>
   <span className="plan-number">{String(index+1).padStart(2,'0')}</span><div><b>{item.goal}</b><div className="plan-meta"><span>Intent: {item.intent}</span>{item.depends_on?.length ? <span>Depends on: {item.depends_on.join(', ')}</span> : null}</div>
   {item.completion_criteria?.length ? <ul>{item.completion_criteria.map((criterion,i)=><li key={i}>{criterion}</li>)}</ul> : null}</div>
  </article>)}</div>
  <p className="plan-note">The Planner creates goals only. The RL policy independently selects each tool.</p>
 </section>
}
