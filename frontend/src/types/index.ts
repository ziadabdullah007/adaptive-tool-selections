export type Verification = {status:string; reason:string; checks:Record<string,boolean>}
export type TraceStep = {step:number|string; subtask:{goal:string;intent:string}; selected_tool:string; tool_result:Record<string,any>; verification:Verification; decision_explanation:Record<string,any>; verification_explanation:Record<string,any>}
export type ExecutionPlan = {goal:string; subtasks:Array<{id:string;goal:string;intent:string;depends_on?:string[];completion_criteria?:string[]}>; completion_criteria?:string[]; planning_model?:string}
export type TaskResult = {task_id:string; algorithm:string; plan:ExecutionPlan; planner_explanation:Record<string,any>; completed:boolean; final_answer:string; execution_trace:TraceStep[]; summary:Record<string,number>}
