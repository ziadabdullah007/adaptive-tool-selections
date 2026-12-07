from __future__ import annotations
from app.rl.policy import INTENTS, TOOLS, ACTIONS

FEATURES = ["task_intent", "csv_file_available", "document_available", "remaining_subtasks", "previous_tool", "verification_status", "attempt"]

def explain_with_shap(policy, state):
    """SHAP KernelExplainer over the policy's actual Q-value function for this decision."""
    import numpy as np
    import shap
    intent, has_csv, has_doc, remaining, previous, verification, attempt = state
    intent_map={v:i for i,v in enumerate(INTENTS)}; tool_map={"none":0, **{t:i+1 for i,t in enumerate(TOOLS)}}; ver_map={"pending":0,"verified":1,"failed":2,"uncertain":3}
    def encode(s): return [intent_map.get(s[0],5),s[1],s[2],s[3],tool_map.get(s[4],0),ver_map.get(s[5],0),s[6]]
    def decode(row):
        intent=INTENTS[max(0,min(5,int(round(row[0]))))]
        prev="none" if int(round(row[4]))==0 else TOOLS[max(0,min(4,int(round(row[4]))-1))]
        ver={0:"pending",1:"verified",2:"failed",3:"uncertain"}.get(int(round(row[5])),"pending")
        return policy.encode(intent,bool(round(row[1])),bool(round(row[2])),int(round(row[3])),prev,ver,int(round(row[6])))
    def predict(matrix): return np.asarray([policy.q[decode(row)] for row in matrix],dtype=float)
    x=np.asarray([encode(state)],dtype=float)
    # Background states are drawn from the learned policy's visited state distribution.
    keys=list(policy.q.keys())
    bg=np.asarray([encode(k) for k in keys[:min(12,len(keys))]],dtype=float) if keys else x
    explainer=shap.KernelExplainer(predict,bg)
    values=explainer.shap_values(x,nsamples=60)
    action_idx=ACTIONS.index(policy.act(state,explore=False))
    arr=values[action_idx] if isinstance(values,list) else np.asarray(values)[0,:,action_idx]
    return {"method":"SHAP KernelExplainer","explained_action":ACTIONS[action_idx],
            "feature_contributions":[{"feature":FEATURES[i],"shap_value":float(arr[i])} for i in range(len(FEATURES))],
            "base_value":float(np.asarray(explainer.expected_value).reshape(-1)[action_idx])}
