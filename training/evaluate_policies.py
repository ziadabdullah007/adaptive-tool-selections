from __future__ import annotations
import csv, json, random, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from app.rl.policy import TabularRLPolicy, INTENTS
from app.rl.environment import ToolSelectionEnvironment
from app.evaluation.metrics import summarize_episode_results, paired_bootstrap_ci

def evaluate_on_fixed_scenarios(policy, scenarios, seed):
    env=ToolSelectionEnvironment(seed); rows=[]
    for intent,has_csv,has_doc,remaining in scenarios:
        rows.append(env.episode(policy,intent,has_csv,has_doc,remaining,train=False))
    return rows

def main():
    parser_seed=2026; rng=random.Random(parser_seed)
    scenarios=[]
    for _ in range(1000):
        intent=rng.choice(INTENTS)
        scenarios.append((intent,intent=='csv',intent=='document',rng.randint(1,3)))
    policies={name:TabularRLPolicy.load(ROOT/'artifacts/models'/f'{name}_policy.json') for name in ('q_learning','sarsa')}
    q_rows=evaluate_on_fixed_scenarios(policies['q_learning'],scenarios,seed=991)
    s_rows=evaluate_on_fixed_scenarios(policies['sarsa'],scenarios,seed=991)
    results={"q_learning":summarize_episode_results(q_rows),"sarsa":summarize_episode_results(s_rows),
             "evaluation_design":"1,000 paired held-out episodes in the synthetic environment; identical task scenarios and environment seed for both policies."}
    significance={"task_success_rate":paired_bootstrap_ci(q_rows,s_rows,'success'),
                  "average_cumulative_reward":paired_bootstrap_ci(q_rows,s_rows,'reward')}
    metrics=ROOT/'artifacts/metrics';metrics.mkdir(parents=True,exist_ok=True)
    (metrics/'algorithm_comparison.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    (metrics/'significance.json').write_text(json.dumps(significance,indent=2),encoding='utf-8')
    with (metrics/'algorithm_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['algorithm','episodes','task_success_rate','average_cumulative_reward','average_tool_calls']);writer.writeheader()
        for name,vals in results.items():
            if isinstance(vals,dict):writer.writerow({'algorithm':name,**vals})
    print(json.dumps({'results':results,'significance':significance},indent=2))
if __name__=='__main__':main()
