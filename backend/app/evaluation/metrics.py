from __future__ import annotations
import random

def summarize_episode_results(rows):
    n=max(1,len(rows))
    return {"episodes":len(rows),"task_success_rate":sum(bool(x['success']) for x in rows)/n,
            "average_cumulative_reward":sum(float(x['reward']) for x in rows)/n,
            "average_tool_calls":sum(int(x['calls']) for x in rows)/n}

def paired_bootstrap_ci(left, right, field, samples=2000, seed=42):
    """95% paired bootstrap CI for mean(left - right); positive favors left."""
    if len(left)!=len(right) or not left: raise ValueError('Paired samples must have equal non-zero length')
    diffs=[float(a[field])-float(b[field]) for a,b in zip(left,right)]
    rng=random.Random(seed); means=[]; n=len(diffs)
    for _ in range(samples): means.append(sum(diffs[rng.randrange(n)] for _ in range(n))/n)
    means.sort(); lo=means[int(.025*samples)]; hi=means[min(samples-1,int(.975*samples))]
    observed=sum(diffs)/n
    return {"metric":field,"mean_difference_q_learning_minus_sarsa":observed,"ci_95":[lo,hi],
            "interpretation":"Q-Learning higher" if lo>0 else "SARSA higher" if hi<0 else "No clear difference at 95% bootstrap interval"}
