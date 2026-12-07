def explain_planner(plan: dict) -> dict:
    return {"method":"Rule-Based Explanation","agent":"Planner Agent",
            "reasoning":"The request was decomposed into goal-oriented subtasks. No tool was assigned by the Planner.",
            "subtasks":[{"goal":s['goal'],"intent":s['intent']} for s in plan.get('subtasks',[])]}

def explain_verification(report: dict) -> dict:
    passed=[k for k,v in report.get('checks',{}).items() if v]
    failed=[k for k,v in report.get('checks',{}).items() if not v]
    return {"method":"Rule-Based Explanation","agent":"Verification Agent","status":report.get('status'),
            "passed_checks":passed,"failed_checks":failed,"reason":report.get('reason')}
