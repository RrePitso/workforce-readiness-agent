from src.agent import run_agent

questions = [
    "Is Thandiwe Mokoena ready to be a Regional Supervisor?",
    "Is Elize Joubert ready to be a Regional Supervisor?",
    "How long must someone be in their role before promotion?",
]
for q in questions:
    print("\nQUESTION:", q)
    print(run_agent(q))