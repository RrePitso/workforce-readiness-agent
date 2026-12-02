from src.policy_search import build_index, search_policies

print("Indexed pieces:", build_index())

questions = [
    "How long must someone be in their current role before promotion?",
    "Who can see an employee's review scores?",
    "Can an employee move to another department?",
]
for q in questions:
    print("\nQUESTION:", q)
    for r in search_policies(q):
        print(f"  [{r['source']}] {r['text'][:150]}")