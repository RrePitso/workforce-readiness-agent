from src.data_loader import load_employees
from src.tools import recommend_training

shown = 0
for name in load_employees()["name"]:
    result = recommend_training(name, "Regional Supervisor")
    if result["status"] != "ok" or not result["plan"]:
        continue
    print(f"\n{name}: R{result['total_cost_zar']:.0f}, {result['total_duration_days']} days")
    for p in result["plan"]:
        print(f"   {p['course_code']} {p['course_name']} -> {p['reason']}")
    if result["unresolved_gaps"]:
        print("   unresolved:", result["unresolved_gaps"])
    if result["non_training_gaps"]:
        print("   not fixable by training:", result["non_training_gaps"])
    shown += 1
    if shown == 4:
        break