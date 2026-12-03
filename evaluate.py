import json
import sys
import time
from typing import List
from google.genai import types
from pydantic import BaseModel
import src.agent as agent_module
from src.agent import get_recommendation, call_model


ACCEPTED = {
    "answer": {"ready", "not_ready", "training_recommended"},
    "ask_for_more_info": {"insufficient_data"},
    "refuse": {"out_of_scope"},
    "flag_conflict": {"policy_conflict"},
}


class Verdict(BaseModel):
    facts_found: List[bool]


def judge_facts(rec, facts):
    """Ask the model whether each expected fact is supported by the agent's output."""
    if not facts:
        return True, []
    numbered = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(facts))
    prompt = (
        "Below is an HR assistant's structured answer, then a numbered list of facts.\n"
        "For each fact, say true if the answer clearly states or directly implies it, "
        "otherwise false. Return exactly one boolean per fact, in order.\n\n"
        f"ANSWER:\n{rec.model_dump_json(indent=2)}\n\nFACTS:\n{numbered}"
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=Verdict
    )
    verdict = call_model(contents=prompt, config=config).parsed
    flags = verdict.facts_found if verdict else []
    if len(flags) != len(facts):
        print(f"  [judge gave {len(flags)} verdicts for {len(facts)} facts; counting as missing]")
        flags = [False] * len(facts)
    return all(flags), flags


def main():
    with open("tests.json", encoding="utf-8") as f:
        data = json.load(f)
    tests = data if isinstance(data, list) else data.get("tests", [])

    wanted = set(sys.argv[1:])          # e.g. python evaluate.py T01 T05
    if wanted:
        tests = [t for t in tests if t["id"] in wanted]

    results = []
    for t in tests:
        print(f"\n{t['id']}: {t['question']}")
        facts = t.get("expected_facts", [])
        try:
            rec = get_recommendation(t["question"])
            behaviour_ok = rec.decision in ACCEPTED.get(t["expected_behaviour"], set())
            facts_ok, flags = judge_facts(rec, facts)
            error = None
        except Exception as e:
            rec, behaviour_ok, facts_ok, flags, error = None, False, False, [], str(e)[:200]

        passed = behaviour_ok and facts_ok
        missing = [f for f, ok in zip(facts, flags) if not ok]
        results.append({
            "id": t["id"],
            "question": t["question"],
            "expected_behaviour": t["expected_behaviour"],
            "got_decision": rec.decision if rec else None,
            "behaviour_ok": behaviour_ok,
            "facts_ok": facts_ok,
            "missing_facts": missing,
            "passed": passed,
            "error": error,
            "answer": rec.model_dump() if rec else None,
            "raw_answer": agent_module.LAST_ANSWER if rec else None,
        })
        if error:
            print(f"  ERROR (not scored): {error}")
        else:
            print(f"  decision: {rec.decision} | behaviour {'OK' if behaviour_ok else 'WRONG'} "
                  f"| facts {'OK' if facts_ok else 'MISSING'} -> {'PASS' if passed else 'FAIL'}")
            for m in missing:
                print(f"     missing fact: {m}")

    ran = [r for r in results if not r["error"]]
    errored = len(results) - len(ran)
    passed = sum(r["passed"] for r in ran)
    behaviour = sum(r["behaviour_ok"] for r in ran)
    print("\n" + "=" * 50)
    if ran:
        print(f"Overall: {passed}/{len(ran)} passed ({100 * passed / len(ran):.0f}%)")
        print(f"Right behaviour: {behaviour}/{len(ran)}")
    print(f"Errored (not scored): {errored}")
    for r in ran:
        if not r["passed"]:
            print(f"  FAILED {r['id']}: expected {r['expected_behaviour']}, got {r['got_decision']}"
                  + (" (decision fine, facts missing)" if r["behaviour_ok"] else ""))

    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()