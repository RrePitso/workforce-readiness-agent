import pandas as pd
from src.data_loader import load_employees, load_roles, load_courses


def parse_skills(skills_str):
    """Turn 'people_management:3;stock_control:4' into {'people_management': 3, ...}"""
    if pd.isna(skills_str) or str(skills_str).strip() == "":
        return {}
    result = {}
    for item in str(skills_str).split(";"):
        name, level = item.split(":")
        result[name.strip()] = int(level)
    return result


def get_employee(name: str) -> dict:
    """Look up one employee by full or partial name and report any data problems."""
    df = load_employees()
    needle = name.strip().lower()

    match = df[df["name"].str.lower() == needle]
    if match.empty:
        match = df[df["name"].str.lower().str.contains(needle, regex=False)]
    if match.empty:
        return {"status": "not_found", "message": f"No employee called '{name}'."}
    if len(match) > 1:
        return {
            "status": "ambiguous",
            "message": "More than one employee matches. Ask which one.",
            "candidates": list(match["name"]),
        }

    row = match.iloc[0]
    issues = []
    skills = parse_skills(row["skills"])
    if not skills:
        issues.append("skills data is missing")
    if pd.isna(row["last_review_score"]):
        issues.append("review score is missing")
    if row["years_in_current_role"] > row["years_experience"]:
        issues.append("years in current role is greater than total experience (data error)")

    return {
        "status": "ok",
        "employee_id": row["employee_id"],
        "name": row["name"],
        "job_title": row["job_title"],
        "department": row["department"],
        "years_experience": int(row["years_experience"]),
        "years_in_current_role": int(row["years_in_current_role"]),
        "skills": skills,
        "last_review_score": None if pd.isna(row["last_review_score"]) else float(row["last_review_score"]),
        "training_completed": str(row["training_completed"]).split(";"),
        "data_issues": issues,
    }


def compare_skills_to_role(name: str, role: str) -> dict:
    """Compare an employee's skills to a role's requirements and list the gaps."""
    emp = get_employee(name)
    if emp["status"] != "ok":
        return emp

    roles = load_roles()
    match = roles[roles["role"].str.lower() == role.strip().lower()]
    if match.empty:
        return {"status": "role_not_found", "message": f"No role called '{role}'."}
    req = match.iloc[0]

    # Don't guess when the data is unreliable.
    if emp["data_issues"]:
        return {
            "status": "insufficient_data",
            "employee": emp["name"],
            "role": req["role"],
            "data_issues": emp["data_issues"],
            "message": "Cannot assess reliably. Ask HR to fix the data first.",
        }

    required = parse_skills(req["required_skills"])
    gaps = []
    for skill, min_level in required.items():
        current = emp["skills"].get(skill, 0)
        if current < min_level:
            gaps.append({"skill": skill, "has": current, "needs": min_level})

    meets_experience = emp["years_experience"] >= req["min_years_experience"]
    meets_review = emp["last_review_score"] >= req["min_review_score"]

    return {
        "status": "ok",
        "employee": emp["name"],
        "role": req["role"],
        "skill_gaps": gaps,
        "meets_experience": bool(meets_experience),
        "meets_review_score": bool(meets_review),
        "meets_all_requirements": bool(not gaps and meets_experience and meets_review),
    }

def list_roles() -> dict:
    """List every role that exists, with its requirements."""
    roles = load_roles()
    return {
        "roles": [
            {
                "role": r["role"],
                "required_skills": parse_skills(r["required_skills"]),
                "min_years_experience": int(r["min_years_experience"]),
                "min_review_score": float(r["min_review_score"]),
            }
            for _, r in roles.iterrows()
        ]
    }


def find_eligible_roles(name: str) -> dict:
    """Check one employee against every role and report which they qualify for."""
    emp = get_employee(name)
    if emp["status"] != "ok":
        return emp
    if emp["data_issues"]:
        return {
            "status": "insufficient_data",
            "employee": emp["name"],
            "data_issues": emp["data_issues"],
            "message": "Cannot assess reliably. Ask HR to fix the data first.",
        }

    results = []
    for _, r in load_roles().iterrows():
        if r["role"].strip().lower() == str(emp["job_title"]).strip().lower():
            continue  # skip the role they already hold
        check = compare_skills_to_role(emp["name"], r["role"])
        results.append({
            "role": r["role"],
            "meets_all_requirements": check["meets_all_requirements"],
            "skill_gaps": check["skill_gaps"],
            "meets_experience": check["meets_experience"],
            "meets_review_score": check["meets_review_score"],
        })
    return {
        "status": "ok",
        "employee": emp["name"],
        "current_title": emp["job_title"],
        "current_department": emp["department"],
        "years_in_current_role": emp["years_in_current_role"],
        "note": "This checks skills, experience and review score only. "
                "Policy rules (time in role, internal mobility) are NOT checked here.",
        "roles": results,
    }

def recommend_training(name: str, target_role: str) -> dict:
    """Recommend catalogue courses that close an employee's skill gaps for a target role."""
    check = compare_skills_to_role(name, target_role)
    if check["status"] != "ok":
        return check

    emp = get_employee(name)
    completed = set(emp["training_completed"])
    courses = load_courses()

    plan, unresolved, planned = [], [], set()

    for gap in check["skill_gaps"]:
        options = courses[courses["skill_trained"] == gap["skill"]]
        if options.empty:
            unresolved.append({"skill": gap["skill"], "reason": "no course in the catalogue"})
            continue

        enough = options[options["level_gained"] >= gap["needs"]].sort_values("cost_zar")
        if enough.empty:
            chosen = options.sort_values("level_gained", ascending=False).iloc[0]
            partial = True
        else:
            chosen = enough.iloc[0]
            partial = False

        if chosen["course_code"] in completed:
            unresolved.append({
                "skill": gap["skill"],
                "reason": f"{chosen['course_code']} is already completed but the skill level "
                          "is still below the requirement; check the skills record",
            })
            continue

        # Walk back through prerequisites the employee has not completed yet.
        chain, current, depth = [], chosen, 0
        while current is not None and depth < 5:
            code = current["course_code"]
            if code in completed or code in planned:
                break
            chain.append(current)
            prereq = current["prerequisite_code"]
            if pd.isna(prereq) or str(prereq).strip() == "":
                break
            prereq = str(prereq).strip()
            if prereq in completed or prereq in planned:
                break
            found = courses[courses["course_code"] == prereq]
            current = found.iloc[0] if not found.empty else None
            depth += 1

        for course in reversed(chain):          # prerequisites first
            is_main = course["course_code"] == chosen["course_code"]
            plan.append({
                "course_code": course["course_code"],
                "course_name": course["course_name"],
                "skill": course["skill_trained"],
                "level_gained": int(course["level_gained"]),
                "duration_days": int(course["duration_days"]),
                "cost_zar": float(course["cost_zar"]),
                "reason": (f"closes gap in {gap['skill']} (has {gap['has']}, needs {gap['needs']})"
                           + (" - only partly, the best available course is below the required level"
                              if is_main and partial else "")
                           if is_main else f"prerequisite for {chosen['course_code']}"),
            })
            planned.add(course["course_code"])

    non_training = []
    if not check["meets_experience"]:
        non_training.append("does not meet the minimum years of experience (training cannot fix this)")
    if not check["meets_review_score"]:
        non_training.append("review score is below the minimum (training cannot fix this)")

    return {
        "status": "ok",
        "employee": emp["name"],
        "target_role": check["role"],
        "plan": plan,
        "total_cost_zar": sum(p["cost_zar"] for p in plan),
        "total_duration_days": sum(p["duration_days"] for p in plan),
        "unresolved_gaps": unresolved,
        "non_training_gaps": non_training,
        "note": "Budget limits and approval thresholds are NOT checked here; "
                "check training_policy.txt.",
    }