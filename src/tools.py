import pandas as pd
from src.data_loader import load_employees, load_roles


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
    """Look up one employee by name and report any data problems."""
    df = load_employees()
    match = df[df["name"].str.lower() == name.strip().lower()]
    if match.empty:
        return {"status": "not_found", "message": f"No employee called '{name}'."}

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