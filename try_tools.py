from src.tools import get_employee, compare_skills_to_role
import pandas as pd
from src.data_loader import load_employees

df = load_employees()
print("First employee:", df.iloc[0]["name"])

first = df.iloc[0]["name"]
print(get_employee(first))
print(compare_skills_to_role(first, "Regional Supervisor"))

# The edge cases
bad_skills = df[df["skills"].isna()].iloc[0]["name"]
print(compare_skills_to_role(bad_skills, "Regional Supervisor"))