import pandas as pd

def load_employees():
    return pd.read_csv("data/employees.csv")

def load_roles():
    return pd.read_csv("data/roles.csv")

def load_courses():
    return pd.read_csv("data/training_catalogue.csv")

if __name__ == "__main__":
    emp = load_employees()
    print(emp.shape)
    print(emp.head())
    print("Missing values per column:")
    print(emp.isna().sum())