"""Generate a reproducible synthetic HR attrition dataset for demo/testing.

This is NOT real employee data. Replace it with an authorized, de-identified
dataset before evaluating the model for any real-world use.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N = 1800

def main():
    rng = np.random.default_rng(SEED)
    age = rng.integers(21, 61, N)
    monthly_income = np.clip(rng.normal(6500 + (age - 21) * 115, 2200, N), 1800, 22000).round()
    years_at_company = np.minimum(rng.poisson(4, N), age - 18)
    years_in_current_role = np.minimum(years_at_company, rng.poisson(2.2, N))
    years_since_promotion = np.minimum(years_at_company, rng.poisson(2.8, N))
    job_level = np.clip((monthly_income / 4500).astype(int), 1, 5)
    job_satisfaction = rng.integers(1, 5, N)
    environment_satisfaction = rng.integers(1, 5, N)
    work_life_balance = rng.integers(1, 5, N)
    overtime = rng.choice(["Yes", "No"], N, p=[0.28, 0.72])
    business_travel = rng.choice(["Non-Travel", "Travel_Rarely", "Travel_Frequently"], N, p=[0.12, 0.68, 0.20])
    department = rng.choice(["Sales", "Research & Development", "Human Resources"], N, p=[0.30, 0.58, 0.12])
    job_role = rng.choice(
        ["Sales Executive", "Research Scientist", "Laboratory Technician",
         "Manufacturing Director", "Healthcare Representative", "Manager",
         "Sales Representative", "Research Director", "Human Resources"],
        N
    )
    distance = rng.integers(1, 30, N)
    training = rng.integers(0, 7, N)
    stock_option = rng.integers(0, 4, N)
    performance = rng.choice([2, 3, 4], N, p=[0.12, 0.72, 0.16])

    # Synthetic label with plausible associations, not a causal model.
    logit = (
        -1.9
        + 0.95 * (overtime == "Yes")
        + 0.55 * (business_travel == "Travel_Frequently")
        + 0.42 * (job_satisfaction == 1)
        + 0.35 * (environment_satisfaction == 1)
        + 0.30 * (work_life_balance == 1)
        + 0.38 * (years_since_promotion >= 4)
        + 0.28 * (years_in_current_role >= 5)
        + 0.20 * (distance >= 20)
        - 0.22 * (stock_option >= 2)
        - 0.20 * (monthly_income >= 9000)
        - 0.18 * (years_at_company >= 8)
    )
    probability = 1 / (1 + np.exp(-logit))
    attrition = rng.binomial(1, probability, N)

    df = pd.DataFrame({
        "Age": age,
        "Department": department,
        "JobRole": job_role,
        "MonthlyIncome": monthly_income.astype(int),
        "JobLevel": job_level,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_promotion,
        "JobSatisfaction": job_satisfaction,
        "EnvironmentSatisfaction": environment_satisfaction,
        "WorkLifeBalance": work_life_balance,
        "OverTime": overtime,
        "BusinessTravel": business_travel,
        "DistanceFromHome": distance,
        "TrainingTimesLastYear": training,
        "StockOptionLevel": stock_option,
        "PerformanceRating": performance,
        "Attrition": np.where(attrition == 1, "Yes", "No")
    })
    out = Path(__file__).parent / "data" / "employee_attrition.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Created {len(df)} synthetic records at {out}")

if __name__ == "__main__":
    main()
