import pandas as pd

CATEGORICAL = ["project_type", "industry", "methodology", "complexity", "priority"]
NUMERIC = [
    "team_size", "team_avg_experience_years", "planned_budget_uah", "planned_duration_months",
    "planned_effort_hours", "resource_utilization_pct", "requirements_volatility_pct",
    "dependency_count", "vendor_count", "risk_register_count", "risk_mitigation_maturity_1_5",
    "stakeholder_engagement_1_5", "expected_change_requests", "expected_team_turnover_pct",
    "legacy_integration_required", "data_quality_maturity_1_5", "security_requirements_level_1_5",
    "governance_maturity_1_5",
]
MATURITY = ["risk_mitigation_maturity_1_5", "stakeholder_engagement_1_5",
            "data_quality_maturity_1_5", "governance_maturity_1_5"]
ADDED = ["budget_per_member", "effort_per_member", "budget_per_month",
         "risk_per_member", "maturity_avg"]
FEATURE_COLUMNS = CATEGORICAL + NUMERIC


def add_features(df):
    """Adds ratios that describe a project's scale and planning, such as budget per team member."""
    out = df.copy()
    team = out["team_size"].astype(float).clip(lower=1)
    months = out["planned_duration_months"].astype(float).clip(lower=1)
    out["budget_per_member"] = out["planned_budget_uah"].astype(float) / team
    out["effort_per_member"] = out["planned_effort_hours"].astype(float) / team
    out["budget_per_month"] = out["planned_budget_uah"].astype(float) / months
    out["risk_per_member"] = out["risk_register_count"].astype(float) / team
    out["maturity_avg"] = out[MATURITY].astype(float).mean(axis=1)
    return out