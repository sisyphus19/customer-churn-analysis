def assign_risk_segment(prob):
    """
    Assign a churn risk segment based on predicted probability.
    """

    if prob < 0.2:
        return "Low"

    elif prob < 0.5:
        return "Moderate"

    elif prob < 0.8:
        return "High"

    else:
        return "Critical"


RISK_STRATEGY = {
    "Low": "Loyalty programs",
    "Moderate": "Engagement emails",
    "High": "Discount offers",
    "Critical": "Personal retention calls",
}


__all__ = ["assign_risk_segment", "RISK_STRATEGY"]