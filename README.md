# Credit Risk Probability Model

## Credit Scoring Business Understanding

### 1. Basel II and Model Interpretability

The Basel II Accord emphasizes accurate risk measurement, transparency, and regulatory compliance. Because credit decisions affect financial institutions and customers, models must be interpretable and well documented. An interpretable model allows risk managers and regulators to understand how predictions are made, validate model behavior, and ensure fairness and consistency in lending decisions.

### 2. Need for a Proxy Target Variable

The dataset does not contain a direct default label indicating whether customers failed to repay loans. Therefore, a proxy variable must be created using observable customer behavior. In this project, customer engagement patterns such as Recency, Frequency, and Monetary value will be used to identify potentially high-risk customers.

The main risk of proxy-based prediction is that the proxy may not perfectly represent actual default behavior. This can introduce bias, misclassification, and reduced predictive accuracy.

### 3. Interpretable vs High-Performance Models

Logistic Regression combined with Weight of Evidence (WoE) is highly interpretable and suitable for regulatory environments because every prediction can be explained.

Gradient Boosting models often provide better predictive performance but are more difficult to explain and audit.

The trade-off is between transparency and predictive accuracy. Financial institutions often prefer models that balance both regulatory compliance and predictive power.

