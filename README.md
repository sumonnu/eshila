# shila-xai

Probability-free conflict detection and Dual-Channel Banzhaf-XOR feature attribution for ensembles of black-box binary classifiers.

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/YOUR_USERNAME/shila-xai.git
```

Or locally from the repository root:

```bash
pip install .
```

## Quick Start

```python
from shila import SHILAExplainer

# Pass any number (K >= 2) of trained binary classifiers (CatBoost, XGBoost, SVM, etc.)
explainer = SHILAExplainer(
    models={
        "LogReg": m1.predict,
        "RandomForest": m2.predict,
        "SVM": m3.predict,
    },
    background_data=X_train,
    feature_names=feature_names,
    sampling_strategy="conditional_gaussian",  # or "interventional"
    n_bg_samples=32,
    tau_conf=0.0,
    random_state=42,
)

# Choose method explicitly: "exact" or "monte_carlo"
results = explainer.explain_dataset(
    X_test,
    method="monte_carlo",   # "exact" or "monte_carlo"
    n_coalitions=100,
    max_instances=20,
    top_k_validate=2,
)

explainer.plot_dashboard(results, save_path="shila_dashboard.png")
```
