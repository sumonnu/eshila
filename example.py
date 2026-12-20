from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from shila import SHILAExplainer

X, y = make_classification(n_samples=300, n_features=6, n_informative=4, random_state=42)
feature_names = [f"F{i}" for i in range(X.shape[1])]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

models = {
    "LogReg": LogisticRegression(random_state=42).fit(X_train, y_train).predict,
    "RandomForest": RandomForestClassifier(n_estimators=50, random_state=42).fit(X_train, y_train).predict,
    "SVM": SVC(kernel="rbf", random_state=42).fit(X_train, y_train).predict,
}

explainer = SHILAExplainer(
    models=models,
    background_data=X_train,
    feature_names=feature_names,
    sampling_strategy="conditional_gaussian",
    n_bg_samples=16,
    tau_conf=0.0,
    random_state=42,
)

# Explicitly choose "exact" or "monte_carlo"
results = explainer.explain_dataset(
    X_test,
    method="monte_carlo",
    n_coalitions=60,
    max_instances=20,
    top_k_validate=2,
)

print(f"Method used: {results['method_used']}")
print(f"Global Disagreement (D_bar_XOR): {results['global_d_xor']:.4f}")
print(f"Conflicted instances: {results['all_conflict_count']} / {len(X_test)}")
explainer.plot_dashboard(results, save_path="shila_dashboard.png")
