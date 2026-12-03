import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.tree import export_text
from sklearn.tree import plot_tree
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score

SEED = 42
print('Ready. scikit-learn version:', sklearn.__version__)

df = pd.DataFrame({
    'Age': [22, 35, 45, 28, 50],
    'Income': ['Low', 'High', 'Medium', 'Low', 'High'],
    'Buys': [0, 1, 1, 0, 1]
})
print(df.to_string(index=False))
print('\nClass counts:')
print(df['Buys'].value_counts().sort_index())
assert df['Buys'].sum() == 3 and len(df) == 5

def gini(labels):
    labels = pd.Series(labels)
    if labels.empty:
        raise ValueError('Cannot calculate Gini for an empty node')
    proportions = labels.value_counts(normalize=True)
    return float(1 - (proportions ** 2).sum())
parent_gini = gini(df['Buys'])
second_example = gini([1, 1, 1, 1, 0])
print('Parent Gini:', round(parent_gini, 2))
print('4 Yes and 1 No Gini:', round(second_example, 2))
assert np.isclose(parent_gini, 0.48)
assert np.isclose(second_example, 0.32)
returned_gini = gini([1, 1, 1, 1, 0])
if not np.isclose(returned_gini, 0.32):
    raise AssertionError(f'Expected Gini 0.32, got {returned_gini}')

left = df.loc[df['Age'] <= 30, 'Buys']
right = df.loc[df['Age'] > 30, 'Buys']
weighted_impurity = (
    len(left) / len(df) * gini(left)
    + len(right) / len(df) * gini(right)
)
reduction = parent_gini - weighted_impurity
print('Left labels:', left.tolist(), 'Gini:', gini(left))
print('Right labels:', right.tolist(), 'Gini:', gini(right))
print('Weighted child impurity:', weighted_impurity)
print('Reduction in Gini impurity:', round(reduction, 2))
assert np.isclose(weighted_impurity, 0)
assert np.isclose(reduction, 0.48)

def split_gain(frame, feature, threshold, target='Buys'):
    left_labels = frame.loc[frame[feature] <= threshold, target]
    right_labels = frame.loc[frame[feature] > threshold, target]
    if left_labels.empty or right_labels.empty:
        return np.nan
    child_impurity = (
        len(left_labels) / len(frame) * gini(left_labels)
        + len(right_labels) / len(frame) * gini(right_labels)
    )
    return gini(frame[target]) - child_impurity

for threshold in [25, 30, 40]:
    print(f'Age ≤ {threshold}: reduction = {split_gain(df, "Age", threshold):.3f}')
assert np.isclose(split_gain(df, 'Age', 30), 0.48)

X_small = df[['Age']]
y_small = df['Buys']
model = DecisionTreeClassifier(criterion='gini', max_depth=1, random_state=SEED)
model.fit(X_small, y_small)
print('Training accuracy:', model.score(X_small, y_small))
print('Tree depth:', model.get_depth())
print('Number of leaves:', model.get_n_leaves())
print(export_text(model, feature_names=['Age']))
print('Root threshold:', model.tree_.threshold[0])
assert np.isclose(model.tree_.threshold[0], 31.5)
new_customers = pd.DataFrame({'Age': [26, 30, 32, 48]})
new_customers['Predicted_Buys'] = model.predict(new_customers[['Age']])
probabilities = model.predict_proba(new_customers[['Age']])
new_customers['P_Buys_1'] = probabilities[:, list(model.classes_).index(1)]
print(new_customers.to_string(index=False))
fig, ax = plt.subplots(figsize=(10, 5))
plot_tree(model, feature_names=['Age'], class_names=['No', 'Yes'],
          filled=True, rounded=True, fontsize=11, ax=ax)
ax.set_title('Decision tree fitted to the five-customer dataset')
plt.tight_layout()
plt.show()
X_encoded = pd.get_dummies(df[['Age', 'Income']], columns=['Income'], dtype=int)
print('Encoded features:', X_encoded.columns.tolist())
print(X_encoded.to_string(index=False))
model_encoded = DecisionTreeClassifier(max_depth=2, random_state=SEED)
model_encoded.fit(X_encoded, y_small)
print('\nRules for the encoded dataset:')
print(export_text(model_encoded, feature_names=list(X_encoded.columns)))
data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=y
)
print('Features:', X.shape[1])
print('Total records:', len(X))
print('Training records:', len(X_train))
print('Test records:', len(X_test))
print('Labels:', dict(enumerate(data.target_names)))
depth_results = []
for depth in [2, 4, None]:
    clf = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
    clf.fit(X_train, y_train)
    depth_results.append({
        'max_depth': str(depth),
        'training_accuracy': clf.score(X_train, y_train),
        'illustrative_test_accuracy': clf.score(X_test, y_test),
        'leaves': clf.get_n_leaves()
    })
print(pd.DataFrame(depth_results).round(3).to_string(index=False))
baseline_tree = DecisionTreeClassifier(max_depth=3, random_state=SEED)
baseline_tree.fit(X_train, y_train)
preliminary_predictions = baseline_tree.predict(X_test)
print(classification_report(y_test, preliminary_predictions,
                            target_names=data.target_names, zero_division=0))
ConfusionMatrixDisplay.from_predictions(
    y_test, preliminary_predictions, display_labels=data.target_names,
    cmap='Blues', values_format='d'
)
plt.title('Confusion matrix for illustrative depth-3 tree')
plt.tight_layout()
plt.show()
leaf_results = []
for leaf in [1, 5, 15, 30]:
    clf = DecisionTreeClassifier(min_samples_leaf=leaf, random_state=SEED)
    clf.fit(X_train, y_train)
    leaf_results.append({
        'min_samples_leaf': leaf,
        'leaves': clf.get_n_leaves(),
        'training_accuracy': clf.score(X_train, y_train)
    })
print(pd.DataFrame(leaf_results).round(3).to_string(index=False))
base = DecisionTreeClassifier(random_state=SEED)
path = base.cost_complexity_pruning_path(X_train, y_train)
alphas = np.unique(path.ccp_alphas)
print('Number of candidate alpha values:', len(alphas))
print('First values:', np.round(alphas[:10], 6))
print('Largest value:', round(float(alphas[-1]), 6))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_results = []
for alpha in alphas:
    candidate = DecisionTreeClassifier(ccp_alpha=float(alpha), random_state=SEED)
    scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring='accuracy')
    cv_results.append({
        'alpha': float(alpha),
        'mean_cv_accuracy': scores.mean(),
        'std_cv_accuracy': scores.std()
    })
cv_table = pd.DataFrame(cv_results)
max_score = cv_table['mean_cv_accuracy'].max()
best_row = cv_table[np.isclose(cv_table['mean_cv_accuracy'], max_score)].iloc[-1]
best_alpha = float(best_row['alpha'])
print('Selected alpha:', round(best_alpha, 7))
print('Best mean cross-validation accuracy:', round(float(max_score), 4))
print(cv_table.sort_values('mean_cv_accuracy', ascending=False).head(6).round(5).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(cv_table['alpha'], cv_table['mean_cv_accuracy'], marker='o')
ax.set_xlabel('Cost-complexity pruning alpha')
ax.set_ylabel('Mean training-fold validation accuracy')
ax.set_title('Selecting pruning strength without test-set tuning')
plt.tight_layout()
plt.show()
final_tree = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=SEED)
final_tree.fit(X_train, y_train)
print('Selected alpha:', round(best_alpha, 7))
print('Depth:', final_tree.get_depth())
print('Leaves:', final_tree.get_n_leaves())
print('Training accuracy:', round(final_tree.score(X_train, y_train), 4))
print('Held-out test accuracy:', round(final_tree.score(X_test, y_test), 4))
unpruned = DecisionTreeClassifier(random_state=SEED).fit(X_train, y_train)
print('Unpruned leaves:', unpruned.get_n_leaves())
print('Unpruned held-out test accuracy (illustrative):',
      round(unpruned.score(X_test, y_test), 4))
X_reg = np.array([1, 2, 3, 4]).reshape(-1, 1)
y_reg = np.array([100, 120, 200, 220])
reg = DecisionTreeRegressor(max_depth=1, random_state=SEED)
reg.fit(X_reg, y_reg)
print('Predictions:', reg.predict(X_reg).tolist())
print('Split threshold:', reg.tree_.threshold[0])
assert np.allclose(reg.predict(X_reg), [110, 110, 210, 210])
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(X_reg.ravel(), y_reg, label='Observed targets')
xx = np.linspace(0.8, 4.2, 200).reshape(-1, 1)
ax.plot(xx.ravel(), reg.predict(xx), label='Tree prediction')
ax.set_xlabel('Input feature')
ax.set_ylabel('Numerical target')
ax.set_title('Regression tree with one split')
ax.legend()
plt.tight_layout()
plt.show()
comparison_rows = []
for depth in [2, 4, None]:
    fold_acc, fold_leaves = [], []
    for train_idx, val_idx in cv.split(X_train, y_train):
        candidate = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
        candidate.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        fold_acc.append(candidate.score(X_train.iloc[val_idx], y_train.iloc[val_idx]))
        fold_leaves.append(candidate.get_n_leaves())
    comparison_rows.append({
        'max_depth': str(depth),
        'mean_validation_accuracy': np.mean(fold_acc),
        'sd_validation_accuracy': np.std(fold_acc),
        'mean_leaf_count': np.mean(fold_leaves)
    })
comparison = pd.DataFrame(comparison_rows)
print(comparison.round(3).to_string(index=False))