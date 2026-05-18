"""
model.py — AcadPredict: AI-Powered Academic Performance Predictor
Run this FIRST to generate cleaned_student_data.xlsx which dashboard.py reads.

Usage:
    python model.py
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, r2_score, mean_absolute_error
)
import matplotlib
matplotlib.use('Agg')          # ← non-interactive backend; safe in all environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load and Clean Data
# ─────────────────────────────────────────────────────────────────────────────
def load_and_clean(file_path: str) -> pd.DataFrame:
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Could not find '{file_path}'.\n"
            "Please make sure the Excel file is in the same directory as model.py."
        )

    df = pd.read_excel(file_path)

    # ── Column rename ──
    new_columns = [
        'Sl_No', 'Reg_No', 'Student_Name', 'SGPA', 'CGPA',
        'Major1_FA', 'Major1_SA', 'Major1_Total', 'Major1_Grade',
        'Core1_FA', 'Core1_SA', 'Core1_Total', 'Core1_Grade',
        'Core2_FA', 'Core2_SA', 'Core2_Total', 'Core2_Grade',
        'Attendance_Pct'
    ]
    if len(df.columns) != len(new_columns):
        raise ValueError(
            f"Expected {len(new_columns)} columns, found {len(df.columns)}. "
            "Check that the Excel file hasn't changed structure."
        )
    df.columns = new_columns

    # Drop the merged-header row (row 0 in the raw file)
    df = df.drop(index=0).dropna(subset=['Student_Name']).reset_index(drop=True)

    # ── Numeric coercion ──
    numeric_cols = [
        'SGPA', 'CGPA',
        'Major1_FA', 'Major1_SA', 'Major1_Total',
        'Core1_FA',  'Core1_SA',  'Core1_Total',
        'Core2_FA',  'Core2_SA',  'Core2_Total',
        'Attendance_Pct'
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    for col in ['Major1_Grade', 'Core1_Grade', 'Core2_Grade']:
        df[col] = df[col].fillna('W').astype(str)

    # ── Target labels ──
    def classify(cgpa: float) -> str:
        if   cgpa >= 9.0: return 'Excellent'
        elif cgpa >= 8.0: return 'Good'
        elif cgpa >= 6.0: return 'Average'
        else:             return 'At Risk'

    df['Actual_Class'] = df['CGPA'].apply(classify)

    # ── Remedial flag ──
    def get_remedials(row) -> str:
        subs = []
        if row['Major1_Total'] < 40: subs.append("Major 1")
        if row['Core1_Total']  < 40: subs.append("Core 1")
        if row['Core2_Total']  < 40: subs.append("Core 2")
        return ", ".join(subs) if subs else "None"

    df['Remedial_Alert'] = df.apply(get_remedials, axis=1)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Load data
# ─────────────────────────────────────────────────────────────────────────────
FILE_NAME  = 'Students_data_with_attendance.xlsx'
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))   # same folder as this script

df = load_and_clean(FILE_NAME)
print(f"\n✅ Loaded {len(df)} student records.")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Features & stratified split
# ─────────────────────────────────────────────────────────────────────────────
FEATURES = ['SGPA', 'Major1_FA', 'Major1_SA', 'Core1_FA', 'Core1_SA',
            'Core2_FA', 'Core2_SA', 'Attendance_Pct']
X = df[FEATURES]
y = df['Actual_Class']

# Check we have enough samples per class for stratification
min_class_size = y.value_counts().min()
n_splits       = min(5, min_class_size)     # guard against tiny classes

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Random Forest Classifier — train on TRAIN split only
# ─────────────────────────────────────────────────────────────────────────────
clf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

y_pred     = clf.predict(X_test)        # ← evaluate on held-out test set
y_pred_all = clf.predict(X)             # ← for saving predictions to the Excel

df['Predicted_Class'] = y_pred_all

CLASS_LABELS = ['At Risk', 'Average', 'Good', 'Excellent']

accuracy  = accuracy_score(y_test,  y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall    = recall_score(y_test,    y_pred, average='weighted', zero_division=0)
f1        = f1_score(y_test,        y_pred, average='weighted', zero_division=0)

print("\n" + "=" * 60)
print("   RANDOM FOREST CLASSIFIER — EVALUATION METRICS")
print("=" * 60)
print(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"  Precision : {precision:.4f}  (weighted avg)")
print(f"  Recall    : {recall:.4f}  (weighted avg)")
print(f"  F1 Score  : {f1:.4f}  (weighted avg)")
print("=" * 60)
print("\nDetailed Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=CLASS_LABELS, zero_division=0))

# ─────────────────────────────────────────────────────────────────────────────
# 5. K-Fold Cross Validation
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print(f"   {n_splits}-FOLD CROSS VALIDATION (Random Forest)")
print("=" * 60)
kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf, X, y, cv=kf, scoring='accuracy')

print(f"  CV Accuracy per fold : {[f'{s:.4f}' for s in cv_scores]}")
print(f"  Mean CV Accuracy     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Algorithm Comparison: RF vs Decision Tree vs KNN
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("   ALGORITHM COMPARISON")
print("=" * 60)

algorithms = {
    'Random Forest': RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'KNN (k=5)':     KNeighborsClassifier(n_neighbors=5),
}

comparison_results = {}
for name, model in algorithms.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cv   = cross_val_score(model, X, y, cv=kf, scoring='accuracy')
    comparison_results[name] = {
        'Accuracy':  round(accuracy_score(y_test, pred), 4),
        'Precision': round(precision_score(y_test, pred, average='weighted', zero_division=0), 4),
        'Recall':    round(recall_score(y_test, pred, average='weighted', zero_division=0), 4),
        'F1 Score':  round(f1_score(y_test, pred, average='weighted', zero_division=0), 4),
        'CV Mean':   round(cv.mean(), 4),
        'CV Std':    round(cv.std(), 4),
    }

comp_df = pd.DataFrame(comparison_results).T
print(comp_df.to_string())
print("=" * 60)
best_algo = comp_df['Accuracy'].idxmax()
print(f"\n✅ Best algorithm: {best_algo}  (Accuracy: {comp_df['Accuracy'].max():.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Confusion Matrix — save image
# ─────────────────────────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS,
            linewidths=0.5, linecolor='gray', ax=ax)
ax.set_title(
    f'Random Forest — Confusion Matrix\n'
    f'Accuracy: {accuracy*100:.2f}%  |  Precision: {precision:.2f}  |  '
    f'Recall: {recall:.2f}  |  F1: {f1:.2f}',
    fontsize=11, pad=14
)
ax.set_xlabel('Predicted Label', fontsize=11)
ax.set_ylabel('True Label', fontsize=11)
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"\nConfusion matrix saved → {cm_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Algorithm Comparison Chart
# ─────────────────────────────────────────────────────────────────────────────
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle('Algorithm Comparison — Random Forest vs Decision Tree vs KNN',
             fontsize=14, fontweight='bold', y=1.02)

colors = ['#2196F3', '#4CAF50', '#FF9800']
for i, metric in enumerate(metrics_to_plot):
    vals = [comparison_results[alg][metric] for alg in comparison_results]
    bars = axes[i].bar(list(comparison_results.keys()), vals, color=colors,
                       edgecolor='white', linewidth=0.5)
    axes[i].set_title(metric, fontsize=12, fontweight='bold')
    axes[i].set_ylim(0, 1.15)
    axes[i].set_xticklabels(list(comparison_results.keys()), rotation=15, ha='right', fontsize=9)
    for bar, val in zip(bars, vals):
        axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    axes[i].grid(axis='y', alpha=0.3)
    axes[i].spines['top'].set_visible(False)
    axes[i].spines['right'].set_visible(False)

plt.tight_layout()
comp_path = os.path.join(OUTPUT_DIR, 'algorithm_comparison.png')
plt.savefig(comp_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Algorithm comparison chart saved → {comp_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. Random Forest Regressor — CGPA prediction
# ─────────────────────────────────────────────────────────────────────────────
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, df['CGPA'], test_size=0.2, random_state=42
)

reg = RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
reg.fit(X_train_r, y_train_r)
y_pred_r = reg.predict(X_test_r)

mse  = mean_squared_error(y_test_r, y_pred_r)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test_r, y_pred_r)
r2   = r2_score(y_test_r, y_pred_r)

print("\n" + "=" * 60)
print("   RANDOM FOREST REGRESSOR — GPA PREDICTION METRICS")
print("=" * 60)
print(f"  Mean Absolute Error  (MAE)  : {mae:.4f}")
print(f"  Mean Squared Error   (MSE)  : {mse:.4f}")
print(f"  Root Mean Sq. Error  (RMSE) : {rmse:.4f}")
print(f"  R² Score (Explained Var)    : {r2:.4f}  ({r2*100:.2f}%)")
print("=" * 60)

df['Predicted_GPA'] = np.round(reg.predict(X), 2)

# ─────────────────────────────────────────────────────────────────────────────
# 10. Feature Importance Plot
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_LABELS = {
    'SGPA': 'Last Sem SGPA', 'Major1_FA': 'Major FA', 'Major1_SA': 'Major SA',
    'Core1_FA': 'Core1 FA', 'Core1_SA': 'Core1 SA',
    'Core2_FA': 'Core2 FA', 'Core2_SA': 'Core2 SA', 'Attendance_Pct': 'Attendance %'
}
imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values()
imp.index = [FEATURE_LABELS[f] for f in imp.index]

fig, ax = plt.subplots(figsize=(9, 5))
colors_imp = ['#f44336' if v == imp.max() else '#2196F3' for v in imp.values]
bars = ax.barh(imp.index, imp.values, color=colors_imp, edgecolor='white')
for bar, val in zip(bars, imp.values):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', fontsize=10)
ax.set_xlabel('Importance Score', fontsize=11)
ax.set_title('Random Forest — Feature Importance', fontsize=13, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
fi_path = os.path.join(OUTPUT_DIR, 'feature_importance.png')
plt.savefig(fi_path, dpi=150)
plt.close()
print(f"Feature importance chart saved → {fi_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 11. Correlation Heatmap
# ─────────────────────────────────────────────────────────────────────────────
CORR_COLS = ['SGPA', 'Major1_FA', 'Major1_SA', 'Core1_FA', 'Core1_SA',
             'Core2_FA', 'Core2_SA', 'Attendance_Pct', 'CGPA']
CORR_LABELS = ['Last Sem SGPA', 'Major FA', 'Major SA',
               'Core1 FA', 'Core1 SA', 'Core2 FA', 'Core2 SA',
               'Attendance %', 'CGPA']

corr_df = df[CORR_COLS].copy()
corr_df.columns = CORR_LABELS
corr_matrix = corr_df.corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask)] = True   # upper triangle masked

sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt='.2f',
    cmap='RdYlGn', center=0, vmin=-1, vmax=1,
    linewidths=0.5, linecolor='#e0e0e0',
    annot_kws={'size': 9}, ax=ax,
    square=True, cbar_kws={'shrink': 0.8}
)
ax.set_title('Feature Correlation Heatmap\n(Spearman — lower triangle)',
             fontsize=13, fontweight='bold', pad=14)
ax.tick_params(axis='x', rotation=30, labelsize=9)
ax.tick_params(axis='y', rotation=0,  labelsize=9)
plt.tight_layout()
corr_path = os.path.join(OUTPUT_DIR, 'correlation_heatmap.png')
plt.savefig(corr_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Correlation heatmap saved → {corr_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 12. Save cleaned Excel (used by dashboard.py)
# ─────────────────────────────────────────────────────────────────────────────
df.index = np.arange(1, len(df) + 1)
df['Sl_No'] = df.index
output_excel = os.path.join(OUTPUT_DIR, 'cleaned_student_data.xlsx')
df.to_excel(output_excel, index_label='Index')
print(f"\n✅ Cleaned data saved → {output_excel}")

# ─────────────────────────────────────────────────────────────────────────────
# 13. Summary report
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("   PROJECT SUMMARY")
print("=" * 60)
print(f"  Total students        : {len(df)}")
print(f"  Excellent  (CGPA≥9)  : {(df['Predicted_Class']=='Excellent').sum()}")
print(f"  Good       (8≤CGPA<9): {(df['Predicted_Class']=='Good').sum()}")
print(f"  Average    (6≤CGPA<8): {(df['Predicted_Class']=='Average').sum()}")
print(f"  At Risk    (CGPA<6)  : {(df['Predicted_Class']=='At Risk').sum()}")
print(f"  Need Remedial         : {(df['Remedial_Alert'] != 'None').sum()}")
print(f"  Below 75% Attendance  : {(df['Attendance_Pct'] < 75).sum()}")
print(f"\n  RF Classifier Accuracy   : {accuracy*100:.2f}%")
print(f"  RF CV Mean Accuracy      : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
print(f"  RF Regressor R² Score    : {r2:.4f}")
print(f"  Best Comparison Algo     : {best_algo}")
print("=" * 60)
print("\n🚀 Run dashboard.py with:  streamlit run dashboard.py\n")
