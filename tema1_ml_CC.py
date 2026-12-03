"""
Tema 1 - Introducere in Machine Learning
Moise Ioan-Vlad | 331CC
Clasificare: vacation | Regresie: salary
"""

# 0. IMPORTS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

import os

# toate fisierele generate (grafice, predictii) se salveaza langa script
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
FIGURES_PATH = os.path.join(SCRIPT_DIR, 'figures')
os.makedirs(FIGURES_PATH, exist_ok=True)

# 1. CITIRE DATE
df_train = pd.read_csv('/mnt/e/IA laborator/tema1/Tema1-CC/CC_education_economy_train.csv')
df_test  = pd.read_csv('/mnt/e/IA laborator/tema1/Tema1-CC/CC_education_economy_test.csv')

print("Train shape:", df_train.shape)
print("Test  shape:", df_test.shape)
print("\nColoane:", list(df_train.columns))

TARGET_CLF = 'vacation'
TARGET_REG = 'salary'

print("\nPrimele 3 randuri din train:")
print(df_train.head(3).to_string())

# 3.1 EDA
print("\n--- 3.1 EXPLORATORY DATA ANALYSIS ---")

# definim separat coloanele numerice si categoriale ca sa nu le amestecam pe parcurs
NUM_COLS = ['experience_years', 'skills_count', 'certifications',
            'salary', 'total_days_worked', 'aggregated_score']
CAT_COLS = ['job_title', 'education_level', 'industry', 'company_size',
            'location', 'remote_work', 'skill_bracket', 'vacation']

# statistici de baza pentru atributele numerice - count, medie, std, percentile etc.
print("\nStatistici atribute numerice (setul de antrenare):")
stats_num = df_train[NUM_COLS].describe().T
stats_num.columns = ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']
print(stats_num.to_string())

# salvam tabelul ca imagine pentru raport
fig, ax = plt.subplots(figsize=(14, 3))
ax.axis('off')
tbl = ax.table(cellText=np.round(stats_num.values, 2).tolist(),
               rowLabels=stats_num.index.tolist(),
               colLabels=stats_num.columns.tolist(),
               cellLoc='center', loc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1.2, 1.4)
plt.title('Tab. 1 - Statistici atribute numerice', fontsize=11, pad=15)
plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}/tab1_statistici_numerice.png', dpi=150, bbox_inches='tight')
plt.close()

# boxplot-uri ca sa vedem vizual distributia si eventualii outlieri pentru fiecare atribut numeric
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for i, col in enumerate(NUM_COLS):
    ax = axes[i // 3][i % 3]
    df_train[col].plot.box(ax=ax, vert=True)
    ax.set_title(col, fontsize=10)
    ax.tick_params(axis='x', labelbottom=False)
plt.suptitle('Fig. 1 - Boxplot-uri atribute numerice (train)', fontsize=12)
plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}/fig1_boxplots_numerice.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Salvat] Fig 1 - Boxplot-uri atribute numerice")

# pentru atributele categoriale ne intereseaza cate valori unice are fiecare
print("\nStatistici atribute categoriale:")
cat_stats = []
for col in CAT_COLS:
    non_null   = df_train[col].notna().sum()
    unique_vals = df_train[col].nunique()
    cat_stats.append({'Atribut': col, 'Count (non-null)': non_null, 'Valori unice': unique_vals})
df_cat_stats = pd.DataFrame(cat_stats)
print(df_cat_stats.to_string(index=False))

# histograme pentru 3 atribute categoriale - vrem sa vedem daca distributia e uniforma sau nu
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for i, col in enumerate(['education_level', 'company_size', 'skill_bracket']):
    vc = df_train[col].value_counts()
    vc.plot.bar(ax=axes[i], color='steelblue', width=0.6)
    axes[i].set_title(f'Distributia: {col}', fontsize=10)
    axes[i].set_xlabel('')
    axes[i].tick_params(axis='x', rotation=30)
plt.suptitle('Fig. 2 - Distributia atributelor categoriale (train)', fontsize=12)
plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}/fig2_histograme_categoriale.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Salvat] Fig 2 - Histograme atribute categoriale")

# analiza echilibrului de clase pentru targetul de clasificare
# daca o clasa domina, metricile macro de tip F1 sunt mai relevante decat accuracy
fig, ax = plt.subplots(figsize=(7, 4))
vc = df_train[TARGET_CLF].value_counts()
vc.plot.bar(ax=ax, color=['#E74C3C', '#F39C12', '#2ECC71', '#3498DB'], width=0.6)
for p in ax.patches:
    ax.annotate(str(int(p.get_height())), (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center', va='bottom', fontsize=10)
ax.set_title('Fig. 3 - Distributia claselor target: vacation (train)', fontsize=12)
ax.set_xlabel('Clasa')
ax.set_ylabel('Numar exemple')
ax.tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}/fig3_class_balance.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Salvat] Fig 3 - Echilibru clase")
print("\nDistributia claselor vacation:")
print(vc)
print(f"\nClasa majoritara: {vc.index[0]} ({vc.iloc[0]/vc.sum()*100:.1f}%)")
print("Observatie: Dataset dezechilibrat - No Vacation domina cu ~54%, deci vom prioritiza F1 macro")

# heatmap Pearson ca sa vedem daca exista atribute numerice puternic corelate intre ele
# doua atribute corelate aproape perfect sunt redundante - nu are sens sa le folosim pe amandoua
fig, ax = plt.subplots(figsize=(8, 6))
corr_matrix = df_train[NUM_COLS].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, ax=ax, mask=mask)
ax.set_title('Fig. 4 - Matricea de corelatie Pearson (atribute numerice)', fontsize=12)
plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}/fig4_corr_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Salvat] Fig 4 - Heatmap corelatie Pearson")

# corelatie atribute numerice vs targetul de clasificare
le_vac = LabelEncoder()
y_clf_num = le_vac.fit_transform(df_train[TARGET_CLF])
print("\nCorelatie atribute numerice vs vacation (label encoded):")
corr_clf = df_train[NUM_COLS].corrwith(pd.Series(y_clf_num, name='vacation'))
print(corr_clf.sort_values(key=abs, ascending=False))

# corelatie atribute numerice vs salary
print("\nCorelatie atribute numerice vs salary:")
corr_reg = df_train[NUM_COLS].corrwith(df_train[TARGET_REG])
print(corr_reg.sort_values(key=abs, ascending=False))

# boxplot salary grupat pe variabile categoriale - ne arata daca tipul companiei sau
# nivelul de educatie influenteaza salariul, ceea ce ar fi util pentru regresie
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

company_order = df_train.groupby('company_size')['salary'].median().sort_values().index.tolist()
groups = [df_train[df_train['company_size'] == c]['salary'].dropna().values for c in company_order]
axes[0].boxplot(groups, labels=company_order)
axes[0].set_title('Fig. 5a - Salary vs company_size', fontsize=10)
axes[0].set_xlabel('company_size')
axes[0].tick_params(axis='x', rotation=20)

educ_order = df_train.groupby('education_level')['salary'].median().sort_values().index.tolist()
groups_edu = [df_train[df_train['education_level'] == c]['salary'].dropna().values for c in educ_order]
axes[1].boxplot(groups_edu, labels=educ_order)
axes[1].set_title('Fig. 5b - Salary vs education_level', fontsize=10)
axes[1].tick_params(axis='x', rotation=25)
plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}/fig5_salary_vs_cat.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Salvat] Fig 5 - Salary vs atribute categoriale")

# testul chi-patrat ne spune daca doua atribute categoriale sunt corelate sau independente
# ipoteza nula: sunt independente; daca p < 0.05 respingem ipoteza nula
print("\nChi-patrat: skill_bracket vs vacation")
ct = pd.crosstab(df_train['skill_bracket'], df_train['vacation'])
chi2, p, dof, _ = chi2_contingency(ct)
print(f"Chi2={chi2:.2f}, p={p:.4f}, dof={dof}")
print("=> Atributele sunt corelate (p<0.05)" if p < 0.05 else "=> Atributele sunt independente")

print("\nChi-patrat: company_size vs vacation")
ct2 = pd.crosstab(df_train['company_size'], df_train['vacation'])
chi2_2, p2, dof2, _ = chi2_contingency(ct2)
print(f"Chi2={chi2_2:.2f}, p={p2:.4f}, dof={dof2}")
print("=> Corelate" if p2 < 0.05 else "=> Independente")

# 3.2 PREPROCESARE DATE
print("\n--- 3.2 PREPROCESARE DATE ---")

# verificam ce coloane au valori lipsa
print("\nValori lipsa per coloana:")
print(df_train.isnull().sum()[df_train.isnull().sum() > 0])
print("\nJustificare imputare: remote_work are ~30% valori lipsa.")
print("Folosim mode (valoarea cea mai frecventa) deoarece e atribut categorial - media nu are sens.")

# identificam outlierii prin metoda IQR - tot ce e sub Q1-1.5*IQR sau peste Q3+1.5*IQR e suspect
print("\nDetectie outlieri prin IQR:")
def find_outliers_iqr(series, q1=0.25, q3=0.75):
    Q1 = series.quantile(q1)
    Q3 = series.quantile(q3)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return lower, upper

for col in ['experience_years', 'certifications', 'aggregated_score']:
    lo, hi = find_outliers_iqr(df_train[col])
    n_out = ((df_train[col] < lo) | (df_train[col] > hi)).sum()
    print(f"  {col}: [{lo:.1f}, {hi:.1f}], outlieri: {n_out}")

# vizualizam efectul clipping-ului IQR pe salary - vrem sa vedem ca outlieri extremi dispar
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df_train['salary'].plot.box(ax=axes[0])
axes[0].set_title('salary (original)', fontsize=10)

lo_sal, hi_sal = find_outliers_iqr(df_train['salary'])
salary_clean = df_train['salary'].clip(lower=lo_sal, upper=hi_sal)
salary_clean.plot.box(ax=axes[1])
axes[1].set_title('salary (dupa clipping IQR)', fontsize=10)
plt.suptitle('Fig. 6 - Outlieri in salary inainte/dupa tratare', fontsize=12)
plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}/fig6_outlieri_salary.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Salvat] Fig 6 - Outlieri salary")

# functia de preprocesare completa - o apelam o data cu fit=True pe train si cu fit=False pe test
# astfel scalarul e antrenat doar pe date de train, nu "vede" testul
def build_preprocessor(df, fit=True, scaler=None):
    df = df.copy()

    y_clf = None
    y_reg = None
    if TARGET_CLF in df.columns:
        y_clf = df[TARGET_CLF].copy()
    if TARGET_REG in df.columns:
        y_reg = df[TARGET_REG].copy()

    drop_cols = [c for c in [TARGET_CLF, TARGET_REG] if c in df.columns]
    X = df.drop(columns=drop_cols)

    # imputam remote_work cu modul valorilor din setul de antrenare
    mode_remote = df_train['remote_work'].mode()[0]
    X['remote_work'] = X['remote_work'].fillna(mode_remote)

    # clipping pentru experience_years ca sa nu avem valori imposibile
    lo_exp, hi_exp = find_outliers_iqr(df_train['experience_years'])
    X['experience_years'] = X['experience_years'].clip(lower=lo_exp, upper=hi_exp)

    # encoding ordinal pentru atributele care au o ordine naturala clara
    # de exemplu High School < Diploma < Bachelor < Master < PhD
    education_order   = ['High School', 'Diploma', 'Bachelor', 'Master', 'PhD']
    company_order_enc = ['Small', 'Medium', 'Large']
    skill_order       = ['low', 'mid', 'high']

    edu_map   = {v: i for i, v in enumerate(education_order)}
    comp_map  = {v: i for i, v in enumerate(company_order_enc)}
    skill_map = {v: i for i, v in enumerate(skill_order)}

    X['education_level_enc'] = X['education_level'].map(edu_map).fillna(0).astype(int)
    X['company_size_enc']    = X['company_size'].map(comp_map).fillna(0).astype(int)
    X['skill_bracket_enc']   = X['skill_bracket'].map(skill_map).fillna(0).astype(int)

    # remote_work e binar - il transformam direct in 0/1
    remote_map = {'Yes': 1, 'No': 0}
    X['remote_work_enc'] = X['remote_work'].map(remote_map).fillna(0).astype(int)

    # one-hot encoding pentru job_title, industry, location - nu au ordine naturala
    X = pd.get_dummies(X, columns=['job_title', 'industry', 'location'], drop_first=False, dtype=int)

    # eliminam coloanele categoriale originale dupa ce le-am encodat
    for col in ['education_level', 'company_size', 'skill_bracket', 'remote_work']:
        if col in X.columns:
            X = X.drop(columns=[col])

    # standardizare - importanta mai ales pentru Logistic Regression care e sensibila la scara
    num_cols_to_scale = ['experience_years', 'skills_count', 'certifications',
                         'total_days_worked', 'aggregated_score',
                         'education_level_enc', 'company_size_enc',
                         'skill_bracket_enc', 'remote_work_enc']
    num_cols_present = [c for c in num_cols_to_scale if c in X.columns]

    if fit:
        scaler = StandardScaler()
        X[num_cols_present] = scaler.fit_transform(X[num_cols_present])
    else:
        X[num_cols_present] = scaler.transform(X[num_cols_present])

    return X, y_clf, y_reg, scaler

# aplicam preprocesarea pe setul de antrenare
print("\nPreprocesare set de antrenare:")
X_train, y_clf_train, y_reg_train, scaler_fit = build_preprocessor(df_train, fit=True)
print(f"X_train shape: {X_train.shape}")

# aplicam aceeasi preprocesare pe test, dar folosind scalerul deja antrenat pe train
print("\nPreprocesare set de testare:")
X_test, y_clf_test, y_reg_test, _ = build_preprocessor(df_test, fit=False, scaler=scaler_fit)

# aliniem coloanele - testul poate sa aiba mai putine categorii OHE decat trainul
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
print(f"X_test shape (dupa aliniere): {X_test.shape}")

# impartim trainul in 80% antrenare / 20% validare locala cu stratificare pe clase
X_tr, X_val, y_clf_tr, y_clf_val, y_reg_tr, y_reg_val = train_test_split(
    X_train, y_clf_train, y_reg_train, test_size=0.2, random_state=42, stratify=y_clf_train
)
print(f"\nSplit train/val: {X_tr.shape[0]} / {X_val.shape[0]}")

# 3.3.A CLASIFICARE - vacation
print("\n--- 3.3.A CLASIFICARE - vacation ---")

# encodam targetul - LabelEncoder transforma clasele string in numere 0,1,2,3
le_clf = LabelEncoder()
y_clf_tr_enc  = le_clf.fit_transform(y_clf_tr)
y_clf_val_enc = le_clf.transform(y_clf_val)
y_clf_test_enc = le_clf.transform(y_clf_test) if y_clf_test is not None else None
print("Clase:", le_clf.classes_)

results_clf = []

# functie helper care antreneaza modelul, calculeaza metricile si le salveaza in lista
def eval_clf(name, model, X_t, y_t, X_v, y_v):
    model.fit(X_t, y_t)
    y_pred_t = model.predict(X_t)
    y_pred_v = model.predict(X_v)
    acc_t = accuracy_score(y_t, y_pred_t)
    acc_v = accuracy_score(y_v, y_pred_v)
    prec  = precision_score(y_v, y_pred_v, average='macro', zero_division=0)
    rec   = recall_score(y_v, y_pred_v, average='macro', zero_division=0)
    f1    = f1_score(y_v, y_pred_v, average='macro', zero_division=0)
    print(f"  {name:50s} | acc_train={acc_t:.4f} | acc_val={acc_v:.4f} | prec={prec:.4f} | rec={rec:.4f} | f1={f1:.4f}")
    results_clf.append({'Model': name, 'Acc Train': acc_t, 'Acc Val': acc_v,
                        'Prec (macro)': prec, 'Recall (macro)': rec, 'F1 (macro)': f1})
    return model

# baseline: Decision Tree cu variatie max_depth - vrem sa gasim un sweet spot intre underfit si overfit
print("\n[Baseline] Decision Tree - variatie max_depth")
best_dt    = None
best_dt_f1 = 0
for depth in [5, 10, 15, None]:
    dt = DecisionTreeClassifier(max_depth=depth, criterion='gini', random_state=42)
    m  = eval_clf(f"DT gini max_depth={depth}", dt, X_tr, y_clf_tr_enc, X_val, y_clf_val_enc)
    if results_clf[-1]['F1 (macro)'] > best_dt_f1:
        best_dt_f1 = results_clf[-1]['F1 (macro)']
        best_dt = m

# ablatie: variatie min_samples_leaf pe cel mai bun max_depth gasit anterior
# un leaf mai mare forteaza arborele sa fie mai conservator si mai generalizabil
print("\n[Ablatie] Decision Tree - variatie min_samples_leaf")
for msl in [2, 5, 10, 20]:
    dt = DecisionTreeClassifier(max_depth=10, min_samples_leaf=msl, criterion='gini', random_state=42)
    eval_clf(f"DT max_depth=10 min_samples_leaf={msl}", dt, X_tr, y_clf_tr_enc, X_val, y_clf_val_enc)

# incercam Random Forest - mai multi arbori votand impreuna ar trebui sa reduca variatia
print("\n[Model 2] Random Forest - variatie n_estimators")
best_rf_clf = None
best_rf_f1  = 0
for n_est in [50, 100, 200]:
    rf = RandomForestClassifier(n_estimators=n_est, max_depth=15, random_state=42, n_jobs=-1)
    m  = eval_clf(f"RF n_est={n_est} max_depth=15", rf, X_tr, y_clf_tr_enc, X_val, y_clf_val_enc)
    if results_clf[-1]['F1 (macro)'] > best_rf_f1:
        best_rf_f1 = results_clf[-1]['F1 (macro)']
        best_rf_clf = m

# Logistic Regression - model liniar, mai simplu, dar util ca referinta
# C este inversul regularizarii: C mic = regularizare puternica = model mai simplu
print("\n[Model 3] Logistic Regression - variatie C (regularizare)")
best_lr_clf = None
best_lr_f1  = 0
for C in [0.01, 0.1, 1.0, 10.0]:
    lr = LogisticRegression(C=C, max_iter=1000, random_state=42, solver='lbfgs')
    m  = eval_clf(f"LogReg C={C}", lr, X_tr, y_clf_tr_enc, X_val, y_clf_val_enc)
    if results_clf[-1]['F1 (macro)'] > best_lr_f1:
        best_lr_f1 = results_clf[-1]['F1 (macro)']
        best_lr_clf = m

# tabel comparativ cu toate experimentele de clasificare
df_results_clf = pd.DataFrame(results_clf)
print("\nTABEL COMPARATIV CLASIFICARE:")
print(df_results_clf.to_string(index=False))

best_idx        = df_results_clf['F1 (macro)'].idxmax()
best_model_name = df_results_clf.loc[best_idx, 'Model']
print(f"\nCel mai bun model (F1 val): {best_model_name}")

# matricea de confuzie arata exact pe ce clase greseste modelul
# de exemplu daca "Medium" e mereu confundata cu "Small" e o problema de granita de decizie
all_models_clf = [best_dt, best_rf_clf, best_lr_clf]
all_f1s        = [best_dt_f1, best_rf_f1, best_lr_f1]
final_best_clf = all_models_clf[np.argmax(all_f1s)]

y_pred_best = final_best_clf.predict(X_val)
cm = confusion_matrix(y_clf_val_enc, y_pred_best)

fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le_clf.classes_)
disp.plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title(f'Fig. 7 - Matrice de confuzie cel mai bun model (val)\n{best_model_name[:50]}', fontsize=10)
plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}/fig7_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Salvat] Fig 7 - Matrice de confuzie")

# F1 per clasa ne arata mai clar unde modelul are probleme
print("\nF1 per clasa (cel mai bun model pe validare):")
f1_per_class   = f1_score(y_clf_val_enc, y_pred_best, average=None, zero_division=0)
prec_per_class = precision_score(y_clf_val_enc, y_pred_best, average=None, zero_division=0)
rec_per_class  = recall_score(y_clf_val_enc, y_pred_best, average=None, zero_division=0)
for cls, p, r, f in zip(le_clf.classes_, prec_per_class, rec_per_class, f1_per_class):
    print(f"  {cls:15s} | Prec={p:.4f} | Recall={r:.4f} | F1={f:.4f}")

# tabel de ablatie - uitam la impactul min_samples_leaf izolat de restul variabilelor
print("\nTabel ablatie DT (min_samples_leaf):")
ablation_data = [r for r in results_clf if 'min_samples_leaf' in r['Model']]
df_abl = pd.DataFrame(ablation_data)
print(df_abl[['Model', 'Acc Val', 'Prec (macro)', 'Recall (macro)', 'F1 (macro)']].to_string(index=False))

# 3.3.B REGRESIE - salary
print("\n--- 3.3.B REGRESIE - salary ---")

# clipam outlieri din target inainte de antrenare - valorile extreme pot destabiliza regresia liniara
lo_sal, hi_sal = find_outliers_iqr(df_train['salary'])
y_reg_tr_clean = y_reg_tr.clip(lower=lo_sal, upper=hi_sal)

results_reg = []

# functie helper pentru evaluarea modelelor de regresie
def eval_reg(name, model, X_t, y_t, X_v, y_v):
    model.fit(X_t, y_t)
    y_pred_t = model.predict(X_t)
    y_pred_v = model.predict(X_v)
    mae_t  = mean_absolute_error(y_t, y_pred_t)
    mse_t  = mean_squared_error(y_t, y_pred_t)
    mae_v  = mean_absolute_error(y_v, y_pred_v)
    mse_v  = mean_squared_error(y_v, y_pred_v)
    rmse_v = np.sqrt(mse_v)
    r2_v   = r2_score(y_v, y_pred_v)
    print(f"  {name:50s} | MAE_train={mae_t:.0f} | MAE_val={mae_v:.0f} | MSE_val={mse_v:.0f} | RMSE_val={rmse_v:.0f} | R2={r2_v:.4f}")
    results_reg.append({'Model': name, 'MAE Train': mae_t, 'MSE Train': mse_t,
                        'MAE Val': mae_v, 'MSE Val': mse_v, 'RMSE Val': rmse_v, 'R2 Val': r2_v})
    return model

# baseline: regresia liniara clasica fara nicio regularizare
print("\n[Baseline] Linear Regression")
lr_base = eval_reg("LinearRegression (baseline)", LinearRegression(),
                   X_tr, y_reg_tr_clean, X_val, y_reg_val)

# Ridge L2 - penalizeaza coeficientii mari, util cand avem multe atribute corelate
# alpha mic = aproape fara regularizare, alpha mare = coeficienti fortati spre zero
print("\n[Ablatie] Ridge (L2) - variatie alpha")
best_ridge     = None
best_ridge_mse = float('inf')
ridge_train_losses = []
ridge_val_losses   = []
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
    ridge = Ridge(alpha=alpha)
    m = eval_reg(f"Ridge alpha={alpha}", ridge, X_tr, y_reg_tr_clean, X_val, y_reg_val)
    ridge_train_losses.append(results_reg[-1]['MSE Train'])
    ridge_val_losses.append(results_reg[-1]['MSE Val'])
    if results_reg[-1]['MSE Val'] < best_ridge_mse:
        best_ridge_mse = results_reg[-1]['MSE Val']
        best_ridge = m

# Lasso L1 - similar cu Ridge dar poate anula complet unele coeficiente (selectie de atribute implicita)
print("\n[Ablatie] Lasso (L1) - variatie alpha")
best_lasso     = None
best_lasso_mse = float('inf')
lasso_train_losses = []
lasso_val_losses   = []
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
    lasso = Lasso(alpha=alpha, max_iter=5000)
    m = eval_reg(f"Lasso alpha={alpha}", lasso, X_tr, y_reg_tr_clean, X_val, y_reg_val)
    lasso_train_losses.append(results_reg[-1]['MSE Train'])
    lasso_val_losses.append(results_reg[-1]['MSE Val'])
    if results_reg[-1]['MSE Val'] < best_lasso_mse:
        best_lasso_mse = results_reg[-1]['MSE Val']
        best_lasso = m

# Random Forest Regressor - un model non-linear care poate captura relatii mai complexe
print("\n[Model 3] Random Forest Regressor")
best_rfr     = None
best_rfr_mse = float('inf')
for n_est in [50, 100, 200]:
    rfr = RandomForestRegressor(n_estimators=n_est, max_depth=20, random_state=42, n_jobs=-1)
    m = eval_reg(f"RandomForestRegressor n_est={n_est}", rfr, X_tr, y_reg_tr_clean, X_val, y_reg_val)
    if results_reg[-1]['MSE Val'] < best_rfr_mse:
        best_rfr_mse = results_reg[-1]['MSE Val']
        best_rfr = m

# graficele de curbe de eroare - le separam in doua ca sa fie lizibile
# stanga: comparam Ridge vs Lasso pe train (cat de bine se fitteaza)
# dreapta: Ridge train vs val (vedem daca face overfit)
alphas_log = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(range(len(alphas_log)), ridge_train_losses, 'b-o', label='Ridge (L2) train')
axes[0].plot(range(len(alphas_log)), lasso_train_losses, 'g-s', label='Lasso (L1) train')
axes[0].set_xticks(range(len(alphas_log)))
axes[0].set_xticklabels([str(a) for a in alphas_log])
axes[0].set_xlabel('alpha')
axes[0].set_ylabel('MSE')
axes[0].set_title('Comparatie MSE train - Ridge vs Lasso', fontsize=10)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(range(len(alphas_log)), ridge_train_losses, 'b-o', label='Ridge train')
axes[1].plot(range(len(alphas_log)), ridge_val_losses,   'r--^', label='Ridge val')
axes[1].set_xticks(range(len(alphas_log)))
axes[1].set_xticklabels([str(a) for a in alphas_log])
axes[1].set_xlabel('alpha')
axes[1].set_ylabel('MSE')
axes[1].set_title('Ridge: MSE train vs val (overfit check)', fontsize=10)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle('Fig. 8 - Curbe eroare modele de regresie', fontsize=12)
plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}/fig8_regresie_curbe.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Salvat] Fig 8 - Curbe eroare regresie")

# tabel comparativ final pentru regresie
df_results_reg = pd.DataFrame(results_reg)
print("\nTABEL COMPARATIV REGRESIE:")
cols_show = ['Model', 'MAE Val', 'MSE Val', 'RMSE Val', 'R2 Val']
print(df_results_reg[cols_show].to_string(index=False))

best_reg_idx  = df_results_reg['MSE Val'].idxmin()
best_reg_name = df_results_reg.loc[best_reg_idx, 'Model']
best_mse      = df_results_reg.loc[best_reg_idx, 'MSE Val']
best_mae      = df_results_reg.loc[best_reg_idx, 'MAE Val']
print(f"\nCel mai bun model (MSE val): {best_reg_name}")
print(f"  MSE = {best_mse:.0f}, MAE = {best_mae:.0f}, RMSE = {np.sqrt(best_mse):.0f}")
print(f"\nTarget cerinta: MSE < {29508**2:.0f} pentru baseline, MSE < {8000**2:.0f} pentru perfectie")

# GENERARE PREDICTII FINALE PENTRU KAGGLE
print("\n--- GENERARE PREDICTII FINALE ---")

# reantrenam cel mai bun model de clasificare pe tot setul de train inainte de predictie pe test
final_best_models = [best_dt, best_rf_clf, best_lr_clf]
final_best_f1s    = [best_dt_f1, best_rf_f1, best_lr_f1]
final_clf_model   = final_best_models[np.argmax(final_best_f1s)]

y_clf_train_enc   = le_clf.transform(y_clf_train)
final_clf_model.fit(X_train, y_clf_train_enc)
y_clf_pred_test   = final_clf_model.predict(X_test)
y_clf_pred_labels = le_clf.inverse_transform(y_clf_pred_test)

print("\nDistributia predictii clasificare pe test:")
unique, counts = np.unique(y_clf_pred_labels, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {u}: {c}")

df_clf_pred = pd.DataFrame({'id': range(1, len(y_clf_pred_labels) + 1),
                             'prediction': y_clf_pred_labels})
df_clf_pred.to_csv(os.path.join(SCRIPT_DIR, 'predictii_clasificare.csv'), index=False)
print(f"\n[Salvat] predictii_clasificare.csv ({len(df_clf_pred)} randuri)")

# reantrenam cel mai bun model de regresie pe tot trainul
all_reg_models  = [best_ridge, best_lasso, best_rfr]
all_reg_mse     = [best_ridge_mse, best_lasso_mse, best_rfr_mse]
final_reg_model = all_reg_models[np.argmin(all_reg_mse)]

final_reg_model.fit(X_train, y_reg_train)
y_reg_pred_test = final_reg_model.predict(X_test)

df_reg_pred = pd.DataFrame({'id': range(1, len(y_reg_pred_test) + 1),
                             'prediction': y_reg_pred_test.astype(int)})
df_reg_pred.to_csv(os.path.join(SCRIPT_DIR, 'predictii_regresie.csv'), index=False)
print(f"[Salvat] predictii_regresie.csv ({len(df_reg_pred)} randuri)")

# FEATURE IMPORTANCE - ne arata ce atribute conteaza cel mai mult in decizia modelului
if hasattr(final_best_models[np.argmax(final_best_f1s)], 'feature_importances_'):
    fi = final_best_models[np.argmax(final_best_f1s)].feature_importances_
    df_fi = pd.DataFrame({'feature': X_train.columns, 'importance': fi})
    df_fi = df_fi.sort_values('importance', ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 6))
    df_fi.plot.barh(x='feature', y='importance', ax=ax, legend=False, color='steelblue')
    ax.invert_yaxis()
    ax.set_title('Fig. 9 - Top 20 Feature Importances (clasificare)', fontsize=12)
    ax.set_xlabel('Importanta')
    plt.tight_layout()
    plt.savefig(f'{FIGURES_PATH}/fig9_feature_importance_clf.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Salvat] Fig 9 - Feature Importance clasificare")

if hasattr(final_reg_model, 'feature_importances_'):
    fi_reg = final_reg_model.feature_importances_
    df_fi_reg = pd.DataFrame({'feature': X_train.columns, 'importance': fi_reg})
    df_fi_reg = df_fi_reg.sort_values('importance', ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 6))
    df_fi_reg.plot.barh(x='feature', y='importance', ax=ax, legend=False, color='tomato')
    ax.invert_yaxis()
    ax.set_title('Fig. 10 - Top 20 Feature Importances (regresie)', fontsize=12)
    ax.set_xlabel('Importanta')
    plt.tight_layout()
    plt.savefig(f'{FIGURES_PATH}/fig10_feature_importance_reg.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Salvat] Fig 10 - Feature Importance regresie")

# REZUMAT FINAL
print("\n--- REZUMAT FINAL ---")
print(f"\nClasificare - Cel mai bun model: {best_model_name[:60]}")
print(f"  F1 macro (val): {max(final_best_f1s):.4f}")
print(f"  Accuracy (val): {df_results_clf.loc[df_results_clf['F1 (macro)'].idxmax(), 'Acc Val']:.4f}")

print(f"\nRegresie - Cel mai bun model: {best_reg_name[:60]}")
print(f"  MSE  (val): {best_mse:.0f}")
print(f"  RMSE (val): {np.sqrt(best_mse):.0f}")
print(f"  MAE  (val): {best_mae:.0f}")
print(f"  R2   (val): {df_results_reg.loc[best_reg_idx, 'R2 Val']:.4f}")
