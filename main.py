from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.base import clone
# 데이터가 없을 때만 공개 Titanic 데이터를 내려받습니다.
O = Path('results')
O.mkdir(exist_ok=True)
p = Path('train.csv')

if p.exists():
    d = pd.read_csv(p)
else:
    d = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')
    d.to_csv(p, index=False)

print('Shape:', d.shape)
print(d.info())
print(d.head())
# 결측치 비율과 데이터 기본 정보를 저장합니다.
d.describe(include='all').T.to_csv(O / 'summary.csv')
d.isna().mean().mul(100).to_csv(O / 'missing.csv', header=['percent'])
num = d.select_dtypes('number')
num.hist(figsize=(12, 8))
plt.tight_layout()
plt.savefig(O / 'histogram.png')
plt.close()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
out = []
for a, c in zip(ax, ['Age', 'Fare']):
    sns.boxplot(y=d[c], ax=a)
    q1, q3 = d[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    # IQR 범위를 벗어난 값의 개수를 세어 봅니다.
    count = ((d[c] < q1 - 1.5 * iqr) | (d[c] > q3 + 1.5 * iqr)).sum()
    out.append([c, int(count)])

plt.tight_layout()
plt.savefig(O / 'boxplot.png')
plt.close()
pd.DataFrame(out, columns=['feature', 'IQR_outliers']).to_csv(O / 'outliers.csv', index=False)
plt.figure(figsize=(9, 7))
sns.heatmap(num.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.tight_layout()
plt.savefig(O / 'heatmap.png')
plt.close()
d.Survived.value_counts().sort_index().plot.bar(rot=0)
plt.xlabel('Survived')
plt.ylabel('count')
plt.tight_layout()
plt.savefig(O / 'countplot.png')
plt.close()
d.Survived.value_counts().to_csv(O / 'target.csv')
# 가족 수, 1인당 요금, 혼자 탑승 여부, 연령대를 파생 변수로 만듭니다.
X = d[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']].copy()
y = d.Survived
X['FamilySize'] = X.SibSp + X.Parch + 1
X['FarePerPerson'] = X.Fare / X.FamilySize
X['IsAlone'] = (X.FamilySize == 1).astype(int)
X['AgeGroup'] = pd.cut(
    X.Age,
    [-np.inf, 12, 19, 39, 59, np.inf],
    labels=['child', 'teen', 'adult', 'middle', 'senior']
).astype(object)
# 두 모델 모두 같은 학습/테스트 데이터를 사용합니다.
tr, te, yt, yv = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
base = ['Pclass', 'SibSp', 'Parch', 'Fare']
original = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
cv = StratifiedKFold(5, shuffle=True, random_state=42)

models = {
    'LR': LogisticRegression(max_iter=3000, random_state=42),
    'RF': RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
}
def make(model, imp='mean', enc='onehot', scale='standard', select=False, features=True):
    """실험마다 전처리 조건을 바꿔 Pipeline을 구성합니다."""
    cols = list(X.columns) if features else original
    cat = [c for c in cols if c in ['Sex', 'Embarked', 'AgeGroup']]
    nums = [c for c in cols if c not in cat]

    scalers = {
        'standard': StandardScaler(),
        'minmax': MinMaxScaler(),
        'robust': RobustScaler()
    }
    encoder = (
        OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        if enc == 'onehot'
        else OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    )

    # 숫자와 문자 데이터는 필요한 전처리가 다르므로 나눠 처리합니다.
    number_pipe = Pipeline([
        ('impute', SimpleImputer(strategy=imp)),
        ('scale', scalers[scale])
    ])
    category_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', encoder)
    ])
    pre = ColumnTransformer([
        ('num', number_pipe, nums),
        ('cat', category_pipe, cat)
    ])

    return Pipeline([
        ('pre', pre),
        ('select', SelectKBest(f_classif, k=6) if select else 'passthrough'),
        ('model', clone(model))
    ])
configs={'Exp-1':('mean','onehot','standard',False,True),'Exp-2':('median','ordinal','minmax',True,True),'Exp-3':('most_frequent','onehot','robust',True,True),'Mean-to-Median':('median','onehot','standard',False,True),'Mean-to-Mode':('most_frequent','onehot','standard',False,True),'Ordinal-only':('mean','ordinal','standard',False,True),'MinMax-only':('mean','onehot','minmax',False,True),'Robust-only':('mean','onehot','robust',False,True),'Selection-only':('mean','onehot','standard',True,True),'No-derived':('mean','onehot','standard',False,False),'Exp-2-no-selection':('median','ordinal','minmax',False,True),'Exp-3-no-selection':('most_frequent','onehot','robust',False,True)}
rows = []
selected = []


def evaluate(name, model_name, fitted_model, train_x, test_x):
    """테스트 데이터에서 성능 지표 다섯 개를 계산합니다."""
    pred = fitted_model.predict(test_x)
    prob = fitted_model.predict_proba(test_x)[:, 1]
    rows.append([
        name, model_name,
        accuracy_score(yv, pred),
        precision_score(yv, pred, zero_division=0),
        recall_score(yv, pred),
        f1_score(yv, pred),
        roc_auc_score(yv, prob)
    ])


for m, model in models.items():
    # Base는 결측치가 없는 수치형 열 네 개만 사용합니다.
    fitted = clone(model).fit(tr[base], yt)
    evaluate('Base', m, fitted, tr[base], te[base])

    for name, cfg in configs.items():
        fitted = make(model, *cfg).fit(tr, yt)
        evaluate(name, m, fitted, tr, te)
        if cfg[3]:
            names = fitted['pre'].get_feature_names_out()
            chosen = names[fitted['select'].get_support()]
            selected.extend([[name, m, n] for n in chosen])
# Random Forest가 어떤 변수를 많이 참고했는지 확인합니다.
rf = make(models['RF']).fit(tr, yt)
names = rf['pre'].get_feature_names_out()
importance = pd.Series(rf['model'].feature_importances_, index=names).sort_values()
importance.to_csv(O / 'importance.csv')
importance.plot.barh(figsize=(9, 7))
plt.tight_layout()
plt.savefig(O / 'importance.png')
plt.close()
# GridSearchCV는 학습 데이터에서만 설정값을 골라 봅니다.
for m, model in models.items():
    if m == 'LR':
        grid = {'model__C': [0.1, 1, 10]}
    else:
        grid = {'model__max_depth': [4, 8, None],
                'model__min_samples_leaf': [1, 4]}
    search = GridSearchCV(make(model), grid, cv=cv, scoring='f1', n_jobs=1)
    search.fit(tr, yt)
    evaluate('GridSearchCV', m, search.best_estimator_, tr, te)
    print(m, search.best_params_, search.best_score_)
res = pd.DataFrame(
    rows, columns=['experiment', 'model', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc']
)
res.to_csv(O / 'scores.csv', index=False)
pd.DataFrame(selected, columns=['experiment', 'model', 'feature']).to_csv(
    O / 'selected.csv', index=False
)
print(res.to_string(index=False))
comp = res[res.experiment.isin(['Base', 'Exp-1', 'Exp-2', 'Exp-3'])]
comp = comp.pivot(index='experiment', columns='model', values='f1')
comp = comp.reindex(['Base', 'Exp-1', 'Exp-2', 'Exp-3'])
comp.plot(kind='bar', figsize=(8, 5), rot=0)
plt.ylim(0, 1)
plt.ylabel('F1')
plt.tight_layout()
plt.savefig(O / 'comparison.png')
plt.close()
# SHAP은 선택 가산점 항목이므로 설치 환경에 따라 실패해도 다른 결과는 저장합니다.
try:
    import shap

    z = rf['pre'].transform(te)
    values = shap.TreeExplainer(rf['model']).shap_values(z)
    if isinstance(values, list):
        v = values[1]
    elif values.ndim == 3:
        v = values[:, :, 1]
    else:
        v = values

    shap.summary_plot(v, z, feature_names=names, show=False)
    plt.tight_layout()
    plt.savefig(O / 'shap.png', bbox_inches='tight')
    plt.close()
except Exception as e:
    print('SHAP failed:', e)

print('Finished:', O.resolve())
