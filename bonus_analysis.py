"""추가 실습: 간단한 자동 모델 비교와 변수 선택 전후 확인."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# 추가 실습 결과도 기존 results 폴더에 저장합니다.
out = Path('results')
out.mkdir(exist_ok=True)
if Path('train.csv').exists():
    data = pd.read_csv('train.csv')
else:
    data = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')
    data.to_csv('train.csv', index=False)

# 본 실험과 같은 입력 변수와 파생 변수를 사용합니다.
X = data[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']].copy()
y = data['Survived']
X['FamilySize'] = X['SibSp'] + X['Parch'] + 1
X['FarePerPerson'] = X['Fare'] / X['FamilySize']
X['IsAlone'] = (X['FamilySize'] == 1).astype(int)
X['AgeGroup'] = pd.cut(X['Age'], [-np.inf, 12, 19, 39, 59, np.inf],
                       labels=['child', 'teen', 'adult', 'middle', 'senior']).astype(object)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

categorical = ['Sex', 'Embarked', 'AgeGroup']
numerical = [c for c in X.columns if c not in categorical]
# 숫자 데이터와 범주형 데이터의 전처리 방법을 나누어 적용합니다.
preprocess = ColumnTransformer([
    ('num', Pipeline([
        ('missing', SimpleImputer(strategy='mean')),
        ('scale', StandardScaler())]), numerical),
    ('cat', Pipeline([
        ('missing', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical)
])
models = {
    'Logistic Regression': LogisticRegression(max_iter=3000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
# 변수 선택을 했을 때와 하지 않았을 때를 각각 비교합니다.
for name, model in models.items():
    for use_selection in [False, True]:
        pipe = Pipeline([
            ('preprocess', preprocess),
            ('feature_selection', SelectKBest(f_classif, k=6) if use_selection else 'passthrough'),
            ('model', model),
        ])
        # 교차검증 점수는 학습 데이터에서만 계산하고, 테스트 데이터는 마지막 평가에만 사용합니다.
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='f1', n_jobs=1).mean()
        pipe.fit(X_train, y_train)
        acc_train = accuracy_score(y_train, pipe.predict(X_train))
        acc_test = accuracy_score(y_test, pipe.predict(X_test))
        f1_test = f1_score(y_test, pipe.predict(X_test))
        rows.append([name, 'Yes' if use_selection else 'No',
                     cv_f1, acc_train, acc_test, acc_train - acc_test, f1_test])

results = pd.DataFrame(
    rows,
    columns=[
        'model', 'selected_top6', 'cv_f1', 'train_accuracy',
        'test_accuracy', 'train_test_gap', 'test_f1'
    ]
)
results.to_csv(out / 'bonus_comparison.csv', index=False)
# 테스트 데이터를 보고 모델을 고르지 않고 학습 교차검증 점수만 사용합니다.
best = results[results.selected_top6 == 'No'].sort_values('cv_f1', ascending=False).iloc[0]
message = (
    f"학습 데이터 5-fold F1 기준 선택 모델: {best['model']}\n"
    f"교차검증 F1: {best['cv_f1']:.4f}\n"
    f"테스트 F1: {best['test_f1']:.4f}\n"
    "이것은 두 모델 중 자동으로 고르는 간단한 비교이며, 전문 AutoML 도구를 사용하지 않았습니다.\n"
)
(out / 'bonus_choice.txt').write_text(message, encoding='utf-8')
print(results.round(4).to_string(index=False))
print(message)
