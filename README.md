# Titanic Feature Engineering

Titanic 생존 예측을 활용한 특성 공학 및 머신러닝 모델 비교 과제입니다.

## 실행 환경
- Python 3.12
- `pip install -r requirements.txt`
- `python main.py`

`main.py`는 최초 실행 시 공개 Titanic 데이터셋을 내려받으며, `results/`에 EDA 및 비교 실험 결과를 저장합니다.

## 실험 구성
- 결측치: Mean / Median / Most Frequent
- 인코딩: One-Hot / Ordinal (Label 방식)
- 스케일링: Standard / MinMax / Robust
- 파생변수: FamilySize, FarePerPerson, IsAlone, AgeGroup
- 변수 선택: SelectKBest
- 분류: Logistic Regression / Random Forest
- 평가: Accuracy, Precision, Recall, F1, ROC-AUC
- 80/20 stratified split, random_state=42; GridSearchCV 5-fold
- Random Forest feature importance 및 SHAP

**주의:** Base는 결측치 없는 원본 수치형 열만 사용하는 기준 모델입니다. 범주형 변수의 결측치는 모든 실험에서 최빈값으로 보정하며, AutoML은 구현하지 않았습니다.

데이터 원본: https://github.com/datasciencedojo/datasets/blob/master/titanic.csv
