# Titanic 특성 공학 실험 (빅데이터분석 과제)

Titanic 승객 데이터를 사용해 결측치 처리, 범주형 인코딩, 스케일링, 파생 변수 생성, 변수 선택에 따른 분류 성능을 비교했습니다.

## 사용 데이터
- 공개 Titanic 데이터 891행 × 12열
- 예측할 값: Survived (0=사망, 1=생존)
- 데이터 출처: https://github.com/datasciencedojo/datasets/blob/master/titanic.csv
- 처음 실행할 때 `train.csv`가 없으면 공개 원본 데이터가 자동으로 내려받아집니다.

## 실행 방법
Windows PowerShell / Python 3.12 기준:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 main.py
```

다른 환경에서는 `python -m pip install -r requirements.txt`와 `python main.py`로 실행할 수 있습니다. 인터넷 연결이 없을 경우 위 원본 데이터를 `train.csv` 이름으로 저장한 뒤 실행하면 됩니다.

## 실험 내용
- 기본 실험 4종: Base, Exp-1, Exp-2, Exp-3
- 결측치 처리: 평균, 중앙값, 최빈값
- 인코딩: One-Hot, Ordinal(Label 방식)
- 스케일링: Standard, MinMax, Robust
- 파생 변수: FamilySize, FarePerPerson, IsAlone, AgeGroup
- 변수 선택: SelectKBest로 상위 6개 선택, 선택 전후 비교
- 분류 모델: Logistic Regression / Random Forest
- 성능 지표: Accuracy, Precision, Recall, F1, ROC-AUC
- 추가 실험: GridSearchCV, Random Forest 변수 중요도, SHAP

학습/테스트 데이터는 80:20으로 나누었고, `random_state=42` 및 층화 분할을 사용했습니다. GridSearchCV는 학습 데이터만 사용한 5-fold 교차검증으로 진행했습니다.

## 주요 결과 (테스트 데이터)
| 실험 | LR Accuracy | RF Accuracy |
|---|---:|---:|
| Base | 64.80% | 59.22% |
| Exp-1 | 82.68% | 81.56% |
| Exp-2 | 78.21% | 77.65% |
| Exp-3 | 77.65% | 77.09% |

자세한 수치는 [results/scores.csv](results/scores.csv)에서 확인할 수 있습니다. 변수 중요도는 [results/importance.csv](results/importance.csv), 선택된 변수는 [results/selected.csv](results/selected.csv)에 저장했습니다.

**실험상 주의:** Base는 비어 있지 않은 원본 수치형 변수 4개만 사용했기 때문에 다른 실험과 입력 변수 수도 다릅니다. 따라서 Base와의 차이를 전처리 효과만으로 해석하면 안 됩니다. 범주형 결측치는 실험마다 최빈값으로 채웠습니다. 이번 과제에서 AutoML 실험은 진행하지 않았습니다.

## 결과 파일
`main.py` 실행이 끝나면 `results/` 폴더에 비교 결과 CSV와 EDA 히스토그램·박스플롯·상관관계 히트맵·막대그래프, 변수 중요도 및 SHAP 그림이 생성됩니다. 일부 CSV는 실습 시 확인한 동일 결과를 저장소에도 올렸습니다.

이번에는 Python 환경에 따라 발생할 수 있는 그래프 표시 오류를 줄이기 위해 막대그래프 부분을 Matplotlib으로 변경했습니다. **모델과 실험 설정, 점수는 바꾸지 않았습니다.**

## 추가 실습: 자동 모델 선택과 변수 선택 전후 비교

- `py -3.12 bonus_analysis.py` 실행
- 기존에 사용한 Logistic Regression, Random Forest 두 모델에 대해 학습 데이터 5-fold 교차검증 평균 F1을 구하고, 더 높은 모델을 자동 선택했습니다.
- 변수 6개 선택 전후의 학습·테스트 정확도를 비교해 과적합 여부도 살펴봤습니다.
- 실제 결과: [results/bonus_comparison.csv](results/bonus_comparison.csv)
- 교차검증 결과 Random Forest(F1 0.7469)가 선택되었고 테스트 F1은 0.7591이었습니다.
- 변수 6개 선택 후 RF의 학습/테스트 정확도 차이가 줄었지만 테스트 정확도도 하락했습니다.

**중요:** 이는 간단한 자동 모델 비교 실습입니다. FLAML, AutoGluon 등 별도 전문 AutoML 프레임워크로 진행한 실험이 아니므로 전문 AutoML 기능을 구현했다고 주장하지 않습니다.
