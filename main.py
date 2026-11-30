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
O=Path('results'); O.mkdir(exist_ok=True)
p=Path('train.csv')
if p.exists(): d=pd.read_csv(p)
else:
 d=pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'); d.to_csv(p,index=False)
print('Shape:',d.shape); print(d.info()); print(d.head())
d.describe(include='all').T.to_csv(O/'summary.csv'); d.isna().mean().mul(100).to_csv(O/'missing.csv',header=['percent'])
num=d.select_dtypes('number'); num.hist(figsize=(12,8)); plt.tight_layout(); plt.savefig(O/'histogram.png'); plt.close()
fig,ax=plt.subplots(1,2,figsize=(10,4)); out=[]
for a,c in zip(ax,['Age','Fare']):
 sns.boxplot(y=d[c],ax=a); q1,q3=d[c].quantile([.25,.75]); i=q3-q1; out.append([c,int(((d[c]<q1-1.5*i)|(d[c]>q3+1.5*i)).sum())])
plt.tight_layout(); plt.savefig(O/'boxplot.png'); plt.close(); pd.DataFrame(out,columns=['feature','IQR_outliers']).to_csv(O/'outliers.csv',index=False)
plt.figure(figsize=(9,7)); sns.heatmap(num.corr(),annot=True,fmt='.2f',cmap='coolwarm'); plt.tight_layout(); plt.savefig(O/'heatmap.png'); plt.close()
d.Survived.value_counts().sort_index().plot.bar(rot=0); plt.xlabel('Survived'); plt.ylabel('count'); plt.tight_layout(); plt.savefig(O/'countplot.png'); plt.close(); d.Survived.value_counts().to_csv(O/'target.csv')
X=d[['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']].copy(); y=d.Survived
X['FamilySize']=X.SibSp+X.Parch+1; X['FarePerPerson']=X.Fare/X.FamilySize; X['IsAlone']=(X.FamilySize==1).astype(int); X['AgeGroup']=pd.cut(X.Age,[-np.inf,12,19,39,59,np.inf],labels=['child','teen','adult','middle','senior']).astype(object)
tr,te,yt,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
base=['Pclass','SibSp','Parch','Fare']; original=['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']; cv=StratifiedKFold(5,shuffle=True,random_state=42)
models={'LR':LogisticRegression(max_iter=3000,random_state=42),'RF':RandomForestClassifier(n_estimators=150,random_state=42,n_jobs=-1)}
def make(model,imp='mean',enc='onehot',scale='standard',select=False,features=True):
 cols=list(X.columns) if features else original
 cat=[c for c in cols if c in ['Sex','Embarked','AgeGroup']]; nums=[c for c in cols if c not in cat]
 pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy=imp)),('scale',{'standard':StandardScaler(),'minmax':MinMaxScaler(),'robust':RobustScaler()}[scale])]),nums),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False) if enc=='onehot' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))]),cat)])
 return Pipeline([('pre',pre),('select',SelectKBest(f_classif,k=6) if select else 'passthrough'),('model',clone(model))])
configs={'Exp-1':('mean','onehot','standard',False,True),'Exp-2':('median','ordinal','minmax',True,True),'Exp-3':('most_frequent','onehot','robust',True,True),'Mean-to-Median':('median','onehot','standard',False,True),'Mean-to-Mode':('most_frequent','onehot','standard',False,True),'Ordinal-only':('mean','ordinal','standard',False,True),'MinMax-only':('mean','onehot','minmax',False,True),'Robust-only':('mean','onehot','robust',False,True),'Selection-only':('mean','onehot','standard',True,True),'No-derived':('mean','onehot','standard',False,False),'Exp-2-no-selection':('median','ordinal','minmax',False,True),'Exp-3-no-selection':('most_frequent','onehot','robust',False,True)}
rows=[]; selected=[]
def evaluate(name,m,p,a,b):
 pred=p.predict(b); prob=p.predict_proba(b)[:,1]; rows.append([name,m,accuracy_score(yv,pred),precision_score(yv,pred,zero_division=0),recall_score(yv,pred),f1_score(yv,pred),roc_auc_score(yv,prob)])
for m,model in models.items():
 p=clone(model).fit(tr[base],yt); evaluate('Base',m,p,tr[base],te[base])
 for name,cfg in configs.items():
  p=make(model,*cfg).fit(tr,yt); evaluate(name,m,p,tr,te)
  if cfg[3]:
   names=p['pre'].get_feature_names_out(); selected.extend([[name,m,n] for n in names[p['select'].get_support()]])
rf=make(models['RF']).fit(tr,yt); names=rf['pre'].get_feature_names_out(); importance=pd.Series(rf['model'].feature_importances_,index=names).sort_values(); importance.to_csv(O/'importance.csv'); importance.plot.barh(figsize=(9,7)); plt.tight_layout(); plt.savefig(O/'importance.png'); plt.close()
for m,model in models.items():
 grid={'model__C':[.1,1,10]} if m=='LR' else {'model__max_depth':[4,8,None],'model__min_samples_leaf':[1,4]}
 g=GridSearchCV(make(model),grid,cv=cv,scoring='f1',n_jobs=1); g.fit(tr,yt); evaluate('GridSearchCV',m,g.best_estimator_,tr,te); print(m,g.best_params_,g.best_score_)
res=pd.DataFrame(rows,columns=['experiment','model','accuracy','precision','recall','f1','roc_auc']); res.to_csv(O/'scores.csv',index=False); pd.DataFrame(selected,columns=['experiment','model','feature']).to_csv(O/'selected.csv',index=False); print(res.to_string(index=False))
comp=res[res.experiment.isin(['Base','Exp-1','Exp-2','Exp-3'])].pivot(index='experiment',columns='model',values='f1').reindex(['Base','Exp-1','Exp-2','Exp-3']); comp.plot(kind='bar',figsize=(8,5),rot=0); plt.ylim(0,1); plt.ylabel('F1'); plt.tight_layout(); plt.savefig(O/'comparison.png'); plt.close()
try:
 import shap
 z=rf['pre'].transform(te); values=shap.TreeExplainer(rf['model']).shap_values(z); v=values[1] if isinstance(values,list) else values[:,:,1] if values.ndim==3 else values
 shap.summary_plot(v,z,feature_names=names,show=False); plt.tight_layout(); plt.savefig(O/'shap.png',bbox_inches='tight'); plt.close()
except Exception as e: print('SHAP failed:',e)
print('Finished:',O.resolve())
