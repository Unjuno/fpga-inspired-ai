"""Spearman correlations with average ranks for ties."""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import spearmanr

root = Path(__file__).resolve().parent.parent
train,test = [],[]
for stage,table in [(306,train),(309,test)]:
    with (root/f'stage{stage}/raw.csv').open() as f:
        table.extend(csv.DictReader(f))
for group in ('all','swap','lane','random'):
    indices = [i for i,r in enumerate(train) if group=='all' or r['group']==group]
    for field in ('reference','greedy','full3','total'):
        x,y = (np.array([int(rows[i][field]) for i in indices]) for rows in (train,test))
        j = x.argmax()
        print(group,field,round(float(spearmanr(x,y).statistic),3),indices[j],y[j],
              int((y>y[j]).sum()),y.max())
