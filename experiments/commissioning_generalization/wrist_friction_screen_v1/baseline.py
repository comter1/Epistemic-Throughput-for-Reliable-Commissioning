"""Probe-only discriminative control. Private simulator parameters never enter X."""
from sklearn.ensemble import RandomForestClassifier

def training_arrays(rows):
    x=[];y=[]
    for row in rows:
        if row['baseline_error']:raise ValueError('Training failures cannot be discarded')
        for obs in row['probe']:
            if obs['error']:raise ValueError('Training failures cannot be discarded')
            if len(obs['values'])!=6:raise ValueError('Expected six acquired statistics')
            x.append(obs['values']);y.append(row['fault_mask'])
    return x,y

def fit_forest(rows):
    x,y=training_arrays(rows)
    return RandomForestClassifier(n_estimators=300,max_features=1.0,random_state=731,n_jobs=1).fit(x,y)
