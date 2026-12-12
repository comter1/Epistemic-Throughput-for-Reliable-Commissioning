"""Frozen eight-state diagnosis; selectors receive acquired observations only."""
import itertools
import time
import numpy as np

BUDGETS = (4.5, 9., 13.5, 18.)
BITS = np.array([[(m >> j) & 1 for j in range(3)] for m in range(8)])

def vector(history):
    return np.concatenate([history[k] for k in sorted(history)])

def fit(rows):
    models = {}
    good = [r for r in rows if not r['failed']]
    for subset in range(8):
        keys = [0] + [j+1 for j in range(3) if subset & (1 << j)]
        x = np.array([vector({k:r['observations'][str(k)] for k in keys}) for r in good])
        y = np.array([r['truth'] for r in good])
        if any(np.sum(y == m) < 4 for m in range(8)):
            raise ValueError('Need at least four successful training cases per class')
        center, scale = x.mean(0), np.maximum(x.std(0), 1e-10)
        z = (x-center)/scale
        means = np.array([z[y == m].mean(0) for m in range(8)])
        # Shared diagonal residual covariance with predeclared regularization.
        variance = np.maximum(np.mean((z-means[y])**2, axis=0), .05)
        models[str(subset)] = dict(center=center.tolist(), scale=scale.tolist(),
                                  means=means.tolist(), variance=variance.tolist())
    return models

def posterior(model, history):
    subset = sum(1 << (k-1) for k in history if k)
    m = model[str(subset)]
    z = (vector(history)-np.array(m['center']))/np.array(m['scale'])
    score = -.5*np.sum((z-np.array(m['means']))**2/np.array(m['variance']), axis=1)
    weights = np.exp(score-score.max())
    return weights/weights.sum()  # balanced design prior; NOT calibrated probability

def choose(method, probs, remaining, order):
    if method == 'fixed':
        return next(j for j in order if j in remaining)
    marginal = probs @ BITS
    if method == 'suspicious':
        return max(remaining, key=lambda j:(marginal[j-1], -j))
    if method == 'uncertain':
        return max(remaining, key=lambda j:(marginal[j-1]*(1-marginal[j-1]), -j))
    raise ValueError(method)

def run(model, acquire, method, budget, order, threshold=.95):
    history, trace = {}, []
    elapsed, planning = 2., 0.
    try:
        elapsed += 2.5
        history[0] = acquire(0)
        while True:
            start = time.perf_counter()
            probs = posterior(model, history)
            pred, confidence = int(probs.argmax()), float(probs.max())
            trace.append(dict(acquired=sorted(history), posterior=probs.tolist(), seconds=elapsed))
            remaining = [j for j in (1,2,3) if j not in history]
            declared = confidence >= threshold
            if declared or elapsed+4.5 > budget+1e-9 or not remaining:
                planning += time.perf_counter()-start
                return dict(status='declared' if declared else 'undetermined',
                    prediction=pred, confidence=confidence, seconds=elapsed,
                    planning_seconds=planning, trace=trace)
            action = choose(method, probs, remaining, order)
            planning += time.perf_counter()-start
            elapsed += 4.5
            history[action] = acquire(action)
    except RuntimeError as exc:
        return dict(status='physical_failure', prediction=None, confidence=None,
                    seconds=elapsed, planning_seconds=planning, trace=trace, error=str(exc))

def evaluate(model, rows, order, threshold):
    output = []
    for budget in BUDGETS:
        for method in ('fixed','suspicious','uncertain'):
            for row in rows:
                def acquire(action):
                    value = row['observations'].get(str(action))
                    if value is None:
                        raise RuntimeError(row['errors'].get(str(action), 'unavailable'))
                    return value
                result = run(model, acquire, method, budget, order, threshold)
                result.update(case=row['case'], truth=row['truth'], method=method, budget=budget)
                output.append(result)
    return output

def summarize(results):
    output=[]
    for budget in BUDGETS:
        for method in ('fixed','suspicious','uncertain'):
            rows=[r for r in results if r['budget']==budget and r['method']==method]
            n=len(rows); declared=[r for r in rows if r['status']=='declared']
            correct=sum(r['prediction']==r['truth'] for r in declared)
            matrix=np.zeros((8,9),dtype=int)
            for r in rows:matrix[r['truth'],r['prediction'] if r['status']=='declared' else 8]+=1
            output.append(dict(method=method,budget_s=budget,n=n,correct=correct,
                complete_accuracy=correct/n,coverage=len(declared)/n,
                wrong_output_rate=(len(declared)-correct)/n,
                conditional_accuracy=correct/len(declared) if declared else None,
                forced_accuracy=sum(r['prediction']==r['truth'] for r in rows)/n,
                mean_acquisition_s=sum(r['seconds'] for r in rows)/n,
                mean_planning_s=sum(r['planning_seconds'] for r in rows)/n,
                failures=sum(r['status']=='physical_failure' for r in rows),
                confusion_matrix=matrix.tolist()))
    return output

def fixed_order(model, validation, threshold):
    scores=[]
    for order in itertools.permutations((1,2,3)):
        results=[r for r in evaluate(model,validation,order,threshold) if r['method']=='fixed']
        correct=sum(r['status']=='declared' and r['prediction']==r['truth'] for r in results)
        wrong=sum(r['status']=='declared' and r['prediction']!=r['truth'] for r in results)
        scores.append((correct,-wrong,-sum(r['seconds'] for r in results),order))
    best=max(scores,key=lambda x:x[:3])
    return list(best[3]),[dict(order=list(s[3]),correct=s[0],wrong=-s[1],seconds=-s[2]) for s in scores]
