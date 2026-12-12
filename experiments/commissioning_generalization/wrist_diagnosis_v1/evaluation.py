"""Paired acquired-only replay, explicit abstentions, full-state reliability metrics."""
import math
import time
from .core import Observation, ACTIONS, COST, BASELINE, units
from .planning import Planner, PlanningLimit, rule_action

METHODS = ('rule', 'fixed', 'greedy_ig', 'greedy_confirmation', 'depth2', 'exact')


def rollout(model, acquire, baseline_safe, method, budget, threshold, planner_options):
    """acquire(action) is the ONLY physical evidence interface; no labels/seeds/bank."""
    if method not in METHODS:
        raise ValueError('Unknown selector')
    remaining = units(budget)-BASELINE
    belief, history, steps = model.prior, [], []
    planner = Planner(model, threshold=threshold, **planner_options)
    planning_s, reading_s, nodes = 0., 0., 0
    status, diagnostic = 'budget_exhausted', None
    sequence = None
    if not baseline_safe:
        status = 'unsafe_baseline'
    else:
        while True:
            probabilities = model.classes(belief)
            if max(probabilities) >= threshold:
                status, diagnostic = 'declared', max(range(4), key=probabilities.__getitem__)
                break
            if not planner.legal(remaining):
                break
            start = time.perf_counter()
            try:
                if method == 'rule':
                    action = rule_action(history, remaining)
                elif method == 'fixed':
                    if sequence is None:
                        _, sequence = planner.fixed(belief, remaining)
                        nodes += planner.nodes
                    action = sequence[len(history)] if len(history) < len(sequence) else None
                elif method.startswith('greedy'):
                    action = planner.greedy(belief, remaining, information=method == 'greedy_ig')
                else:
                    _, action = planner.adaptive(belief, remaining, depth=2 if method == 'depth2' else None)
                    nodes += planner.nodes
            except PlanningLimit:
                planning_s += time.perf_counter()-start
                nodes += planner.nodes
                status = 'planning_limit'
                break
            planning_s += time.perf_counter()-start
            if action is None:
                status = 'policy_abstain'
                break
            if action not in planner.legal(remaining):
                raise ValueError('Selector exceeded budget')
            remaining -= COST[action]  # Failed attempts are charged, never erased.
            try:
                observation = acquire(action)
                if observation.action != action:
                    raise ValueError('Acquisition returned a different action')
            except Exception as exc:
                status = 'acquisition_error'
                steps.append({'action': action, 'error': str(exc)})
                break
            if not observation.safe:
                status = 'unsafe_execution'
                steps.append({'action': action, 'safe': False})
                break
            start = time.perf_counter()
            outcome = model.encode(observation)
            belief = model.update(belief, action, outcome)
            reading_s += time.perf_counter()-start
            history.append(observation)
            steps.append({'action': action, 'values': observation.values, 'outcome': outcome,
                          'probabilities': model.classes(belief), 'remaining_s': remaining/2})
    return {'method': method, 'budget_s': budget, 'threshold': threshold, 'status': status,
            'diagnosis': diagnostic, 'probabilities': model.classes(belief), 'steps': steps,
            'acquisition_s': budget-remaining/2, 'planning_s': planning_s, 'reader_s': reading_s,
            'serial_s': budget-remaining/2+planning_s+reading_s, 'search_nodes': nodes}


def evaluate_row(model, row, method, budget, threshold, planner_options):
    counts = dict.fromkeys(ACTIONS, 0)
    def acquire(action):
        i = counts[action]
        counts[action] += 1
        obs = row['observations'][action][i]
        return Observation(action, tuple(obs['values']), obs['safe'])
    result = rollout(model, acquire, row.get('baseline_safe', False), method, budget, threshold, planner_options)
    if row.get('failed'):
        # Preserve failed collection cases in denominator; never report success.
        result['status'], result['diagnosis'] = 'bank_failure', None
    result.update(seed=row['seed'], truth=row['label'])
    result['correct'] = result['diagnosis'] == row['label']
    return result


def wilson(success, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = success/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0., center-radius), min(1., center+radius)]


def summarize(rows):
    n = len(rows)
    declared = [r for r in rows if r['diagnosis'] is not None]
    correct = sum(r['correct'] for r in declared)
    confusion = [[0]*5 for _ in range(4)]
    for r in rows:
        confusion[r['truth']][r['diagnosis'] if r['diagnosis'] is not None else 4] += 1
    confidence_bins = []
    for low, high in ((0., .5), (.5, .8), (.8, .9), (.9, .95), (.95, 1.0000001)):
        part = [r for r in rows if low <= max(r['probabilities']) < high]
        confidence_bins.append({'range': [low, min(high, 1.)], 'n': len(part),
            'mean_confidence': sum(max(r['probabilities']) for r in part)/len(part) if part else None,
            'map_accuracy': sum(max(range(4), key=r['probabilities'].__getitem__) == r['truth'] for r in part)/len(part) if part else None})
    return {'n': n, 'declared': len(declared), 'coverage': len(declared)/n,
            'correct_full_state_rate': correct/n, 'wrong_declaration_rate': (len(declared)-correct)/n,
            'abstention_rate': (n-len(declared))/n,
            'accuracy_given_declaration': correct/len(declared) if declared else None,
            'accuracy_given_declaration_wilson95': wilson(correct, len(declared)),
            'mean_acquisition_s': sum(r['acquisition_s'] for r in rows)/n,
            'mean_planning_s': sum(r['planning_s'] for r in rows)/n,
            'mean_reader_s': sum(r['reader_s'] for r in rows)/n,
            'mean_serial_s': sum(r['serial_s'] for r in rows)/n,
            'mean_nll_bits': sum(-math.log2(max(1e-300, r['probabilities'][r['truth']])) for r in rows)/n,
            'mean_brier': sum(sum((p-int(i==r['truth']))**2 for i,p in enumerate(r['probabilities'])) for r in rows)/n,
            'status_counts': {s: sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})},
            'confusion_rows_truth_columns_prediction_plus_abstain': confusion,
            'reliability_bins': confidence_bins}
