"""Private physical collector. Selectors never receive this object or the bank."""
from pathlib import Path
import hashlib


def reset_seed(case_seed, action, repeat):
    s = f'wrist-diagnosis-v1/{case_seed}/{action}/{repeat}'.encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], 'big')


def draw_case(seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    family = int(rng.choice(4, p=[.12, .42, .42, .04]))
    damping = rng.uniform(.75, 1.35, size=2)
    high = () if family == 0 else ((0, 1) if family == 3 else (family-1,))
    for axis in high:
        damping[axis] = rng.uniform(3.25, 5.5)
    return family, damping


class Collector:
    def __init__(self, asset_dir):
        from payload_change_v1 import physics
        physics.ASSET = Path(asset_dir).resolve()
        physics._compiled.cache_clear()
        from wrist_module_recheck_v1.wrist import Plant, B0, LOW_PROBE, PROFILES
        profiles = {p.name: p for p in PROFILES}
        self.plant = Plant()
        self.baseline = B0
        self.profiles = {'probe': LOW_PROBE, 'joint5': profiles['fast_000'], 'joint7': profiles['fast_090']}

    def case(self, seed, split, repeats, raw_dir):
        import numpy as np
        from .core import ACTIONS, COST
        label, damping = draw_case(seed)
        row = {'seed': seed, 'split': split, 'label': label, 'damping': damping.tolist(),
               'observations': {a: [] for a in ACTIONS}, 'failed': None, 'physical_bank_seconds': 0.}
        raw_dir = Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        try:
            baseline = self.plant.run(damping, self.baseline, reset_seed(seed, 'baseline', 0))
            row['baseline_safe'] = baseline['contact_ticks'] == 0
            row['physical_bank_seconds'] += baseline['physical_seconds']
            np.savez_compressed(raw_dir / 'baseline.npz', trace=baseline['trace'])
            if abs(baseline['physical_seconds']-2.) > 1e-8:
                raise ValueError('Baseline cost changed')
            for a in ACTIONS:
                for r in range(repeats):
                    # Independent reset noise for every (case, action, occurrence).
                    result = self.plant.run(damping, self.profiles[a], reset_seed(seed, a, r))
                    row['physical_bank_seconds'] += result['physical_seconds']
                    if abs(result['physical_seconds']-COST[a]/2) > 1e-8:
                        raise ValueError('Inherited action cost changed')
                    np.savez_compressed(raw_dir / f'{a}-{r}.npz', trace=result['trace'])
                    values = result['slope'] if a == 'probe' else result['rms_rad']
                    row['observations'][a].append({'values': values, 'safe': result['contact_ticks'] == 0,
                                                  'saturation_ticks': result['saturation_ticks']})
        except Exception as exc:
            row['failed'] = f'{type(exc).__name__}: {exc}'
        return row
