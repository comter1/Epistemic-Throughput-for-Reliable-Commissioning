"""Real Panda executions and observable evidence for a gateway upgrade."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from cgx.env.system import System, generate_task
from cgx.graphs.generator import validate_graph
from cgx.observation.clocks import stable_seed
from cgx.observation.wire import EVENT


STAGES = ('ingress', 'debounce', 'resample', 'handoff', 'mailbox')
TAPS = tuple(f'{node}:out' for node in ('encoder', *STAGES))
STAGE_TAPS = tuple(zip(TAPS[:-1], TAPS[1:], strict=True))
PAIRS = tuple(combinations(TAPS, 2))
SECONDS_PER_RUN = 10
TAP_LIMIT = 2
PREVIEW_HZ = 10
CAPTURE_HZ = 100
FAULT_LIMIT_MS = 40
MIN_MATCHES = 100
PREVIEW_BIN_MRAD = 2.0
BENIGN_DELAYS = (0, 1, 2)
REGRESSED_DELAYS = (5, 6, 7, 8, 9)


def gateway_graph():
    """Five state buffers on one gateway clock, followed by the stock servo path."""
    nodes, edges = [], []
    path = [('encoder', 'sensor'), *((name, 'cache') for name in STAGES),
            ('servo', 'controller'), ('drive_units', 'adapter'),
            ('drive_queue', 'queue'), ('drive', 'actuator')]
    for index, (name, kind) in enumerate(path):
        ports = []
        if index:
            state = index <= len(STAGES) + 1
            ports.append({'name': 'in', 'direction': 'in', 'channels': list(range(7)),
                          'width': 14 if state else 7,
                          'unit': 'state_rad' if state else 'command_rad'})
            edges.append({'source': path[index - 1][0], 'source_port': 'out',
                          'target': name, 'target_port': 'in',
                          'relation': 'state_flow' if state else 'command_flow'})
        if index < len(path) - 1:
            state = index <= len(STAGES)
            ports.append({'name': 'out', 'direction': 'out', 'channels': list(range(7)),
                          'width': 14 if state else 7,
                          'unit': 'state_rad' if state else 'command_rad'})
        nominal = {'scale': 1., 'offset': 0.} if kind == 'adapter' else {}
        nodes.append({'id': name, 'type': kind, 'ports': ports, 'nominal': nominal,
                      'clock_domain': 'gateway' if index <= len(STAGES) else 'robot'})
    graph = {'schema_version': 'cgx.graph.v1', 'nodes': nodes, 'edges': edges,
             'clock_domains': ['robot', 'gateway'], 'sample_rates_hz': [10, 50, 100]}
    validate_graph(graph)
    return graph


GRAPH = gateway_graph()


@dataclass(frozen=True)
class Case:
    seed: int
    stage: int | None
    delays: tuple[int, ...]


def draw_case(seed, *, healthy=False):
    rng = np.random.default_rng(stable_seed(seed, 'gateway-delays'))
    delays = rng.choice(BENIGN_DELAYS, size=len(STAGES))
    stage = None if healthy else int(rng.integers(len(STAGES)))
    if stage is not None:
        delays[stage] = rng.choice(REGRESSED_DELAYS)
    return Case(seed, stage, tuple(map(int, delays)))


def open_case(case, asset_dir):
    rng = np.random.default_rng(stable_seed(case.seed, 'gateway-clocks'))
    clock_offsets = {clock: float(rng.uniform(-20, 20)) for clock in GRAPH['clock_domains']}
    config = {'fault_family': 'healthy', 'fault_node': None, 'severity': None,
              'observer_offsets_ms': clock_offsets,
              'streams': {'noise': stable_seed(case.seed, 'gateway-observation')}}
    system = System(GRAPH, config, generate_task(stable_seed(case.seed, 'gateway-task')),
                    asset_path=asset_dir)
    for name, delay in zip(STAGES, case.delays, strict=True):
        system.modules[name].delay_ticks = delay
    return system


def traces(observation, taps):
    selected = {port: [] for port in taps}
    for record in observation['records']:
        if record['port'] in selected:
            selected[record['port']].append(record)
    return selected


def preview(observation):
    """Coarse polled position deltas on the common gateway clock."""
    sampled = traces(observation, TAPS)
    scores = []
    for left, right in STAGE_TAPS:
        a, b = sampled[left], sampled[right]
        if not a or len(a) != len(b):
            raise RuntimeError('Gateway polls are incomplete')
        time_a = np.array([event['local_time_s'] for event in a])
        time_b = np.array([event['local_time_s'] for event in b])
        if np.max(np.abs(time_a - time_b)) > .01:
            raise RuntimeError('The common-clock gateway polls did not align')
        qa = np.array([event['values'][:7] for event in a])
        qb = np.array([event['values'][:7] for event in b])
        rms_mrad = 1000 * np.sqrt(np.mean((qa - qb) ** 2))
        scores.append(int(np.rint(rms_mrad / PREVIEW_BIN_MRAD)))
    return tuple(scores)


def choose_recheck(scores):
    """Route using only the purchased preview."""
    return STAGE_TAPS[int(np.argmax(scores))]


def unique_times(records):
    times, repeated = {}, set()
    for event in records:
        if event['missing']:
            continue
        token = event['message_token']
        if token in times:
            repeated.add(token)
        else:
            times[token] = event['local_time_s']
    return {token: stamp for token, stamp in times.items() if token not in repeated}


def proof(observation, taps):
    """Certify a local stage only with matching IDs acquired on both its boundaries."""
    sampled = traces(observation, taps)
    times = {port: unique_times(events) for port, events in sampled.items()}
    result = {}
    for index, (left, right) in enumerate(STAGE_TAPS):
        if left not in times or right not in times:
            continue
        a, b = times[left], times[right]
        delta = [1000 * (b[token] - stamp) for token, stamp in a.items() if token in b]
        median = float(np.median(delta)) if delta else None
        result[index] = {'matched_packets': len(delta), 'median_ms': median,
                         'verified': len(delta) >= MIN_MATCHES and median > FAULT_LIMIT_MS}
    return result


def safe(result):
    return not any(result.metrics[key] for key in ('joint_limit_violations',
                                                   'command_limit_violations',
                                                   'prohibited_contacts'))


def byte_charge(observation, taps):
    observed_ports = set(taps) | {'external:out'}
    return EVENT.size * sum(event['port'] in observed_ports for event in observation['records'])


def measure_case(seed, asset_dir, *, healthy=False):
    case = draw_case(seed, healthy=healthy)
    system = open_case(case, asset_dir)
    initial = system.run(execution_index=0)
    polls = system.run(TAPS, PREVIEW_HZ, execution_index=1)
    captures = [system.run(TAPS, CAPTURE_HZ, execution_index=index) for index in (1, 2)]
    for execution in (initial, polls, *captures):
        if execution.metrics['simulated_seconds'] != SECONDS_PER_RUN:
            raise RuntimeError('An execution did not consume the declared replay interval')
    return {
        'seed': seed, 'regressed_stage': case.stage,
        'preview': preview(polls.observation),
        'preview_10hz_proof': list(proof(polls.observation, TAPS).values()),
        'rechecks': [list(proof(recheck.observation, TAPS).values()) for recheck in captures],
        'safe': [safe(execution) for execution in (initial, polls, *captures)],
        'task_pass': [execution.metrics['task_pass'] for execution in (initial, polls, *captures)],
        'initial_bytes': len(initial.wire),
        'preview_bytes': len(polls.wire),
        'pair_bytes': [
            [byte_charge(recheck.observation, pair) for pair in PAIRS]
            for recheck in captures
        ],
    }
