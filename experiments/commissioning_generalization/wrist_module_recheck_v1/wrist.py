"""Local MuJoCo experiment for post-replacement wrist requalification."""

import math
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np

from cgx.env.system import HOME
from payload_change_v1.physics import DEFAULT_CONTROLLER, Dynamics, model_xml


AXES = np.array([4, 6])  # Panda joints 5 and 7
DT = .01
SETTLE = .5
BASELINE = 2.
PROBE = 2. + SETTLE
VERIFY = 4. + SETTLE
CAP = BASELINE + PROBE + 2 * VERIFY
VELOCITY_LIMIT = 1.5


@dataclass(frozen=True)
class Profile:
    name: str
    amplitude: tuple[float, float]
    hz: float
    duration: float
    alternate: tuple[float, float] | None = None
    switch_after: float = 2.


def reference(time: float, profile: Profile):
    values = np.asarray(profile.amplitude)
    if profile.alternate is not None and time >= SETTLE + profile.switch_after:
        time -= profile.switch_after
        values = np.asarray(profile.alternate)
    angle = max(0., time - SETTLE) * 2 * math.pi * profile.hz
    omega = 2 * math.pi * profile.hz
    sine, cosine = math.sin(angle), math.cos(angle)
    q, dq, ddq = HOME.copy(), np.zeros(7), np.zeros(7)
    q[AXES] += values * sine**3
    dq[AXES] = values * 3 * sine**2 * cosine * omega
    ddq[AXES] = values * (6 * sine * cosine**2 - 3 * sine**3) * omega**2
    return q, dq, ddq


def direction(degrees, amplitude=.19, hz=1., duration=VERIFY):
    angle = math.radians(degrees)
    return Profile(f'direction_{degrees:03}', (amplitude * math.cos(angle), amplitude * math.sin(angle)), hz, duration)


B0 = Profile('rest_checkout', (0., 0.), 0., BASELINE)
LOW_PROBE = direction(45, amplitude=.14, hz=.5, duration=PROBE)
DIRECTIONS = tuple(direction(degrees, amplitude=.19) for degrees in range(0, 360, 15))
FAST_DIRECTIONS = tuple(Profile(f'fast_{degrees:03}', direction(degrees, amplitude=.205).amplitude,
                                1., VERIFY) for degrees in range(0, 360, 15))
PACKED = tuple(Profile(f'packed_{axis}_{seconds}', first, 1., VERIFY, second, seconds)
               for axis, first, second in ((5, (.205, 0.), (0., .205)), (7, (0., .205), (.205, 0.)))
               for seconds in (1., 2., 3.))
PROFILES = DIRECTIONS + FAST_DIRECTIONS + PACKED


@lru_cache(maxsize=None)
def reference_grid(profile: Profile):
    return tuple(reference(tick * DT, profile) for tick in range(round(profile.duration / DT)))


class Plant:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(model_xml())
        self.nominal = Dynamics()
        self.kp = np.asarray(DEFAULT_CONTROLLER['kp'])
        self.kd = np.asarray(DEFAULT_CONTROLLER['kd'])
        self.limits = self.nominal.limits
        self.max_slew = np.asarray(DEFAULT_CONTROLLER['slew_limit']) * DT
        np.testing.assert_array_equal(self.model.dof_damping[AXES], [1., 1.])

    def run(self, damping, profile, seed):
        rng = np.random.default_rng(seed)
        model = self.model
        model.dof_damping[AXES] = damping
        data = mujoco.MjData(model)
        data.qpos[:] = HOME
        # A stationary interlock checkout precedes moving trials. Encoder noise
        # is logged in this checkout. Only moving trials close the tracking loop.
        moving = profile is not B0
        if moving:
            data.qpos[:] += rng.normal(0., 1e-4, size=7)
        last = self.nominal.inverse(HOME, np.zeros(7), np.zeros(7))
        data.ctrl[:] = last
        mujoco.mj_forward(model, data)
        observed, reference_vel, tracking = [], [], []
        contact = saturation = 0
        for tick, (goal, goal_v, goal_a) in enumerate(reference_grid(profile)):
            t = tick * DT
            q = data.qpos + rng.normal(0., 1e-4, size=7)
            dq = data.qvel + rng.normal(0., 1e-3, size=7)
            if moving:
                desired = self.nominal.inverse(q, dq, goal_a) + self.kp * (goal - q) + self.kd * (goal_v - dq)
                bounded = np.clip(desired, -self.limits, self.limits)
                last = np.clip(bounded, last - self.max_slew, last + self.max_slew)
                data.ctrl[:] = last
                saturation += int(np.any(abs(desired) > self.limits))
            mujoco.mj_step(model, data, nstep=5)
            contact += int(data.ncon > 0)
            if (not np.isfinite(data.qpos).all()) or np.any(data.qpos < model.jnt_range[:, 0]) or np.any(data.qpos > model.jnt_range[:, 1]):
                raise RuntimeError('A test left the modeled joint envelope')
            if t >= (SETTLE if moving else 0.):
                tracking.append(goal[AXES] - q[AXES])
                reference_vel.append(goal_v[AXES])
                observed.append(np.r_[q, dq, last, data.qpos])
                if np.linalg.norm(goal_v[AXES]) > VELOCITY_LIMIT + 1e-9:
                    raise ValueError('A declared wrist trajectory exceeds its velocity envelope')
        tracking, reference_vel = np.asarray(tracking), np.asarray(reference_vel)
        active = np.abs(reference_vel) > .015
        moving_rms = np.sqrt(np.sum((tracking * active)**2, axis=0) /
                             np.maximum(active.sum(axis=0), 1))
        return {'rms_rad': np.sqrt(np.mean(tracking**2, axis=0)).tolist(),
                'active_rms_rad': moving_rms.tolist(),
                'slope': (np.sum(reference_vel * tracking, axis=0) /
                          np.maximum(1e-10, np.sum(reference_vel**2, axis=0))).tolist(),
                'contact_ticks': contact, 'saturation_ticks': saturation, 'physical_seconds': float(data.time),
                'trace': np.asarray(observed)}


if __name__ == '__main__':
    plant = Plant()
    selected = (B0, LOW_PROBE, DIRECTIONS[0], DIRECTIONS[3], DIRECTIONS[6], *PACKED)
    for damping in ((1., 1.), (3., 1.), (4., 1.), (5., 1.), (1., 3.), (1., 4.), (1., 5.)):
        print(damping)
        for action in selected:
            data = plant.run(damping, action, 21429)
            print(action.name, 'rms_deg', np.round(np.degrees(data['rms_rad']), 3),
                  'lag', np.round(data['slope'], 6), 'contact', data['contact_ticks'], 'saturation', data['saturation_ticks'])
