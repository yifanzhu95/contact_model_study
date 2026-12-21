"""Engineering validity envelope, independent of the simulator and of reward values."""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class Envelope:
    distance_m: float = 1.0
    linear_speed_m_s: float = 20.0
    angular_speed_rad_s: float = 1000.0
    quaternion_norm_error: float = 0.05

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError('Envelope limits must be positive and finite')


NONFINITE = 1
DISTANCE = 32
LINEAR_SPEED = 64
ANGULAR_SPEED = 128
QUATERNION = 256
REASONS = {NONFINITE: 'nonfinite_q_or_v', DISTANCE: 'distance_envelope',
           LINEAR_SPEED: 'linear_speed_envelope', ANGULAR_SPEED: 'angular_speed_envelope',
           QUATERNION: 'quaternion_representation_envelope'}


def classify_first_onsets(tape, first, envelope_first):
    """Label the first event, even if a finite explosion becomes nonfinite later."""
    tape=np.asarray(tape)
    first,envelope_first=[np.asarray(x,dtype=np.int64) for x in (first,envelope_first)]
    finite=np.zeros(len(first),dtype=bool)
    nonfinite=np.zeros(len(first),dtype=bool)
    for w,k in enumerate(first):
        if k < 0:
            continue
        numerical_finite=np.isfinite(tape[k,w,:105]).all()
        finite[w]=numerical_finite and envelope_first[w]==k
        nonfinite[w]=not numerical_finite
    return finite,nonfinite


def classify_numpy(q, v, goals, limits=Envelope()):
    q, v, goals = [np.asarray(x, dtype=np.float64) for x in (q, v, goals)]
    if q.ndim != 2 or q.shape[1] != 23 or v.shape != (len(q), 22) or goals.shape[0] != len(q):
        raise ValueError('Expected q[N,23], v[N,22], goals[N,>=3]')
    bits = np.zeros(len(q), np.int32)
    bits[~(np.isfinite(q).all(1) & np.isfinite(v).all(1) & np.isfinite(goals).all(1))] |= NONFINITE
    with np.errstate(invalid='ignore', over='ignore'):
        distance = np.linalg.norm(q[:, 16:19] - goals[:, :3], axis=1)
        linear = np.linalg.norm(v[:, 16:19], axis=1)
        angular = np.linalg.norm(v[:, 19:22], axis=1)
        norm = np.linalg.norm(q[:, 19:23], axis=1)
        bits[distance > limits.distance_m] |= DISTANCE
        bits[linear > limits.linear_speed_m_s] |= LINEAR_SPEED
        bits[angular > limits.angular_speed_rad_s] |= ANGULAR_SPEED
        bits[np.abs(norm - 1) > limits.quaternion_norm_error] |= QUATERNION
    return bits, dict(distance=distance, linear_speed=linear, angular_speed=angular, quaternion_norm=norm)


def valid_torch(q, v, goals, limits=Envelope()):
    import torch
    finite = torch.isfinite(q).all(1) & torch.isfinite(v).all(1) & torch.isfinite(goals).all(1)
    q, v, goals = q.double(), v.double(), goals.double()
    return (finite & ((q[:, 16:19] - goals[:, :3]).norm(dim=1) <= limits.distance_m)
            & (v[:, 16:19].norm(dim=1) <= limits.linear_speed_m_s)
            & (v[:, 19:22].norm(dim=1) <= limits.angular_speed_rad_s)
            & ((q[:, 19:23].norm(dim=1) - 1).abs() <= limits.quaternion_norm_error))

