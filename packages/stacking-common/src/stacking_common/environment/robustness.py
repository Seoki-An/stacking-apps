"""Placement robustness under sustained horizontal COM forces."""

from dataclasses import dataclass, replace
from collections.abc import Mapping

import numpy as np


@dataclass(frozen=True)
class PlaceStabilityConfig:
    enabled: bool = False
    n_noise: int = 0
    rotation_weight: float = 0.0
    fail_displacement: float | None = None
    reject_failed_trials: bool = False
    settling_position_tolerance: float = 0.0
    settling_rotation_tolerance_deg: float = 0.0
    contact_hops: int | None = None
    # Platform profiles set the force as a fraction of the candidate weight.
    force_ratio: float = 0.0
    force_duration: float = 1.0

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError('place_stability.enabled must be boolean')
        if not isinstance(self.reject_failed_trials, bool):
            raise ValueError('place_stability.reject_failed_trials must be boolean')
        if type(self.n_noise) is not int or self.n_noise < 0:
            raise ValueError('place_stability.n_noise must be a non-negative integer')
        if self.contact_hops is not None and (
                type(self.contact_hops) is not int or self.contact_hops < 0):
            raise ValueError('place_stability.contact_hops must be null or a non-negative integer')
        if (not np.isfinite(self.force_duration) or self.force_duration <= 0
                or isinstance(self.force_duration, bool)):
            raise ValueError('place_stability.force_duration must be finite and positive')
        if (self.force_ratio is None or isinstance(self.force_ratio, bool)
                or not np.isfinite(self.force_ratio) or self.force_ratio < 0):
            raise ValueError('place_stability.force_ratio must be finite and non-negative')
        limits = (self.rotation_weight,
                  self.settling_position_tolerance, self.settling_rotation_tolerance_deg)
        if self.fail_displacement is not None:
            limits += (self.fail_displacement,)
        for value in limits:
            if value is None or not np.isfinite(value) or value < 0:
                raise ValueError('place_stability limits and deviations must be finite and non-negative')

    @classmethod
    def from_mapping(cls, values):
        if not isinstance(values, Mapping):
            raise TypeError('reward.place_stability must be a mapping')
        values = dict(values)
        obsolete = {'position_std', 'rotation_std_deg', 'linear_velocity_std',
                    'angular_velocity_std_deg', 'linear_velocity_magnitude', 'seed'}
        legacy = obsolete.intersection(values)
        if legacy:
            # Older force-profile snapshots serialized unused velocity defaults.
            # Read those without restoring a velocity mode or changing a replay.
            if (values.get('force_ratio') is None
                    or any(key in values for key in ('position_std', 'rotation_std_deg'))
                    or values.get('linear_velocity_magnitude') is not None
                    or np.any(np.asarray(values.get('linear_velocity_std', 0)) != 0)
                    or values.get('angular_velocity_std_deg', 0) != 0):
                raise ValueError('initial-velocity/pose-noise place_stability settings are obsolete; '
                                 'configure force_ratio and force_duration')
            for key in legacy:
                values.pop(key)
        return cls(**values)

    @property
    def active(self):
        return self.enabled and self.n_noise > 0

    def failed(self, displacement, trial_failure_reasons=()):
        if not self.active:
            return False
        # Invalid simulations and excessive excursions always reject.
        if not np.isfinite(displacement) or any(
                (reason or '').startswith('simulation_cuda_')
                or reason in ('excursion_limit', 'nonfinite_simulation', 'incomplete_robustness_history')
                for reason in trial_failure_reasons):
            return True
        return bool(
            (self.reject_failed_trials and any(
                reason not in (None, 'bounded_rocking') for reason in trial_failure_reasons))
            or (self.fail_displacement is not None and displacement > self.fail_displacement)
        )


def pose_displacement(initial, final, rotation_weight):
    """Metres of translation plus angular distance weighted in metres/radian."""
    if not np.all(np.isfinite(final)):
        return float('inf')
    distance = float(np.linalg.norm(final[:3] - initial[:3]))
    if rotation_weight > 0:
        a = initial[3:] / np.linalg.norm(initial[3:])
        b = final[3:] / np.linalg.norm(final[3:])
        distance += rotation_weight * 2 * np.arccos(np.clip(abs(a @ b), 0.0, 1.0))
    return float(distance)


def pose_window_extent(poses):
    """Conservative translation/rotation diameters; invariant to quaternion sign.

    Bounding-box diagonals bound every pairwise distance without an O(N^2)
    comparison. The quaternion chord bound is converted to an angle in radians.
    """
    poses = np.asarray(poses, dtype=float)
    position = float(np.linalg.norm(np.ptp(poses[:, :3], axis=0)))
    q = poses[:, 3:] / np.linalg.norm(poses[:, 3:], axis=1)[:, None]
    q = np.where((q @ q[0])[:, None] < 0, -q, q)
    angle = min(np.pi, 4 * np.arcsin(min(1., np.linalg.norm(np.ptp(q, axis=0)) / 2)))
    return position, float(angle)


def trial_outcome(initial, poses, config, phase, *, energy_settled):
    """Peak excursion penalty and terminal-window classification of a trial.

    `poses` contains every completed integration step, excluding the initial
    pose. Neither a large excursion followed by a return nor missing history
    can pass as a small final displacement.
    """
    import stacking_core as core

    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 2 or poses.shape[1:] != (7,):
        return float('inf'), 'nonfinite_simulation'
    peak = core.peak_excursion(np.asarray(initial, dtype=float), poses,
                               float(config.rotation_weight))
    if not np.isfinite(peak):
        return float('inf'), 'nonfinite_simulation'
    if config.fail_displacement is not None and peak > config.fail_displacement:
        return peak, 'excursion_limit'
    if energy_settled:
        return peak, None
    window = phase.extra_steps + 1
    if (config.settling_position_tolerance > 0 and config.settling_rotation_tolerance_deg > 0
            and len(poses) >= window
            and (len(poses) - phase.extra_steps) * phase.dt > phase.min_time):
        position, angle = pose_window_extent(poses[-window:])
        if (position <= config.settling_position_tolerance
                and angle <= np.deg2rad(config.settling_rotation_tolerance_deg)):
            return peak, 'bounded_rocking'
    return peak, 'not_settled'


def robustness_dynamic_entities(backend, snapshot, action, contacts):
    """Select movable stones using the final nominal, undirected contact graph.

    Static bodies (including ground) cannot connect neighborhoods. The selected
    set stays fixed throughout a trial; distant bodies retain collision geometry.
    A missing setting preserves full-scene behavior for older saved profiles.
    """
    dynamic = {body.id for body in snapshot.bodies
               if body.mobility == backend.core.Mobility.DYNAMIC}
    hops = backend.place_stability.contact_hops
    if hops is None:
        return dynamic
    adjacency = {entity: set() for entity in dynamic}
    for contact in contacts:
        first, second = int(contact['entity_first']), int(contact['entity_second'])
        if first in adjacency and second in adjacency:
            adjacency[first].add(second)
            adjacency[second].add(first)
    active = {backend.scene_builder.entity_id(action.object_index)} & dynamic
    frontier = active.copy()
    for _ in range(hops):
        if not frontier:
            break
        frontier = set().union(*(adjacency[entity] for entity in frontier)) - active
        active.update(frontier)
    return active


def disturbance_scene(backend, snapshot, dynamic_entities=None):
    """Keep nominal poses, freeze distant stones, and start all bodies at rest."""
    zero = np.zeros(3)
    bodies = [backend.core.BodyInstance(
        body.id, body.model, body.pose,
        linear=zero,
        angular=zero,
        mobility=(backend.core.Mobility.STATIC
                  if dynamic_entities is not None
                  and body.mobility == backend.core.Mobility.DYNAMIC
                  and body.id not in dynamic_entities else body.mobility),
    ) for body in snapshot.bodies]
    return backend.core.SceneSnapshot(snapshot.frame_id, bodies)


def disturbance_forces(backend, snapshot, action, trial):
    """World-frame force alpha*m*|g| at the candidate COM, with no applied torque."""
    config = backend.place_stability
    if config.force_ratio == 0:
        return {}
    entity = backend.scene_builder.entity_id(action.object_index)
    body = next(body for body in snapshot.bodies if body.id == entity)
    theta = 2 * np.pi * trial / config.n_noise
    direction = np.array([np.cos(theta), np.sin(theta), 0.])
    physics = (backend.simulation_config if backend.simulation_config is not None
               else backend.core.SimulationConfig())
    return {entity: config.force_ratio * body.model.mass *
            np.linalg.norm(physics.gravity) * direction}


def disturbance_force_steps(config, dt):
    return max(1, int(np.ceil(config.force_duration / dt - 1e-9)))


def disturbance_phase(backend, state):
    phase = backend.config.structural
    extra = phase.extra_steps
    if len(state.placed_object_indices) + 1 == len(backend.object_ids):
        extra = phase.final_extra_steps or 2 * extra
    dt = 2 * phase.dt
    minimum = phase.min_time
    minimum = max(minimum, disturbance_force_steps(backend.place_stability, dt) * dt)
    if minimum >= phase.max_time:
        raise ValueError('place_stability.force_duration must leave time for recovery before max_time')
    return replace(phase, dt=dt, extra_steps=extra, min_time=minimum)


def scene_trial_outcome(initial, histories, config, phase, *, energy_settled):
    """Worst excursion across dynamic bodies; every body must recover."""
    outcomes = [trial_outcome(pose, histories[entity], config, phase,
                             energy_settled=energy_settled)
                for entity, pose in initial.items()]
    peak = max((value for value, _ in outcomes), default=float('inf'))
    reasons = {reason for _, reason in outcomes}
    for reason in ('nonfinite_simulation', 'excursion_limit', 'not_settled', 'bounded_rocking'):
        if reason in reasons:
            return peak, reason
    return peak, None


def evaluate_place_stability(backend, state, action, snapshot, contacts=()):
    config = backend.place_stability
    if not config.active:
        return 0., [], []
    dynamic = robustness_dynamic_entities(backend, snapshot, action, contacts)
    outcomes = [_simulate_disturbance(backend, state, action, snapshot, dynamic, trial)
                for trial in range(config.n_noise)]
    values, reasons = map(list, zip(*outcomes))
    return max(values), values, reasons


def _simulate_disturbance(backend, state, action, snapshot, dynamic_entities, trial=0):
    scene = disturbance_scene(backend, snapshot, dynamic_entities)
    simulator = backend._new_simulator()
    phase = disturbance_phase(backend, state)
    bodies = [body for body in scene.bodies if body.mobility == backend.core.Mobility.DYNAMIC]
    initial = {body.id: np.asarray(body.pose) for body in bodies}
    histories = {body.id: [] for body in bodies}
    forces = disturbance_forces(backend, snapshot, action, trial)
    force_steps = disturbance_force_steps(backend.place_stability, phase.dt)
    settled_steps = 0
    for step in range(int(np.floor(phase.max_time / phase.dt + 1e-9)) + 1):
        scene = (simulator.step(scene, phase.dt, external_forces=forces)
                 if forces and step < force_steps else simulator.step(scene, phase.dt)).snapshot
        energies = []
        for body in bodies:
            pose = np.asarray(scene.body_pose(body.id), dtype=float)
            v = np.asarray(scene.body_linear_velocity(body.id))
            w = np.asarray(scene.body_angular_velocity(body.id))
            energy = float(v @ v + w @ np.asarray(body.model.inertia) @ w / body.model.mass)
            if not np.all(np.isfinite(pose)) or not np.isfinite(energy):
                return float('inf'), 'nonfinite_simulation'
            histories[body.id].append(pose.copy())
            energies.append(energy)
        quiet = max(energies, default=float('inf')) < phase.energy_threshold
        settled_steps = settled_steps + 1 if quiet and (step + 1) * phase.dt > phase.min_time else 0
        if settled_steps >= phase.extra_steps:
            break
        limit = backend.place_stability.fail_displacement
        if limit is not None and any(pose_displacement(initial[e], h[-1],
                backend.place_stability.rotation_weight) > limit for e, h in histories.items()):
            break
    return scene_trial_outcome(initial, histories, backend.place_stability, phase,
                               energy_settled=settled_steps >= phase.extra_steps)
