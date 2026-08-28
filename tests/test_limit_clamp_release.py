"""Regression: a joint parked on its position limit must not snap on release.

Background
----------
``mink.solve_ik`` substitutes ``[ConfigurationLimit(model)]`` when it is called
with ``limits=None`` (``mink/solve_ik.py`` ``_compute_qp_inequalities``), so
GMR has always enforced ``jnt_range``.  ``ConfigurationLimit`` is a barrier on
*position* only: it parks a joint on its bound for as long as the task target
keeps pushing past it and puts no bound whatsoever on the return once the
constraint goes inactive.  ``GeneralMotionRetargeting.retarget`` takes up to
``2 * (1 + max_iter) == 22`` integration steps per call, so everything the
parked joint could not do while blocked comes out inside a single output frame.

Observed on a real clip (``left_hip_yaw_joint``, ``jnt_range`` -1.55 rad):
parked for 8 frames, then +1.9106 rad in one 20 ms frame -- 95.5 rad/s, against
a corpus whose p99.9 is 16.5 rad/s.  The fix is a uniform ``VelocityLimit``
(``max_joint_velocity``, default ``3*pi`` rad/s -- upstream GMR's own value),
which caps the per-solve displacement: the wound-up task error bleeds off over
several frames instead of one.

This test drives the scenario through the public ``retarget`` API and asserts
both halves in one run: the old behaviour still reproduces the snap when the
limit is disabled, and the shipped default bounds the per-frame step.
"""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

import mujoco as mj  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

from general_motion_retargeting.motion_retarget import (  # noqa: E402
    GeneralMotionRetargeting,
)

JOINT = "left_hip_yaw_joint"
LOWER_BOUND = -1.55  # assets/unitree_g1/g1_mocap_29dof.xml:67 range="-1.55 1.55"
LEFT_LEG = ("left_hip", "left_knee", "left_foot")

# Frames: ramp the left leg's yaw target well past the bound, hold there, then
# swing it back to the far side in a single frame.
PROFILE = np.concatenate(
    [np.linspace(0.0, -2.4, 25), np.full(10, -2.4), np.full(12, 0.6)]
)
PARK_START, PARK_END = 25, 35  # indices held against the bound


def _nominal_human_data(gmr, qpos_ref):
    """Human targets whose table-1 task poses are exactly ``FK(qpos_ref)``.

    Inverts ``scale_human_data`` then ``offset_human_data`` (the order
    ``update_targets`` applies them), so the scenario is anchored on a real
    robot pose rather than on invented numbers.  ``test_scenario_is_anchored``
    checks the inversion, so a change to either transform fails loudly here
    instead of silently weakening the scenario.
    """
    data = mj.MjData(gmr.model)
    data.qpos[:] = qpos_ref
    mj.mj_kinematics(gmr.model, data)

    un_offset = {}
    for frame_name, entry in gmr.ik_match_table1.items():
        body_name = entry[0]
        bid = mj.mj_name2id(gmr.model, mj.mjtObj.mjOBJ_BODY, frame_name)
        pos_f, quat_f = data.xpos[bid].copy(), data.xquat[bid].copy()
        rot_f = R.from_quat(quat_f, scalar_first=True)
        un_offset[body_name] = (
            pos_f - rot_f.apply(gmr.pos_offsets1[body_name]),
            (rot_f * gmr.rot_offsets1[body_name].inv()).as_quat(scalar_first=True),
        )

    root = gmr.human_root_name
    scale = gmr.human_scale_table
    scaled_root_pos = un_offset[root][0]
    root_pos = scaled_root_pos / scale[root]
    out = {root: (root_pos, un_offset[root][1])}
    for body_name, (pos, quat) in un_offset.items():
        if body_name == root:
            continue
        out[body_name] = (
            (pos - scaled_root_pos) / scale[body_name] + root_pos,
            quat,
        )
    return out


def _yawed(human_data, theta):
    """Rotate only the left-leg targets about world z through the pelvis."""
    rot_z = R.from_rotvec([0.0, 0.0, theta])
    pelvis = human_data["pelvis"][0]
    frame = {}
    for name, (pos, quat) in human_data.items():
        if name in LEFT_LEG:
            pos = pelvis + rot_z.apply(pos - pelvis)
            quat = (rot_z * R.from_quat(quat, scalar_first=True)).as_quat(
                scalar_first=True
            )
        # retarget() mutates the dict it is handed; give it fresh arrays.
        frame[name] = [np.array(pos, float), np.array(quat, float)]
    return frame


def _reference_qpos(model):
    qpos = model.qpos0.copy()
    qpos[2] = 0.8  # stand the pelvis up; qpos0 puts the model at the origin
    return qpos


def _rollout(max_joint_velocity):
    gmr = GeneralMotionRetargeting(
        "smplx", "unitree_g1", max_joint_velocity=max_joint_velocity
    )
    jid = mj.mj_name2id(gmr.model, mj.mjtObj.mjOBJ_JOINT, JOINT)
    adr = gmr.model.jnt_qposadr[jid]
    human_data = _nominal_human_data(gmr, _reference_qpos(gmr.model))
    qpos = np.array(
        [gmr.retarget(_yawed(human_data, theta)).copy() for theta in PROFILE]
    )
    return gmr, qpos[:, adr], qpos[:, 7:]


def _per_frame_bound(gmr):
    """Largest |dq| one retarget() call may produce, from the fix's own terms."""
    integrations = 2 * (1 + gmr.max_iter)  # both ik tables are active for g1
    return integrations * gmr.max_joint_velocity * gmr.model.opt.timestep


@pytest.fixture(scope="module")
def unlimited():
    return _rollout(None)


@pytest.fixture(scope="module")
def limited():
    return _rollout(3 * np.pi)


def test_scenario_is_anchored_on_a_real_robot_pose(unlimited):
    """theta = 0 must retarget back to (near) the reference pose."""
    gmr, _, dof = unlimited
    ref = _reference_qpos(gmr.model)[7:]
    assert np.abs(dof[0] - ref).max() < 0.05


def test_the_position_limit_is_never_crossed(unlimited, limited):
    """Whatever else changes, ConfigurationLimit must keep holding."""
    for _, yaw, _ in (unlimited, limited):
        assert yaw.min() >= LOWER_BOUND - 1e-9


def test_the_joint_actually_parks_on_its_bound(unlimited):
    """Without the parking there is no windup and the test proves nothing."""
    _, yaw, _ = unlimited
    parked = yaw[PARK_START:PARK_END]
    assert np.all(parked <= LOWER_BOUND + 2e-3)
    assert np.abs(np.diff(parked)).max() < 1e-3  # held, not still moving


def test_without_the_velocity_limit_the_release_is_a_super_jump(unlimited):
    """The defect, reproduced: a whole clamped excursion inside one frame."""
    gmr, yaw, dof = unlimited
    step = np.abs(np.diff(dof, axis=0))
    assert step.max() > 1.5  # rad in one 20 ms output frame -> >75 rad/s
    worst_frame = int(step.max(axis=1).argmax())
    assert PARK_END - 2 <= worst_frame <= PARK_END + 1
    # ...and it is the parked joint that snaps.
    assert np.abs(np.diff(yaw)).max() > 1.5


def test_with_the_velocity_limit_every_frame_is_bounded(limited):
    """The fix: no per-frame delta exceeds what the cap can produce."""
    gmr, yaw, dof = limited
    bound = _per_frame_bound(gmr)
    step = np.abs(np.diff(dof, axis=0))
    assert step.max() <= bound + 1e-9, (
        f"max per-frame |dq| {step.max():.4f} rad exceeds the "
        f"{bound:.4f} rad bound implied by "
        f"{gmr.max_joint_velocity:.4f} rad/s"
    )
    # The excursion is still made -- it is spread over frames, not suppressed.
    assert yaw[-1] > 0.2


def test_the_default_constructor_ships_the_fix():
    """A caller who passes nothing must get the bounded behaviour."""
    gmr = GeneralMotionRetargeting("smplx", "unitree_g1")
    assert gmr.max_joint_velocity == pytest.approx(3 * np.pi)
    kinds = [type(limit).__name__ for limit in gmr.ik_limits]
    assert kinds == ["ConfigurationLimit", "VelocityLimit"]
    assert len(gmr.ik_limits[1].indices) == gmr.model.nu == 29


def test_the_velocity_limit_reads_no_dynamics_from_the_model():
    """Revision-independence: the cap is authored, never derived.

    GMR's retarget invariance across G1 revisions rests on the solver touching
    kinematics and jnt_range only.  A limit that consumed armature, damping or
    effort would lapse that argument, so pin it: every capped value is exactly
    the number the caller passed.
    """
    cap = 1.234
    gmr = GeneralMotionRetargeting("smplx", "unitree_g1", max_joint_velocity=cap)
    assert np.allclose(gmr.ik_limits[1].limit, cap)


def test_the_limit_can_be_disabled_for_bit_exact_comparison(unlimited):
    """Pinned study clips were retargeted without it; keep that path reachable."""
    gmr, _, _ = unlimited
    assert gmr.max_joint_velocity is None
    assert [type(limit).__name__ for limit in gmr.ik_limits] == [
        "ConfigurationLimit"
    ]
