"""Scripted 'pick domino B, stack it on domino A' for STANDING dominoes (small face on small face).
Closed loop on the MEASURED tool position (joint states -> FK), exactly what the real robot gives you."""
import numpy as np
from omx4_stand_env import GRIP_OPEN, GRIP_CLOSE

TRAVEL_Z = 0.078        # tool stays vertical only up to ~0.08-0.09 m tip height (4-DOF), so carry low
GRASP_TIP_Z = 0.014     # fingertip height above the table when pinching (lower half of the 48 mm domino)
HELD_TIP_TO_BOTTOM = 0.0200   # measured: while pinched, B's bottom edge sits ~20 mm below the fingertip site (pads push the hand up ~6 mm on closing)
PLACE_GAP = 0.0015      # B's bottom ends this far above A's top when released
CARRY_SPEED = 0.35      # fraction of max step while holding B (limits swinging)


def goto(env, target, grip, tol=0.0012, max_steps=220, speed=1.0, frames=None, every=0):
    for _ in range(max_steps):
        err = target - env.ee_pos                      # measured tool position (joint states -> FK)
        if np.linalg.norm(err) < tol:
            return True
        # progress of the commanded target + a slow integral correction of the measured error (removes gravity sag
        # without the oscillation you get from feeding the full measured error back every step)
        a = ((target - env.ee_target) + 0.25 * err) / env.max_delta
        n = np.abs(a).max()
        if n > speed:
            a = a * (speed / n)
        env.step(a, grip)
        if frames is not None and every and env.t % every == 0:
            frames.append(env.render())
    return False


def hold(env, grip, n=10, frames=None, every=0):
    for _ in range(n):
        env.step(np.zeros(3), grip)
        if frames is not None and every and env.t % every == 0:
            frames.append(env.render())


def stack_b_on_a(env, b_xy_est=None, a_xy_est=None, frames=None, every=0, place_dxy=(0.0, 0.0)):
    """b_xy_est / a_xy_est: positions as the camera sees them (default: ground truth)."""
    a_true, _ = env.domino_pose(0); b_true, _ = env.domino_pose(1)
    bx, by = (b_true[:2] if b_xy_est is None else b_xy_est)
    ax, ay = (a_true[:2] if a_xy_est is None else a_xy_est)
    ax += place_dxy[0]; ay += place_dxy[1]
    kw = dict(frames=frames, every=every)
    H = env.size[2]
    ok = goto(env, np.array([bx, by, TRAVEL_Z]), GRIP_OPEN, **kw)
    ok &= goto(env, np.array([bx, by, GRASP_TIP_Z]), GRIP_OPEN, speed=0.6, **kw)
    hold(env, GRIP_CLOSE, 14, **kw)
    # B's bottom is still on the table (z=0), so the tool height measured right after closing IS the bottom-to-tip distance
    held = float(np.clip(env.ee_pos[2], 0.0, 0.03))
    # B did not move while the pads closed, so (tool xy at closing) - (B xy seen by the camera) = how far B sits off-centre in the hand
    off = env.ee_pos[:2] - np.array([bx, by])
    ok &= goto(env, np.array([bx, by, TRAVEL_Z]), GRIP_CLOSE, speed=CARRY_SPEED, **kw)
    ax_t, ay_t = ax + off[0], ay + off[1]                  # shift the target so that B (not the tool) ends up over A
    ok &= goto(env, np.array([ax_t, ay_t, TRAVEL_Z]), GRIP_CLOSE, speed=CARRY_SPEED, **kw)
    ok &= goto(env, np.array([ax_t, ay_t, H + PLACE_GAP + held]), GRIP_CLOSE, speed=0.3, **kw)
    for g in np.linspace(GRIP_CLOSE, GRIP_OPEN, 10):      # open slowly so the pads do not flick B
        hold(env, g, 2, **kw)
    hold(env, GRIP_OPEN, 4, **kw)
    ok &= goto(env, np.array([ax_t, ay_t, TRAVEL_Z]), GRIP_OPEN, **kw)
    return bool(ok)
