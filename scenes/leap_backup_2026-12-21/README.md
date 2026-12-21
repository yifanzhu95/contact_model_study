# LEAP hand before the RL calibration (backup, 2026-12-21)

These are the four hand files from `scenes/leap/` as of commit 1ee571b, before the
RL handoff's calibrated servos were applied: every finger joint used the
`<position kp="3" kv="0.01">` default, armature 0.001, no frictionloss and no torque limit.

Their mesh paths (`meshdir="./leap_hand/assets/"`) are relative to `scenes/leap/`, so they
only load if copied back there. The calibrated originals, with the first-order lag filter
and 16 actuator states that `scenes/leap` leaves out, are `scenes/rl/models/hand_*.xml`.
