def run_teacher(env, spec):
    role, hand = "apple", "right"
    diagnostics = {}

    if env.is_terminal():
        return diagnostics

    env.approach_and_look(role, stand_dist=0.40)
    if env.is_terminal():
        return diagnostics

    env.grasp_aligned(role, hand=hand, preset="power", palm="angled", stand_dist=0.38)
    if env.is_terminal():
        return diagnostics

    diagnostics["contact_dist_m"] = env.oracle.query_contact(role, side=hand)
    env.lift_and_hold(hand, delta_z=0.34, hold_s=1.2)
    return diagnostics
