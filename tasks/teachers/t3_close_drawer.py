DRAWER_JOINT = "drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0_joint_0"


def run_teacher(env, spec):
    """Approach the drawer and push it to the closed end of its slide."""
    diagnostics = {}

    if not env.is_terminal():
        env.approach_and_look(DRAWER_JOINT, stand_dist=0.30, is_articulated=True)

    if not env.is_terminal():
        visible = bool(env.oracle.query_visibility(DRAWER_JOINT)["visible"])
        diagnostics["visible_before_push"] = visible
        if visible:
            env.articulate_joint(DRAWER_JOINT, target_fraction=0.0, stand_dist=0.30)

    state = env.oracle.query_articulated(DRAWER_JOINT)
    diagnostics["open_fraction"] = float(state["open_fraction"])
    return diagnostics
