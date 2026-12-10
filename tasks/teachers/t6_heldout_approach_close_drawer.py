def run_teacher(env, spec):
    joint = "drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0_joint_0"
    visible = None

    for stand_dist in (0.40, 0.30):
        if env.is_terminal():
            break
        env.approach_and_look(joint, stand_dist=stand_dist, is_articulated=True)
        if env.is_terminal():
            break

        visible = bool(env.oracle.query_visibility(joint)["visible"])
        if visible:
            env.articulate_joint(joint, target_fraction=0.0, stand_dist=0.30)
            break

    return {
        "visible_before_push": visible,
        "open_fraction": float(env.oracle.query_articulated(joint)["open_fraction"]),
    }
