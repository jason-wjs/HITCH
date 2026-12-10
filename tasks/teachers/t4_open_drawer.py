def run_teacher(env, spec):
    joint = env.oracle.list_roles()["articulated"]
    stand_dist = 0.46
    visible = None

    if not env.is_terminal():
        env.approach_and_look(joint, stand_dist=stand_dist, is_articulated=True)
        if not env.is_terminal():
            visible = bool(env.oracle.query_visibility(joint)["visible"])
            if visible:
                env.articulate_joint(
                    joint, target_fraction=0.95, hand="auto",
                    pull_steps=3, stand_dist=stand_dist,
                )

    drawer = env.oracle.query_articulated(joint)
    return {
        "visible_before_pull": visible,
        "open_fraction": float(drawer["open_fraction"]),
        "drawer_position_m": float(drawer["qpos"]),
    }
