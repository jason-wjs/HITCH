DRAWER_JOINT = "drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0_joint_0"


def run_teacher(env, spec):
    visible = None
    pulls = 0
    target = 0.95

    # Offset the stance to bring the handle closer to one shoulder.
    # If the hook slips, try a closer stance on the opposite side.
    for stand_dist, lateral_offset in ((0.30, 0.12), (0.27, -0.12)):
        if env.is_terminal():
            break

        env.approach_and_look(
            DRAWER_JOINT,
            stand_dist=stand_dist,
            lateral_offset=lateral_offset,
            is_articulated=True,
        )
        if env.is_terminal():
            break

        visible = bool(env.oracle.query_visibility(DRAWER_JOINT)["visible"])
        if visible:
            pulls += 1
            env.articulate_joint(
                DRAWER_JOINT,
                target_fraction=target,
                hand="auto",
                pull_steps=3,
                stand_dist=stand_dist,
            )
            if env.is_terminal():
                break
            if env.oracle.query_articulated(DRAWER_JOINT)["open_fraction"] >= target:
                break

    drawer = env.oracle.query_articulated(DRAWER_JOINT)
    return {
        "handle_visible": visible,
        "pull_attempts": pulls,
        "open_fraction": float(drawer["open_fraction"]),
    }
