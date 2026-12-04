import pytest

from sparsify.train.recovery import RECOVERY_GRACE_AVERAGED, RecoveryGate

POLICY = "rolling_ce_v1"


def holdout(losses, top1s=None, *, start=361500):
    if top1s is None:
        top1s = [0.84] * len(losses)
    return {
        start + i * 250: {"loss": loss, "top1": top1}
        for i, (loss, top1) in enumerate(zip(losses, top1s, strict=True))
    }


def cycle_67():
    # Production extension holdout rows through the committed +1250 checkpoint.
    return holdout(
        [0.6978903605461121, 0.6916915378570556, 0.6990944641113281,
         0.691256109046936, 0.6903561363220215, 0.6895290455818176],
        [0.8352, 0.8372, 0.8379, 0.8383, 0.8387, 0.8392],
    )


def test_logged_cycle_67_ceiling_earns_an_opt_in_interval():
    rows = cycle_67()
    previous = RecoveryGate(500, 0.69, 0.835, 1250, window_trial=True)
    assert previous.decision(rows, 361500, 362750, 250)["status"] == "ceiling"

    policy = RecoveryGate(500, 0.69, 0.835, 1250, window_trial=True,
                          grace_policy=POLICY, grace_max_steps=1750)
    assert policy.decision(rows, 361500, 362500, 250) == previous.decision(rows, 361500, 362500, 250)
    assert policy.grace_eligible(rows, 361500, 362750)
    decision = policy.decision(rows, 361500, 362750, 250)
    assert decision["status"] == "continue"
    assert decision["censored"] is False
    assert decision["offset"] == 1250
    assert decision["grace_policy"] == POLICY
    assert decision["would_stop"] == "ceiling"
    assert decision["mean_losses"][-1] == pytest.approx(0.6903804303169251)
    assert decision["min_top1s"][-1] == 0.8383


def test_grace_repeats_after_resume_but_cannot_cross_the_original_cap():
    policy = RecoveryGate(500, 0.69, 0.835, 1250,
                          grace_policy=POLICY, grace_max_steps=1750)
    rows = cycle_67()
    rows[363000] = {"loss": 0.6902, "top1": 0.8391}

    # Rebuild the gate with the original start, saved rows and a new evaluation.
    decision = policy.decision(rows, 361500, 363000, 250)
    assert decision["offset"] == 1500
    assert decision["status"] == "continue"
    assert decision["grace_policy"] == POLICY

    rows[363250] = {"loss": 0.6904, "top1": 0.8400}
    assert policy.grace_eligible(rows, 361500, 363250) is False
    decision = policy.decision(rows, 361500, 363250, 250)
    assert decision["offset"] == 1750
    assert decision["status"] == "trend_stop"
    assert "grace_policy" not in decision

    rows[363250] = {"loss": 0.6898, "top1": 0.8400}
    assert policy.decision(rows, 361500, 363250, 250) == {
        "offset": 1750, "status": "passed", "censored": False,
    }
    rows[363500] = {"loss": 0.68, "top1": 0.84}
    with pytest.raises(ValueError, match="exceeds the grace step limit"):
        policy.decision(rows, 361500, 363500, 250)


def test_logged_legacy_trial_shape_earns_grace_on_trend_rejection():
    rows = holdout([0.696885, 0.697018, 0.689528, 0.691251, 0.690709],
                   [0.8345, 0.8369, 0.8405, 0.8398, 0.8402])
    policy = RecoveryGate(500, 0.69, 0.835, 1250,
                          grace_policy=POLICY, grace_max_steps=1750)
    decision = policy.decision(rows, 361500, 362500, 250)
    assert decision["status"] == "continue"
    assert decision["would_stop"] == "trend_stop"
    assert "window_trial" not in decision


@pytest.mark.parametrize("losses,top1s,expected", [
    ([0.695] * 5, None, "plateau"),
    ([0.695, 0.694, 0.693, 0.695, 0.692], None, "trend_stop"),
    ([0.712, 0.708, 0.705, 0.702, 0.699], None, "trend_stop"),
    ([0.7, 0.699, 0.698, 0.697, 0.696], [0.84, 0.84, 0.8349, 0.84, 0.84], "trend_stop"),
])
def test_grace_requires_declining_means_and_raw_loss_and_top1_floors(losses, top1s, expected):
    policy = RecoveryGate(500, 0.69, 0.835, 1000,
                          grace_policy=POLICY, grace_max_steps=1750)
    rows = holdout(losses, top1s)
    assert policy.grace_eligible(rows, 361500, 362500) is False
    decision = policy.decision(rows, 361500, 362500, 250)
    assert decision["status"] == expected
    assert "grace_policy" not in decision


def test_grace_includes_the_raw_ce_and_top1_boundaries():
    policy = RecoveryGate(500, 0.69, 0.835, 1250,
                          grace_policy=POLICY, grace_max_steps=1750)
    rows = holdout([0.710, 0.709, 0.704, 0.70, 0.70], [0.834, 0.834, 0.835, 0.835, 0.835])
    assert policy.grace_eligible(rows, 361500, 362500)
    assert policy.decision(rows, 361500, 362500, 250)["would_stop"] == "trend_stop"


def test_grace_requires_consecutive_finite_history_for_replay():
    policy = RecoveryGate(500, 0.69, 0.835, 1250,
                          grace_policy=POLICY, grace_max_steps=1750)
    rows = cycle_67()
    rows[361750]["top1"] = float("inf")
    assert policy.grace_eligible(rows, 361500, 362750) is False
    del rows[361750]
    assert policy.grace_eligible(rows, 361500, 362750) is False


def test_integrated_moving_cycle_counts_extension_time_from_end_of_base():
    policy = RecoveryGate(1750, 0.69, 0.835, 1250, trend_offset=2000,
                          grace_policy=POLICY, grace_max_steps=1750)
    start = 359500
    rows = cycle_67()
    rows.update({step: {"loss": 0.68, "top1": 0.84} for step in range(360500, 361500, 250)})
    assert policy.decision(rows, start, 361000, 250) is None
    assert policy.decision(rows, start, 361250, 250) == {
        "offset": -250, "status": "passed", "censored": False,
    }
    assert policy.decision(rows, start, 362250, 250) is None
    assert policy.decision(rows, start, 362750, 250)["offset"] == 1250
    assert policy.grace_eligible(rows, start, 362750)


def test_averaged_grace_keeps_training_after_a_close_top1_plateau():
    start = 361500
    rows = holdout([.632] * 5, [.836, .8357, .8353, .8349, .8342], start=start)
    legacy = RecoveryGate(1000, .69, .835, 1250, grace_policy=POLICY, grace_max_steps=1750)
    averaged = RecoveryGate(1000, .69, .835, 1250, grace_policy=RECOVERY_GRACE_AVERAGED, grace_max_steps=1750)
    assert legacy.decision(rows, start, start + 1000, 250)["status"] == "plateau"
    first = averaged.decision(rows, start, start + 1000, 250)
    assert first["status"] == "continue" and first["would_stop"] == "plateau"
    assert not averaged.passes(rows, start, start + 1000, 250)
    for offset, top1 in ((1250, .8355), (1500, .8354), (1750, .8356)):
        rows[start + offset] = {"loss": .631, "top1": top1}
    assert averaged.decision(rows, start, start + 1500, 250)["status"] == "continue"
    assert averaged.decision(rows, start, start + 1750, 250)["status"] == "passed"
    rows[start + 1750]["top1"] = .8349
    assert averaged.decision(rows, start, start + 1750, 250)["status"] != "continue"


@pytest.mark.parametrize("loss,top1", [(.701, .8342), (.631, .8319)])
def test_averaged_grace_stops_when_raw_quality_is_outside_the_recovery_band(loss, top1):
    start = 361500
    rows = holdout([.632] * 4 + [loss], [.836, .8357, .8353, .8349, top1], start=start)
    gate = RecoveryGate(1000, .69, .835, 1250, grace_policy=RECOVERY_GRACE_AVERAGED, grace_max_steps=1750)
    assert not gate.grace_eligible(rows, start, start + 1000)
    assert gate.decision(rows, start, start + 1000, 250)["status"] != "continue"


def test_late_feature_ceiling_keeps_the_passing_end_of_the_c383_window():
    start = 1012750
    step = 1016500
    rows = holdout([.639, .638, .637, .635469, .633736, .633672],
                   [.834, .834, .8341, .8342, .8356, .8358], start=step - 1250)
    gate = RecoveryGate(2500, .69, .835, 1250, trend_offset=2000,
                        grace_policy="late_feature_top1_v1", grace_max_steps=2000)
    legacy = RecoveryGate(2500, .69, .835, 1250, trend_offset=2000,
                          grace_policy=RECOVERY_GRACE_AVERAGED, grace_max_steps=1750)
    assert gate.decision(rows, start, step - 250, 250)["status"] == legacy.decision(rows, start, step - 250, 250)["status"]
    assert legacy.decision(rows, start, step, 250)["status"] == "ceiling"
    assert gate.decision(rows, start, step, 250)["status"] == "continue"
    assert not gate.passes(rows, start, step, 250)
    rows[step + 250] = {"loss": .634164, "top1": .8352}
    assert gate.decision(rows, start, step + 250, 250)["status"] == "passed"
    rows[step + 250]["top1"] = .8349
    assert gate.decision(rows, start, step + 250, 250)["status"] != "continue"


@pytest.mark.parametrize("loss,top1s", [(.701, [.8342, .8356, .8358]),
                                         (.632, [.8339, .8356, .8358]),
                                         (.632, [.8342, .8349, .8358])])
def test_late_feature_ceiling_stops_when_one_step_cannot_repair_the_top1_window(loss, top1s):
    rows = holdout([.638, .637, .635469, .633736, loss], [.834, .8341, *top1s], start=1015500)
    gate = RecoveryGate(2500, .69, .835, 1250, trend_offset=2000,
                        grace_policy="late_feature_top1_v1", grace_max_steps=2000)
    assert gate.decision(rows, 1012750, 1016500, 250)["status"] != "continue"


@pytest.mark.parametrize("settings", [
    {"grace_policy": "unknown", "grace_max_steps": 1750},
    {"grace_policy": POLICY},
    {"grace_max_steps": 1750},
    {"grace_policy": POLICY, "grace_max_steps": 1000},
    {"grace_policy": POLICY, "grace_max_steps": 2000},
    {"grace_policy": "late_feature_top1_v1", "grace_max_steps": 2000},
    {"grace_policy": "late_feature_top1_v1", "grace_max_steps": 1750, "trend_offset": 2000},
    {"trend_offset": 1234},
])
def test_recovery_rejects_invalid_policy_and_step_limits(settings):
    with pytest.raises(ValueError):
        RecoveryGate(500, 0.69, 0.835, 1250, **settings)
