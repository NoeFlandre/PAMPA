from pampa_common.dispatch.health import FOREVER, PAUSE_S, Health


def test_a_name_is_left_alone_after_two_failures_in_a_row_then_tried_again():
    health = Health()
    health.fail("nancy/gres", 0.0)
    assert health.ok("nancy/gres", 0.0)
    health.fail("nancy/gres", 10.0)
    assert not health.ok("nancy/gres", 9.0 + PAUSE_S)
    assert health.ok("nancy/gres", 10.0 + PAUSE_S)
    health.fail("nancy/gres", 10.0 + PAUSE_S)
    assert health.ok("nancy/gres", 10.0 + PAUSE_S)


def test_a_success_forgets_the_failures():
    health = Health()
    health.fail("a", 0.0)
    health.succeed("a")
    health.succeed("never seen")
    health.fail("a", 0.0)
    assert health.ok("a", 0.0)


def test_the_number_of_failures_and_the_pause_can_be_set():
    health = Health()
    health.fail("once", 0.0, strikes=1, pause_s=5.0)
    health.fail("for good", 0.0, strikes=1, pause_s=FOREVER)
    assert health.left_alone(4.0) == ["for good", "once"]
    assert health.left_alone(5.0) == ["for good"]
