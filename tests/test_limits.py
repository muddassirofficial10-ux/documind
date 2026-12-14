import time

from documind.limits import RateLimiter


def test_allows_up_to_the_limit_then_blocks():
    limiter = RateLimiter(limit=3, window=60)
    assert [limiter.allow("1.2.3.4") for _ in range(4)] == [True, True, True, False]


def test_each_visitor_has_their_own_limit():
    limiter = RateLimiter(limit=1, window=60)
    assert limiter.allow("visitor-a")
    assert limiter.allow("visitor-b")
    assert not limiter.allow("visitor-a")


def test_old_actions_expire_after_the_window():
    limiter = RateLimiter(limit=1, window=0.05)
    assert limiter.allow("x")
    assert not limiter.allow("x")
    time.sleep(0.1)            # wait longer than the 0.05 s window
    assert limiter.allow("x")  # the first action has expired