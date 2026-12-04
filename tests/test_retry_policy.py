import pytest

from src.ingest.retry_policy import (
    RetriesExhaustedError,
    call_with_retry,
    compute_backoff_delay_seconds,
    is_retryable_error,
)


class FakeApiError(Exception):
    def __init__(self, code: int):
        super().__init__(f"status {code}")
        self.code = code


def build_flaky_operation(failures_before_success: list[Exception], success_value: str = "ok"):
    remaining_failures = list(failures_before_success)
    call_counter = {"calls": 0}

    def flaky_operation():
        call_counter["calls"] += 1
        if remaining_failures:
            raise remaining_failures.pop(0)
        return success_value

    return flaky_operation, call_counter


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_rate_limit_and_server_errors_are_retryable(status_code):
    assert is_retryable_error(FakeApiError(status_code))


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_client_errors_are_not_retryable(status_code):
    assert not is_retryable_error(FakeApiError(status_code))


def test_connection_errors_are_retryable():
    assert is_retryable_error(ConnectionError("reset"))


def test_backoff_grows_exponentially_and_is_capped_without_jitter():
    delays = [
        compute_backoff_delay_seconds(attempt, 1.0, 2.0, 5.0, 0.0) for attempt in range(1, 6)
    ]
    assert delays == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_backoff_jitter_stays_within_fraction():
    lowest_delay = compute_backoff_delay_seconds(1, 1.0, 2.0, 30.0, 0.25, random_generator=lambda: 0.0)
    highest_delay = compute_backoff_delay_seconds(1, 1.0, 2.0, 30.0, 0.25, random_generator=lambda: 1.0)
    assert (lowest_delay, highest_delay) == (0.75, 1.25)


def test_call_with_retry_succeeds_after_rate_limits():
    recorded_sleeps = []
    flaky_operation, call_counter = build_flaky_operation([FakeApiError(429), FakeApiError(429)])
    result = call_with_retry(flaky_operation, "test", maximum_attempts=5, sleep_function=recorded_sleeps.append)
    assert result == "ok"
    assert call_counter["calls"] == 3
    assert len(recorded_sleeps) == 2


def test_call_with_retry_raises_after_exhausting_attempts():
    flaky_operation, call_counter = build_flaky_operation([FakeApiError(429)] * 10)
    with pytest.raises(RetriesExhaustedError):
        call_with_retry(flaky_operation, "test", maximum_attempts=3, sleep_function=lambda _: None)
    assert call_counter["calls"] == 3


def test_call_with_retry_does_not_retry_client_errors():
    flaky_operation, call_counter = build_flaky_operation([FakeApiError(400)])
    with pytest.raises(FakeApiError):
        call_with_retry(flaky_operation, "test", maximum_attempts=5, sleep_function=lambda _: None)
    assert call_counter["calls"] == 1
