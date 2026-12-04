import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

from config.settings import (
    GEMINI_BACKOFF_JITTER_FRACTION,
    GEMINI_BACKOFF_MULTIPLIER,
    GEMINI_INITIAL_BACKOFF_SECONDS,
    GEMINI_MAXIMUM_BACKOFF_SECONDS,
    GEMINI_MAXIMUM_RETRY_ATTEMPTS,
    GEMINI_RETRYABLE_STATUS_CODES,
)

logger = logging.getLogger(__name__)

OperationResult = TypeVar("OperationResult")


class RetriesExhaustedError(Exception):
    pass


def extract_status_code(error: Exception) -> int | None:
    status_code = getattr(error, "code", None)
    return status_code if isinstance(status_code, int) else None


def is_retryable_error(error: Exception, retryable_status_codes: tuple[int, ...] = GEMINI_RETRYABLE_STATUS_CODES) -> bool:
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    return extract_status_code(error) in retryable_status_codes


def compute_backoff_delay_seconds(
    attempt_number: int,
    initial_backoff_seconds: float = GEMINI_INITIAL_BACKOFF_SECONDS,
    backoff_multiplier: float = GEMINI_BACKOFF_MULTIPLIER,
    maximum_backoff_seconds: float = GEMINI_MAXIMUM_BACKOFF_SECONDS,
    jitter_fraction: float = GEMINI_BACKOFF_JITTER_FRACTION,
    random_generator: Callable[[], float] = random.random,
) -> float:
    base_delay_seconds = min(initial_backoff_seconds * backoff_multiplier ** (attempt_number - 1), maximum_backoff_seconds)
    jitter_seconds = base_delay_seconds * jitter_fraction * (2 * random_generator() - 1)
    return max(0.0, base_delay_seconds + jitter_seconds)


def call_with_retry(
    operation: Callable[[], OperationResult],
    operation_description: str,
    maximum_attempts: int = GEMINI_MAXIMUM_RETRY_ATTEMPTS,
    sleep_function: Callable[[float], None] = time.sleep,
) -> OperationResult:
    if maximum_attempts < 1:
        raise ValueError("maximum_attempts must be at least 1")
    for attempt_number in range(1, maximum_attempts + 1):
        try:
            return operation()
        except Exception as operation_error:
            if not is_retryable_error(operation_error):
                raise
            if attempt_number == maximum_attempts:
                raise RetriesExhaustedError(
                    f"{operation_description} failed after {maximum_attempts} attempts: {operation_error}"
                ) from operation_error
            delay_seconds = compute_backoff_delay_seconds(attempt_number)
            logger.warning(
                "%s failed on attempt %s (%s); retrying in %.1fs",
                operation_description,
                attempt_number,
                operation_error,
                delay_seconds,
            )
            sleep_function(delay_seconds)
    raise RetriesExhaustedError(f"{operation_description} did not run")
