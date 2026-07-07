import time
from functools import wraps


def with_retry(max_attempts: int = 3, base_delay: float = 1.0, max_delay: float = 8.0):
    """Retry a function on transient exceptions with exponential backoff.

    The wrapped function receives an extra keyword argument `attempt` starting
    at 1. Delays are 1s, 2s, 4s, ... capped at max_delay.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, attempt=attempt, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt >= max_attempts:
                        break
                    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                    time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator
