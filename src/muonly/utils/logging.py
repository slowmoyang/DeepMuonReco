import logging
import time
import json
from contextlib import contextmanager


_logger = logging.getLogger(__name__)


@contextmanager
def elapsed_timer():
    start = time.perf_counter()
    yield lambda: time.perf_counter() - start


# FIXME:
def is_json_serializable(obj) -> bool:
    try:
        json.dumps(obj)
        return True
    except (TypeError, OverflowError):
        return False
