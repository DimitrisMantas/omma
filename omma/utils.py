import os
import sys
from contextlib import contextmanager


@contextmanager
def disable_stdout():
    stdout = sys.stdout
    try:
        sys.stdout = open(os.devnull, mode="w")
        yield
    finally:
        sys.stdout.close()
        sys.stdout = stdout
