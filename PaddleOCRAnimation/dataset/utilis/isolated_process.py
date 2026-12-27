import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, TypeVar

from .create_dataset_utilis import redirect_c_stdout_to_logger

LOG_FILE = 'create_ocr_dataset.log'

T = TypeVar('T')


def configure_logging(level: str) -> None:
    """Send the logs of the current process to `LOG_FILE`, in the current directory."""
    # Several processes can share this file: it is opened in append mode and each record is a single write
    logging.basicConfig(
        filename=LOG_FILE, level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        encoding='utf-8'
    )


def initialize_process(logging_level: str, ass_log_level: str | None) -> None:
    """Prepare a new process: its logs and the messages of libass go to `LOG_FILE`.

    Args:
        logging_level (str): Logging level of the process.
        ass_log_level (str | None): See `redirect_c_stdout_to_logger`.
    """
    configure_logging(logging_level)
    redirect_c_stdout_to_logger(ass_log_level=ass_log_level)


def run_in_new_process(
        function: Callable[..., T], logging_level: str, ass_log_level: str | None, **kwargs
    ) -> T:
    """Call a function in a process of its own and wait for its result.

    If libass crashes, or if the memory runs out, only this call is lost. The memory that libass
    does not free is also given back at the end of each call.

    Args:
        function (Callable): Function to call. It must be importable, its arguments and its result
            must be picklable.
        logging_level (str): Logging level of the process.
        ass_log_level (str | None): See `redirect_c_stdout_to_logger`.
        **kwargs: Arguments of the function.

    Raises:
        BrokenProcessPool: If the process died before returning a result.
        Exception: Any exception raised by the function.
    """
    # "spawn" because this is called from several threads, which "fork" does not support.
    # It also gives each process its own random seed.
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context('spawn'),
        initializer=initialize_process,
        initargs=(logging_level, ass_log_level)
    ) as executor:
        return executor.submit(function, **kwargs).result()


def stop_running_processes() -> None:
    """Stop the calls of `run_in_new_process` in progress, which then raise BrokenProcessPool.

    Any other `multiprocessing` process started by the current process is stopped too.
    """
    for process in multiprocessing.active_children():
        process.terminate()
