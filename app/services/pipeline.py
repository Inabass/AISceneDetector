import queue
import threading
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")


def prefetch_batches(
    items: Iterable[T],
    batch_size: int,
    *,
    queue_size: int = 2,
) -> Iterator[list[T]]:
    """Yield batches produced on a thread while the caller consumes.

    Video decode/preprocess (producer) overlaps GPU inference
    (consumer). Errors from the producer are re-raised in the caller;
    abandoning iteration stops the producer at the next batch boundary.
    """
    batch_size = max(1, int(batch_size))
    batches: queue.Queue[object] = queue.Queue(maxsize=max(1, queue_size))
    stop = threading.Event()
    sentinel = object()

    def produce() -> None:
        batch: list[T] = []
        try:
            for item in items:
                if stop.is_set():
                    return
                batch.append(item)
                if len(batch) >= batch_size:
                    while not stop.is_set():
                        try:
                            batches.put(batch, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    batch = []
            if batch and not stop.is_set():
                while not stop.is_set():
                    try:
                        batches.put(batch, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # propagated to consumer below
            if not stop.is_set():
                batches.put(exc)
        finally:
            if not stop.is_set():
                batches.put(sentinel)

    thread = threading.Thread(
        target=produce, name="aisd-frame-producer", daemon=True
    )
    thread.start()
    try:
        while True:
            item = batches.get()
            if item is sentinel:
                return
            if isinstance(item, BaseException):
                raise item
            yield item  # type: ignore[misc]
    finally:
        stop.set()
