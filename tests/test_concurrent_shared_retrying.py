"""Regression tests for sharing one AsyncRetrying across concurrent calls.

Two coroutines share a single controller and each talks to its own downstream
connection. Each connection fails its first two attempts and succeeds on the
third. The first call parks inside its retry decision so the action pipeline
is interleaved deterministically while the second call runs; on the old code
the shared per-controller ``IterState`` plan was reset by the overlapping
call, which could make the parked chain return ``None`` after one attempt,
run extra attempts on the other chain and route a terminal error to the wrong
call. Per-call iteration state keeps the two chains isolated.
"""

import asyncio

import pytest

from tenacity import AsyncRetrying, RetryCallState, stop_after_attempt
from tenacity.wait import wait_none

from .test_asyncio import asynctest


class _Connection:
    """A downstream connection with its own attempt counter."""

    def __init__(self, name: str, fail_times: int = 2) -> None:
        self.name = name
        self.fail_times = fail_times
        self.calls = 0

    async def fetch(self, label: str) -> str:
        # Yield like a real downstream round trip so the chains overlap.
        await asyncio.sleep(0)
        self.calls += 1
        if self.calls <= self.fail_times:
            raise OSError(f"connection {label} failed on attempt {self.calls}")
        return f"payload-from-{label}"


@asynctest
async def test_two_concurrent_calls_each_succeed_on_third_attempt() -> None:
    conn_a = _Connection("A", fail_times=2)
    conn_b = _Connection("B", fail_times=2)
    first_parked = asyncio.Event()
    release_first = asyncio.Event()

    async def retry_policy(retry_state: RetryCallState) -> bool:
        name = retry_state.args[0]
        if name == "A" and retry_state.attempt_number == 1:
            first_parked.set()
            # Suspend inside the action pipeline while the other call runs,
            # giving the shared plan a chance to be reset underneath us.
            await release_first.wait()
        assert retry_state.outcome is not None
        return retry_state.outcome.failed

    retrying = AsyncRetrying(
        stop=stop_after_attempt(5),
        wait=wait_none(),
        retry=retry_policy,
    )

    task_a: asyncio.Task[str] = asyncio.create_task(retrying(conn_a.fetch, "A"))
    await asyncio.wait_for(first_parked.wait(), timeout=5)

    # B runs concurrently with A's parked pipeline and finishes all three
    # attempts on its own connection.
    result_b: str = await asyncio.wait_for(retrying(conn_b.fetch, "B"), timeout=10)

    release_first.set()
    result_a = await asyncio.wait_for(task_a, timeout=10)

    assert result_a == "payload-from-A"
    assert result_b == "payload-from-B"
    assert conn_a.calls == 3
    assert conn_b.calls == 3


@asynctest
async def test_two_concurrent_calls_keep_error_on_own_chain() -> None:
    good = _Connection("good", fail_times=2)
    bad = _Connection("bad", fail_times=10)
    bad_parked = asyncio.Event()
    release_bad = asyncio.Event()

    async def retry_policy(retry_state: RetryCallState) -> bool:
        name = retry_state.args[0]
        if name == "bad" and retry_state.attempt_number == 1:
            bad_parked.set()
            await release_bad.wait()
        assert retry_state.outcome is not None
        return retry_state.outcome.failed

    retrying = AsyncRetrying(
        stop=stop_after_attempt(3),
        wait=wait_none(),
        retry=retry_policy,
        reraise=True,
    )

    bad_task: asyncio.Task[str] = asyncio.create_task(retrying(bad.fetch, "bad"))
    await asyncio.wait_for(bad_parked.wait(), timeout=5)

    good_result: str = await asyncio.wait_for(retrying(good.fetch, "good"), timeout=10)

    release_bad.set()
    with pytest.raises(OSError, match="connection bad failed"):
        await asyncio.wait_for(bad_task, timeout=10)

    assert good_result == "payload-from-good"
    assert good.calls == 3
    assert bad.calls == 3
