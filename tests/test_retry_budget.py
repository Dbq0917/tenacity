import asyncio
import contextlib
import typing

import pytest

import tenacity
from tenacity import RetryBudget, RetryError, Retrying, retry, stop_after_attempt


def test_budget_ratio_is_exact_after_many_successes() -> None:
    budget = RetryBudget(ratio=0.1)
    for _ in range(100):
        budget.record_success()

    assert budget.tokens == 10
    assert budget.available == 10

    permits = [budget.acquire() for _ in range(10)]
    assert all(permits)
    for permit in permits:
        assert permit.consume()

    assert budget.tokens == 0
    assert budget.retries == 10
    assert not budget.acquire()
    assert budget.denied == 1


def test_unused_and_early_exit_permits_are_returned() -> None:
    budget = RetryBudget(ratio=0.1, initial_tokens=1)

    permit = budget.acquire()
    assert permit
    assert budget.tokens == 0
    assert permit.release()
    assert not permit.release()
    assert budget.tokens == 1
    assert budget.reserved == 0

    with pytest.raises(RuntimeError), budget.acquire():
        raise RuntimeError("abandoned retry")

    assert budget.tokens == 1
    assert budget.reserved == 0
    assert budget.refunded == 2


def test_consumed_permit_is_not_returned() -> None:
    budget = RetryBudget(ratio=0.1, initial_tokens=1)
    permit = budget.acquire()
    assert permit.consume()
    assert not permit.release()
    assert budget.tokens == 0
    assert budget.retries == 1


def test_exhausted_budget_raises_last_exception_without_waiting() -> None:
    budget = RetryBudget(ratio=0.1)
    calls: list[int] = []
    slept: list[float] = []

    def fail() -> None:
        calls.append(1)
        raise ValueError("downstream is slow")

    retrying = Retrying(
        stop=stop_after_attempt(4),
        wait=tenacity.wait_fixed(10),
        sleep=slept.append,
        retry_budget=budget,
    )

    with pytest.raises(ValueError, match="downstream is slow"):
        retrying(fail)

    assert len(calls) == 1
    assert slept == []
    assert budget.denied == 1
    assert budget.retries == 0


def test_budget_gates_each_retry() -> None:
    budget = RetryBudget(ratio=0.1, initial_tokens=1)
    calls: list[int] = []

    def fail() -> None:
        calls.append(1)
        raise ValueError("retry once, then stop")

    with pytest.raises(ValueError, match="retry once, then stop"):
        Retrying(
            stop=stop_after_attempt(4),
            wait=tenacity.wait_none(),
            retry_budget=budget,
        )(fail)

    assert len(calls) == 2
    assert budget.retries == 1
    assert budget.denied == 1
    assert budget.tokens == 0


def test_one_hundred_successes_allow_ten_retries_end_to_end() -> None:
    budget = RetryBudget(ratio=0.1)

    def succeed() -> None:
        return None

    for _ in range(100):
        Retrying(stop=stop_after_attempt(1), retry_budget=budget)(succeed)

    calls: list[int] = []

    def always_fail() -> None:
        calls.append(1)
        raise ValueError("budget spent")

    with pytest.raises(ValueError, match="budget spent"):
        Retrying(
            stop=stop_after_attempt(11),
            wait=tenacity.wait_none(),
            retry_budget=budget,
        )(always_fail)

    assert len(calls) == 11
    assert budget.retries == 10
    assert budget.denied == 1
    assert budget.tokens == 0


def test_before_sleep_error_releases_reservation() -> None:
    budget = RetryBudget(ratio=0.1, initial_tokens=1)

    def fail() -> None:
        raise ValueError("fail")

    def broken_before_sleep(retry_state: tenacity.RetryCallState) -> None:
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        Retrying(
            stop=stop_after_attempt(3),
            before_sleep=broken_before_sleep,
            retry_budget=budget,
        )(fail)

    assert budget.tokens == 1
    assert budget.reserved == 0
    assert budget.retries == 0


def test_successful_calls_share_one_budget_across_decorators() -> None:
    budget = RetryBudget(ratio=0.1)

    @retry(stop=stop_after_attempt(1), retry_budget=budget)
    def first() -> str:
        return "first"

    @retry(stop=stop_after_attempt(1), budget=budget)
    def second() -> str:
        return "second"

    assert first() == "first"
    assert second() == "second"
    assert budget.successes == 2
    assert budget.tokens == pytest.approx(0.2)
    assert first.retry.retry_budget is budget
    assert second.retry.budget is budget


def test_budget_does_not_change_stop_or_retry_semantics() -> None:
    budget = RetryBudget(ratio=1, initial_tokens=1)

    with pytest.raises(RetryError):
        Retrying(
            stop=stop_after_attempt(1),
            retry_budget=budget,
        )(lambda: (_ for _ in ()).throw(ValueError("stop")))

    assert budget.tokens == 1
    assert budget.denied == 0

    def fail() -> None:
        raise ValueError("do not retry")

    with pytest.raises(ValueError, match="do not retry"):
        Retrying(
            retry=tenacity.retry_never,
            retry_budget=budget,
        )(fail)

    assert budget.tokens == 1
    assert budget.denied == 0


def test_sync_context_manager_uses_same_budget() -> None:
    budget = RetryBudget(ratio=0.1, initial_tokens=1)
    attempts = 0

    with pytest.raises(ValueError, match="context boom"):
        for attempt in Retrying(
            stop=stop_after_attempt(4),
            wait=tenacity.wait_none(),
            retry_budget=budget,
        ):
            with attempt:
                attempts += 1
                raise ValueError("context boom")

    assert attempts == 2
    assert budget.retries == 1
    assert budget.denied == 1


def test_budget_is_picklable() -> None:
    import pickle

    budget = RetryBudget(ratio=0.1, initial_tokens=1)
    restored = pickle.loads(pickle.dumps(budget))

    assert restored.tokens == 1
    assert restored.ratio == 0.1
    permit = restored.acquire()
    assert permit


def asynctest(
    fn: typing.Callable[[], typing.Coroutine[typing.Any, typing.Any, typing.Any]],
) -> typing.Callable[[], None]:
    def wrapper() -> None:
        asyncio.run(fn())

    return wrapper


@asynctest
async def test_async_exhausted_budget_matches_sync_behavior() -> None:
    budget = RetryBudget(ratio=0.1, initial_tokens=1)
    calls: list[int] = []

    async def fail() -> None:
        calls.append(1)
        raise ValueError("async retry once, then stop")

    with pytest.raises(ValueError, match="async retry once, then stop"):
        await tenacity.AsyncRetrying(
            stop=stop_after_attempt(4),
            wait=tenacity.wait_none(),
            retry_budget=budget,
        )(fail)

    assert len(calls) == 2
    assert budget.retries == 1
    assert budget.denied == 1


@asynctest
async def test_async_success_deposits_into_shared_budget() -> None:
    budget = RetryBudget(ratio=0.1)

    @tenacity.retry(stop=stop_after_attempt(1), retry_budget=budget)
    async def succeed() -> str:
        return "ok"

    assert await succeed() == "ok"
    assert budget.successes == 1
    assert budget.tokens == pytest.approx(0.1)


@asynctest
async def test_async_context_manager_uses_same_budget() -> None:
    budget = RetryBudget(ratio=0.1, initial_tokens=1)
    attempts = 0

    with pytest.raises(ValueError, match="async context boom"):
        async for attempt in tenacity.AsyncRetrying(
            stop=stop_after_attempt(4),
            wait=tenacity.wait_none(),
            retry_budget=budget,
        ):
            with attempt:
                attempts += 1
                raise ValueError("async context boom")

    assert attempts == 2
    assert budget.retries == 1
    assert budget.denied == 1


@asynctest
async def test_async_cancellation_releases_reservation() -> None:
    budget = RetryBudget(ratio=0.1, initial_tokens=1)

    async def fail() -> None:
        raise ValueError("fail")

    async def cancel_during_sleep(_: float) -> None:
        raise asyncio.CancelledError

    async def run() -> None:
        with contextlib.suppress(asyncio.CancelledError):
            await tenacity.AsyncRetrying(
                stop=stop_after_attempt(3),
                sleep=cancel_during_sleep,
                retry_budget=budget,
            )(fail)

    await run()
    assert budget.tokens == 1
    assert budget.reserved == 0
    assert budget.retries == 0
