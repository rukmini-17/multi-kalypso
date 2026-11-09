import asyncio
import importlib.util
import pathlib
from types import SimpleNamespace as NS

import pytest

_root = pathlib.Path(__file__).resolve().parents[1] / "vllm/kalypso/workers"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _root / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


policy = _load("kalypso_policy", "policy.py")
router_mod = _load("kalypso_router", "router.py")


class FakeExec:
    def __init__(self, name, log, gate=None):
        self.name, self.log, self.gate, self.fail = name, log, gate, False
        self.determinism = []

    async def execute(self, raw_request, prompt, max_tokens, pin=False, priority=0, determinism=None):
        self.log.append(self.name)
        self.determinism.append(determinism)
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise RuntimeError("boom")
        return NS(text="x")


class FakeWorker:
    def __init__(self, name, executor, cap):
        self.name, self.executor = name, executor
        self.manager = NS(capacity=lambda: cap, bytes_per_token=2)


class FakePool:
    def __init__(self, workers):
        self.workers = workers

    def manager(self, w):
        return w.manager


def make(cap=100, pol=None, gates=None, budget=80):
    log, gates = [], gates or {}
    workers = [FakeWorker(f"w{i}", FakeExec(f"w{i}", log, gates.get(f"w{i}")), cap) for i in range(2)]
    r = router_mod.CallRouter(FakePool(workers), pol or policy.RoundRobinPolicy(),
                              lambda prompt, max_tokens: budget)
    return r, log


def make_sized(sizes, default=10, cap=1000, pol=None, gates=None):
    log, gates = [], gates or {}
    workers = [FakeWorker(f"w{i}", FakeExec(f"w{i}", log, gates.get(f"w{i}")), cap) for i in range(2)]
    r = router_mod.CallRouter(FakePool(workers), pol or policy.RoundRobinPolicy(),
                              lambda prompt, max_tokens: sizes.get(prompt, default))
    return r, log


def test_round_robin_alternates_per_call():
    async def go():
        r, log = make()
        for _ in range(4):
            await r.execute(None, "p", 8)
        assert log == ["w0", "w1", "w0", "w1"]
    asyncio.run(go())


def test_execute_passes_determinism_to_the_chosen_worker():
    async def go():
        r, log = make()
        strategy = object()
        await r.execute(None, "p", 8, determinism=strategy)
        await r.execute(None, "p", 8)
        assert log == ["w0", "w1"]
        assert r.workers[0].executor.determinism == [strategy]
        assert r.workers[1].executor.determinism == [None]
    asyncio.run(go())


def test_skips_full_worker():
    async def go():
        gate = asyncio.Event()
        r, log = make(gates={"w0": gate})
        a = asyncio.create_task(r.execute(None, "p", 8))  # w0, held
        await asyncio.sleep(0.01)
        await r.execute(None, "p", 8)                      # w1
        await r.execute(None, "p", 8)                      # turn is w0 (full) -> w1
        assert log == ["w0", "w1", "w1"]
        gate.set()
        await a
    asyncio.run(go())


def test_waits_when_all_full_then_proceeds():
    async def go():
        gate = asyncio.Event()
        r, log = make(gates={"w0": gate, "w1": gate})
        a = asyncio.create_task(r.execute(None, "p", 8))
        b = asyncio.create_task(r.execute(None, "p", 8))
        await asyncio.sleep(0.01)
        c = asyncio.create_task(r.execute(None, "p", 8))
        await asyncio.sleep(0.01)
        assert log == ["w0", "w1"] and not c.done()
        gate.set()
        await asyncio.gather(a, b, c)
        assert len(log) == 3
    asyncio.run(go())


def test_oversized_call_runs_on_idle_worker():
    async def go():
        r, log = make(budget=1000)  # larger than any worker's capacity
        await r.execute(None, "p", 8)
        assert log == ["w0"]
    asyncio.run(go())


def test_least_outstanding_picks_idle_worker():
    async def go():
        gate = asyncio.Event()
        r, log = make(cap=1000, pol=policy.LeastOutstandingPolicy(), gates={"w0": gate})
        a = asyncio.create_task(r.execute(None, "p", 8))  # tie -> w0, held
        await asyncio.sleep(0.01)
        await r.execute(None, "p", 8)                      # w1
        await r.execute(None, "p", 8)                      # w0 busy -> w1 again
        assert log == ["w0", "w1", "w1"]
        gate.set()
        await a
    asyncio.run(go())


def test_reservation_released_on_error():
    async def go():
        r, log = make()
        r.workers[0].executor.fail = True
        try:
            await r.execute(None, "p", 8)
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass
        assert r.inflight == {"w0": 0, "w1": 0} and r.used == {"w0": 0, "w1": 0}
    asyncio.run(go())


def test_unpin_and_abort_not_supported():
    async def go():
        r, _ = make()
        for fn in (r.unpin, r.abort):
            try:
                await fn(None, "id")
                assert False, "expected NotImplementedError"
            except NotImplementedError:
                pass
    asyncio.run(go())


def test_cost_aware_is_registered_and_per_call():
    p = policy.make_policy("cost_aware")
    assert p.name == "cost_aware" and p.sticky is False


def test_cost_aware_differs_from_least_outstanding():
    async def run(pol):
        gate = asyncio.Event()
        r, log = make_sized({"big": 600}, pol=pol, gates={"w0": gate, "w1": gate})
        tasks = []
        for p in ("big", "small", "next"):
            tasks.append(asyncio.create_task(r.execute(None, p, 8)))
            await asyncio.sleep(0.01)
        gate.set()
        await asyncio.gather(*tasks)
        return log

    async def go():
        # Both workers hold one call when "next" arrives. Counts tie, bytes do not.
        assert await run(policy.LeastOutstandingPolicy()) == ["w0", "w1", "w0"]
        assert await run(policy.CostAwarePolicy()) == ["w0", "w1", "w1"]
    asyncio.run(go())


def test_router_cost_tracks_reserved_bytes():
    async def go():
        gate = asyncio.Event()
        r, _ = make_sized({"big": 600}, gates={"w0": gate})
        a = asyncio.create_task(r.execute(None, "big", 8))
        await asyncio.sleep(0.01)
        w0, w1 = r.workers
        assert r.cost(w0) == 600 and r.cost(w1) == 0
        gate.set()
        await a
        assert r.cost(w0) == 0
    asyncio.run(go())

def test_call_scope_wraps_each_call_with_its_cost():
    async def go():
        events = []

        class Scope:
            def __init__(self, cost, call):
                self.cost = cost
                assert call.prompt == "big"
                assert call.predicted_cached_tokens is None
                assert call.on_first_token is None

            def __enter__(self):
                events.append(("enter", self.cost))

            def __exit__(self, *exc):
                events.append(("exit", self.cost))

        r, _ = make_sized({"big": 600})
        r.call_scope = Scope
        orig = r.workers[0].executor.execute

        async def spy(*a, **k):
            events.append(("call", None))
            return await orig(*a, **k)

        r.workers[0].executor.execute = spy
        await r.execute(None, "big", 8)
        assert events == [("enter", 600), ("call", None), ("exit", 600)]
    asyncio.run(go())


@pytest.mark.parametrize("fail", [False, True])
def test_policy_receives_same_call_through_completion_or_error(fail):
    async def go():
        events, calls, tokenized = [], [], []

        class Policy(policy.LeastOutstandingPolicy):
            def rank(self, pool, task=None):
                assert pool._cond.locked()
                calls.append(task)
                events.append(("rank", task.prompt))
                assert pool.prompt_tokens(task) == [11, 22, 33]
                assert pool.prompt_tokens(task) == [11, 22, 33]
                return super().rank(pool, task)

            def on_assigned(self, worker, pool, task=None):
                assert pool._cond.locked()
                calls.append(task)
                events.append(("assigned", worker.name))

            def on_finished(self, worker, pool, task=None):
                assert pool._cond.locked()
                calls.append(task)
                events.append(("finished", worker.name))

        r, log = make(pol=Policy(), cap=101)
        r.tokens_fn = lambda prompt: tokenized.append(prompt) or [11, 22, 33]
        r.workers[0].executor.fail = fail
        if fail:
            with pytest.raises(RuntimeError, match="boom"):
                await r.execute(None, "hello", 8)
        else:
            assert (await r.execute(None, "hello", 8)).text == "x"
        assert events == [("rank", "hello"), ("assigned", "w0"), ("finished", "w0")]
        assert all(call is calls[0] for call in calls)
        assert tokenized == ["hello"] and log == ["w0"]
        assert r.kv_tokens(r.workers[0]) == 50
        assert r.inflight == {"w0": 0, "w1": 0} and r.used == {"w0": 0, "w1": 0}
    asyncio.run(go())


def test_row_affinity_policy_is_sticky():
    assert policy.make_policy("row_affinity").sticky is True
    assert policy.make_policy("round_robin").sticky is False
    assert policy.make_policy("least_outstanding").sticky is False


@pytest.mark.parametrize("outcome", ["token", "error", "cancel"])
def test_lmetric_first_token_drains_once_and_finish_cleans_up(outcome):
    async def go():
        calls, prefilled = [], []

        class Policy(policy.LMetricPolicy):
            def on_prefill_done(self, worker, pool, task=None):
                prefilled.append(task)
                super().on_prefill_done(worker, pool, task)

        pol = Policy()
        r, _ = make(pol=pol)
        r.tokens_fn = lambda prompt: [1, 2, 3]
        r.call_scope = lambda cost, call: calls.append(call) or router_mod.contextlib.nullcontext()

        async def execute(**kwargs):
            assert pol.pending_prefill["w0"] == 3
            if outcome == "error":
                raise RuntimeError("before first token")
            if outcome == "cancel":
                raise asyncio.CancelledError()
            calls[0].on_first_token()
            calls[0].on_first_token()  # a repeat must not drain twice
            assert prefilled == calls * 2
            assert pol.pending_prefill["w0"] == 0
            assert r.inflight["w0"] == 1  # decode still holds the reservation
            return NS(text="done")

        r.workers[0].executor.execute = execute
        if outcome == "token":
            assert (await r.execute(None, "p", 8)).text == "done"
        else:
            with pytest.raises(RuntimeError if outcome == "error" else asyncio.CancelledError):
                await r.execute(None, "p", 8)
        assert pol.pending_prefill["w0"] == 0
        assert r.inflight["w0"] == r.used["w0"] == 0
    asyncio.run(go())


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"\n{len(tests)} tests passed")
