"""Worker-selection policies for multi-worker Kalypso.

No vllm imports here, so these can be unit-tested without a GPU or torch.

A policy never admits anything itself. It only ranks the workers in the order
they should be tried. The caller tries each worker until one has memory, then
calls on_assigned() with the worker that actually accepted the row.

The pool is expected to provide:
    pool.workers         ordered list of workers
    pool.outstanding(w)  number of admitted, unfinished tasks on worker w
    pool.cost(w)         reserved KV bytes on worker w (only cost_aware uses it)

Per-call routing (CallRouter) passes a call object as `task` to rank() and
on_assigned(), then (for streams=True policies) to on_prefill_done() at the
call's first streamed chunk,
and to on_finished() when the call ends, including errors and cancellation.
Queued prefill drains once, at the first chunk or at finish if no chunk arrives.
Row-level admit() passes the row task to rank() and nothing to on_assigned().
"""
from collections import OrderedDict


class RoundRobinPolicy:
    name = "round_robin"
    sticky = False
    streams = False  # True: the router reports each call's first streamed chunk

    def __init__(self):
        self.next = 0  # index of the worker whose turn it is

    def rank(self, pool, task=None):
        ws = list(pool.workers)
        if not ws:
            return []
        start = self.next % len(ws)
        return ws[start:] + ws[:start]

    def on_assigned(self, worker, pool, task=None):
        # Advance from the worker that actually accepted the row, so a full
        # worker that was skipped does not cause the next row to land on the
        # worker that just took one.
        self.next = (pool.workers.index(worker) + 1) % len(pool.workers)

    def on_finished(self, worker, pool, task=None):
        pass


class LeastOutstandingPolicy:
    name = "least_outstanding"
    sticky = False
    streams = False

    def rank(self, pool, task=None):
        ws = list(pool.workers)
        # Ties break by worker index so the result is deterministic.
        return sorted(ws, key=lambda w: (pool.outstanding(w), ws.index(w)))

    def on_assigned(self, worker, pool, task=None):
        pass  # stateless: the load figure comes from the pool

    def on_finished(self, worker, pool, task=None):
        pass


class CostAwarePolicy:
    name = "cost_aware"
    sticky = False
    streams = False

    def rank(self, pool, task=None):
        ws = list(pool.workers)
        # Lowest reserved bytes first. Ties break by worker index so runs are reproducible.
        return sorted(ws, key=lambda w: (pool.cost(w), ws.index(w)))

    def on_assigned(self, worker, pool, task=None):
        pass  # stateless: the cost figure comes from the pool

    def on_finished(self, worker, pool, task=None):
        pass


class LMetricPolicy:
    """LMetric (OSDI '26): lowest P_token * (BS + 1), where P_token is the
    prefill work already queued on the worker plus this call's uncached tokens.

    Uncached tokens come from a coordinator-side copy ("shadow") of each
    worker's prefix cache. The paper's hotspot detector is not implemented.

    The pool must also provide:
        pool.prompt_tokens(call)  token ids of the call's prompt
        pool.kv_tokens(w)         KV cache capacity of worker w, in tokens
    """
    name = "lmetric"
    sticky = False
    streams = True  # drains queued prefill at each call's first chunk
    BLOCK_SIZE = 16  # vLLM's default CUDA block size

    def __init__(self):
        self.shadow = {}           # worker name -> OrderedDict of block hashes, LRU order
        self.pending_prefill = {}  # worker name -> tokens still awaiting first chunk

    def _blocks(self, pool, task):
        # Chain-hash full blocks like vLLM, so a block only matches when every
        # block before it matches too. The partial last block is never cached.
        # Hashed once per call, since rank() reruns while the call waits for room.
        if getattr(task, "blocks", None) is None:
            tokens, h, task.blocks = pool.prompt_tokens(task), None, []
            for i in range(0, len(tokens) - self.BLOCK_SIZE + 1, self.BLOCK_SIZE):
                h = hash((h, tuple(tokens[i:i + self.BLOCK_SIZE])))
                task.blocks.append(h)
        return task.blocks

    def _cached(self, blocks, n_tokens, worker):
        # vLLM always recomputes the last prompt token, so a full hit stops one
        # token short (kv_cache_manager.py: max_cache_hit_length = num_tokens - 1).
        limit = min(len(blocks), (n_tokens - 1) // self.BLOCK_SIZE)
        cache, n = self.shadow.get(worker.name, {}), 0
        while n < limit and blocks[n] in cache:
            n += 1
        return n * self.BLOCK_SIZE

    def rank(self, pool, task=None):
        ws = list(pool.workers)
        if task is None:  # row-level admit() has no prompt to score
            return sorted(ws, key=lambda w: (pool.outstanding(w), ws.index(w)))
        n_tokens = len(pool.prompt_tokens(task))
        blocks = self._blocks(pool, task)
        uncached = {w.name: n_tokens - self._cached(blocks, n_tokens, w) for w in ws}
        task.rank_scores = {w.name: [self.pending_prefill.get(w.name, 0),
                                    uncached[w.name], pool.outstanding(w)] for w in ws}

        def score(w):
            pending, new, bs = task.rank_scores[w.name]
            return ((pending + new) * (bs + 1), new, ws.index(w))
        return sorted(ws, key=score)

    def on_assigned(self, worker, pool, task=None):
        if task is None:
            return
        n_tokens = len(pool.prompt_tokens(task))
        blocks = self._blocks(pool, task)
        cached = self._cached(blocks, n_tokens, worker)
        cache = self.shadow.setdefault(worker.name, OrderedDict())
        for h in blocks:
            cache[h] = None
            cache.move_to_end(h)  # refresh existing blocks as most recent
        for _ in range(len(cache) - pool.kv_tokens(worker) // self.BLOCK_SIZE):
            cache.popitem(last=False)
        task.predicted_cached_tokens = cached  # logged per request
        task.lmetric_scores = dict(getattr(task, "rank_scores", {}))  # logged per request
        task.uncached_tokens = n_tokens - cached
        task.prefill_drained = False
        self.pending_prefill[worker.name] = (
            self.pending_prefill.get(worker.name, 0) + task.uncached_tokens)

    def on_prefill_done(self, worker, pool, task=None):
        if task is not None and not task.prefill_drained:
            self.pending_prefill[worker.name] -= task.uncached_tokens
            task.prefill_drained = True

    def on_finished(self, worker, pool, task=None):
        self.on_prefill_done(worker, pool, task)  # no-op if the first chunk already drained it


class RowAffinityPolicy(RoundRobinPolicy):
    """Round robin for a row's first placement; every later call of the row stays there."""
    name = "row_affinity"
    sticky = True


POLICIES = {
    RoundRobinPolicy.name: RoundRobinPolicy,
    LeastOutstandingPolicy.name: LeastOutstandingPolicy,
    CostAwarePolicy.name: CostAwarePolicy,
    RowAffinityPolicy.name: RowAffinityPolicy,
    LMetricPolicy.name: LMetricPolicy,
}


def make_policy(name):
    try:
        return POLICIES[name]()
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}")


async def admit(stage, task, pool, policy):
    """Pick a worker for a task and reserve memory on it.

    Returns the reserved budget, or None if no worker has room.
    `stage` only needs an async accept(task, manager) method that returns a
    budget on success and None (with no side effects) on failure.
    """
    state = task.ctx.state

    # Follow-up (retry, later operator): stay on the assigned worker.
    if state.worker is not None:
        return await stage.accept(task, pool.manager(state.worker))

    # Fresh row: try workers in the policy's order until one has room.
    for w in policy.rank(pool, task):
        budget = await stage.accept(task, pool.manager(w))
        if budget is not None:
            state.worker = w
            state.executor = w.executor  # operators call state.executor, so they need no edits
            policy.on_assigned(w, pool)
            return budget
    return None
