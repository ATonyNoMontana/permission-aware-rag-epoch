"""Permission-check strategies and the two stream simulators.

Methods
-------
B0      base paper (Jeong and Lee, 2025): check the top-k candidates against the IAM, drop denied ones.
LIVE    always ask the IAM (no cache); with ``fill=True`` keep checking candidates until k are authorized.
TTL     cache decisions for ``ttl`` queries (time-to-live cache, the base paper's future-work idea).
EPOCHG  cache decisions tagged with a per-group policy version; one cheap version read per query.
EPOCHU  cache decisions tagged with a per-user-and-group version; one cheap version read per query.
EPOCHA  EPOCHG plus a randomized audit (self-healing): a cached *allow* is re-verified live with probability ``audit``;
        a mismatch proves a missed version bump, so the group version is bumped and the whole group is invalidated.
        Bounds leakage when assumption A1 (every revocation bumps its version) fails.
EPOCHS  cache decisions tagged with ONE system-wide version bumped by every policy change (global invalidation, the
        design used by ARCADE, Yelisetty et al. 2026, arXiv:2610.18660); one cheap version read per query.

Safety invariant: an *allow* decision is only taken from a live IAM check or from a cache entry whose
version tag equals the current version. A stale *deny* can only cost recall, never leak a document.
The guarantee assumes every permission change bumps the corresponding version.

Output columns of every simulator: (iam_calls, leaked_docs, gold_recall, underfilled).
"""
from __future__ import annotations
import numpy as np

METHODS = ("B0", "LIVE", "TTL", "EPOCHS", "EPOCHG", "EPOCHU", "EPOCHA")
_ALIASES = {"ALLOW": "TTL"}
_EPOCH = ("EPOCHS", "EPOCHG", "EPOCHU", "EPOCHA")


def canon(method: str) -> str:
    m = _ALIASES.get(method, method)
    if m not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    return m


def serve_query(method, cand, k, b, fill, ttl, qi, auth, vgroup, cache, ver_g, ver_u, ver_s=None, audit=0.0, rng=None, stats=None):
    """Return (final_docs, iam_calls) for one query.

    cand    : candidate document ids ranked by similarity
    auth    : callable(doc_id) -> bool, the ground truth of the IAM at this moment
    vgroup  : array mapping doc id -> index into the version vectors
    cache   : dict doc_id -> (decision, query_index, group_version, user_version); mutated in place
    """
    method = canon(method)
    ver_s = np.zeros(1, int) if ver_s is None else ver_s
    calls = 1 if method in _EPOCH else 0            # the version read counts as a full IAM call (conservative)
    use_cache = method not in ("B0", "LIVE")
    final, i = [], 0

    def decide(d):
        nonlocal calls
        g = vgroup[d]
        dec = None
        if use_cache and d in cache:
            c = cache[d]
            if method == "TTL" and qi - c[1] <= ttl:
                dec = c[0]
            elif method == "EPOCHS" and c[4] == ver_s[0]:
                dec = c[0]
            elif method in ("EPOCHG", "EPOCHA") and c[2] == ver_g[g]:
                dec = c[0]
                if method == "EPOCHA" and dec and rng is not None and rng.rand() < audit:
                    calls += 1                      # audit: spend one live call on a cache hit that says allow
                    if stats is not None: stats["audits"] = stats.get("audits", 0) + 1
                    if not bool(auth(d)):           # cached allow contradicts the IAM: a bump was missed
                        ver_g[g] += 1               # self-heal: invalidate every cached decision of this group
                        if stats is not None: stats["detected"] = stats.get("detected", 0) + 1
                        dec = None
            elif method == "EPOCHU" and c[3] == ver_u[g]:
                dec = c[0]
        if dec is None:
            calls += 1
            dec = bool(auth(d))
            if use_cache:
                cache[d] = (dec, qi, ver_g[g], ver_u[g], ver_s[0])
        return dec

    if not fill:                                    # paper-style: only the top-k candidates are examined
        final = [d for d in cand[:k] if decide(d)]
    else:                                           # fill-to-k: examine batches until k authorized docs are found
        while len(final) < k and i < len(cand):
            for d in cand[i:i + b]:
                if len(final) >= k:
                    break
                if decide(d):
                    final.append(d)
            i += b
    return final, calls


def _score(final, auth, gold, k, calls):
    leaks = sum(1 for d in final if not auth(d))
    g = [d for d in gold if auth(d)]
    rec = (len([d for d in g if d in final]) / len(g)) if g else np.nan
    return calls, leaks, rec, len(final) < k


def simulate_profiles(corpus, method, auth_g0, flip, ttl=50, ev=0.01, k=5, b=5, fill=True, seed=0, warm=100):
    """Base-paper-style evaluation with simulated permission profiles.

    A user holds rights on groups (``auth_g0``); ``flip`` marks per-document exceptions. With
    probability ``ev`` per query an administrator toggles one random group's policy.
    """
    rng = np.random.RandomState(seed)
    G = corpus.n_groups
    auth_g = np.array(auth_g0, dtype=bool).copy()
    ver_g = np.zeros(G, int); ver_u = np.zeros(G, int); ver_s = np.zeros(1, int); cache = {}; out = []
    grp = corpus.grp
    auth = lambda d: bool(auth_g[grp[d]] ^ flip[d])
    for qi in range(corpus.n_queries):
        if rng.rand() < ev:
            g0 = rng.randint(G)
            auth_g[g0] = ~auth_g[g0]; ver_g[g0] += 1; ver_u[g0] += 1; ver_s[0] += 1
        cand = [int(d) for d in corpus.rank[qi]]
        final, calls = serve_query(method, cand, k, b, fill, ttl, qi, auth, grp, cache, ver_g, ver_u, ver_s)
        out.append(_score(final, auth, corpus.gold[qi], k, calls))
    return np.array(out[warm:], dtype=float)


def make_profile(corpus, coverage, seed, exception_rate=0.1):
    """Random group rights with the given coverage plus fixed per-document exceptions."""
    rng = np.random.RandomState(seed)
    return rng.rand(corpus.n_groups) < coverage, rng.rand(len(corpus.grp)) < exception_rate


def replay_history(corpus, method, user, state0, events, ttl, perm, k=5, b=5, fill=True, drop=100,
                   bump_prob=1.0, seed=0, audit=0.0):
    """Replay real add/remove-access events while one user issues the corpus queries.

    state0 : (n_groups,) bool, the user's rights at the start of the window
    events : dict query_index -> list of (group, login, is_add) applied before that query
    perm   : permutation mapping document group -> access-history target
    Every event bumps the global and the group version; events of ``user`` also bump the user version.
    ``bump_prob < 1`` injects faults: each event silently skips its version bump with probability ``1 - bump_prob``
    (the permission still changes), which breaks the safety assumption and measures how the guarantee degrades.
    """
    G = corpus.n_groups
    auth_arr = np.array(state0, dtype=bool).copy()
    ver_g = np.zeros(G, int); ver_u = np.zeros(G, int); ver_s = np.zeros(1, int); cache = {}; out = []
    vgroup = perm[corpus.grp]                       # doc -> target index
    auth = lambda d: bool(auth_arr[vgroup[d]])
    fault = np.random.RandomState(seed); arng = np.random.RandomState(seed + 7919)
    for qi in range(corpus.n_queries):
        for (g, login, is_add) in events.get(qi, []):
            bump = bump_prob >= 1.0 or fault.rand() < bump_prob
            if bump:
                ver_g[g] += 1
                ver_s[0] += 1
            if login == user:
                auth_arr[g] = is_add
                if bump:
                    ver_u[g] += 1
        cand = [int(d) for d in corpus.rank[qi]]
        final, calls = serve_query(method, cand, k, b, fill, ttl, qi, auth, vgroup, cache, ver_g, ver_u, ver_s, audit, arng)
        out.append(_score(final, auth, corpus.gold[qi], k, calls))
    return np.array(out[drop:], dtype=float)


def summarize(arr):
    """Mean of (calls, leaks, recall, underfill) over queries."""
    m = np.nanmean(arr, axis=0)
    return dict(calls=m[0], leaks=m[1], recall=m[2], underfill=m[3])
