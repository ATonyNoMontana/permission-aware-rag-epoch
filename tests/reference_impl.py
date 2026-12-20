"""Verbatim copies of the first exploratory implementations (Colab cells), used only to check that the
refactored library reproduces them exactly. Globals mimic the notebook state."""
import numpy as np


def sim_real_ref(method, user, st0, evq, T, perm, qs, grp, rank, gold_all, G, K=5, B=5, DROP=100):
    auth = st0.copy(); verG = np.zeros(G, int); verU = np.zeros(G, int); cache = {}; out = []
    for qi in range(len(qs)):
        for (g, lg, ad) in evq.get(qi, []):
            verG[g] += 1
            if lg == user: auth[g] = ad; verU[g] += 1
        tgt = lambda d: perm[grp[d]]
        calls = 1 if method in ("EPOCHG", "EPOCHU") else 0
        cand = [int(d) for d in rank[qi]]
        if method == "B0":
            final = [d for d in cand[:K] if auth[tgt(d)]]; calls = K
        else:
            final = []; i = 0
            while len(final) < K and i < len(cand):
                batch = cand[i:i + B]; i += B
                for d in batch:
                    if len(final) >= K: break
                    g = tgt(d); dec = None
                    if d in cache:
                        c = cache[d]
                        if method.startswith("ALLOW") and qi - c[1] <= T: dec = c[0]
                        if method == "EPOCHG" and c[2] == verG[g]: dec = c[0]
                        if method == "EPOCHU" and c[3] == verU[g]: dec = c[0]
                    if dec is None:
                        calls += 1; dec = bool(auth[g])
                        if method != "LIVE": cache[d] = (dec, qi, verG[g], verU[g])
                    if dec: final.append(d)
        leaks = sum(1 for d in final if not auth[tgt(d)])
        gold = [d for d in gold_all[qi] if auth[tgt(d)]]
        rec = (len([d for d in gold if d in final]) / len(gold)) if gold else np.nan
        out.append((calls, leaks, rec, len(final) < K))
    return np.array(out[DROP:], dtype=float)


def sim_profiles_ref(method, authG0, flip, qs, grp, rank, gold_all, G, WARM=100, T=50, ev=0.01, k=5, b=5, seed=0):
    rng = np.random.RandomState(seed)
    authG = authG0.copy(); cache = {}; gep = np.zeros(G, int); st = []
    for qi in range(len(qs)):
        if rng.rand() < ev:
            g0 = rng.randint(G); authG[g0] = ~authG[g0]; gep[g0] += 1
        auth = lambda d: bool(authG[grp[d]] ^ flip[d])
        calls = 1 if method == "EPOCHG" else 0
        cand = [int(d) for d in rank[qi]]
        if method == "B0":
            final = [d for d in cand[:k] if auth(d)]; calls = k
        else:
            final = []; i = 0
            while len(final) < k and i < len(cand):
                batch = cand[i:i + b]; i += b
                for d in batch:
                    if len(final) >= k: break
                    dec = None
                    if d in cache:
                        if method == "ALLOW" and qi - cache[d][1] <= T: dec = cache[d][0]
                        if method == "EPOCHG" and cache[d][2] == gep[grp[d]]: dec = cache[d][0]
                    if dec is None:
                        calls += 1; dec = auth(d)
                        if method in ("ALLOW", "EPOCHG"): cache[d] = (dec, qi, gep[grp[d]])
                    if dec: final.append(d)
        leaks = sum(1 for d in final if not auth(d))
        g = [d for d in gold_all[qi] if auth(d)]
        rec = (len([d for d in g if d in final]) / len(g)) if g else np.nan
        st.append((calls, leaks, rec, len(final) < k))
    return np.array(st[WARM:], dtype=float)
