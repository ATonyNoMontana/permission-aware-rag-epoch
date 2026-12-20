"""UCI Amazon Access Samples: real add_access / remove_access history as a permission-change stream."""
from __future__ import annotations
import numpy as np
import pandas as pd


class AccessHistory:
    """Targets are the ``n_groups`` most held resources among heavy users; each is one document group."""

    def __init__(self, csv_path: str, n_groups: int = 20, min_targets: int = 20,
                 date_range=("1995-01-01", "2013-12-31")):
        H = pd.read_csv(csv_path, usecols=["ACTION", "TARGET_NAME", "LOGIN", "AUTHORIZATION_DATE"])
        H["T"] = pd.to_datetime(H.AUTHORIZATION_DATE, errors="coerce")
        self.n_bad_dates = int(H["T"].isna().sum())
        H = H.dropna(subset=["T"])
        H = H[(H["T"] >= date_range[0]) & (H["T"] <= date_range[1])].sort_values("T").reset_index(drop=True)
        H["add"] = (H.ACTION == "add_access")
        touched = H.groupby("LOGIN").TARGET_NAME.nunique()
        self.heavy = set(touched[touched >= min_targets].index)
        final = H.groupby(["LOGIN", "TARGET_NAME"]).add.last()
        held = final[final].reset_index()
        held = held[held.LOGIN.isin(self.heavy)]
        pool = held.TARGET_NAME.value_counts().index[:n_groups].tolist()
        self.G = n_groups
        tix = {t: i for i, t in enumerate(pool)}
        Hp = H[H.TARGET_NAME.isin(pool)].copy()
        Hp["g"] = Hp.TARGET_NAME.map(tix).astype(int)
        self.events = Hp
        first = Hp.groupby(["LOGIN", "g"])["add"].first()
        # a first action of "remove" means the user held the right before the log starts
        self.base = (~first).unstack().reindex(columns=range(n_groups)).fillna(False).astype(bool)
        self.n_rows = len(H)

    def state_at(self, t0) -> pd.DataFrame:
        """Boolean (user x group) matrix of rights just before time ``t0``."""
        Hp = self.events
        pre = Hp[Hp["T"] < t0].groupby(["LOGIN", "g"])["add"].last().unstack().reindex(index=self.base.index,
                                                                                         columns=range(self.G))
        m = pre.notna()
        return self.base.where(~m, pre.fillna(False).astype(bool)).astype(bool)

    def window_events(self, t0, t1, n_queries: int) -> dict:
        """Map events in [t0, t1) onto query indices proportionally to time."""
        Hp = self.events
        W = Hp[(Hp["T"] >= t0) & (Hp["T"] < t1)]
        ev = {}
        for t, g, lg, ad in zip(W["T"], W["g"], W["LOGIN"], W["add"]):
            qi = min(n_queries - 1, int((t - t0) / (t1 - t0) * n_queries))
            ev.setdefault(qi, []).append((int(g), lg, bool(ad)))
        return ev

    def n_events(self, t0, t1) -> int:
        Hp = self.events
        return int(((Hp["T"] >= t0) & (Hp["T"] < t1)).sum())
