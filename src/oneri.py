"""RP3β öneri modeli (asistan ve uygulama bunu kullanır; değerlendirme notebook'tadır).

RP3BetaModel      İlan–misafir ağında 3 adımlı rastgele yürüyüş (Christoffel ve ark., 2015).
RP3BetaYanModel   RP3β + yan bilgi: ağa mahalle, oda tipi, kapasite grubu ve fiyat dilimi düğümleri eklenir.
                  Ortak misafiri olmayan iki ilan aynı özellik düğümü üzerinden birbirine ulaşabilir.
"""
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from src.config import PROCESSED_FILES, REPORTS_ONERI


def keep_top_k(W: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Her satırda en büyük k değeri tutar."""
    W = W.tocsr()
    rows, cols, vals = [], [], []
    for i in range(W.shape[0]):
        s, e = W.indptr[i], W.indptr[i + 1]
        d, c = W.data[s:e], W.indices[s:e]
        if len(d) > k:
            idx = np.argpartition(-d, k)[:k]
            d, c = d[idx], c[idx]
        rows.append(np.full(len(d), i))
        cols.append(c)
        vals.append(d)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=W.shape,
                         dtype=np.float32)


class RP3BetaModel:
    """Skor = kullanıcının geçmişi @ W.
    W = P(ilan -> misafir) @ P(misafir -> ilan), olasılıklar alpha kuvvetiyle; sütunlar popülerlik^beta ile bölünür.
    Her ilan için en benzer top_k komşu tutulur."""

    def __init__(self, alpha=1.0, beta=0.5, top_k=200):
        self.alpha, self.beta, self.top_k = alpha, beta, int(top_k)
        self.name = f"rp3beta(alpha={alpha:.3g},beta={beta:.3g},k={self.top_k})"

    def fit(self, X):
        X = X.tocsr().astype(np.float32)
        pop = np.asarray((X > 0).sum(axis=0)).ravel().astype(np.float32)
        P_ui = normalize(X, norm="l1", axis=1)
        P_iu = normalize(X.T.tocsr(), norm="l1", axis=1)
        if self.alpha != 1.0:
            P_ui.data = np.power(P_ui.data, self.alpha)
            P_iu.data = np.power(P_iu.data, self.alpha)
        W = (P_iu @ P_ui).tocsr()
        W.setdiag(0)
        W.eliminate_zeros()
        if self.beta > 0:
            W = W @ sp.diags(1.0 / np.power(np.maximum(pop, 1.0), self.beta))
        self.W = keep_top_k(W, self.top_k)
        self.X = X
        return self

    def score(self, user_idx):
        return self.score_rows(self.X[user_idx])

    def score_rows(self, H):
        """H: her satır bir kullanıcının geçmişi. Veri setinde olmayan bir kullanıcı için de skor verir."""
        return (sp.csr_matrix(H, dtype=np.float32) @ self.W).toarray()


def kapasite_grubu(n) -> str:
    return "1-2" if n <= 2 else "3-4" if n <= 4 else "5-6" if n <= 6 else "7+"


def item_attribute_matrix(n_items: int) -> sp.csr_matrix:
    """İlan x özellik düğümü (mahalle, oda tipi, kapasite grubu, fiyatın beşte birlik dilimi) ikili matrisi."""
    items = pd.read_parquet(PROCESSED_FILES["item_index"])
    info = pd.read_parquet(PROCESSED_FILES["listings"],
                           columns=["listing_id", "neighbourhood_cleansed", "room_type", "accommodates", "price"])
    df = items.merge(info, on="listing_id", how="left").sort_values("item_idx")
    dilim = pd.qcut(df["price"].where(df["price"] > 0), 5, labels=False, duplicates="drop")
    keys = pd.DataFrame({
        "mahalle": "mahalle=" + df["neighbourhood_cleansed"].astype(str),
        "oda": "oda=" + df["room_type"].astype(str),
        "kapasite": "kapasite=" + df["accommodates"].fillna(2).map(kapasite_grubu),
        "fiyat": ("fiyat=" + dilim.astype("Int64").astype(str)).where(dilim.notna()),
    }, index=df["item_idx"].to_numpy())
    long = keys.stack().dropna()
    codes, names = pd.factorize(long.to_numpy())
    return sp.csr_matrix((np.ones(len(codes), dtype=np.float32), (long.index.get_level_values(0), codes)),
                         shape=(n_items, len(names)))


class RP3BetaYanModel(RP3BetaModel):
    """Skor = geçmiş @ W + w * (geçmiş @ P_ia) @ P_ai / pop^beta.
    İlk terim misafir yolu (RP3β), ikincisi özellik yolu (ilan -> özellik -> ilan). w = 0'da RP3β'ya eşittir."""

    def __init__(self, alpha=1.0, beta=0.5, top_k=200, w=0.1):
        super().__init__(alpha, beta, top_k)
        self.w = float(w)
        self.name = f"rp3beta_yan(alpha={alpha:.3g},beta={beta:.3g},k={self.top_k},w={self.w:.3g})"

    def fit(self, X):
        super().fit(X)
        A = item_attribute_matrix(X.shape[1])
        P_ia = normalize(A, norm="l1", axis=1)
        P_ai = normalize(A.T.tocsr(), norm="l1", axis=1)
        if self.alpha != 1.0:
            P_ia.data = np.power(P_ia.data, self.alpha)
            P_ai.data = np.power(P_ai.data, self.alpha)
        pop = np.asarray((self.X > 0).sum(axis=0)).ravel().astype(np.float32)
        self.ceza = (1.0 / np.power(np.maximum(pop, 1.0), self.beta)).astype(np.float32)
        self.P_ia, self.P_aiT = P_ia.tocsr(), P_ai.T.tocsr()
        return self

    def score_rows(self, H):
        H = sp.csr_matrix(H, dtype=np.float32)
        misafir = (H @ self.W).toarray()
        if self.w <= 0:
            return misafir
        dugum = (H @ self.P_ia).toarray()            # kullanıcı x özellik düğümü
        ozellik = (self.P_aiT @ dugum.T).T            # kullanıcı x ilan
        return misafir + self.w * ozellik * self.ceza[None, :]


# ----------------------------------------------------------------------------- seçilen ayarlar
def tuning_path(name: str):
    return REPORTS_ONERI / f"tuning_{name}.csv"


def best_params(name: str) -> dict:
    """Bayesçi aramanın seçtiği ayar: kapsam kısıtını sağlayan denemeler içinde NDCG@10'u en yüksek olan."""
    df = pd.read_csv(tuning_path(name))
    ok = df[df["kisit_saglandi"]] if df["kisit_saglandi"].any() else df
    return json.loads(ok.sort_values("ndcg", ascending=False).iloc[0]["params_json"])


def secilen_rp3():
    """Asistanın kullandığı model: RP3β ile yan bilgili RP3β'dan doğrulama NDCG@10'u yüksek olan."""
    skor = {}
    for ad in ("rp3beta", "rp3beta_yan"):
        df = pd.read_csv(tuning_path(ad))
        ok = df[df["kisit_saglandi"]] if df["kisit_saglandi"].any() else df
        skor[ad] = ok["ndcg"].max()
    ad = max(skor, key=skor.get)
    cls = RP3BetaYanModel if ad == "rp3beta_yan" else RP3BetaModel
    return ad, cls, best_params(ad)
