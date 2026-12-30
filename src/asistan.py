"""Konaklama asistanı: istek -> tercih -> filtreler -> yön uyumu -> RP3β -> son skor -> açıklama.

1. LLM isteği yapılandırılmış tercihe çevirir (src/llm.py).
2. Sert filtreler: aktif ilan, minimum gece, kapasite, yatakhane, oda tipi, bütçe, özel banyo, ilçe/mahalle.
3. Yön uyumu = Σ öncelik · z(yön skoru) − Σ z(istenen yere uzaklık) + 0,5 · ortalama(z(log popülerlik), z(genel puan)).
   Son terim düşük ağırlıklı bir eşitlik bozucudur.
4. RP3β: tohum = beğenilen ilanlar; beğeni yoksa yön uyumunda ilk 5 ilan.
5. Son skor = z(uyum) + λ · z(RP3β). λ beğeni yokken notebook'un 7. bölümünde seçilen değer
   (reports/asistan/asistan_ayar.json), beğeni varken 1,0. Fiyat etiketi sıralamaya girmez, açıklamada gösterilir.
6. LLM ilk ilanlar için yalnızca kanıta dayanan bir açıklama yazar; açıklamadaki sayılar kanıtla karşılaştırılır.
"""
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import (ASPECTS, KISA_LISTE, LAMBDA_BEGENI, LAMBDA_TOHUM, MAX_PER_HOST, PROCESSED_FILES, REPORTS_ASISTAN,
                        SHORT_STAY_MAX_NIGHTS, TOHUM_SAYISI)
from src.llm import ASPECT_TR, ROOM_TYPES, chat, explain, extract_preferences, unsupported_numbers
from src.oneri import secilen_rp3

TEMEL_AGIRLIK = 0.5
DORM = r"\bdorm(?:itory|itorio)?s?\b|\bbed in (?:a )?(?:\d+[- ]?bed )?(?:mixed |female |male )?(?:dorm|shared)|\blitera"
ETIKET_TR = {1.0: "benzerlerine göre ucuz", 0.0: "benzerleriyle aynı düzeyde", -1.0: "benzerlerine göre pahalı"}


def _z(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) == 0 or np.isnan(x).all():
        return np.zeros(len(x))
    x = np.where(np.isnan(x), np.nanmean(x), x)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def _r(v, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return int(round(float(v))) if nd == 0 else round(float(v), nd)


AYAR_DOSYASI = REPORTS_ASISTAN / "asistan_ayar.json"


def asistan_ayari() -> tuple[int | None, float]:
    """Kısa liste ve beğeni yokken RP3β ağırlığı: notebook'un 7. bölümünde seçilen ayar, yoksa config."""
    if AYAR_DOSYASI.exists():
        d = json.loads(AYAR_DOSYASI.read_text())
        return d["kisa_liste"], float(d["lambda_tohum"])
    return KISA_LISTE, LAMBDA_TOHUM


class Asistan:
    def __init__(self, llm=chat):
        self.L = pd.read_parquet(PROCESSED_FILES["app_listings"]).sort_values("item_idx").reset_index(drop=True)
        self.E = pd.read_parquet(PROCESSED_FILES["app_evidence"]).set_index(["listing_id", "aspect"])
        self.karar = json.loads(PROCESSED_FILES["yon_karari"].read_text())["kaynak"]
        self.districts = sorted(self.L["neighbourhood_group_cleansed"].dropna().unique())
        self.neighbourhoods = sorted(self.L["neighbourhood_cleansed"].dropna().unique())
        self.id_to_idx = dict(zip(self.L["listing_id"], self.L["item_idx"]))
        self.llm = llm
        # RP3β bütün konaklamalarla (eğitim + doğrulama + test) eğitilir. Saf ya da yan bilgili RP3β'dan
        # doğrulamada iyi olanı ve onun ayarları notebook'un 4. bölümündeki aramadan gelir.
        split = pd.read_parquet(PROCESSED_FILES["split"], columns=["user_idx", "item_idx"])
        X = sp.csr_matrix((np.ones(len(split), dtype=np.float32), (split["user_idx"], split["item_idx"])),
                          shape=(split["user_idx"].max() + 1, len(self.L)))
        self.rp3_adi, cls, params = secilen_rp3()
        self.rp3 = cls(**params).fit(X)
        self.kisa_liste, self.lam_tohum = asistan_ayari()

    # -- 1. tercih
    def parse(self, text: str) -> dict:
        return extract_preferences(text, self.districts, self.neighbourhoods, llm=self.llm)

    # -- 2. sert filtreler
    def candidate_mask(self, prefs: dict, exclude_ids=(), only_active: bool = True) -> tuple[np.ndarray, dict]:
        L, steps = self.L, {}
        mask = np.ones(len(L), dtype=bool)

        def apply(name, cond):
            nonlocal mask
            mask &= np.asarray(cond, dtype=bool)
            steps[name] = int(mask.sum())

        apply("başlangıç", np.ones(len(L), dtype=bool))
        if only_active:
            apply("aktif ilan", L["aktif"].fillna(False))
        nights = prefs.get("gece_sayisi") or SHORT_STAY_MAX_NIGHTS
        apply(f"minimum gece ≤ {nights}", L["minimum_nights"] <= nights)
        if prefs.get("kisi_sayisi"):
            apply(f"kapasite ≥ {prefs['kisi_sayisi']}", L["accommodates"] >= prefs["kisi_sayisi"])
        if prefs.get("oda_tipi") != "ortak_oda":   # yatakhanede "kapasite" odanın tamamıdır, kiralanan tek yatak
            dorm = ((L["room_type"] == "Shared room")
                    | L["property_type"].fillna("").str.contains("shared room", case=False)
                    | L["name"].fillna("").str.contains(DORM, case=False, regex=True))
            apply("yatakhane hariç", ~dorm)
        if prefs.get("oda_tipi"):
            apply(f"oda tipi: {prefs['oda_tipi']}", L["room_type"] == ROOM_TYPES[prefs["oda_tipi"]])
        if prefs.get("butce_gece_max"):
            apply(f"fiyat ≤ {prefs['butce_gece_max']:g} €", L["fiyat"] <= prefs["butce_gece_max"])
        if prefs.get("butce_gece_min"):
            apply(f"fiyat ≥ {prefs['butce_gece_min']:g} €", L["fiyat"] >= prefs["butce_gece_min"])
        if prefs.get("ozel_banyo"):
            apply("özel banyo", ~L["bathroom_shared"].fillna(False).astype(bool))
        if prefs.get("mahalleler") or prefs.get("ilceler"):
            apply("ilçe / mahalle", L["neighbourhood_cleansed"].isin(prefs.get("mahalleler") or [])
                  | L["neighbourhood_group_cleansed"].isin(prefs.get("ilceler") or []))
        if len(exclude_ids):
            apply("beğenilen / gizlenen hariç", ~L["listing_id"].isin(list(exclude_ids)))
        return mask, steps

    # -- 3-5. sıralama
    def uyum(self, cand: pd.DataFrame, prefs: dict, use_preferences: bool = True) -> np.ndarray:
        u = TEMEL_AGIRLIK * 0.5 * (_z(np.log1p(cand["populerlik"])) + _z(cand["review_scores_rating"]))
        if use_preferences:
            for a, w in prefs.get("oncelikler", {}).items():
                if w > 0:
                    col = "sosyallik_orani" if a == "sosyallik" else f"yon_{a}"
                    u = u + w * _z(cand[col])
            for key in prefs.get("yakin_olsun", []):
                u = u - _z(cand[f"d_{key}"])
        return u

    def recommend(self, prefs: dict, liked_ids=(), k: int = 5, hidden_ids=(), only_active: bool = True,
                  use_preferences: bool = True, lam: float | None = None,
                  kisa_liste="ayar") -> tuple[pd.DataFrame, dict]:
        """lam: RP3β ağırlığını elle vermek için (notebook'un 7. bölümü); verilmezse config'deki değerler.
        kisa_liste: yön uyumuna göre RP3β'ya geçen ilan sayısı; None ise eleme yapılmaz, bütün adaylar tek skorla
        sıralanır. "ayar": notebook'un 7. bölümündeki seçim (yoksa config)."""
        if kisa_liste == "ayar":
            kisa_liste = self.kisa_liste
        mask, steps = self.candidate_mask(prefs, list(liked_ids) + list(hidden_ids), only_active)
        cand = self.L[mask].copy()
        if cand.empty:
            return cand, steps
        cand["uyum"] = self.uyum(cand, prefs, use_preferences)
        cand = cand.sort_values("uyum", ascending=False)
        if kisa_liste is not None:
            cand = cand.head(kisa_liste)
            steps["kısa liste (yön uyumu)"] = len(cand)
        cand = cand.copy()

        liked = [self.id_to_idx[i] for i in liked_ids if i in self.id_to_idx]
        seeds = liked or cand["item_idx"].head(TOHUM_SAYISI).tolist()
        H = sp.csr_matrix((np.ones(len(seeds), np.float32), ([0] * len(seeds), seeds)), shape=(1, len(self.L)))
        cand["rp3"] = self.rp3.score_rows(H)[0][cand["item_idx"].to_numpy()]
        lam = (LAMBDA_BEGENI if liked else self.lam_tohum) if lam is None else lam
        cand["skor"] = _z(cand["uyum"]) + lam * _z(cand["rp3"])
        cand = cand.sort_values("skor", ascending=False)
        cand = cand[cand.groupby("host_id").cumcount() < MAX_PER_HOST]
        return cand.head(k).reset_index(drop=True), steps

    def over_budget(self, prefs: dict, main: pd.DataFrame, liked_ids=(), margin: float = 0.15, n: int = 2,
                    hidden_ids=(), only_active: bool = True) -> pd.DataFrame:
        """Bütçeyi en fazla margin oranında aşan ama isteğe ana listedekilerden daha iyi uyan ilanlar.
        Bütçe kesin kısıt olarak kalır; bunlar ayrı ve açıkça etiketlenmiş alternatiflerdir."""
        budget = prefs.get("butce_gece_max")
        if not budget or margin <= 0 or main.empty:
            return main.iloc[0:0]
        wide = {**prefs, "butce_gece_max": budget * (1 + margin)}
        pool, _ = self.recommend(wide, liked_ids, k=50, hidden_ids=hidden_ids, only_active=only_active)
        ref = pool[pool["listing_id"].isin(main["listing_id"])]
        if pool.empty or ref.empty:
            return pool.iloc[0:0]
        extra = pool[(pool["fiyat"] > budget) & (pool["uyum"] > ref["uyum"].mean())
                     & (pool["skor"] > ref["skor"].min())].head(n).copy()
        extra["fazla_eur"] = (extra["fiyat"] - budget).round(0)
        extra["fazla_yuzde"] = (100 * (extra["fiyat"] / budget - 1)).round(0)
        return extra.reset_index(drop=True)

    # -- 6. kanıt ve açıklama
    def aspect_info(self, row: pd.Series, a: str) -> dict | None:
        """Bir yön için kanıt: NLP'den bahsedilme ve olumlu payı, örnek cümleler; alt skor kaynaklıysa yıldız."""
        lid = row["listing_id"]
        item = {"yon": ASPECT_TR[a]}
        if self.karar.get(a) == "alt_skor" and pd.notna(row.get(f"alt_ham_{a}")):
            item["airbnb_alt_skoru"] = _r(row[f"alt_ham_{a}"], 2)
        if (lid, a) in self.E.index:
            e = self.E.loc[(lid, a)]
            item.update({"bahsedilme": int(e["bahsedilme"]), "olumlu_yuzde": int(e["olumlu_pay"])})
            if a == "sosyallik" and pd.notna(row.get("sosyallik_orani")):
                item["yorumlarda_bahsedilme_yuzdesi"] = int(round(100 * row["sosyallik_orani"]))
            if isinstance(e["ornek_olumlu"], str):
                item["ornek_olumlu_cumle"] = e["ornek_olumlu"]
            if isinstance(e["ornek_olumsuz"], str):
                item["ornek_olumsuz_cumle"] = e["ornek_olumsuz"]
        return item if len(item) > 1 else None

    def evidence(self, row: pd.Series, prefs: dict) -> dict:
        pri = prefs.get("oncelikler", {})
        order = sorted(ASPECTS, key=lambda a: (-pri.get(a, 0), -(row.get(f"n_{a}") or 0)))
        aspects = []
        for a in order:
            if pri.get(a, 0) == 0 and len(aspects) >= 3:
                continue
            info = self.aspect_info(row, a)
            if info:
                aspects.append({**info, "kullanici_onceligi": pri.get(a, 0)})
        ev = {"ilan": row["name"], "mahalle": row["neighbourhood_cleansed"], "ilce": row["neighbourhood_group_cleansed"],
              "oda_tipi": row["room_type"], "kapasite": int(row["accommodates"]),
              "banyo": "ortak" if bool(row.get("bathroom_shared")) else "özel",
              "gecelik_fiyat_eur": _r(row["fiyat"], 0), "genel_puan": _r(row["review_scores_rating"], 2),
              "yorum_sayisi": int(row["number_of_reviews"]), "yorumlardan_yonler": aspects}
        if pd.notna(row.get("fark_yuzde")):
            ev["fiyat_kiyasi"] = {"benzer_ilanlara_gore_tahmini_fiyat_eur": _r(row["tahmini_fiyat"], 0),
                                  "fark_yuzde": _r(row["fark_yuzde"], 0),
                                  "degerlendirme": ETIKET_TR.get(row.get("fiyat_etiketi"))}
        budget = prefs.get("butce_gece_max")
        if budget and pd.notna(row["fiyat"]) and row["fiyat"] > budget:
            ev["butce_durumu"] = {"butce_eur": _r(budget, 0), "asim_eur": _r(row["fiyat"] - budget, 0)}
        if prefs.get("yakin_olsun"):
            ev["istenen_yerlere_uzaklik_km"] = {k: _r(row[f"d_{k}"], 1) for k in prefs["yakin_olsun"]}
        return ev

    def explain(self, row: pd.Series, prefs: dict, request: str) -> tuple[str, list, dict]:
        ev = self.evidence(row, prefs)
        text = explain(ev, request, llm=self.llm)
        return text, unsupported_numbers(text, ev, request), ev

