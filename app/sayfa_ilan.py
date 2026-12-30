"""İlan detayı: fiyat kıyası, yön skorları (alt puan ya da yorumlar) ve örnek cümleler, uzaklıklar, RP3β komşuları."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

from ortak import (ASPECT_TR, LANDMARK_TR, ROOM_EN_TR, SAFETY_NOTE, alt_bilgi, baslik, bitir, fmt_price, get_assistant,
                   make_map, page_setup, price_badge)
from src.config import ASPECTS

page_setup()
a = get_assistant()
ss = st.session_state

baslik("Fiyat kıyası, yorumlardan çıkan yön skorları, uzaklıklar ve benzer ilanlar.", sayfa="İlan detayı")
q = st.text_input("İlan numarası veya adı", value=str(ss.get("detay_id", "")))
L = a.L
if q.strip().isdigit():
    match = L[L["listing_id"] == int(q.strip())]
elif q.strip():
    match = L[L["name"].fillna("").str.contains(q.strip(), case=False, regex=False)].sort_values(
        "populerlik", ascending=False).head(50)
else:
    match = L.iloc[0:0]
if match.empty:
    st.info("Bir ilan numarası gir ya da Asistan sayfasındaki bir önerinin 'Ayrıntılar' düğmesine bas.")
    bitir()
if len(match) > 1:
    lid = st.selectbox("Eşleşen ilanlar", match["listing_id"],
                       format_func=lambda i: f"{L.set_index('listing_id').at[i, 'name']} ({i})")
    row = L[L["listing_id"] == lid].iloc[0]
else:
    row = match.iloc[0]
lid = int(row["listing_id"])

st.subheader(row["name"])
st.markdown(f'<span class="kucuk">{row["neighbourhood_cleansed"]}, {row["neighbourhood_group_cleansed"]} · '
            f'{ROOM_EN_TR.get(row["room_type"], row["room_type"])} · {row["property_type"]} · '
            f'[Airbnb\'de aç](https://www.airbnb.com/rooms/{lid})</span>', unsafe_allow_html=True)

c = st.columns(5)
c[0].metric("Gecelik fiyat", fmt_price(row["fiyat"]))
if pd.isna(row.get("fiyat_etiketi")):
    c[1].metric("Tahmini fiyat", "—", help="Bu ilanın fiyatı fiyat modelinin kapsadığı aralığın dışında "
                "(uzun konaklama ilanları ya da pazarın uç fiyat dilimleri); kıyas yapılmaz.")
else:
    c[1].metric("Tahmini fiyat", fmt_price(row["tahmini_fiyat"]),
                help="Fiyat modelinin benzer ilanlara göre tahmini; ilan, kendi fiyatını görmeyen modelden "
                     "(çapraz doğrulama) tahmin edildi.")
c[2].metric("Puan", f"{row['review_scores_rating']:.2f}" if pd.notna(row["review_scores_rating"]) else "-")
c[3].metric("Yorum", f"{int(row['number_of_reviews']):,}".replace(",", "."))
c[4].metric("Kapasite / min. gece", f"{int(row['accommodates'])} kişi / {int(row['minimum_nights'])}")
badge = price_badge(row)
if badge:
    st.markdown(f"Fiyat değerlendirmesi: {badge}", unsafe_allow_html=True)

left, right = st.columns([5, 6], gap="large")
with left:
    make_map(L[L["listing_id"] == lid], list(LANDMARK_TR), height=360)
    dist = pd.DataFrame({"Yer": [LANDMARK_TR[k] for k in LANDMARK_TR],
                         "Uzaklık (km)": [round(row[f"d_{k}"], 1) for k in LANDMARK_TR]})
    st.dataframe(dist.sort_values("Uzaklık (km)"), hide_index=True, width="stretch")

with right:
    st.markdown("**Yorumlar ne diyor?**")
    st.caption("Yorumlar parçalara ayrılıp her parçanın hangi konudan hangi duyguyla söz ettiği çok dilli "
               "bir BERT modeliyle bulundu. Bazı konularda sıralama Airbnb'nin alt puanını kullanır (analiz: "
               "notebook'un 3. bölümü). Az yorumlu ilanlarda skor genel ortalamaya doğru çekilmiştir.")
    for asp in ASPECTS:
        if (lid, asp) not in a.E.index:
            continue
        e = a.E.loc[(lid, asp)]
        alt = row.get(f"alt_ham_{asp}") if a.karar.get(asp) == "alt_skor" else None
        with st.container(border=True):
            st.progress(int(e["olumlu_pay"]) / 100,
                        text=f"**{ASPECT_TR[asp].capitalize()}**: %{int(e['olumlu_pay'])} olumlu · "
                             f"{int(e['bahsedilme'])} bahsedilme")
            if alt is not None and pd.notna(alt):
                st.caption(f"Sıralamada kullanılan: Airbnb alt puanı {alt:.2f} / 5")
            if asp == "sosyallik" and pd.notna(row.get("sosyallik_orani")):
                st.caption(f"Yorumlarda sosyal çevreden (restoran, kafe, bar) bahsedilme oranı: "
                           f"%{100 * row['sosyallik_orani']:.0f}")
            if asp == "guvenlik":
                st.caption(SAFETY_NOTE)
            if isinstance(e["ornek_olumlu"], str):
                st.caption(f"Olumlu örnek: “{e['ornek_olumlu']}” ({e['ornek_olumlu_dil']})")
            if isinstance(e["ornek_olumsuz"], str):
                st.caption(f"Olumsuz örnek: “{e['ornek_olumsuz']}” ({e['ornek_olumsuz_dil']})")

st.markdown("**Bu ilanda kalanlar başka nerede kaldı?** (RP3β: tohum yalnızca bu ilan)")
idx = int(row["item_idx"])
H = sp.csr_matrix((np.ones(1, np.float32), ([0], [idx])), shape=(1, len(L)))
cand = L.assign(rp3=a.rp3.score_rows(H)[0])
cand = cand[cand["aktif"].fillna(False) & (cand["host_id"] != row["host_id"]) & (cand["rp3"] > 0)]
top = cand.nlargest(5, "rp3")
if top.empty:
    st.caption("Bu ilanın misafirlerinin başka konaklaması yok (soğuk ilan).")
else:
    show = pd.DataFrame({
        "İlan": top["name"], "Mahalle": top["neighbourhood_cleansed"],
        "Fiyat": top["fiyat"].map(fmt_price), "Puan": top["review_scores_rating"].round(2),
        "Numara": top["listing_id"].astype(str)})
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("Aynı ev sahibinin ilanları hariç. Bir ilanı açmak için numarasını yukarıdaki kutuya yaz.")

alt_bilgi()
