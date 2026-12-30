"""Asistan sayfası: istek -> anlaşılan tercihler (düzenlenebilir) -> harita ve açıklamalı öneriler."""
import copy
import json

import pandas as pd
import streamlit as st

from ortak import (ASPECT_TR, LANDMARK_TR, ROOM_EN_TR, ROOM_TR, SAFETY_NOTE, alt_bilgi, aspect_lines, baslik, bitir,
                   demo_users, fmt_price, get_assistant, make_map, page_setup, price_badge)
from src.config import ASPECTS

page_setup()
a = get_assistant()
ss = st.session_state
ss.setdefault("tercih", None)
ss.setdefault("istek", "")
ss.setdefault("aciklamalar", {})
ss.setdefault("begendim", [])
for _k in ("fb_like", "fb_hide", "fb_gecmis"):
    ss.setdefault(_k, [])

EXAMPLES = [
    "2 kişiyiz, sessiz ve temiz bir daire, gecelik 150 euroya kadar, fiyatına değsin",
    "Sagrada Família'ya yakın, 4 kişilik bir ev, ev sahibi ilgili olsun",
    "4 kişiyiz, merkeze yakın, restoranı barı bol sosyal bir bölge, güvenli olsun, özel banyo, en fazla 150 euro",
]
PRI_LABELS = {0.0: "Önemsiz", 0.5: "İstenmiş", 1.0: "Çok önemli"}


def en_yakin(v) -> float:
    # LLM ara bir değer (ör. 0,7) verirse kaydırıcıda en yakın seçenek gösterilir
    return min(PRI_LABELS, key=lambda o: abs(o - float(v or 0.0)))


def empty_prefs() -> dict:
    return {"kisi_sayisi": None, "gece_sayisi": None, "butce_gece_max": None, "butce_gece_min": None,
            "oda_tipi": None, "ilceler": [], "mahalleler": [], "yakin_olsun": [], "ozel_banyo": None,
            "oncelikler": {x: 0.0 for x in ASPECTS}, "karsilanamayan": [], "uyarilar": []}


def run_request(text: str) -> None:
    ss.istek = text
    ss.aciklamalar = {}
    try:
        with st.spinner("İsteğin anlaşılıyor..."):
            ss.tercih = a.parse(text)
        ss.llm_hata = None
    except Exception as e:  # anahtar yok, kredi bitti, ağ hatası
        ss.tercih = empty_prefs()
        ss.llm_hata = str(e)


# --- Kenar çubuğu: kişiselleştirme ve ayarlar --------------------------------------
with st.sidebar:
    st.subheader("Kişiselleştirme")
    mode = st.radio("Geçmiş", ["Yok", "Örnek bir kullanıcı", "Beğendiğim ilanları seçeceğim"],
                    help="Geçmiş verilirse RP3β beğenilen ilanlardan başlar ve sıralamadaki ağırlığı artar; "
                         "verilmezse isteğe en uyan ilanlar başlangıç olarak kullanılır.")
    liked = []
    if mode == "Örnek bir kullanıcı":
        du = demo_users()
        users = du["user_idx"].unique()
        uid = st.selectbox("Kullanıcı", users, format_func=lambda u: f"Kullanıcı {u} · "
                           f"{(du['user_idx'] == u).sum()} konaklama")
        liked = du.loc[du["user_idx"] == uid, "listing_id"].tolist()
        names = a.L.set_index("listing_id").loc[liked, "name"]
        st.caption("Geçmişi: " + " · ".join(names.astype(str).str[:35]))
    elif mode == "Beğendiğim ilanları seçeceğim":
        q = st.text_input("İlan adı veya numarası ara")
        pool = a.L
        if q:
            pool = a.L[a.L["name"].fillna("").str.contains(q, case=False, regex=False)
                       | (a.L["listing_id"].astype(str) == q.strip())]
        options = pool.sort_values("populerlik", ascending=False).head(200)
        labels = dict(zip(a.L["listing_id"], a.L["name"].fillna("").str[:50] + " · "
                          + a.L["neighbourhood_cleansed"].fillna("")))
        liked = st.multiselect("Beğendiğim ilanlar", options=sorted(set(options["listing_id"]) | set(ss.begendim)),
                               default=ss.begendim, format_func=lambda i: labels.get(i, str(i)))
        ss.begendim = liked
    st.divider()
    st.subheader("Ayarlar")
    view = st.radio("Görünüm", ["Kart destesi", "Liste"], horizontal=True,
                    help="Kart destesi: ilanlar tek tek gelir, her tepkinden sonra deste yeniden sıralanır.")
    k = st.slider("Öneri sayısı", 3, 10, 5)
    auto_n = st.slider("Otomatik açıklama yazılacak öneri", 0, 5, 3,
                       help="Her açıklama bir LLM çağrısıdır; diğerleri için düğmeye basılabilir.")
    only_active = st.checkbox("Yalnızca aktif ilanlar (son 1 yılda yorum almış)", value=True)
    st.divider()
    n_like, n_no = len(ss.fb_like), len(ss.fb_hide)
    st.subheader("Geri bildirim")
    st.caption(f"{n_like} beğeni · {n_no} ret. Kartlardaki düğmelerle öneriler senin tepkine göre değişir.")
    if (n_like or n_no) and st.button("Geri bildirimleri sıfırla"):
        ss.fb_like, ss.fb_hide, ss.fb_gecmis = [], [], []
        st.rerun()
    flex = st.slider("Bütçe esnekliği (%)", 0, 30, 15, step=5,
                     help="Bütçeyi bu oranda aşan ama tercihlerine daha uygun ilanlar ayrı bir bölümde, "
                          "açıkça etiketlenerek gösterilir. 0 = gösterme.")

# --- İstek ---------------------------------------------------------------------------
baslik("Ne aradığını kendi cümlelerinle yaz; asistan isteğini anlar, misafir yorumlarına dayanarak önerir "
       "ve neden önerdiğini açıklar.")

cols = st.columns(len(EXAMPLES))
for c, ex in zip(cols, EXAMPLES):
    if c.button(ex, width="stretch"):
        run_request(ex)
text = st.chat_input("Ne tür bir yer arıyorsun?")
if text:
    run_request(text)

if ss.tercih is None:
    st.write("")
    ADIMLAR = [(":material/edit_note:", "İsteğini yaz", "Kaç kişi olduğunu, bütçeni ve senin için neyin önemli olduğunu "
                "kendi cümlelerinle anlat; ya da yukarıdaki örneklerden birini seç."),
               (":material/reviews:", "Yorumlara dayalı öneri", "Bir milyona yakın misafir yorumundan çıkan temizlik, "
                "sessizlik, konum gibi on yön skoruyla isteğine en uygun evler sıralanır."),
               (":material/fact_check:", "Nedenini gör", "Her öneri için kısa bir açıklama, fiyat kıyası ve haritada "
                "konumu gösterilir; beğendikçe öneriler sana göre değişir.")]
    for col, (ikon, ad, metin) in zip(st.columns(3), ADIMLAR):
        with col.container(border=True):
            st.markdown(f"### {ikon}")
            st.markdown(f'<div class="adim"><b>{ad}</b>{metin}</div>', unsafe_allow_html=True)
    bitir()

if ss.get("llm_hata"):
    st.warning("İstek LLM ile çözümlenemedi; tercihleri aşağıdaki formdan elle girebilirsin. "
               f"Ayrıntı: {ss.llm_hata}")

prefs = ss.tercih
if ss.istek:
    st.markdown(f"**İstek:** {ss.istek}")

# --- Anlaşılan tercihler: etiketler + düzenleme formu --------------------------------
chips = []
if prefs["kisi_sayisi"]:
    chips.append(f"{prefs['kisi_sayisi']} kişi")
if prefs["gece_sayisi"]:
    chips.append(f"{prefs['gece_sayisi']} gece")
if prefs["butce_gece_min"] or prefs["butce_gece_max"]:
    lo, hi = prefs["butce_gece_min"], prefs["butce_gece_max"]
    chips.append(f"{lo:g}–{hi:g} €" if lo and hi else (f"en fazla {hi:g} €" if hi else f"en az {lo:g} €"))
if prefs["oda_tipi"]:
    chips.append(ROOM_TR[prefs["oda_tipi"]])
if prefs.get("ozel_banyo"):
    chips.append("özel banyo")
chips += prefs["ilceler"] + prefs["mahalleler"]
chips += [f"yakın: {LANDMARK_TR[x]}" for x in prefs["yakin_olsun"]]
chips += [f"{ASPECT_TR[x]}{' (çok önemli)' if w == 1 else ''}" for x, w in prefs["oncelikler"].items() if w > 0]
st.markdown("".join(f'<span class="etiket">{c}</span>' for c in chips) or
            '<span class="kucuk">Belirli bir tercih anlaşılmadı; popüler ilanlar gösteriliyor.</span>',
            unsafe_allow_html=True)
for w in prefs.get("uyarilar", []):
    st.caption(f"Not: {w}")
if prefs.get("karsilanamayan"):
    st.warning("Şunları değerlendiremedim (veride karşılığı yok): " + ", ".join(prefs["karsilanamayan"]))
if prefs["oncelikler"].get("guvenlik", 0) > 0:
    st.caption(SAFETY_NOTE)

with st.expander("Anlaşılan tercihleri düzenle", expanded=bool(ss.get("llm_hata"))):
    with st.form("tercih_formu"):
        c1, c2, c3, c4 = st.columns(4)
        kisi = c1.number_input("Kişi sayısı", 0, 16, int(prefs["kisi_sayisi"] or 0), help="0 = belirtilmedi")
        gece = c2.number_input("Gece sayısı", 0, 60, int(prefs["gece_sayisi"] or 0), help="0 = belirtilmedi")
        bmin = c3.number_input("En az €/gece", 0, 2000, int(prefs["butce_gece_min"] or 0))
        bmax = c4.number_input("En fazla €/gece", 0, 2000, int(prefs["butce_gece_max"] or 0), help="0 = sınır yok")
        c5, c6, c7 = st.columns(3)
        oda_keys = [None] + list(ROOM_TR)
        oda = c5.selectbox("Oda tipi", oda_keys, index=oda_keys.index(prefs["oda_tipi"]),
                           format_func=lambda x: "Farketmez" if x is None else ROOM_TR[x])
        ilce = c6.multiselect("İlçe", a.districts, default=prefs["ilceler"])
        mah = c7.multiselect("Mahalle", a.neighbourhoods, default=prefs["mahalleler"])
        c8, c9 = st.columns([3, 1])
        yakin = c8.multiselect("Yakın olsun", list(LANDMARK_TR), default=prefs["yakin_olsun"],
                               format_func=LANDMARK_TR.get)
        banyo = c9.checkbox("Özel banyo", value=bool(prefs.get("ozel_banyo")))
        st.caption("Öncelikler")
        pc = st.columns(5) + st.columns(5)
        pri = {x: pc[i].select_slider(ASPECT_TR[x].capitalize(), options=list(PRI_LABELS),
                                      value=en_yakin(prefs["oncelikler"].get(x, 0.0)), format_func=PRI_LABELS.get)
               for i, x in enumerate(ASPECTS)}
        if st.form_submit_button("Önerileri güncelle"):
            ss.tercih = {"kisi_sayisi": kisi or None, "gece_sayisi": gece or None,
                         "butce_gece_max": float(bmax) or None, "butce_gece_min": float(bmin) or None,
                         "oda_tipi": oda, "ilceler": ilce, "mahalleler": mah, "yakin_olsun": yakin,
                         "ozel_banyo": True if banyo else None, "oncelikler": pri,
                         "karsilanamayan": prefs.get("karsilanamayan", []), "uyarilar": []}
            ss.aciklamalar = {}
            st.rerun()

# --- Öneriler -------------------------------------------------------------------------
liked = list(dict.fromkeys(list(liked) + ss.fb_like))
recs, steps = a.recommend(prefs, liked_ids=liked, k=k, only_active=only_active, hidden_ids=ss.fb_hide)
st.caption("Eleme: " + " → ".join(f"{name} {n:,}".replace(",", ".") for name, n in steps.items()))
if recs.empty:
    zero = next((name for name, n in steps.items() if n == 0), None)
    st.error(f"Bu kısıtlarla uygun ilan kalmadı (son eleyen adım: {zero}). Tercihleri gevşetmeyi dene.")
    bitir()
if liked:
    st.caption(f"Sıralama {len(liked)} beğenilen ilana göre kişiselleştirildi (RP3β).")

key_base = json.dumps(prefs, sort_keys=True, ensure_ascii=False) + json.dumps(sorted(liked))


# --- Geri bildirim kaydı (geri alınabilir) ----------------------------------------------
def record(kind: str, lid: int) -> None:
    """kind: like | hide. Tercihlerin o anki kopyası da saklanır: geri alınınca o da döner."""
    ss.fb_gecmis.append((kind, lid, copy.deepcopy(ss.tercih)))
    ss[f"fb_{kind}"].append(lid)


def undo() -> None:
    if ss.fb_gecmis:
        kind, lid, pref = ss.fb_gecmis.pop()
        if lid in ss[f"fb_{kind}"]:
            ss[f"fb_{kind}"].remove(lid)
        ss.tercih = pref


def dislike(row, prefix: str = "") -> None:
    """Ret nedenine göre: ilanı gizle ya da tercihleri güncelle."""
    lid = int(row["listing_id"])
    price = row["fiyat"]
    if st.button("Bunu gösterme", key=f"{prefix}h{lid}"):
        record("hide", lid)
        st.rerun()
    if pd.notna(price) and st.button("Çok pahalı", key=f"{prefix}p{lid}"):
        record("hide", lid)
        new = float(int(price * 0.9))
        ss.tercih["butce_gece_max"] = min(ss.tercih["butce_gece_max"] or new, new)
        st.toast(f"Bütçe gecelik {ss.tercih['butce_gece_max']:.0f} €'ya indirildi.")
        st.rerun()
    if st.button("Merkezden uzak", key=f"{prefix}m{lid}"):
        record("hide", lid)
        if "placa_catalunya" not in ss.tercih["yakin_olsun"]:
            ss.tercih["yakin_olsun"].append("placa_catalunya")
        st.toast("Merkeze yakınlık tercihlerine eklendi.")
        st.rerun()
    if st.button("Gürültülü olabilir", key=f"{prefix}g{lid}"):
        record("hide", lid)
        ss.tercih["oncelikler"]["gurultu"] = 1.0
        st.toast("Sessizlik 'çok önemli' yapıldı.")
        st.rerun()


# --- Kart içeriği ------------------------------------------------------------------------
def card_body(row, rank, note: str | None = None, auto: bool = True, n_aspects: int = 3) -> str:
    """Kartın bilgi kısmı; açıklama önbellek anahtarını döndürür."""
    link = f"https://www.airbnb.com/rooms/{row['listing_id']}"
    badge = f'<span class="sira">{rank}</span>' if rank else ""
    st.markdown(f'{badge}**[{row["name"]}]({link})**', unsafe_allow_html=True)
    st.markdown(
        f'<span class="kucuk">{row["neighbourhood_cleansed"]}, {row["neighbourhood_group_cleansed"]} · '
        f'{ROOM_EN_TR.get(row["room_type"], row["room_type"])} · {int(row["accommodates"])} kişi · '
        f'{"ortak" if bool(row["bathroom_shared"]) else "özel"} banyo · '
        f'puan {row["review_scores_rating"]:.2f} ({int(row["number_of_reviews"])} yorum)</span>',
        unsafe_allow_html=True)
    st.markdown(f"**{fmt_price(row['fiyat'])}** &nbsp; {price_badge(row)}", unsafe_allow_html=True)
    if pd.notna(row["fiyat"]) and pd.isna(row.get("fiyat_etiketi")):
        st.caption("Fiyat kıyası yapılmadı: fiyatı, fiyat modelinin kapsadığı aralığın dışında.")
    if note:
        st.markdown(f'<span class="pahali">{note}</span>', unsafe_allow_html=True)
    for value, label, _ in aspect_lines(a, row, prefs["oncelikler"], limit=n_aspects):
        st.progress(min(max(value, 0.0), 1.0), text=label)
    for key in prefs["yakin_olsun"]:
        st.caption(f"{LANDMARK_TR[key]}: {row[f'd_{key}']:.1f} km")

    ck = key_base + str(row["listing_id"])
    if ck not in ss.aciklamalar and auto and not ss.get("llm_hata"):
        try:
            with st.spinner("Açıklama yazılıyor..."):
                text, bad, _ = a.explain(row, prefs, ss.istek or "")
            ss.aciklamalar[ck] = (text, bad)
        except Exception as e:
            ss.aciklamalar[ck] = (f"Açıklama yazılamadı: {e}", [])
    if ck in ss.aciklamalar:
        text, bad = ss.aciklamalar[ck]
        st.write(text)
        if bad:
            st.caption(f"Uyarı: açıklamadaki şu sayılar kanıtta yok: {', '.join(bad)}")
    return ck


def explain_button(row, ck, col, key) -> None:
    if ck not in ss.aciklamalar and col.button("Neden bu ilan?", key=key):
        with st.spinner("Açıklama yazılıyor..."):
            try:
                text, bad, _ = a.explain(row, prefs, ss.istek or "")
            except Exception as e:
                text, bad = f"Açıklama yazılamadı: {e}", []
        ss.aciklamalar[ck] = (text, bad)
        st.rerun()


def card(row, rank, note: str | None = None, auto: bool = True) -> None:
    """Liste görünümündeki kart."""
    lid = int(row["listing_id"])
    with st.container(border=True):
        ck = card_body(row, rank, note, auto)
        b2, b1, b3, b4 = st.columns([2, 3, 1, 1])
        explain_button(row, ck, b1, f"n{lid}")
        if b3.button(":material/thumb_up:", key=f"y{lid}", help="Beğendim: benzerlerini öner"):
            record("like", lid)
            st.toast("Beğenilenlere eklendi; öneriler buna göre kişiselleştirildi.")
            st.rerun()
        with b4.popover(":material/thumb_down:", help="Beğenmedim"):
            st.markdown("**Neden?**")
            dislike(row)
        if b2.button("Ayrıntılar", key=f"d{lid}"):
            ss.detay_id = lid
            st.switch_page("sayfa_ilan.py")


extra = a.over_budget(prefs, recs, liked, margin=flex / 100, n=2, hidden_ids=ss.fb_hide, only_active=only_active)
shortlist = a.L[a.L["listing_id"].isin(ss.fb_like)]

# --- Kart destesi ----------------------------------------------------------------------
KART_YUKSEKLIGI = 640   # harita, yanındaki kartla aynı boyda dursun
if view == "Kart destesi":
    row = recs.iloc[0]
    lid = int(row["listing_id"])
    n_seen = len(ss.fb_like) + len(ss.fb_hide)
    st.markdown(f'<span class="kucuk">Değerlendirdiğin: {n_seen} · beğendiğin: {len(ss.fb_like)}</span>',
                unsafe_allow_html=True)
    left, right = st.columns([5, 6], gap="large")
    with left:
        make_map(recs.head(1), prefs["yakin_olsun"], height=KART_YUKSEKLIGI, shortlist=shortlist)
        st.caption("Pembe: şu anki ilan · gri: istediğin yerler · turkuaz: beğendiklerin")
    with right:
        with st.container(border=True):
            ck = card_body(row, None, auto=True, n_aspects=4)
            c1, c2, c3 = st.columns(3)
            with c1.popover(":material/thumb_down: Beğenmedim", width="stretch"):
                st.markdown("**Neden?**")
                dislike(row, prefix="k")
            if c2.button(":material/skip_next: Atla", key=f"ka{lid}", width="stretch",
                         help="Fikrim yok, sonrakini göster (sıralamayı etkilemez)."):
                record("hide", lid)
                st.rerun()
            if c3.button(":material/thumb_up: Beğendim", key=f"ky{lid}", type="primary", width="stretch"):
                record("like", lid)
                st.rerun()
        st.markdown('<div class="deste"><div class="k1"></div><div class="k2"></div></div>',
                    unsafe_allow_html=True)
        nxt = recs.iloc[1:4]
        if len(nxt):
            st.caption("Sırada: " + " · ".join(nxt["name"].fillna("").str[:30]))
        d1, d2, _ = st.columns([2, 2, 3])
        if d1.button("Ayrıntılar", key=f"kd{lid}"):
            ss.detay_id = lid
            st.switch_page("sayfa_ilan.py")
        if ss.fb_gecmis and d2.button(":material/undo: Geri al", key="geri_al"):
            undo()
            st.rerun()
        if len(extra):
            st.caption(f"Bütçeni en fazla %{flex} aşan ama isteklerine daha uygun {len(extra)} ilan daha var; "
                       "Liste görünümünde görebilirsin.")

    st.markdown(f"#### Beğendiklerin ({len(shortlist)})")
    if shortlist.empty:
        st.caption("Beğendiğin ilanlar burada toplanır; kısa listen olur.")
    for _, r in shortlist.iterrows():
        c1, c2, c3 = st.columns([6, 2, 1])
        c1.markdown(f"[{r['name']}](https://www.airbnb.com/rooms/{r['listing_id']}) · "
                    f'<span class="kucuk">{r["neighbourhood_cleansed"]}</span>', unsafe_allow_html=True)
        c2.markdown(fmt_price(r["fiyat"]))
        if c3.button(":material/close:", key=f"cik{r['listing_id']}", help="Listeden çıkar"):
            ss.fb_like.remove(int(r["listing_id"]))
            st.rerun()
    bitir()

# --- Liste ---------------------------------------------------------------------------
left, right = st.columns([5, 6], gap="large")
with left:
    make_map(pd.concat([recs, extra]), prefs["yakin_olsun"], shortlist=shortlist)
    if len(extra):
        nums = (f"{len(recs) + 1} numaralı nokta" if len(extra) == 1
                else f"{len(recs) + 1}–{len(recs) + len(extra)} numaralı noktalar")
        st.caption(f"Haritadaki {nums} bütçeyi biraz aşan alternatif.")
with right:
    for i, row in recs.iterrows():
        card(row, i + 1, auto=i + 1 <= auto_n)
    if len(extra):
        st.markdown(f"**Bütçeni biraz aşan ama isteklerine daha uygun seçenekler** "
                    f"(en fazla %{flex} üstü)")
        st.caption("Bunlar bütçe sınırının üstünde; isteğine (öncelikler ve yakınlık) yukarıdaki "
                   "önerilerin ortalamasından daha iyi uyduğu için ayrıca gösteriliyor.")
        for j, row in extra.iterrows():
            note = (f"Bütçenden {row['fazla_eur']:.0f} € fazla (%{row['fazla_yuzde']:.0f} üstü), "
                    "isteklerine daha uygun")
            card(row, len(recs) + j + 1, note=note, auto=False)

alt_bilgi()
