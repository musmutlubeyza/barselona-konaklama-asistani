"""Streamlit sayfalarının ortak parçaları: önbelleğe alınan yükleyiciler ve biçimlendirme.

Ağır işler (veri okuma, RP3β'nın eğitimi) uygulama açılışında bir kez yapılır ve
st.cache_resource / st.cache_data ile saklanır; kullanıcı etkileşiminde yalnızca LLM çağrılır.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import base64  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import src.llm as llm_module  # noqa: E402
from src.config import PROCESSED_FILES  # noqa: E402
from src.llm import ASPECT_TR  # noqa: E402
from src.config import ASPECTS, BEACHES, LANDMARKS  # noqa: E402

# Airbnb renkleri (tema ayrıca .streamlit/config.toml dosyasında)
ACCENT = "#FF385C"   # Rausch
IKINCIL, CIZGI, ZEMIN = "#717171", "#DDDDDD", "#F7F7F7"   # ikincil metin, çizgi, zemin

LANDMARK_TR = {
    "placa_catalunya": "Plaça de Catalunya (merkez)", "sagrada_familia": "Sagrada Família",
    "park_guell": "Park Güell", "casa_batllo": "Casa Batlló", "katedral_gotik": "Katedral (Gotik)",
    "camp_nou": "Camp Nou", "montjuic_mnac": "Montjuïc (MNAC)", "plaj": "Plaj",
}
ROOM_TR = {"tum_ev": "Tüm ev", "ozel_oda": "Özel oda", "otel_odasi": "Otel odası", "ortak_oda": "Ortak oda"}
ROOM_EN_TR = {"Entire home/apt": "Tüm ev", "Private room": "Özel oda", "Hotel room": "Otel odası",
              "Shared room": "Ortak oda"}

CSS = f"""
<style>
.block-container {{padding-top: 3.5rem; max-width: 1100px;}}
.etiket {{display:inline-block; padding:2px 10px; margin:0 6px 6px 0; border-radius:12px;
          background:#FFF0F3; color:#E31C5F; font-size:0.85rem;}}
.ucuz {{color:#008489; font-weight:600;}}
.pahali {{color:#C13515; font-weight:600;}}
.sira {{display:inline-block; width:1.7rem; height:1.7rem; line-height:1.7rem; text-align:center;
        border-radius:50%; background:{ACCENT}; color:white; font-weight:600; margin-right:0.5rem;}}
.kucuk {{color:{IKINCIL}; font-size:0.85rem;}}
.deste {{margin-top:-14px;}}
.deste div {{margin:0 auto; border:1px solid {CIZGI}; border-top:none; border-radius:0 0 12px 12px;}}
.deste .k1 {{width:96%; height:9px; background:{ZEMIN};}}
.deste .k2 {{width:91%; height:8px; background:#EBEBEB;}}
.baslik {{display:flex; align-items:center; gap:16px; margin:0 0 1.2rem;}}
.baslik img {{width:56px; height:56px;}}
.baslik .ad {{font-size:2rem; font-weight:700; color:#222222; line-height:1.15; letter-spacing:-0.02em;}}
.baslik .ad span {{color:{ACCENT};}}
.baslik .alt {{color:{IKINCIL}; font-size:0.95rem; margin-top:2px;}}
.adim {{font-size:0.9rem; color:{IKINCIL}; line-height:1.5; padding-bottom:8px;}}
.adim b {{display:block; color:#222222; font-size:1rem; margin:6px 0 4px;}}
.altbilgi {{margin-top:3rem; padding-top:1rem; border-top:1px solid {CIZGI}; color:{IKINCIL}; font-size:0.8rem;}}
[data-testid="stChatInput"] textarea {{font-size:1rem;}}
</style>
"""


UYGULAMA_ADI = "Barselona Konaklama Asistanı"
LOGO = Path(__file__).with_name("logo.svg")
_LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(LOGO.read_bytes()).decode()


def page_setup() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def baslik(alt: str, sayfa: str | None = None) -> None:
    """Logolu sayfa başlığı; sayfa verilirse uygulama adının yanında gösterilir."""
    ad = "Barselona Konaklama <span>Asistanı</span>" if sayfa is None else f"{sayfa}"
    st.markdown(f'''<div class="baslik"><img src="{_LOGO_URI}" alt="">
<div><div class="ad">{ad}</div><div class="alt">{alt}</div></div></div>''', unsafe_allow_html=True)


def bitir() -> None:
    """Alt bilgiyi gösterip sayfayı durdurur (st.stop yerine)."""
    alt_bilgi()
    st.stop()


def alt_bilgi() -> None:
    st.markdown('<div class="altbilgi">Veri: Inside Airbnb, Barselona. İTÜ ISL533 Veri Madenciliği dönem projesi '
                '(Beyza Mutlu, Seher Köseoğlu). Airbnb ile bir bağlantısı yoktur.</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Modeller yükleniyor (yalnızca ilk açılışta)...")
def get_assistant():
    from src.asistan import Asistan
    # llm modül üzerinden verilir: testlerde src.llm.chat yerine sahte fonksiyon konabilir
    return Asistan(llm=lambda *a, **k: llm_module.chat(*a, **k))


@st.cache_data(show_spinner=False)
def demo_users(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Gösterim için gerçek kullanıcı geçmişleri: eğitimde en az 3 farklı ilanı olan kullanıcılar."""
    split = pd.read_parquet(PROCESSED_FILES["split"], columns=["user_idx", "listing_id", "split", "date"])
    train = split[split["split"] == "train"]
    counts = train.groupby("user_idx").size()
    users = counts[counts >= 3].index.to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(users, size=min(n, len(users)), replace=False)
    return train[train["user_idx"].isin(chosen)].sort_values(["user_idx", "date"])


def price_badge(row) -> str:
    """Fiyat etiketi (notebook'un 5. bölümü): ucuz, normal ya da pahalı; kapsam dışı ilanlarda boş."""
    if pd.isna(row.get("fiyat_etiketi")):
        return ""
    if row["fiyat_etiketi"] == 0:
        return '<span class="kucuk">fiyatı benzerleriyle aynı düzeyde</span>'
    cls, word = ("ucuz", "ucuz") if row["fiyat_etiketi"] > 0 else ("pahali", "pahalı")
    return f'<span class="{cls}">benzerlerine göre %{abs(row["fark_yuzde"]):.0f} daha {word}</span>'


def fmt_price(v) -> str:
    return "fiyat bilinmiyor" if pd.isna(v) else f"{v:,.0f} €/gece".replace(",", ".")


SAFETY_NOTE = ("Güvenlik bilgisi misafir yorumlarındaki deneyimlere dayanır; resmî suç istatistiği değildir "
               "ve bir bölge hakkında kesin yargı yerine geçmez.")


def aspect_lines(a, row, priorities: dict | None = None, limit: int = 5) -> list[tuple]:
    """(oran 0-1, metin, öncelik mi) listesi; önce kullanıcının öncelikleri, sonra en çok bahsedilenler.
    Sosyallikte olumlu oranı yerine yorumlarda bahsedilme oranı gösterilir (yakınlık göstergesi)."""
    pri = priorities or {}
    lid = row["listing_id"]
    out = []
    for asp in sorted(ASPECTS, key=lambda x: (-pri.get(x, 0), -(row.get(f"n_{x}") or 0))):
        if (lid, asp) not in a.E.index:
            continue
        e = a.E.loc[(lid, asp)]
        tag = " · öncelik" if pri.get(asp, 0) > 0 else ""
        alt = row.get(f"alt_ham_{asp}") if a.karar.get(asp) == "alt_skor" else None
        if alt is not None and pd.notna(alt):
            out.append((float(alt) / 5, f"{ASPECT_TR[asp].capitalize()}: Airbnb alt puanı {alt:.2f} / 5 · "
                        f"yorumlarda {int(e['bahsedilme'])} bahsedilme{tag}", tag != ""))
        elif asp == "sosyallik" and pd.notna(row.get("sosyallik_orani")):
            r = float(row["sosyallik_orani"])
            out.append((r, f"Sosyallik: yorumlarda bahsedilme oranı %{100 * r:.0f}{tag}", tag != ""))
        else:
            out.append((int(e["olumlu_pay"]) / 100, f"{ASPECT_TR[asp].capitalize()}: %{int(e['olumlu_pay'])} olumlu · "
                        f"{int(e['bahsedilme'])} bahsedilme{tag}", tag != ""))
    return out[:limit]


def make_map(rows: pd.DataFrame, landmarks=(), height: int = 420, shortlist: pd.DataFrame | None = None) -> None:
    """Önerileri numaralı noktalar, istenen yerleri gri noktalar, beğenilenleri yeşil noktalar olarak
    gösterir (pydeck, Streamlit ile gelir)."""
    import pydeck as pdk

    pts = rows.reset_index(drop=True).assign(
        sira=lambda d: (d.index + 1).astype(str),
        etiket=lambda d: d["sira"] + ". " + d["name"].fillna("").str[:40] + " · " + d["fiyat"].map(fmt_price))
    marks = []
    for key in landmarks:
        coords = BEACHES.values() if key == "plaj" else [LANDMARKS[key]]
        marks += [{"latitude": la, "longitude": lo, "etiket": LANDMARK_TR[key]} for la, lo in coords]
    marks = pd.DataFrame(marks, columns=["latitude", "longitude", "etiket"])

    layers = []
    short = pd.DataFrame(columns=["latitude", "longitude", "etiket"])
    if shortlist is not None and len(shortlist):
        short = shortlist.assign(etiket="Beğendiğin: " + shortlist["name"].fillna("").str[:40])
        layers.append(pdk.Layer("ScatterplotLayer", short[["latitude", "longitude", "etiket"]],
                                get_position="[longitude, latitude]", get_fill_color=[0, 166, 153],
                                radius_min_pixels=7, pickable=True))
    if len(marks):
        layers.append(pdk.Layer("ScatterplotLayer", marks, get_position="[longitude, latitude]",
                                get_fill_color=[72, 72, 72], radius_min_pixels=6, pickable=True))
    layers += [
        pdk.Layer("ScatterplotLayer", pts, get_position="[longitude, latitude]", get_fill_color=[255, 56, 92],
                  get_line_color=[255, 255, 255], stroked=True, line_width_min_pixels=2,
                  radius_min_pixels=12, pickable=True),
        pdk.Layer("TextLayer", pts, get_position="[longitude, latitude]", get_text="sira",
                  get_color=[255, 255, 255], get_size=13, font_weight=700,
                  get_alignment_baseline="'center'", get_text_anchor="'middle'"),
    ]
    both = pd.concat([pts[["latitude", "longitude"]], marks[["latitude", "longitude"]],
                      short[["latitude", "longitude"]]])
    if len(both) > 1:
        view = pdk.data_utils.compute_view(both[["longitude", "latitude"]].to_numpy().tolist(), view_proportion=1)
        view.zoom = min(max(view.zoom - 1.2, 11), 15)
    else:
        view = pdk.ViewState(latitude=float(both["latitude"].iloc[0]) if len(both) else 41.3874,
                             longitude=float(both["longitude"].iloc[0]) if len(both) else 2.1686, zoom=14)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style="light",
                             tooltip={"text": "{etiket}"}), height=height)
