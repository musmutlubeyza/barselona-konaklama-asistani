"""Barselona Konaklama Asistanı: Streamlit uygulaması.

Çalıştırma (proje klasöründe, sanal ortam açıkken):
    streamlit run app/streamlit_app.py

Önkoşullar:
    ISL533_proje.ipynb çalıştırılmış olmalı (yön skorları, RP3β ayarları, fiyat tahminleri, uygulama tabloları)
    .env dosyasında OPENROUTER_API_KEY (yoksa uygulama tercih formuyla çalışır, açıklama yazılmaz)

Yayında (Streamlit Community Cloud): OPENROUTER_API_KEY ve isteğe bağlı APP_SIFRE, uygulamanın Secrets ayarına yazılır.
"""
import hmac
from pathlib import Path

import streamlit as st

KLASOR = Path(__file__).parent
st.set_page_config(page_title="Barselona Konaklama Asistanı", page_icon=str(KLASOR / "logo.png"), layout="wide")
st.logo(str(KLASOR / "logo.svg"), size="large")


def giris_tamam() -> bool:
    """Yayındaki uygulamada şifre: Streamlit secrets'ta APP_SIFRE varsa sorulur (yerelde yoksa doğrudan açılır)."""
    try:
        sifre = st.secrets.get("APP_SIFRE")
    except Exception:
        sifre = None
    if not sifre or st.session_state.get("giris"):
        return True
    st.image(str(KLASOR / "logo.svg"), width=72)
    st.markdown("### Barselona Konaklama Asistanı")
    girilen = st.text_input("Şifre", type="password")
    if girilen:
        if hmac.compare_digest(girilen, str(sifre)):
            st.session_state.giris = True
            st.rerun()
        st.error("Şifre yanlış.")
    return False


if not giris_tamam():
    st.stop()

pages = [
    st.Page("sayfa_asistan.py", title="Asistan", icon=":material/chat:", default=True),
    st.Page("sayfa_ilan.py", title="İlan detayı", icon=":material/home:"),
]
st.navigation(pages).run()
