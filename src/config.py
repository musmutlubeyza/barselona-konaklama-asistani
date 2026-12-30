"""Projenin ortak ayarları: klasörler, dosyalar ve sabitler.

Notebook (ISL533_proje.ipynb) ve Streamlit uygulaması aynı değerleri buradan okur.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

# ----------------------------------------------------------------------------- klasörler
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"   # uzun adımların ara sonuçları ve LLM önbelleği
REPORTS_YORUM = REPORTS / "yorum"
REPORTS_ONERI = REPORTS / "oneri"
REPORTS_FIYAT = REPORTS / "fiyat"
REPORTS_ASISTAN = REPORTS / "asistan"

# ----------------------------------------------------------------------------- dosyalar
# Inside Airbnb, Barselona, 17 Eylül 2026 kesiti (ayrıntılı listings ve reviews dosyaları)
SNAPSHOT_DATE = "2026-09-17"
RAW_FILES = {
    "listings": DATA_RAW / "listings.csv.gz",
    "reviews": DATA_RAW / "reviews.csv.gz",
}
PROCESSED_FILES = {
    "listings": DATA_PROCESSED / "listings_clean.parquet",
    "interactions": DATA_PROCESSED / "interactions.parquet",
    "reviews_nlp": DATA_PROCESSED / "reviews_nlp.parquet",
    "split": DATA_PROCESSED / "split.parquet",
    "item_index": DATA_PROCESSED / "item_index.parquet",
    "user_index": DATA_PROCESSED / "user_index.parquet",
    "train_matrix": DATA_PROCESSED / "train_matrix.npz",
    "trainval_matrix": DATA_PROCESSED / "trainval_matrix.npz",
    "parcalar": DATA_PROCESSED / "parcalar.parquet",
    "llm_etiketleri": DATA_PROCESSED / "llm_etiketleri.parquet",
    "yon_bert": DATA_PROCESSED / "yon_bert.parquet",
    "yon_skorlari": DATA_PROCESSED / "yon_skorlari.parquet",
    "yon_karari": DATA_PROCESSED / "yon_karari.json",
    "fiyat_tahminleri": DATA_PROCESSED / "fiyat_tahminleri.parquet",
    "app_listings": DATA_PROCESSED / "app_listings.parquet",
    "app_evidence": DATA_PROCESSED / "app_evidence.parquet",
}

# ----------------------------------------------------------------------------- sabitler
MAX_REVIEWS_PER_LISTING = 30            # yorum analizi için ilan başına en yeni 30 yorum
PRICE_TRIM_QUANTILES = (0.005, 0.995)   # her pazarda fiyat modelinin dışında kalan uç dilimler
SHORT_STAY_MAX_NIGHTS = 30              # minimum gecesi bunu aşan ilanlar aylık kiralama pazarıdır
MIN_REAL_PRICE = 10                     # bunun altındaki fiyatlar yer tutucu değer sayılır
MIN_LISTINGS_FOR_TEST = 3               # doğrulama ve teste girmek için en az kaç farklı ilan
SHRINK_M = 5                            # yön skorlarında Bayesçi küçültmenin ağırlığı
KAPSAM_MIN = 0.40                       # öneri ayar aramasında kapsam kısıtı

# Asistan
KISA_LISTE = 50          # ilk tasarım: yön uyumunda ilk 50 ilan RP3β'ya geçer (07'de elemesiz sürümle karşılaştırılır)
TOHUM_SAYISI = 5         # beğeni yokken RP3β'nın başladığı ilan sayısı
LAMBDA_TOHUM = 0.3       # ilk tasarımda beğeni yokken RP3β ağırlığı (seçilen değer reports/asistan/asistan_ayar.json)
LAMBDA_BEGENI = 1.0      # kullanıcı bir ilanı beğendiğinde RP3β ağırlığı
MAX_PER_HOST = 2         # aynı ev sahibinden gösterilecek en fazla ilan

# 10 yön (BERT'in sınıflandırdığı yönler; sıra modelin çıktı sırasıdır)
ASPECTS = ["temizlik", "konum", "ev_sahibi", "gurultu", "fiyat_performans", "guvenlik", "sosyallik",
           "konfor_bakim", "erisim", "dogruluk"]

# Simge yerler ve plajlar (enlem, boylam)
LANDMARKS = {
    "placa_catalunya": (41.3870, 2.1700),
    "sagrada_familia": (41.4036, 2.1744),
    "park_guell": (41.4145, 2.1527),
    "casa_batllo": (41.3916, 2.1649),
    "katedral_gotik": (41.3839, 2.1763),
    "camp_nou": (41.3809, 2.1228),
    "montjuic_mnac": (41.3686, 2.1535),
}
BEACHES = {
    "barceloneta": (41.3784, 2.1925),
    "nova_icaria": (41.3911, 2.2036),
    "bogatell": (41.3947, 2.2078),
    "mar_bella": (41.3998, 2.2124),
}
