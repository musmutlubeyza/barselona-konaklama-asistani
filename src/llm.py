"""LLM katmanı (OpenRouter üzerinden).

İki görev:
    1. extract_preferences  Kullanıcının serbest metin isteğini yapılandırılmış tercihe (JSON) çevirir.
    2. explain              Önerilen ilan için, YALNIZCA verilen kanıta dayanan kısa bir açıklama yazar.

LLM öneri yapmaz ve ilan seçmez: sıralama src/asistan.py'de, önceden hesaplanmış modellerle yapılır.
LLM'in görevi dili anlamak ve kanıtı anlaşılır cümlelere dökmektir. Böylece LLM'in ilan uydurması
(halüsinasyon) mümkün olmaz; açıklamadaki sayılar da otomatik olarak kanıtla karşılaştırılır.

Ayarlar proje klasöründeki .env dosyasından okunur (bu dosya GitHub'a gönderilmez):
    OPENROUTER_API_KEY=sk-or-...
    OPENROUTER_MODEL=anthropic/claude-haiku-5.5     (isteğe bağlı; yoksa DEFAULT_MODEL)
"""
import hashlib
import json
import os
import re
import time
import unicodedata
from difflib import get_close_matches
from pathlib import Path

from src.config import ASPECTS, LANDMARKS, ROOT

DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
BASE_URL = "https://openrouter.ai/api/v1"

ASPECT_TR = {"temizlik": "temizlik", "konum": "konum", "ev_sahibi": "ev sahibi", "gurultu": "sessizlik",
             "fiyat_performans": "fiyat/performans", "guvenlik": "güvenlik", "sosyallik": "sosyallik",
             "konfor_bakim": "konfor ve bakım", "erisim": "erişim (merdiven, asansör)", "dogruluk": "ilanın doğruluğu"}
ROOM_TYPES = {"tum_ev": "Entire home/apt", "ozel_oda": "Private room", "otel_odasi": "Hotel room",
              "ortak_oda": "Shared room"}
PROXIMITY_KEYS = list(LANDMARKS) + ["plaj"]

_client = None
# Tercih çıkarmada modelin düşünme (reasoning) adımı açık, açıklamada kapalı: önceki değerlendirmede düşünme
# tercih çıkarmayı iyileştirdi, açıklamada ise yanıtları yarıda kesiyordu (notebook'un 7. bölümü ikisini karşılaştırır).
EXTRACT_REASONING = True
# Önbellek: bir dosya yolu verilirse (notebook'un 7. bölümü) her yanıt ve süresi oraya yazılır; aynı çağrı tekrar
# yapılınca API yerine dosyadan okunur. Notebook yeniden çalıştırıldığında sonuçlar aynı kalır, ücret ödenmez.
ONBELLEK = None
SON_SURE = 0.0   # son çağrının (önbellekten geldiyse ilk çağrıdaki) süresi, saniye
_cache = None


def model_name() -> str:
    return os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL


def _get_client():
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env")
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY bulunamadı. Proje klasöründe .env dosyası oluşturup "
                               "OPENROUTER_API_KEY=sk-or-... satırını ekleyin.")
        _client = OpenAI(base_url=BASE_URL, api_key=key)
    return _client


def chat(system: str, user: str, temperature: float = 0.0, max_tokens: int = 1500,
         reasoning: bool = False) -> str:
    """Tek bir sohbet çağrısı (ONBELLEK verilmişse önce önbelleğe bakılır)."""
    global _cache, SON_SURE
    if ONBELLEK is None:
        t0 = time.time()
        out = _chat(system, user, temperature, max_tokens, reasoning)
        SON_SURE = time.time() - t0
        return out
    path = Path(ONBELLEK)
    if _cache is None or _cache[0] != path:
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x] if path.exists() else []
        _cache = (path, {r["anahtar"]: r for r in rows})
    key = hashlib.sha256(json.dumps([model_name(), system, user, temperature, max_tokens, reasoning],
                                    ensure_ascii=False).encode()).hexdigest()
    if key not in _cache[1]:
        t0 = time.time()
        out = _chat(system, user, temperature, max_tokens, reasoning)
        row = {"anahtar": key, "model": model_name(), "sure_sn": round(time.time() - t0, 2), "yanit": out}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        _cache[1][key] = row
    SON_SURE = _cache[1][key]["sure_sn"]
    return _cache[1][key]["yanit"]


def _chat(system: str, user: str, temperature: float, max_tokens: int, reasoning: bool) -> str:
    """Tek bir API çağrısı.

    reasoning=False: düşünme adımı kapatılır ({"effort": "none"}). OpenRouter'da düşünme tokenları
    çıktı sınırından düşer; kapatılmazsa kısa yanıtlar yarıda kesilebilir. Model kapatmayı kabul
    etmezse parametre çıkarılıp yeniden denenir. reasoning=True: modelin varsayılan ayarı kullanılır.
    Yanıt sınıra takılırsa (finish_reason = "length") sınır iki katına çıkarılır.
    Geçici hatalarda (ağ, hız sınırı) toplam 4 deneme yapılır.
    """
    extra = None if reasoning else {"reasoning": {"effort": "none"}}
    last = None
    for attempt in range(4):
        try:
            res = _get_client().chat.completions.create(
                model=model_name(), temperature=temperature, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                **({"extra_body": extra} if extra else {}),
            )
        except RuntimeError:
            raise
        except Exception as e:
            if extra and "reason" in str(e).lower():
                extra = None          # model düşünme ayarını desteklemiyor
                continue
            last = e
            time.sleep(2 * (attempt + 1))
            continue
        choice = res.choices[0]
        if choice.finish_reason == "length" and attempt < 3:
            max_tokens *= 2
            continue
        return choice.message.content or ""
    raise RuntimeError(f"LLM çağrısı başarısız: {last}")


# ---------------------------------------------------------------------------
# 1. Tercih çıkarma
# ---------------------------------------------------------------------------

EXTRACT_SYSTEM = """Sen Barselona için bir konaklama asistanının istek çözümleyicisisin.
Kullanıcının isteğini (Türkçe, İngilizce, İspanyolca veya başka bir dilde olabilir) aşağıdaki JSON
şemasına çevir. YALNIZCA JSON yaz; açıklama ekleme.

{
  "kisi_sayisi": tam sayı veya null,
  "gece_sayisi": tam sayı veya null,
  "butce_gece_max": gecelik en yüksek bütçe (euro, sayı) veya null,
  "butce_gece_min": gecelik en düşük bütçe (euro, sayı) veya null,
  "oda_tipi": "tum_ev" | "ozel_oda" | "otel_odasi" | "ortak_oda" | null,
  "ilceler": [İLÇE listesinden adlar],
  "mahalleler": [MAHALLE listesinden adlar],
  "yakin_olsun": [YAKINLIK listesinden anahtarlar],
  "ozel_banyo": true veya null,
  "oncelikler": {"temizlik": 0-1, "konum": 0-1, "ev_sahibi": 0-1, "gurultu": 0-1, "fiyat_performans": 0-1,
                 "guvenlik": 0-1, "sosyallik": 0-1, "konfor_bakim": 0-1, "erisim": 0-1, "dogruluk": 0-1},
  "karsilanamayan": [şemada karşılığı olmayan istekler, kullanıcının ifadesiyle kısaca]
}

Kurallar:
- Belirtilmeyen alanlar null ya da boş liste; tahmin yürütme.
- kisi_sayisi: "2 yetişkin 1 çocuk" = 3. Tek kişilik anlatım ("tek başıma", "kalacağım") = 1.
- gece_sayisi: "bir hafta" = 7, "bir ay" = 30, "hafta sonu" ancak gece sayısı yazılmışsa.
- Bütçe kişi başı verilmişse kişi sayısıyla çarp. "100-150 euro" -> min 100, max 150.
- oda_tipi: daire, ev, apartman, piso, apartment, flat -> "tum_ev"; oda, habitación, room -> "ozel_oda".
- İlçe ve mahalle adlarını listelerde yazıldığı biçimde döndür. Mahalle adı geçiyorsa mahalleler'e,
  ilçe adı geçiyorsa ilceler'e yaz (ikisi aynı adı taşıyorsa ilçe say).
- yakin_olsun: belirli bir yere yakınlık istenirse. "plaj/deniz/beach/playa" -> "plaj";
  "merkez, şehir merkezi, merkezi" -> "placa_catalunya"; katedral veya Gotik mahalle yakını ->
  "katedral_gotik"; stadyum/Barça maçı -> "camp_nou". Listede olmayan yerleri yazma.
- oncelikler: açıkça çok önemli ("mutlaka", "her şeyden önemli", "çok önemli") = 1.0; sadece
  istenmiş/bahsedilmiş = 0.5; bahsedilmemiş veya önemsiz olduğu söylenmiş = 0.
  "sessiz, sakin, gürültüsüz, quiet, tranquilo" -> gurultu. "fiyatına değsin, fiyat/performans" ->
  fiyat_performans; sadece "ucuz" veya bütçe söylemek fiyat_performans DEĞİLDİR.
  "ev sahibi ilgili, iletişimi iyi, buen anfitrión" -> ev_sahibi.
- "güvenli, güvenli muhit/bölge, safe, seguro" -> guvenlik. "sosyal/canlı bir bölge, restoran-kafe-bar,
  gece hayatı, eğlence, nightlife, vida nocturna" -> sosyallik (bir yere yakınlık değil, öncelik olarak).
- "rahat yatak, klima, iyi wifi, her şey çalışsın, bakımlı" -> konfor_bakim. "merdivensiz, asansörlü,
  bavulla rahat çıkılsın, yaşlı/engelli için uygun" -> erisim. "fotoğraflardaki gibi, ilanda yazdığı gibi
  olsun" -> dogruluk.
- ozel_banyo: "özel banyo, kendi banyosu, private bathroom, baño privado" -> true. Tüm ev isteniyorsa
  ayrıca yazma.
- karsilanamayan: şemaya sığmayan her isteği yaz (örn. "havuz", "evcil hayvan", "otopark", "balkon").
  Şemaya sığan bir isteği buraya YAZMA.
- Belirli bir yere yakınlık ("Sagrada Família'ya yakın", "plaja yürüme mesafesi", "merkezi bir yer")
  YALNIZCA yakin_olsun'a yazılır; tek başına konum önceliği DEĞİLDİR. konum önceliği yalnızca
  konumun genel olarak iyi olması istendiğinde verilir ("konumu iyi/harika olsun", "konum önemli").
"""


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().strip()
    s = re.sub(r"^(el|la|les|els|l')\s*", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def match_names(names, allowed: list[str]) -> tuple[list[str], list[str]]:
    """LLM'in yazdığı adları gerçek listeye eşler (aksan, artikel ve küçük yazım farklarını tolere eder)."""
    lookup = {_norm(a): a for a in allowed}
    found, unknown = [], []
    for n in names or []:
        key = _norm(n)
        if key not in lookup:
            close = get_close_matches(key, list(lookup), n=1, cutoff=0.85)
            key = close[0] if close else None
        if key:
            found.append(lookup[key])
        else:
            unknown.append(str(n))
    return list(dict.fromkeys(found)), unknown


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"LLM yanıtında eksiksiz JSON yok (yanıt {len(text)} karakter): {text[:120]}")
    try:
        return json.loads(m.group())
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM yanıtındaki JSON bozuk: {e}") from e


def _num(v, cast=float):
    try:
        return None if v in (None, "", "null") else cast(float(v))
    except (TypeError, ValueError):
        return None


def clean_preferences(raw: dict, districts: list[str], neighbourhoods: list[str]) -> dict:
    """LLM çıktısını doğrular: tipleri düzeltir, adları gerçek listelerle eşler, bilinmeyenleri ayıklar."""
    warn = []
    ilceler, u1 = match_names(raw.get("ilceler"), districts)
    mahalleler, u2 = match_names(raw.get("mahalleler"), neighbourhoods)
    # Mahalle olarak yazılmış ilçe adları (veya tersi) doğru yere taşınır
    for n in list(u2):
        hit, _ = match_names([n], districts)
        if hit:
            ilceler += hit
            u2.remove(n)
    for n in list(u1):
        hit, _ = match_names([n], neighbourhoods)
        if hit:
            mahalleler += hit
            u1.remove(n)
    if u1 or u2:
        warn.append(f"Tanınmayan yer adı: {', '.join(u1 + u2)}")

    near = [k for k in (raw.get("yakin_olsun") or []) if k in PROXIMITY_KEYS]
    pri_raw = raw.get("oncelikler") or {}
    pri = {a: min(max(_num(pri_raw.get(a)) or 0.0, 0.0), 1.0) for a in ASPECTS}
    oda = raw.get("oda_tipi") if raw.get("oda_tipi") in ROOM_TYPES else None
    unmet = [str(x).strip() for x in (raw.get("karsilanamayan") or []) if str(x).strip()]
    return {
        "kisi_sayisi": _num(raw.get("kisi_sayisi"), int),
        "gece_sayisi": _num(raw.get("gece_sayisi"), int),
        "butce_gece_max": _num(raw.get("butce_gece_max")),
        "butce_gece_min": _num(raw.get("butce_gece_min")),
        "oda_tipi": oda,
        "ilceler": list(dict.fromkeys(ilceler)),
        "mahalleler": list(dict.fromkeys(mahalleler)),
        "yakin_olsun": list(dict.fromkeys(near)),
        "ozel_banyo": True if raw.get("ozel_banyo") in (True, "true", "evet", 1) else None,
        "oncelikler": pri,
        "karsilanamayan": unmet,
        "uyarilar": warn,
    }


def extract_preferences(text: str, districts: list[str], neighbourhoods: list[str], llm=chat) -> dict:
    user = (f"İLÇE listesi: {json.dumps(sorted(districts), ensure_ascii=False)}\n"
            f"MAHALLE listesi: {json.dumps(sorted(neighbourhoods), ensure_ascii=False)}\n"
            f"YAKINLIK listesi: {json.dumps(PROXIMITY_KEYS)}\n\n"
            f"Kullanıcı isteği: {text}")
    kw = {"max_tokens": 4000, "reasoning": EXTRACT_REASONING}
    try:
        raw = parse_json(llm(EXTRACT_SYSTEM, user, **kw))
    except ValueError:   # yarım kalmış veya bozuk JSON: bir kez daha, daha kesin talimatla
        raw = parse_json(llm(EXTRACT_SYSTEM, user + "\n\nYalnızca geçerli ve eksiksiz JSON yaz.", **kw))
    return clean_preferences(raw, districts, neighbourhoods)


# ---------------------------------------------------------------------------
# 2. Kanıta dayalı açıklama
# ---------------------------------------------------------------------------

EXPLAIN_SYSTEM = """Sen bir konaklama asistanısın. Sana bir kullanıcının isteği ve önerilen bir ilan
hakkında KANIT (JSON) verilecek. Bu ilanın neden önerildiğini Türkçe, 3-4 cümleyle açıkla.

Kurallar:
- YALNIZCA KANIT'taki bilgileri kullan. Kanıtta olmayan hiçbir özellik, sayı veya yorum uydurma.
- Sayıları kanıtta yazdığı gibi aktar (yüzde, euro, km, puan); yuvarlama veya hesaplama yapma.
- Önce kullanıcının önceliklerine (oncelikler) değin; varsa olumsuz örnek cümleyi de dürüstçe belirt.
- Yorumlardan en fazla bir kısa alıntı yap: tırnak içinde orijinal dilinde, ardından parantez
  içinde Türkçe anlamı.
- Fiyat kıyası (fark_yuzde) varsa doğal cümleyle aktar: negatifse "benzer ilanlara göre yaklaşık
  %X daha ucuz", pozitifse "yaklaşık %X daha pahalı" (X = mutlak değer). Yoksa fiyat yorumu yapma.
- Bir yönde airbnb_alt_skoru varsa bunun misafirlerin verdiği yıldız ortalaması olduğunu belirt
  ("misafirlerin temizlik puanı 4,8"); olumlu_yuzde ise yorumlardan çıkarılan orandır.
- Kanıtta butce_durumu varsa ilanın bütçeyi kaç euro aştığını ilk cümlede açıkça söyle.
- Güvenlik yönünden söz edersen bunun misafir yorumlarındaki deneyimlere dayandığını belirt.
- Sosyallik için "yorumların yüzde kaçında bahsedildiğini" aktar; bu bir yakınlık göstergesidir.
- Pazarlama dili kullanma; sade ve bilgilendirici yaz. Başlık veya madde işareti kullanma.
"""


def explain(evidence: dict, request: str, llm=chat) -> str:
    user = f"Kullanıcı isteği: {request}\n\nKANIT:\n{json.dumps(evidence, ensure_ascii=False, indent=1)}"
    return llm(EXPLAIN_SYSTEM, user, temperature=0.2, max_tokens=1500).strip()


_NUM = re.compile(r"\d{1,3}(?:\.\d{3})+(?!\d)|\d+(?:[.,]\d+)?")


def _variants(token: str) -> set[str]:
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):      # Türkçe binlik ayraç: 1.270 -> 1270
        token = token.replace(".", "")
    v = float(token.replace(",", "."))
    return {f"{v:g}", f"{round(v)}", f"{v:.1f}"}


def _numbers(text: str) -> set[str]:
    out = set()
    for n in _NUM.findall(text):
        out |= _variants(n)
    return out


def unsupported_numbers(explanation: str, evidence: dict, request: str = "") -> list[str]:
    """Açıklamada geçip ne kanıtta ne de kullanıcının isteğinde bulunan sayılar (uydurma göstergesi).
    İstekteki sayılar (bütçe, kişi sayısı) açıklamada tekrarlanabilir; alıntılar da kanıtın parçasıdır."""
    allowed = _numbers(json.dumps(evidence, ensure_ascii=False)) | _numbers(request)
    return [n for n in _NUM.findall(explanation) if not (_variants(n) & allowed)]


def is_truncated(explanation: str) -> bool:
    """Açıklama cümle sonu işaretiyle bitmiyorsa yarıda kesilmiş sayılır."""
    t = explanation.strip()
    return bool(t) and t[-1] not in '.!?)"»…\''
