# AcoSemantic-TR: mutlu kelimeler gergin bir sesle söylendiğinde bunu yakalayın

<p>
  <img src="https://github.com/yagmurtncr/AcoSemantic-TR/actions/workflows/ci.yml/badge.svg" alt="CI" />
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E" />
  <img src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" />
</p>

> **Türkçe konuşma için akustik–anlamsal duygu analizi.** Metnin anlamını ve akustik özellikleri
> (ton, stres) birlikte değerlendirerek duygu uyumsuzluklarını ve anomalileri tespit eder; yeniden
> kullanılabilir JSON çıktısı veren, üretime hazır bir analiz katmanı sunar (FastAPI + Streamlit).

[English](README.md) · **Türkçe**

## Bu nedir?

İnsanlar bazen "her şey harika" derken sesleri tam tersini söyler. Bu proje Türkçe konuşmayı dinler ve **iki şeyi aynı anda** kontrol eder: kelimeler ne kadar olumlu ve ses ne kadar gergin. Neşeli kelimeler gergin bir sesle geldiğinde kaydı işaretler; bu, çağrı merkezi kalite kontrolünde, mülakatlarda ya da iyi oluş uygulamalarında işe yarayabilir.

- **İki sinyal, tek karar:** bir metin modeli kelimeleri okur; bir ses modeli ile basit perde/ses şiddeti ölçümleri tonu dinler.
- **Ses modeli olmadan da çalışır:** model yüklenemezse yerleşik, modelsiz bir stres puanı devreye girer.
- **Hemen bağlanmaya hazır:** FastAPI uç noktası ve Streamlit sayfası aynı anlaşılır JSON raporunu döndürür.

![Kelimeler sesle uyuşuyor mu?](docs/images/how_it_works_tr.svg)

## 👀 Örnek kayıtlardaki sonuçlar

Repoda 26 örnek kayıt ve eksiksiz bir demo çalıştırmasının çıktısı bulunur ([`demo_samples/demo_results.json`](demo_samples/demo_results.json)). Aşağıdaki her nokta bir kayıttır. Mutlu kelimeleri gergin bir sesle eşleştirmek için hazırlanan iki demo vakası tam olarak işaretli köşeye düşen iki kayıttır; diğer 24 kayıt tutarlı olarak geçer.

![26 örnek kayıtta kelimeler ve ses](docs/images/words_vs_voice_tr.svg)

## Genel Bakış

AcoSemantic-TR, **kelimelerin anlamını** ve **sesin akustik özelliklerini** (ton, stres) birlikte
değerlendirerek Türkçe konuşmadaki duygusal uyumsuzlukları ve anomalileri tespit eden bir analiz servisidir.

Amaç, yeniden kullanılabilir JSON çıktısı döndüren uçtan uca, üretime hazır bir analiz katmanıdır.

**Yeni (v1.1):** Akustik taraf artık tek bir modele bağlı değil; **modelsiz, sıfırdan yazılmış bir
prozodik özellik çıkarıcı** (perde/F0, enerji, konuşma hızı, duraklamalar) eklendi. Böylece akustik
analiz gerçekten "ton/stres" ölçer ve sistem **akustik model olmadan da çalışmaya devam eder**
(prozodi yedeği). Bir değerlendirme modülü de **eşikleri gerçek veriyle kalibre eder**.

## Mimari

<details>
<summary>Ayrıntılı mimari</summary>

```mermaid
flowchart LR
    AUDIO["🔊 Konuşma sesi"] --> ASR["ASR → metin"]
    AUDIO --> ACO["Akustik özellikler<br/>(perde, ton, stres)"]

    ASR --> SEM["Anlamsal duygu<br/>(metnin anlamı)"]
    ACO --> AEMO["Akustik duygu<br/>(ses)"]

    SEM --> CMP{"Karşılaştır<br/>anlamsal ve akustik"}
    AEMO --> CMP
    CMP -->|"uyumsuzluk / anomali"| FLAG["⚠️ Duygu çelişkisi işaretlendi"]
    CMP -->|"tutarlı"| OK["Tutarlı"]

    FLAG --> JSON["Yapılandırılmış JSON rapor"]
    OK --> JSON
    JSON --> API["FastAPI / Streamlit"]
```

</details>

## Hızlı Başlangıç

1. Bir sanal ortam oluşturup etkinleştirin (ör. venv).
2. Bağımlılıkları kurun:

```bash
pip install -r requirements.txt
```

3. Hugging Face token'ınızı ayarlayın (bkz. Token Yönetimi).

## Token Yönetimi

Model erişimi için `HF_TOKEN` ya da `HUGGINGFACE_HUB_TOKEN` gerekir. Bu token'ı repoya **eklemeyin**;
PowerShell'de geçici olarak ayarlayın ya da yerel, gitignore'daki `.streamlit/secrets.toml` dosyasına koyun:

```toml
HF_TOKEN = "hugging_face_tokeniniz"
HUGGINGFACE_HUB_TOKEN = "hugging_face_tokeniniz"
```

PowerShell örneği:

```powershell
$env:HF_TOKEN = "hugging_face_tokeniniz"
$env:HUGGINGFACE_HUB_TOKEN = $env:HF_TOKEN
streamlit run app.py
```

## Nasıl Çalıştırılır

API'yi başlatın:

```bash
uvicorn api:app --reload
```

Sağlık kontrolü:

```bash
curl http://127.0.0.1:8000/health
```

Bir dosyayı analiz edin (curl):

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -F "file=@demo_samples/ornek.wav" \
  -F "asr_model=Whisper Small" \
  -F "sentiment_model=Savasy Turkish Sentiment" \
  -F "acoustic_model=DynAnn Speech Emotion"
```

Streamlit arayüzünü çalıştırın:

```bash
streamlit run app.py
```

## 🧪 Testler ve Kod Kalitesi

Karar mantığı (`src/decision.py`) ses okuma ve modellerden ayrılmıştır; bu yüzden saf, hızlı ve
**ağır bağımlılıklar olmadan test edilebilir**.

```bash
ruff check .     # lint (CI'da zorunlu)
pytest -q        # birim testleri (~0.1 sn, torch/librosa gerekmez)
```

- **CI**: GitHub Actions her push/PR'da `ruff` + `pytest` çalıştırır
- **Testler** karar motorunun tüm dallarını (maskeleme anomalisi, sınır durumları, dışarıdan
  verilebilen eşikler) ve yapılandırma bütünlüğünü kapsar

---

## 🎚️ Prozodik Analiz (modelsiz) ve Değerlendirme

**`src/prosody.py`**: saf NumPy DSP ile ham dalga biçiminden çıkarılan, yorumlanabilir prozodik özellikler:

| Özellik | Neyi ölçer |
|---------|------------|
| `pitch_mean_hz` / `pitch_std_hz` | Otokorelasyona dayalı F0 ve **perde değişkenliği** (uyarılma/stres) |
| `rms_mean` / `rms_std` | Ses şiddeti ve değişkenliği |
| `zcr_mean` | Sıfır geçiş oranı (konuşma hızı / gürültülülük göstergesi) |
| `pause_ratio` / `voiced_ratio` | Sessizlik / duraklama oranı |
| `stress_index` (0–1) | Yukarıdakilerden türetilen **bileşik prozodik stres puanı** |

Bunlar her analize eklenir; akustik model yüklenemezse `stress_index` **yedek** olarak kullanılır.

**`src/evaluation.py`**: "eşikleri gerçek veriyle kalibre et" hedefini karşılar:
`precision / recall / F1 / accuracy` metrikleri ve **F1'i en yükseğe çıkarmak için karar eşiklerini
ızgara aramasıyla bulan** `calibrate_thresholds(...)`. RAVDESS gibi etiketli verilerle çalışır.

```python
from src.evaluation import calibrate_thresholds
# samples: (positivity, stress, is_discordant) ...
best = calibrate_thresholds(samples)
print(best.positive_threshold, best.stress_threshold, best.metrics["f1"])
```

## Proje Yapısı (Önemli Dosyalar)

- `api.py`: FastAPI uç noktaları
- `app.py`: Streamlit arayüzü
- `src/analysis.py`: uçtan uca analiz akışı (prozodi + yedek dahil)
- `src/decision.py`: duygu uyumsuzluğu karar motoru (saf, test edilebilir)
- `src/prosody.py`: modelsiz prozodik özellik çıkarımı (NumPy DSP)
- `src/evaluation.py`: metrikler + eşik kalibrasyonu
- `src/models.py`: model yükleme ve çıkarım
- `demo_samples/`: örnek sesler ve demo çıktıları

## Varsayılan Modeller ve Eşikler

- ASR: `openai/whisper-small` (varsayılan)
- Duygu: `savasy/bert-base-turkish-sentiment-cased` (varsayılan)
- Akustik: `dynann/emotion-speech-recognition` (varsayılan)
- Karar eşikleri (varsayılan, veriyle doğrulayın): text_positivity > 0.50, voice_stress > 0.30

## Docker (Hızlı)

Üretime benzer tek servisli çalıştırma için:

```bash
docker build -t acosemantic-tr-api .
docker run --rm -p 8000:8000 --env-file .env acosemantic-tr-api
```

## Notlar ve İpuçları

- Akustik model yüklenemezse akış hata vermek yerine modelsiz prozodik stres puanına geçer
  (yukarıdaki v1.1'e bakın).
- `demo_samples/` klasörüne test sesi bırakırsanız arayüz onu otomatik listeler.

## Yol Haritası

1. ✅ Eşik kalibrasyonu artık `src/evaluation.py` ile veriye dayalı (F1 ızgara araması).
2. Duman testlerini ve temel birim testlerini çalıştırmak.
3. Biçimlendiricileri ve bir linter'ı çalıştırmak (Black, isort, ruff/flake8).
4. Üretim `.env` dosyasını ve gizli anahtar yönetimini doğrulamak.

## Lisans

[MIT Lisansı](LICENSE) ile yayınlanmıştır.
