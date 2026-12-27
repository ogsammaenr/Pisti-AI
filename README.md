# Pişti AI

React, TypeScript ve Vite ile geliştirilmiş; **Hibrit Ağaç Araması (PIMC Alpha-Beta, SO-ISMCTS, Kesin Oyun Sonu Çözücü)** ve **DouZero tarzı Ağaçsız Derin Monte-Carlo (DMC) Q(s, a) Sinir Ağı** motorlarına sahip interaktif 1v1 Pişti iskambil oyunu ve eğitim altyapısı.

## Özellikler

### Oyun Motoru ve Arayüz
- **Tam Pişti Kuralları:** 52'lik deste, başlangıçta yere açılan 3 kapalı + 1 açık kart, ilk kapmada gizli kartların açılması, Normal Pişti (`10` puan), Vale Pişti (`20` / `10` / `0` puan ayarlanabilir), kart çoğunluğu (`3` puan), As (`1`), Vale (`1`), Sinek 2 (`2`) ve Karo 10 (`3`) puanlaması.
- **Özelleştirilebilir Maç Ayarları:** Hedef skor (`Tek El`, `51`, `101`, `151`), oyun hızı (`Yavaş`, `Normal`, `Hızlı`), masa temaları (`Zümrüt`, `Lacivert`, `Bordo`), kart arka yüzleri (`Altın Kafes`, `İznik Mavi`, `Kraliyet Damask`) ve Web Audio API tabanlı sentezlenmiş kart/pişti ses efektleri.
- **Canlı Yapay Zeka Analiz Paneli:** Aday hamle puanları, Pişti riski, kazanma olasılığı (Match Equity), Bayesian rakip profili, dinamik skor baskısı ve arama ağacı/ziyaret telemetrisini canlı görüntüleme.
- **İpucu ve Açık Kart Modu:** Oyuncu hamlesi için canlı AI önerisi alma ve eğitim/inceleme amaçlı açık kart modu.
- **Yerel İstatistikler:** Zorluk bazlı galibiyet/mağlubiyet oranları, pişti sayaçları ve son maç geçmişi (`localStorage`).

### Yapay Zeka Mimarisi
- **Sıkı Bilgi Gizleme (Anti-Cheat):** AI, yasal olarak görmediği kapalı başlangıç kartlarını ve rakip elini asla doğrudan okuyamaz; yalnızca kamuya açık geçmişten çıkarım yapar.
- **4 Zorluk Seviyesi:** `Başlangıç`, `Orta`, `Zor`, `Usta`.
- **2 AI Motor Modu (Web Worker üzerinde arayüzü bloklamadan çalışır):**
  - **Hibrit Ağaç Araması (`tree-search`):**
    - **Bayesian İnanç Durumu & Canlı Rakip Modelleme:** Rakibin oyun geçmişinden elindeki muhtemel kart dağılımını ve oyun stilini (agresif/temkinli) günceller.
    - **PIMC Alpha-Beta & SO-ISMCTS:** `Usta` modda tam el simülasyonlu Bayesian SO-ISMCTS; orta/zor seviyelerde PIMC Alpha-Beta arama.
    - **Tiny Residual MLP Değer Ağı (`24 → 32 → 16 → 1`):** Doğrusal sezgisel değerlendiricinin kaçırdığı doğrusal-olmayan durum farklarını tahmin eder (`500.000` self-play eliyle eğitilmiş gömülü ağırlıklar).
    - **Match Equity & Dinamik Skor Baskısı:** Hedef skora göre simetrik kazanma olasılığı ve gerideyken artan agresiflik modeli.
  - **Ağaçsız Derin Monte-Carlo (`dmc`):**
    - `40 → 256 → 128 → 64 → 1` (`SiLU` + lineer çıkış) mimarisine sahip `Q(s, a)` sinir ağı (`2.400.000` self-play eli / `86.4M` geçiş ile GPU üzerinde eğitilmiş gömülü ağırlıklar).
  - **Kesin Oyun Sonu Çözücü (Exact Endgame Solver):** Son dağıtımda (deste bittiğinde) her iki motor da tam bilgili kesin Minimax çözücüsüne geçer.

## Kurulum ve Çalıştırma

### Gereksinimler
- Node.js 18+ ve npm

### Geliştirme Sunucusu
```bash
npm install
npm run dev
```
Varsayılan olarak `http://localhost:5173` adresinde açılır.

### Test ve Derleme
```bash
# Birim testlerini çalıştır (Vitest)
npm test

# TypeScript kontrolü ve üretim derlemesi
npm run build

# Üretim derlemesini önizle
npm run preview
```

## Proje Yapısı

```text
pisti-ai/
├── index.html
├── package.json
├── vite.config.ts
├── tsconfig.json
├── src/
│   ├── engine/          # Pişti kuralları, deste, tipler ve motor testleri
│   ├── ai/              # Bayesian belief, opponent model, evaluator, MLP, DMC, SO-ISMCTS, search & Web Worker
│   ├── components/      # Oyun masası, SVG kartlar, modallar ve AI analiz paneli
│   ├── audio/           # Web Audio API ses motoru
│   ├── storage/         # Ayar ve maç istatistiği kalıcılığı
│   ├── App.tsx
│   ├── main.tsx
│   └── styles.css
├── scripts/             # TypeScript CMA-ES, MLP, DMC eğitim ve ağırlık aktarım scriptleri
├── cuda-trainer/        # PyTorch & TensorFlow CUDA GPU CMA-ES eğiticileri
└── native-trainer/      # C++ OpenCL GPU & OpenMP CPU (CMA-ES, MLP, DMC) yüksek hızlı eğiticiler
```

## Eğitim ve Ağırlık Optimizasyonu

Üretimde kullanılan eğitilmiş ağırlıklar halihazırda [src/ai/evaluator.ts](src/ai/evaluator.ts), [src/ai/mlpWeightsData.ts](src/ai/mlpWeightsData.ts) ve [src/ai/dmcWeightsData.ts](src/ai/dmcWeightsData.ts) dosyalarına gömülüdür; oyunu oynamak için ek eğitim gerekmez.

Kendi modellerinizi eğitmek ve doğrulayıp projeye aktarmak için:

- **TypeScript Scriptleri:**
  - `npm run tune:cmaes` — CPU üzerinde CMA-ES ağırlık optimizasyonu
  - `npm run train:mlp` — Tiny Residual MLP değer ağı eğitimi
  - `npm run train:dmc` — DMC Q(s, a) ağı eğitimi
  - `npm run apply:cuda-weights -- <json> [--write]` — CMA-ES ağırlıklarını doğrula ve uygula
  - `npm run apply:mlp-weights -- <json> [--write]` — MLP ağırlıklarını doğrula ve uygula
  - `npm run apply:dmc-weights -- <json> [--write]` — DMC ağırlıklarını doğrula ve uygula
- **Yüksek Hızlı C++ OpenCL / OpenMP Eğiticiler:** Detaylı derleme ve çalıştırma yönergeleri için [native-trainer/README.md](native-trainer/README.md) dosyasına bakın.
- **Python CUDA (PyTorch / TensorFlow) Eğiticiler:** Kurulum ve kullanım için [cuda-trainer/README.md](cuda-trainer/README.md) dosyasına bakın.
