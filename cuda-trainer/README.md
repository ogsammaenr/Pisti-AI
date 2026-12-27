# Pişti AI — CUDA Çekirdekleri Üzerinde CMA-ES Eğitimi

Bu klasör, [pisti-ai](../) projesinin **League Self-Play + CMA-ES** ağırlık optimizasyonunu Docker dışındaki host makinenizde doğrudan **NVIDIA CUDA çekirdekleri** üzerinde çok yüksek maç sayılarıyla çalıştırmanız için hazırlanmıştır.

## Nasıl Çalışır?
- [pisti_cuda_cmaes.py](./pisti_cuda_cmaes.py), Pişti oyun kurallarını, **Bayesian rakip el çıkarımını**, **Match Equity** modelini, **dinamik skor baskısını** ve **2-ply Expectiminimax** karar motorunu tamamen dallanmasız PyTorch tensörleriyle vektörleştirir.
- Her CUDA dalgasında **binlerce (8.192 – 32.768) tam 101'lik maçı eşzamanlı** olarak GPU üzerinde oynatır.
- Tüm adaylar **4'lü İnsan/Şampiyon Arketip Ligi** (Şampiyon, Agresif-85, Temkinli-15, Gürültülü Acemi) karşısında ortak deste sıralarıyla (**CRN / Duplicate Deals**) değerlendirilir.
- Eğitim sonunda eğitimde hiç görülmemiş binlerce destede **bağımsız Holdout doğrulaması** yapar ve sonuçları JSON olarak kaydeder.

---

## 1. Kurulum / Mevcut Ortamı Kullanma (Docker Dışında, Host Makinede)

İki hazır backend mevcuttur — hangisi kuruluysa onu doğrudan kullanabilirsiniz:
- **TensorFlow GPU ortamınız varsa** → [pisti_tf_cuda_cmaes.py](./pisti_tf_cuda_cmaes.py) (ek kurulum gerektirmez, sadece `tensorflow` + `numpy`)
- **PyTorch CUDA ortamınız varsa** → [pisti_cuda_cmaes.py](./pisti_cuda_cmaes.py) (ek kurulum gerektirmez, sadece `torch`)

### Seçenek A: Mevcut TensorFlow GPU Ortamı ile Doğrudan Çalıştırma
```bash
# Mevcut TensorFlow venv/conda ortamınızı aktive edin, ardından:
cd pisti-ai/cuda-trainer
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
python pisti_tf_cuda_cmaes.py --gens 40 --pop 16 --matches-per-opp 128 --holdout-pairs 1024
```

### Seçenek B: PyTorch CUDA Kurulumu (Python 3.10+)

```bash
cd pisti-ai/cuda-trainer
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / WSL:
# source .venv/bin/activate

# CUDA 12.4 için PyTorch kurulumu (CUDA 12.1 için cu121 kullanabilirsiniz):
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

GPU'nun algılandığını doğrulayın:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 2. Eğitimi Çalıştırma

### Standart Yüksek-Tekrarlı Koşu (~650.000 tam 101'lik maç)
```bash
python pisti_cuda_cmaes.py --gens 40 --pop 16 --matches-per-opp 128 --holdout-pairs 1024
```

### Ultra Yüksek-Tekrarlı / Düşük Varyanslı Koşu (~2.000.000+ tam 101'lik maç — RTX 3070/4070+ için)
```bash
python pisti_cuda_cmaes.py --gens 60 --pop 16 --matches-per-opp 256 --holdout-pairs 2048 --max-batch 32768
```

### Parametreler
| Parametre | Varsayılan | Açıklama |
|---|---:|---|
| `--gens` | `40` | CMA-ES nesil sayısı |
| `--pop` | `16` | Her nesildeki aday ağırlık sayısı |
| `--matches-per-opp` | `128` | Rakip başına koltuk değişimli deste çifti (`128` çift = `256` maç/rakip, 4 rakiple `1.024` maç/aday) |
| `--holdout-pairs` | `1024` | Bağımsız holdout testi deste çifti (`1024` çift = `2.048` görülmemiş maç) |
| `--max-batch` | `16384` | Aynı anda GPU'da koşacak maksimum paralel maç (VRAM'e göre `8192`–`65536`) |
| `--device` | `auto` | `cuda`, `cpu` veya `auto` |
| `--out` | `cmaes-cuda-result.json` | Rapor ve kazanan ağırlıkların kaydedileceği JSON dosyası |

---

## 3. Kazanan Ağırlıkları Projeye Doğrulayıp Uygulama

CUDA eğitimi bitince oluşan `cuda-trainer/cmaes-cuda-result.json` dosyasını, ana projenin **gerçek TypeScript PIMC Alpha-Beta (`hard`) motorunda** doğrulayıp `src/ai/evaluator.ts` içine otomatik aktarmak için:

```bash
cd pisti-ai

# Sadece TypeScript PIMC motorunda holdout doğrulaması yap:
npm run apply:cuda-weights -- cuda-trainer/cmaes-cuda-result.json

# Doğrulamayı geçerse (veya zorla uygulamak için --write ile) src/ai/evaluator.ts dosyasını güncelle:
npm run apply:cuda-weights -- cuda-trainer/cmaes-cuda-result.json --write
```
