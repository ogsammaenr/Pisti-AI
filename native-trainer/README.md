# Pişti AI — 0 MB İndirmeli OpenCL GPU (RTX 3050) + OpenMP CPU CMA-ES

Hiçbir CUDA Toolkit, PyTorch veya TensorFlow GPU paketi indirmeden (**0 MB indirme**), sisteminizde halihazırda kurulu olan `g++` ve NVIDIA sürücüsünün yerleşik `libOpenCL.so.1` kütüphanesiyle doğrudan **RTX 3050 CUDA çekirdekleri** üzerinde çalışır.

## 1. Derleme (2 saniye, 0 MB indirme)

```bash
cd pisti-ai/native-trainer
g++ -O3 -march=native -fopenmp pisti_opencl_cmaes.cpp -ldl -o pisti_opencl_cmaes
```

## 2. RTX 3050 GPU Üzerinde Çalıştırma (OpenCL — Varsayılan)

```bash
# Hızlı test (~3-5 saniye):
./pisti_opencl_cmaes --gens 5 --pop 12 --matches-per-opp 64 --holdout-pairs 512

# Yüksek tekrarlı asıl eğitim (~1.4 Milyon tam 101'lik maç + 4.096 holdout maçı):
./pisti_opencl_cmaes --gens 50 --pop 16 --matches-per-opp 256 --holdout-pairs 2048

# Çok yüksek tekrarlı (~3 Milyon+ maç):
./pisti_opencl_cmaes --gens 80 --pop 16 --matches-per-opp 512 --holdout-pairs 4096 --max-batch 65536
```

## 3. İsteğe Bağlı: Tüm CPU Çekirdekleriyle Çalıştırma (OpenMP)

```bash
./pisti_opencl_cmaes --backend cpu --gens 30 --pop 14 --matches-per-opp 128 --holdout-pairs 1024
```

## 4. Kazanan Ağırlıkları Ana Projeye Doğrulayıp Aktarma

```bash
cd pisti-ai
npm run apply:cuda-weights -- native-trainer/cmaes-opencl-result.json --write
```

---

## 5. Tiny Residual MLP Değer Ağı Eğitimi (24 → 32 → 16 → 1, 0 MB İndirme)

Milyonlarca self-play elinden doğrusal-olmayan artık değer ağı (Residual Value Network) eğitmek için:

```bash
cd pisti-ai/native-trainer
g++ -std=c++17 -O3 -march=native -fopenmp pisti_mlp_train.cpp -o pisti_mlp_train

# 500.000 self-play eli (~25 saniye, 12 thread CPU):
./pisti_mlp_train --hands 500000 --val-hands 20000 --epochs 25 --out mlp-weights.json

# Ana projenin TypeScript motorunda doğrulayıp src/ai/mlpWeightsData.ts içine aktar:
cd ..
npm run apply:mlp-weights -- native-trainer/mlp-weights.json --write
```

---

## 6. DouZero Tarzı Ağaçsız DMC Q(s, a) Ağı Eğitimi (40 → 64 → 32 → 1, 0 MB İndirme)

İteratif ε-greedy self-play ile yüz binlerce / milyonlarca elden ağaçsız `Q(s, a)` sinir ağı eğitmek için:

```bash
cd pisti-ai/native-trainer
g++ -std=c++17 -O3 -march=native -fopenmp pisti_dmc_train.cpp -o pisti_dmc_train

# 5 iteratif tur x 60.000 el = 300.000 self-play eli (~45 sn, 12 thread CPU):
./pisti_dmc_train --rounds 5 --hands-per-round 60000 --epochs 10 --out dmc-weights.json

# Ana projede Tree-Search'e karşı doğrulayıp src/ai/dmcWeightsData.ts içine aktar:
cd ..
npm run apply:dmc-weights -- native-trainer/dmc-weights.json --pairs=40 --write
```

---

## 7. Maksimum Güç OpenCL GPU DMC Eğiticisi (`40 → 256 → 128 → 64 → 1`, 0 MB İndirme)

`SiLU` aktivasyonlu, lineer çıkışlı, 51.713 parametreli büyük DMC Q(s, a) ağını doğrudan **NVIDIA GPU (OpenCL)** üzerinde VRAM Replay Buffer + MSE + TD(λ) + dinamik ε azaltma + 101'lik Arena Best-Checkpoint ile eğitmek için:

```bash
cd pisti-ai/native-trainer
g++ -std=c++17 -O3 -march=native -fopenmp pisti_dmc_opencl.cpp -ldl -o pisti_dmc_opencl

# 1.200.000 el (~43,2 Milyon örnek) — GPU varsayılan:
./pisti_dmc_opencl --rounds 12 --hands-per-round 100000 --out dmc-weights-max.json

# 2.000.000 el (~72 Milyon örnek):
./pisti_dmc_opencl --rounds 16 --hands-per-round 125000 --epochs 4 --batch 4096 --out dmc-weights-2m.json

# Doğrulayıp ana web projesine aktar:
cd ..
npm run apply:dmc-weights -- native-trainer/dmc-weights-max.json --pairs=60 --write
```
