# Comparação — resumo

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 01_baseline

Referência: `yolo11n`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n | 0 | 0.2355 | nan | +0.0772 | melhor | f0: +0.077 | 0.458 | 0.484 | 0.484 | 3.6 |
| yolo11n | 0 | 0.1583 | nan | +0.0000 | referência |  | 0.338 | 0.394 | 0.394 | 2.5 |

Maior valor: **yolo26n** (mAP50_95 = 0.2355, Δ = +0.0772, veredito: melhor). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 02_models

Referência: `n (E1)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| n (E1) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| s | 0 | 0.1888 | nan | -0.0467 | pior | f0: -0.047 | 0.423 | 0.475 | 0.475 | 3.2 |
| m | 0 | 0.1312 | nan | -0.1043 | pior | f0: -0.104 | 0.324 | 0.372 | 0.372 | 6.8 |

Maior valor: **n (E1)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 03_imgsz

Referência: `imgsz 960 (E1/E2)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| imgsz 960 (E1/E2) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| imgsz_1280 | 0 | 0.1930 | nan | -0.0425 | pior | f0: -0.042 | 0.399 | 0.449 | 0.449 | 3.2 |

Maior valor: **imgsz 960 (E1/E2)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 04_clahe

Referência: `sem CLAHE (E1-E3)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| sem CLAHE (E1-E3) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| clahe1 | 0 | 0.2202 | nan | -0.0153 | pior | f0: -0.015 | 0.423 | 0.480 | 0.480 | 4.3 |
| clahe2 | 0 | 0.2147 | nan | -0.0207 | pior | f0: -0.021 | 0.438 | 0.504 | 0.504 | 3.9 |

Maior valor: **sem CLAHE (E1-E3)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 05_augmentation

Referência: `padrão (E1-E4)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| padrão (E1-E4) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| close_mosaic_20 | 0 | 0.2355 | nan | +0.0000 | empate | f0: +0.000 | 0.458 | 0.484 | 0.484 | 3.4 |
| mixup | 0 | 0.2218 | nan | -0.0137 | empate | f0: -0.014 | 0.470 | 0.500 | 0.500 | 4.3 |
| luz_forte | 0 | 0.2173 | nan | -0.0182 | pior | f0: -0.018 | 0.473 | 0.515 | 0.515 | 5.2 |
| geometria | 0 | 0.2162 | nan | -0.0192 | pior | f0: -0.019 | 0.447 | 0.532 | 0.532 | 4.1 |

Maior valor: **padrão (E1-E4)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 05b_freeze

Referência: `sem freeze (E1-E5)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| sem freeze (E1-E5) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| freeze10 | 0 | 0.2071 | nan | -0.0284 | pior | f0: -0.028 | 0.454 | 0.514 | 0.514 | 2.7 |
| freeze20 | 0 | 0.1271 | nan | -0.1084 | pior | f0: -0.108 | 0.262 | 0.322 | 0.322 | 2.7 |

Maior valor: **sem freeze (E1-E5)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 06b_optuna_best

Referência: `vigente (E1-E5b)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| best_trial | 0 | 0.2532 | nan | +0.0178 | melhor | f0: +0.018 | 0.474 | 0.527 | 0.527 | 3.5 |
| vigente (E1-E5b) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |

Maior valor: **best_trial** (mAP50_95 = 0.2532, Δ = +0.0178, veredito: melhor). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

