# Comparação — 04_clahe

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 04_clahe

Referência: `sem CLAHE (E1-E3)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| sem CLAHE (E1-E3) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| clahe1 | 0 | 0.2202 | nan | -0.0153 | pior | f0: -0.015 | 0.423 | 0.480 | 0.480 | 4.3 |
| clahe2 | 0 | 0.2147 | nan | -0.0207 | pior | f0: -0.021 | 0.438 | 0.504 | 0.504 | 3.9 |

Maior valor: **sem CLAHE (E1-E3)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

