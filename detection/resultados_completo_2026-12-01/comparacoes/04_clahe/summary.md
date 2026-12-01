# Comparação — 04_clahe

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 04_clahe

Referência: `sem CLAHE (E1-E3)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sem CLAHE (E1-E3) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| clahe2 | 0 | 0.1535 | nan | -0.0225 | pior | f0: -0.023 | 0.308 | 0.359 | 0.531 | 0.282 | 0.264 | 3.8 |
| clahe1 | 0 | 0.1532 | nan | -0.0228 | pior | f0: -0.023 | 0.317 | 0.359 | 0.536 | 0.231 | 0.310 | 3.6 |

Maior valor: **sem CLAHE (E1-E3)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

