# Comparação — 01_baseline

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 01_baseline

Referência: `yolo11n`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n | 0 | 0.1761 | nan | +0.0324 | melhor | f0: +0.032 | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| yolo11n | 0 | 0.1437 | nan | +0.0000 | referência |  | 0.310 | 0.367 | 0.483 | 0.297 | 0.321 | 3.8 |

Maior valor: **yolo26n** (mAP50_95 = 0.1761, Δ = +0.0324, veredito: melhor). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

