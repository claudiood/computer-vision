# Comparação — 03_imgsz

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 03_imgsz

Referência: `imgsz 960 (E1/E2)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imgsz 960 (E1/E2) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| imgsz_1280 | 0 | 0.1394 | nan | -0.0367 | pior | f0: -0.037 | 0.281 | 0.328 | 0.458 | 0.115 | 0.410 | 3.8 |

Maior valor: **imgsz 960 (E1/E2)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

