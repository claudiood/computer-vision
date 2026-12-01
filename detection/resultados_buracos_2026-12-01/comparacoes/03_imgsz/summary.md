# Comparação — 03_imgsz

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 03_imgsz

Referência: `imgsz 960 (E1/E2)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| imgsz 960 (E1/E2) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| imgsz_1280 | 0 | 0.1930 | nan | -0.0425 | pior | f0: -0.042 | 0.399 | 0.449 | 0.449 | 3.2 |

Maior valor: **imgsz 960 (E1/E2)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

