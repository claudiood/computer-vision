# Comparação — 01_baseline

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 01_baseline

Referência: `yolo11n`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n | 0 | 0.2355 | nan | +0.0772 | melhor | f0: +0.077 | 0.458 | 0.484 | 0.484 | 3.6 |
| yolo11n | 0 | 0.1583 | nan | +0.0000 | referência |  | 0.338 | 0.394 | 0.394 | 2.5 |

Maior valor: **yolo26n** (mAP50_95 = 0.2355, Δ = +0.0772, veredito: melhor). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

