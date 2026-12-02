# Validação cruzada — 3 folds

Configuração: `06b_optuna_best/best_trial` (modelo yolo26n.pt, imgsz 960, dataset pavement_v3, oversample None).

| fold | mAP50_95 | mAP50 | P | R | F1 | F1_op | best_conf | melhor época |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.253 | 0.474 | 0.788 | 0.396 | 0.527 | 0.517 | 0.326 | 66 |
| 1 | 0.197 | 0.443 | 0.551 | 0.418 | 0.475 | 0.479 | 0.299 | 49 |
| 2 | 0.299 | 0.575 | 0.658 | 0.516 | 0.579 | 0.564 | 0.221 | 24 |
| **média ± desvio** | **0.250 ± 0.051** | **0.497 ± 0.069** | **0.666 ± 0.119** | **0.443 ± 0.064** | **0.527 ± 0.052** | **0.520 ± 0.043** | **0.282 ± 0.055** | |

## Por classe (média ± desvio entre folds)

| métrica | média | desvio |
|---|---|---|
| F1__buraco | 0.527 | 0.052 |
| mAP50_95__buraco | 0.250 | 0.051 |
| mAP50__buraco | 0.497 | 0.069 |

## Overfitting: treino × validação (best.pt de cada fold)

| fold | mAP50 treino | mAP50 validação | diferença | mAP50-95 treino | mAP50-95 validação | diferença |
|---|---|---|---|---|---|---|
| 0 | 0.890 | 0.474 | +0.416 | 0.587 | 0.253 | +0.334 |
| 1 | 0.870 | 0.443 | +0.427 | 0.558 | 0.197 | +0.362 |
| 2 | 0.652 | 0.575 | +0.078 | 0.372 | 0.299 | +0.073 |

Diferença média de mAP50: **+0.307**. Quanto maior, mais o modelo decorou o treino (vai bem no que já viu e pior no que não viu).

Mediana da melhor época: **49** (referência de quantas épocas a configuração precisa).
Limiar de confiança que maximiza o F1 (mediana): **0.29929929929929927** (use no teste com `final_test.py --conf cv`).

Observação: o fold 0 foi usado em todas as decisões (modelo, tamanho, resolução, CLAHE, aumento e Optuna); os folds 1 e 2 não participaram de nenhuma escolha. Se a média dos folds 1 e 2 ficar bem abaixo do fold 0, as escolhas se ajustaram demais ao fold 0.
