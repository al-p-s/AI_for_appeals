# Сравнительный отчет: Baseline vs Augmented KERYX
*Дата эксперимента:* 2026-10-01 23:23:37
*Оборудование:* NVIDIA GeForce RTX 5070 Ti (16302.6 МБ VRAM)

## 1. Сравнение параметров датасетов
| Параметр | Baseline (Исходный) | Augmented (Расширенный) | Изменение |
|---|---|---|---|
| Всего примеров | 1 340 | **2 930** | **+1 590 (+118.7%)** |
| Покрытие L4 (cats4.json) | 216 / 1220 (17.7%) | **1 220 / 1 220 (100.0%)** | **+1 004 класса (100% таксономии)** |
| Zero-shot классов L4 | 1 004 (82.3%) | **0 (0.0%)** | **Ликвидированы (-100%)** |

## 2. Сравнение качества классификации (Validation Set)
| Уровень | Метрика | Baseline | Augmented | Дельта (Δ) |
|---|---|---|---|---|
| **L2** | Cls Accuracy (Best) | 75.37% | **76.45%** | +1.08% |
| **L2** | Exact Match (Final) | 73.13% | **75.09%** | +1.96% |
| **L2** | Jaccard Similarity   | 78.51% | **76.85%** | -1.66% |
| **L2** | Partial Hit Rate     | 88.06% | **80.20%** | -7.86% |
| **L3** | Cls Accuracy (Best) | 84.33% | **81.57%** | -2.76% |
| **L3** | Exact Match (Final) | 83.58% | **79.86%** | -3.72% |
| **L3** | Jaccard Similarity   | 87.89% | **82.99%** | -4.90% |
| **L3** | Partial Hit Rate     | 88.56% | **84.93%** | -3.63% |
| **L4** | Cls Accuracy (Best) | 66.12% | **71.52%** | +5.40% |
| **L4** | Exact Match (Final) | 52.99% | **60.07%** | +7.08% |
| **L4** | Jaccard Similarity   | 65.43% | **67.89%** | +2.46% |
| **L4** | Partial Hit Rate     | 70.46% | **75.03%** | +4.57% |

## 3. Сравнение времени обучения и утилизации ресурсов
| Уровень | Время Baseline | Время Augmented | Затраты VRAM (Peak) |
|---|---|---|---|
| **L2** | 1924.1с (32.1м) | **4210.2с (70.2м)** | 6111.8 МБ |
| **L3** | 1203.4с (20.1м) | **2418.2с (40.3м)** | 6111.8 МБ |
| **L4** | 1694.3с (28.2м) | **3028.4с (50.5м)** | 6111.8 МБ |
| **Всего (T_seq)** | 4821.8с (80.4м) | **9656.8с (160.9м)** | — |

## 4. Контрольные точки (Checkpoints)
- Модель L2: [`experiments/hpc_experiment/models/augmented/L2`](file:///C:/Users/Администратор/PycharmProjects/AI_for_appeals/experiments/hpc_experiment/models/augmented/L2)
- Модель L3: [`experiments/hpc_experiment/models/augmented/L3`](file:///C:/Users/Администратор/PycharmProjects/AI_for_appeals/experiments/hpc_experiment/models/augmented/L3)
- Модель L4: [`experiments/hpc_experiment/models/augmented/L4`](file:///C:/Users/Администратор/PycharmProjects/AI_for_appeals/experiments/hpc_experiment/models/augmented/L4)
