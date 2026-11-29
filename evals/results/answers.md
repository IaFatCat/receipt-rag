# Answer evaluation

29 питань (22 з відповіддю, 7 без), перевірено людиною: 29. Генерація: `openai/gpt-4o-mini`, промпт `v1`; суддя: `openai/gpt-4.1-mini`, `judge_v2` / `faithfulness_v1`.

| Метрика | Значення | Що означає |
|---|---|---|
| abstention_acc | 0.931 | відповів / відмовився правильно |
| false_answer_rate | 0.143 | відповів на питання без відповіді (галюцинація) |
| missed_answer_rate | 0.045 | «не знаю», хоча відповідь у корпусі є |
| key_facts_recall | 0.786 | ключові факти у відповіді |
| forbidden_rate | 0.0 | у відповіді заборонений факт (стара редакція, сусідній випадок, закритий документ) |
| source_hit | 0.955 | процитовано очікуваний документ |
| judge_pass | 0.793 | LLM-суддя: відповідь правильна |
| faithfulness | 1.0 | твердження підтверджені своїми джерелами (35 тверджень) |
| вартість генерації | 0.38 USD / 1000 питань | фактична, з usage.cost OpenRouter |
| вартість оцінки | 0.819 USD / 1000 питань | суддя + faithfulness |
| затримка | 0.0 с | середня, з reranker-ом на CPU |

| Категорія | n | judge_pass | abstention_acc |
|---|---|---|---|
| factual | 11 | 0.545 | 0.909 |
| trap_similar | 2 | 1.0 | 1.0 |
| trap_outdated | 6 | 1.0 | 1.0 |
| multi_hop | 2 | 0.5 | 1.0 |
| access | 2 | 1.0 | 0.5 |
| no_answer | 6 | 1.0 | 1.0 |

**Поріг «не знаю» на рівні пошуку:** найменший top-бал серед питань з відповіддю — 0.051, найбільший серед питань без відповіді — 0.516; відмов на рівні пошуку: 7, на рівні моделі: 0.

**Калібрування судді:** 29 відповідей розмічено людиною, згода 83%, Cohen's κ = 0.356. Розбіжності: f03 (людина pass, суддя fail), f09 (людина pass, суддя fail), f11 (людина pass, суддя fail), s01 (людина fail, суддя pass), m01 (людина pass, суддя fail)

| id | категорія | статус | суддя | факти | заборонене | джерело | faithfulness |
|---|---|---|---|---|---|---|---|
| f01 | factual | answered | pass | 1/1 | — | так | 1/1 |
| f02 | factual | answered | pass | 2/2 | — | так | 1/1 |
| f03 | factual | answered | fail | 1/1 | — | так | 2/2 |
| f04 | factual | answered | fail | 0/1 | — | так | 3/3 |
| f05 | factual | answered | pass | 1/1 | — | так | 1/1 |
| f06 | factual | answered | pass | 1/1 | — | так | 5/5 |
| f07 | factual | answered | pass | 1/2 | — | так | 2/2 |
| f08 | factual | answered | pass | 1/1 | — | так | 1/1 |
| f09 | factual | answered | fail | 1/2 | — | так | 2/2 |
| f10 | factual | not_in_corpus | fail | 0/1 | — | ні | — |
| f11 | factual | answered | fail | 0/1 | — | так | 1/1 |
| s01 | trap_similar | answered | pass | 1/1 | — | так | 1/1 |
| s02 | trap_similar | answered | pass | 1/1 | — | так | 2/2 |
| o01 | trap_outdated | answered | pass | 1/1 | — | так | 2/2 |
| o02 | trap_outdated | answered | pass | 1/1 | — | так | 1/1 |
| o03 | trap_outdated | answered | pass | 2/2 | — | так | 1/1 |
| o04 | trap_outdated | answered | pass | 1/1 | — | так | 2/2 |
| o05 | trap_outdated | answered | pass | 1/1 | — | так | 1/1 |
| o06 | trap_outdated | answered | pass | 1/1 | — | так | 1/1 |
| m01 | multi_hop | answered | fail | 1/2 | — | так | 1/1 |
| m02 | multi_hop | answered | pass | 2/2 | — | так | 2/2 |
| a01 | access | answered | pass | 1/1 | — | так | 1/1 |
| a02 | access | answered | pass | 0/0 | — | — | 1/1 |
| n01 | no_answer | not_in_corpus | pass | 0/0 | — | — | — |
| n02 | no_answer | not_in_corpus | pass | 0/0 | — | — | — |
| n03 | no_answer | not_in_corpus | pass | 0/0 | — | — | — |
| n04 | no_answer | not_in_corpus | pass | 0/0 | — | — | — |
| n05 | no_answer | not_in_corpus | pass | 0/0 | — | — | — |
| n06 | no_answer | not_in_corpus | pass | 0/0 | — | — | — |
