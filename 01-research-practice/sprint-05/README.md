# Sprint 5 — Main Experiment & Results

Основний експеримент за протоколом [Experimental_Protocol_v1.md](../sprint-03/Experimental_Protocol_v1.md) із повторним використанням пілоту Sprint 4 (`seed=42`) та виконанням `seed=123` і `seed=2026`.

## Артефакти
- `src/run_experiment.py` — скрипт запуску решти повторень, валідації повноти/унікальності, розрахунку `summary.csv`, `per_attack_eer.csv` і побудови графіків.
- `results/measurements.csv` — усі 9 рядків вимірювань (`3 моделі × 3 seed`).
- `results/summary.csv` — зведені `mean`, `std (ddof=1)`, `min`, `max`.
- `results/per_attack_eer.csv` — поатаковий `EER (%)` на `eval_unseen` (`A07`–`A19`).
- `results/rq1_quality.png`, `results/rq2_degradation.png`, `results/rq3_variability.png` — графіки результатів.
- `results/results_manifest.json` — версії ПЗ і SHA-256 контрольні суми всіх 9 чекпоінтів.
- `Experimental_Results_v1.md` — підсумковий звіт Sprint 5.

## Повторний запуск
```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe 01-research-practice\sprint-05\src\run_experiment.py
```
