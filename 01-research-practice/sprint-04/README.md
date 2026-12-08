# Sprint 4 — Reproducible Baseline v1.0

Реалізація експериментального протоколу ([Experimental_Protocol_v1.md](../sprint-03/Experimental_Protocol_v1.md)) для теми **«Виявлення синтезованого мовлення та аудіо-діпфейків за допомогою методів глибокого навчання»**.

## Структура
- `configs/pilot_config.json` — єдина конфігурація датасету, препроцесингу, гіперпараметрів і `seed`.
- `src/dataset.py` — парсинг протоколів `ASVspoof 2019 LA`, контроль відсутності перетину дикторів, фільтрація `unseen`-атак і фіксована нарізка/pad (`16 kHz`, `64 600` відліків).
- `src/models.py` — `CQTLCNN` (Baseline), `AASISTL` (raw waveform), `Wav2Vec2Classifier` (`Wav2Vec 2.0 + Linear`).
- `src/metrics.py` — `EER`, `macro-F1` (поріг фіксується за `dev`), `ROC-AUC`, $\Delta\text{EER}$, $\Delta\text{F1}$.
- `src/pilot.py` — пілотний прогін для `seed=42` зі збереженням чекпоінтів, `results/pilot_results.csv` і `results/manifest.json`.
- `tests/test_smoke.py` — smoke-тести парсингу протоколу, перевірки витоку дикторів і детермінізму препроцесингу.

## Запуск
1. Встановити залежності (рекомендовано в Google Colab із GPU або локальному оточенні з CUDA):
   ```bash
   pip install -r requirements.txt
   ```
2. Завантажити `ASVspoof 2019 LA` (DOI: `10.7488/ds/2555`) у `data/LA/` (не комітити аудіофайли в Git).
3. Перевірити smoke-тести:
   ```bash
   python -m unittest tests/test_smoke.py -v
   ```
4. Запустити пілотний експеримент (`seed=42`):
   ```bash
   python src/pilot.py --config configs/pilot_config.json
   ```
