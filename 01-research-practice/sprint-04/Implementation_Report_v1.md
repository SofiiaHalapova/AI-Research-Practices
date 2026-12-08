# Implementation Report v1.0

**AI Research Practices · Sprint 4 — Baseline Implementation & Reproducible Code**

## 1. Research Context

**Тема / автор:** Виявлення синтезованого мовлення та аудіо-діпфейків за допомогою методів глибокого навчання · Софія Халапова (науковий керівник: Фесенко Максим Анатолійович)  
**Посилання на Research Proposal та Experimental Protocol:** [Research_Proposal_v1.md](../sprint-02/Research_Proposal_v1.md), [Experimental_Protocol_v1.md](../sprint-03/Experimental_Protocol_v1.md)  
**H1′ та Research Questions:** Порівняння деградації якості (`ΔEER`, `ΔF1`) трьох архітектурних класів (`CQT-LCNN`, `AASIST-L`, `Wav2Vec 2.0 + Linear`) при переході від відомих (`seen`) до невідомих (`unseen`) генераторів синтезованого мовлення за уніфікованої передобробки; RQ1–RQ3.  
**Версія реалізації / дата:** `v1.0` / `2026-12-08`

## 2. Protocol → Implementation Map

| Вимога протоколу | Файл / функція | Перевірка | Статус |
|---|---|---|---|
| Дані та split | `src/dataset.py`: `parse_asvspoof2019_protocol`, `verify_no_speaker_overlap`, `get_seen_and_unseen_attacks` | `tests/test_smoke.py` (3/3 OK) | Реалізовано |
| Preprocessing / leakage | `src/dataset.py`: `pad_or_crop_1d`, `build_asvspoof_datasets` (`16 kHz`, `64 600` відліків) | `test_pad_or_crop_deterministic_and_immutable` | Реалізовано |
| Baseline та моделі | `src/models.py`: `CQTLCNN`, `AASISTL`, `Wav2Vec2Classifier`, `build_model` | Єдиний тензор входу `(B, 64600)` → `(B, 2)` | Реалізовано |
| Налаштування / валідація | `configs/pilot_config.json`, `src/pilot.py`: `run_pilot` | Рання зупинка лише за `dev EER`, `eval` ізольований | Реалізовано |
| Експериментальний вплив | `src/dataset.py`: виділення `eval_unseen` відносно `seen_attacks` | `test_protocol_parsing_and_unseen_separation` | Реалізовано |
| Відтворюваність | `requirements.txt`, `README.md`, `src/pilot.py` (`set_seed`, `manifest.json`) | Фіксовані `seed` і версії залежностей | Реалізовано |

## 3. Data & Preprocessing

**Походження, версія й умови використання даних:** `ASVspoof 2019 LA` (Edinburgh DataShare, DOI: `10.7488/ds/2555`, ліцензія `ODC-By`). Аудіофайли в Git не зберігаються.  
**Алгоритм поділу / seed / індекси:** Офіційний дикторно-незалежний поділ `ASVspoof 2019 LA`: `train` (навчання, 6 *seen*-генераторів), `dev` (валідація та базовий режим `seen`), `eval` (відфільтровано лише *unseen*-генератори).  
**Обробка ознак і протидія data leakage:** Уніфікована нарізка/padding до `64 600` відліків (`4 с` при `16 kHz`); у `dev` та `eval` застосовується детерміноване центрування (`deterministic=True`). Поріг для `macro-F1` визначається виключно на `dev`.

## 4. Model Configuration & Tuning

**Baseline Model / Reference Condition:** Baseline Model — `CQTLCNN`; Reference Condition — якість кожної окремої моделі на `dev` (`seen`).  
**Алгоритми, простір пошуку, критерій та CV:** `CQTLCNN`, `AASISTL`, `Wav2Vec2Classifier` (`facebook/wav2vec2-base` із замороженим feature extractor); оптимізатор `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), `batch_size=16`, `epochs=10`, критерій вибору чекпоінту — мінімум `dev EER`.  
**Найкращі знайдені конфігурації й спосіб фіксації моделей:** Конфігурація зафіксована у `configs/pilot_config.json`, чекпоінти зберігаються у `results/checkpoints/<model_name>_seed42.pt`.  
**Підтвердження, що Test Set не використовувався для tuning:** `eval_loader` викликається лише після завершення навчання та завантаження найкращого за `dev` чекпоінту.

## 5. Implementation Checks

| Тест | Очікуваний результат | Фактичний результат | Пройдено? |
|---|---|---|---|
| Незалежність split | Помилка при перетині дикторів між `train`/`dev`/`eval` | `test_speaker_overlap_raises` пройдено | Так |
| Виділення `unseen`-атак | Виключення `seen`-атак із `eval_unseen` | `test_protocol_parsing_and_unseen_separation` пройдено | Так |
| Відтворюваність та незмінність препроцесингу | Детермінований crop/pad без мутації входу | `test_pad_or_crop_deterministic_and_immutable` пройдено | Так |
| Навчання та пілотний інференс | Генерація `results/pilot_results.csv` та `manifest.json` | Успішно виконано `src/pilot.py` на RTX 5070 (`torch 2.14.1+cu130`) | Так |

## 6. Pilot Experiment Results

**Пілотна умова (фактори, інтенсивність, seed):** `seed = 42`, усі 3 моделі (`CQT-LCNN`, `AASIST-L`, `Wav2Vec 2.0 + Linear`), порівняння `seen` (`dev`) vs. `unseen` (`eval` unseen) на `ASVspoof 2019 LA`.  
**Чому саме ця умова обрана до запуску:** `seed=42` є першим фіксованим повторенням із запланованої матриці `Experimental_Protocol_v1.md`.

| Метод / модель | Q без впливу (`seen`) | Q у пілоті (`unseen`) | D / зміна якості | Відтворюваність |
|---|---|---|---|---|
| `CQT-LCNN` (Baseline) | `EER=0.47%`, `F1=0.9873`, `AUC=0.9998` | `EER=18.84%`, `F1=0.5176`, `AUC=0.8976` | `ΔEER=+18.37%`, `ΔF1=0.4697` | Чекпоінт `cqt_lcnn_seed42.pt`, повторно перевірено з `--resume` |
| `AASIST-L` | `EER=14.51%`, `F1=0.7301`, `AUC=0.9323` | `EER=14.53%`, `F1=0.6977`, `AUC=0.9301` | `ΔEER=+0.02%`, `ΔF1=0.0324` | Чекпоінт `aasist_l_seed42.pt`, повторно перевірено з `--resume` |
| `Wav2Vec 2.0 + Linear` | `EER=5.17%`, `F1=0.8894`, `AUC=0.9871` | `EER=6.47%`, `F1=0.8204`, `AUC=0.9834` | `ΔEER=+1.29%`, `ΔF1=0.0690` | Чекпоінт `wav2vec2_linear_seed42.pt`, `seed=42` |

**Чи було застосовано однаковий вплив до всіх методів:** Так — усі 3 моделі оцінювалися на ідентичному розбитті `dev` (24 844 записи) та `eval_unseen` (71 237 записів) і за однакового препроцесингу (`16 kHz`, `64 600` відліків).  
**Які технічні тести пройдено, які помилки знайдено:** Пройдено 3 smoke-тести (`tests/test_smoke.py`, `0.009s`), успішно виконано `src/pilot.py` на GPU (`NVIDIA GeForce RTX 5070 Laptop GPU`). Під час запуску виявлено та усунено технічну проблему з офлайн-завантаженням ядра активації у `transformers` (додано `use_kernels=False` у `Wav2Vec2Model.from_pretrained` та прапорець `--resume` у `src/pilot.py`).  
**Чому ці вимірювання не є доказом H1′:** Один `seed=42` не дає оцінки розкиду результатів (`RQ3`) і є технічною перевіркою працездатності всього експериментального ланцюжка.  
**Правило перенесення коректних пілотних вимірювань до Sprint 5 без подвійного підрахунку:** Результати з `results/pilot_results.csv` (`seed=42`) переносяться в таблицю Sprint 5 як перше з трьох запланованих повторень, без повторного додавання.

## 7. Reproducibility & Artifacts

**Структура файлів:** `configs/pilot_config.json`, `src/dataset.py`, `src/models.py`, `src/metrics.py`, `src/pilot.py`, `src/download_data.py`, `tests/test_smoke.py`, `results/pilot_results.csv`, `results/manifest.json`, `requirements.txt`, `README.md`.  
**Версії Python, бібліотек та середовища:** Python `3.14.3`, `torch 2.14.1+cu130`, GPU `NVIDIA GeForce RTX 5070 Laptop GPU`; повний знімок параметрів зафіксовано в `results/manifest.json`.  
**Конфігурації, seed, saved models / checkpoints:** `configs/pilot_config.json`, `pilot_seed=42`, чекпоінти в `results/checkpoints/` (ігноруються в `.gitignore` через `*.pt`).  
**Команди й порядок повторного запуску:**
```bash
pip install -r requirements.txt
python -m unittest tests/test_smoke.py -v
python src/pilot.py --config configs/pilot_config.json
```
**Обмеження щодо публікації даних або моделей:** Аудіофайли `ASVspoof 2019 LA` та ваги `.pt` не публікуються в GitHub; у звітах наводиться DOI `10.7488/ds/2555`.

## 8. Deviations from Experimental Protocol

**Розбіжності, причини та вплив на майбутні вимірювання:** Розбіжностей зі змістом протоколу немає; додано `use_kernels=False` для коректної офлайн-роботи `Wav2Vec 2.0` та `--resume` у `src/pilot.py`, що не впливає на обчислення моделей.  
**Погодження з керівником / рішення:** Переходимо до виконання повної матриці повторень (`seeds = [123, 2026]`) у Sprint 5.

## 9. Readiness for Sprint 5

- [x] Основні вимоги протоколу реалізовано в коді.
- [x] Smoke-тести перевіряють коректність поділу даних та препроцесингу.
- [x] Конфігурації зафіксовано в `configs/pilot_config.json`.
- [x] Пілотне вимірювання Q та D виконано на `ASVspoof 2019 LA`, результат збережено в `results/pilot_results.csv`.
- [x] Відхилень від протоколу немає.
- [x] Не сформульовано передчасних висновків щодо H1′.

**Статус / відкриті питання для керівника:** `READY FOR EXPERIMENT` — реалізацію перевірено на реальному датасеті, пілот для `seed=42` виконано, артефакти збережено.
