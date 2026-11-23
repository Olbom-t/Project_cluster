# Запуск исследовательского этапа

Каталог v6 добавлен рядом с неизменённой версией 5.0. Требуется репозиторий Project_cluster с pilot1, v4, v5, исходным архивом и таблицами 5.0. Зависимости численного ядра указаны в requirements-pilot.txt репозитория. Для книги и рисунка нужны также openpyxl, XlsxWriter и Matplotlib. Проверенная среда — Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0. Проверка Windows 11 и продуктовая оболочка относятся к последующей стадии.

## Откуда берутся данные

Из каталога research/feature_selection/v6 в отдельной рабочей копии выполнить команды ниже. Если подготовленные и проверенные рабочие таблицы уже есть, указать их каталог в study_tables и пропустить распаковку и подготовку. Аудит CSV разбирает входной архив целиком по прежним правилам. В экспериментах v6 читаются только коды 01, 11 и 12, то есть Алтайский край (Дума), Ростовская область (Дума) и Ростовская область (президент). Суммы счётчиков и идентификаторы УИК контролируются, исходные CSV остаются входными файлами.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
study_work=$(mktemp -d)
export MPLCONFIGDIR="$study_work/matplotlib"
study_tables="$study_work/tables"
python -m zipfile -e ../source_csv.zip "$study_work/source"
python ../audit.py --input "$study_work/source" --audit "$study_work/audit" --working "$study_tables"
python ../v5/check.py "$study_tables"
```

## Пересчёт

В репозитории уже есть результаты. Для автономного повторения запускать в отдельной копии: программы обновляют собственные CSV, JSON и книгу v6. Подготовка, поиск и проверка отделены; lock.py выполняется до validation.py. Аналитические таблицы считаются по сохранённым значениям с 11 значащими цифрами. Время подгонки и метаданные книги могут изменяться.

```bash
python audit.py "$study_tables"
python legacy_audit.py
python grid.py "$study_tables"
python lock.py "$study_tables"
python features.py "$study_tables"
python isolate.py "$study_tables"
python interactions.py "$study_tables"
python validation.py "$study_tables"
python benchmark.py "$study_tables"
python multistart.py "$study_tables"
python reselect.py "$study_tables"
python precision.py "$study_tables"
python anchors.py "$study_tables"
python assemble.py "$study_tables"
python tables_text.py
python check.py "$study_tables"
```

Математические тесты отдельно проверяют поправку к ближайшим группам для одиночек, согласованность Jaccard с прямым перебором, разрез иерархии при равных высотах, сохранение массы в обеих моделях, обработку чистого профиля и формулу потери TV. Интеграционная проверка сопоставляет первичные метки, фактические расстояния, размеры групп, сохранённые ARI и книгу со всеми тремя массивами. В отдельном чистом каталоге повторный запуск обеих подтверждающих серий версии 6 на ростовском президентском массиве в точности воспроизвёл численные сводки, группы, все значения ARI и индивидуальные назначения. Из сравнения исключено время исполнения. Команда `sha256sum -c frozen.sha256` сверяет опубликованный снимок до пересчёта.

## Навигация

|Материал|Содержание|
|---|---|
|[REPORT.md](REPORT.md), [METHOD.md](METHOD.md), [DECISIONS.md](DECISIONS.md)|Выводы, формальные определения, параметры и журнал методологических изменений|
|[FEATURES.md](FEATURES.md), [COMPARISONS.md](COMPARISONS.md), [TABLES.xlsx](TABLES.xlsx)|Все признаки, сравнения в двух разных режимах, профили крупнейших типов, сводная книга|
|[PRIMARY.csv](PRIMARY.csv), results/{01,11,12}/decision.json и primary.csv|Сводное решение исследовательского правила, одна метка на каждый УИК, две оценки слабости, доли и относительная нетипичность|
|results/*/primary_groups.csv|Медоид, размеры, исходная TV и воспроизводимость каждой основной группы. Метки локальны для массива|
|results/*/v5_replay.csv, v5_resolution_audit.csv, v5_margin_audit.csv|Аудит прежних значений, порогов и допусков|
|results/*/feature_folds.csv, prediction.csv, features.csv, isolated_draws.csv, interactions.csv|Вклад каждой доли в двух алгоритмах, изменения при абляции и фиксации баланса, взаимодействия|
|results/*/moments.csv, equal_variance.csv|Аналитическая и эмпирическая ковариация, сравнение при согласованной амплитуде|
|results/*/stageA.json, expanded_grid.csv, thresholds.csv|Составы и параметры, зафиксированные до контрольных реализаций, сетки и чувствительность|
|results/*/hold_summary.csv и all_summary.csv|Все варианты в режимах fixed и adaptive. Полные распределения ARI в *_repeats.csv, индивидуальная и групповая устойчивость в *_points.csv и *_groups.csv|
|results/*/precision.csv, reselect.csv, anchor_lock.json, anchors.csv, same_seed_v5.csv|Неопределённость выбора k, отдельный контрольный прогон и парное сравнение с исторической детализацией|
|results/01/altai_front.csv, altai_whole_grid.csv, multistart.csv, [рисунок](altai.png)|Фронт решений, все 30 конфигураций на полном Алтае и проверка нескольких начальных медоидов|

В книге геометрические значения даны в долях; для процентных пунктов умножить на 100. Один исторический и один новый прогон ARI могут отличаться из-за числа и состава случайных реализаций. Сравнивать алгоритмы напрямую следует внутри общей серии. Процедура выдаёт основную метку и при обнаруженном компромиссе. В исследованиях особой близости сохраняется отдельная разметка v4.
