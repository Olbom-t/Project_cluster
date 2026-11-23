# Запуск версии 7.0 и состав результатов

Метод и численный протокол зафиксированы до первого эксперимента на девяти массивах в коммите `cb648de`. Все команды ниже выполняются из research/feature_selection/v7 в отдельной копии Project_cluster. Подготовленные файлы, исходные счётчики и предыдущие версии читаются без изменений. Исследовательская серия имеет фиксированный порядок строк и требует точного совпадения SHA-256 рабочих таблиц со снимками v4. Переименование, сортировка и импорт новых файлов относятся к будущему продуктовому адаптеру.

## Среда и данные

Проверенная конфигурация — Python 3.12.14 на Linux. Численное ядро использует NumPy, SciPy и компилируемые Numba циклы для обновления медоидов и таблиц пересечений. Версии зависимостей зафиксированы в requirements.txt. На чистом окружении установить их через `python -m pip install -r requirements.txt`. Времена зависят в том числе от первого запуска компилятора. В Windows каталог кэша Numba должен быть доступен для записи. Испытание на Windows 11 остаётся частью продуктовой приёмки.

Если исходные данные ещё не подготовлены, выполнить прежний аудит, сохранив имена, порядок записей и кодировку. Для уже подготовленных данных можно сразу указать путь к каталогу в переменной study_tables.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
study_work=$(mktemp -d)
export NUMBA_CACHE_DIR="$study_work/numba" MPLCONFIGDIR="$study_work/matplotlib"
study_tables="$study_work/tables"
python -m zipfile -e ../source_csv.zip "$study_work/source"
python ../audit.py --input "$study_work/source" --audit "$study_work/audit" --working "$study_tables"
```

## Повтор полной серии

Стадии prepare, fixed и nested разделены. Первые две строки следующего блока проверяют вход и фиксируют кандидатов. Варианты отдельно выбираются для каждого массива по одному правилу. Явный список кодов показывает, какие данные относятся к разработке и какие к переносу. Команды перезаписывают только результаты этой версии в рабочей копии. Выполнение на одном-двух массивах одновременно ограничивает пиковую память.

```bash
study_ids="01 11 12 02 03 04 05 06 07 08 09 10"
python baseline.py "$study_tables" $study_ids
python experiment.py "$study_tables" prepare $study_ids
python experiment.py "$study_tables" fixed $study_ids
python experiment.py "$study_tables" nested $study_ids
python feature_audit.py "$study_tables" $study_ids
python modes_check.py "$study_tables" $study_ids
python rostov.py "$study_tables"
python bench.py "$study_tables" 07
python bench.py "$study_tables" 10
python deliver.py "$study_tables"
python evidence.py "$study_tables" $study_ids
python evidence.py summarize
python deliver.py "$study_tables"
python publish.py
python figure.py
python test_method.py
python verify.py "$study_tables"
python verify.py "$study_tables" --replay 09
```

Для продолжения прерванной вычислительной серии run_batch.py выполняет недостающие основные стадии для переданных кодов. Для полного чистого повтора пользоваться явными командами выше. Файл frozen.sha256 относится к опубликованному снимку, включая фактически измеренное время. Численные результаты проверяются отдельно от времени и метаданных Excel.

## Основные файлы

|Материал|Содержание|
|---|---|
|[REPORT.md](REPORT.md), [FROZEN_RULE.md](FROZEN_RULE.md), [METHOD.md](METHOD.md)|Выводы, заранее зафиксированное правило, определения и допуски|
|[RESULTS.md](RESULTS.md), [SUMMARY.csv](SUMMARY.csv), [TABLES.xlsx](TABLES.xlsx)|Сводка всех 12 массивов, две модели, два способа проверки устойчивости, версии 5.0 и 4.0|
|[FEATURES.md](FEATURES.md), [REDUCTIONS.md](REDUCTIONS.md)|Решение для каждой доли, основания, контрольные сравнения и три режима детализации|
|results/XX/primary.csv и primary_groups.csv|Ровно одна основная метка каждого УИК и одна строка на выбранную группу. Номера локальны для массива; исходные доли p1…pd идут в порядке бюллетеня|
|results/XX/grid.csv, lock.json и screen.csv|Все исследованные конфигурации, результаты двух половин настроечных повторов, зафиксированные соперники и их скрининг|
|results/XX/hold_summary.csv и all_summary.csv|Сравнения fixed/adaptive с полным профилем, практические ограничения и скорректированные нижние границы эффектов|
|results/XX/nested_СОСТАВ.csv, nested_groups_СОСТАВ.csv, nested_points_СОСТАВ.csv|Выбор на каждой внешней реализации, ARI при тех же шумах с фиксированным k, групповой и индивидуальный Jaccard|
|results/XX/feature_audit.csv, features.csv, decisions.csv|Все одиночные удаления и пары, проверка вне обучения, основания выбора на уровне признака и состава|
|results/12/resolution_by_sample.csv и size_diagnostic.csv|Отдельный опыт по расхождению настроечной, контрольной и полной президентской таблиц|
|results/XX/v5.json и v5_grid/|Источник исторической или перенесённой настройки полного профиля 5.0. В девяти случаях сохранены и исходные поисковые таблицы её метода|

В CSV и Excel TV записана от 0 до 1. В текстовых сравнительных таблицах она переведена в процентные пункты. Вывод о нестабильности касается модельного повторения, не достоверности официальных результатов.

Дополнительная серия evidence.py воспроизводит разработческую проверку статуса 7.1 с отдельным потоком случайных чисел. Второй вызов deliver.py добавляет её итог в Excel. [Правило 7.1](development_7_1/RULE.md) · [Статусы всех массивов](development_7_1/STATUS.csv) · [График внешних повторов](retuning.png)
