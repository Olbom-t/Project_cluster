# Запуск исследовательского ядра

Команды выполняются из research/feature_selection/v8 в репозитории. Соседние v7/v6/v5, pilot1 и v4 являются зависимостями. Установить Python 3.12 и зависимости в виртуальное окружение. Для Windows 11 используется тот же CLI. Исследовательский бенчмарк panel_study.py использует Linux resource; проверочное ядро validate.py от него независимо. Подтверждённый запуск выполнен на Linux.

```sh
python -m pip install -r requirements.txt
python test_core.py
python validate.py manifest.example.json output
```

В рабочей копии манифеста заменить пример спецификациями реальных файлов. Путь к CSV считается относительно манифеста. Переменные OPENBLAS_NUM_THREADS и OMP_NUM_THREADS установить в 1, каталог NUMBA_CACHE_DIR должен быть доступен для записи. Проверочная восьмёрка запускается только после согласования, командой `python validate.py approved.json validation-01 --confirm-eight`. Выходной каталог должен быть новым. Успешные файлы публикуются по одному, сводка и ошибки сохраняются в batch.json. Повторять серию в отдельный каталог, связывая с первым запуском. В Excel/CSV выгружаются метки, типы, признаки, скрининг, выполненные проверки, исключения и все внешние повторы. При раннем отказе кандидата журнал gates содержит только контроль. JSON хранит итоги и причину технического сбоя. Строковые идентификаторы следует импортировать в Excel как текст.

Для повторения аудита архивные CSV готовятся историческим audit.py по [инструкции 7.0](../v7/RUN.md). Далее передать каталог проверенных whole_tables. Синтетика создаётся из семян в памяти. Код никогда не ищет новые выборы по файловой системе.

```sh
python audit.py "$tables"
python real_features.py "$tables"
python primary.py "$tables"
python real_outer.py "$tables" 09 10 12 05 07 01 02 03 04 06 08 11
python concentration.py "$tables"
python continuity.py "$tables"
python synthetic.py
python probes.py
python split_diagnostic.py
python depth.py
python legacy_synth.py
for key in 09 10 12 05 07; do
  for mode in A B C; do python panel_study.py "$tables" "$key" "$mode"; done
done
for key in 09 10; do
  for mode in A B C; do python panel_study.py "$tables" "$key" "$mode" extended; done
done
python dev_manifest.py "$tables" 11 dev11.json
python validate.py dev11.json results/replay11
python publish.py
```

Перед повторением в свежей копии перенести опубликованный каталог results/replay11 в каталог сравнения; старые данные не перезаписываются CLI. Опыты публикуют CSV с полными числами; время, метаданные рабочей станции и служебные поля Excel могут отличаться. Контрольные суммы снимка указаны в SHA256SUMS.

Для проверки самой поставки запустите `python verify_release.py`. На Linux командой `sha256sum -c CODE.sha256` проверяются ядро и его архивные зависимости, а `sha256sum -c SHA256SUMS` — все материалы 8.0-RC. Версия исполняемого кандидата и протокола — `dbf7252`. В компактном архиве вместе с v8 поставляются исходные 12 CSV внутри source_csv.zip, исторический аудит, используемые исходники, настройки и таблицы соперников для этого этапа.
