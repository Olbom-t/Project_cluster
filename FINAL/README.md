# Итоговая методика Project_cluster

[Математическое описание](FINAL_METHOD.md) · [Результаты по 24 массивам](FINAL_RESULTS.xlsx) · [История решений](RESEARCH_HISTORY.md)

## Где находится код

| Назначение | Реализация |
|---|---|
| Президентская ветвь | [Контроль 12.0-D](../research/feature_selection/v12/structure12.py), [интерфейс a18d560b](../research/feature_selection/dimensional_selection/selection_api.py), [номинация](../research/feature_selection/dimensional_selection/dimension_fit.py), [ранжирование](../research/feature_selection/dimensional_selection/recommend.py) |
| Думская ветвь | [Дерево](../research/feature_selection/hellinger_selection/noise_tree.py), [адаптация a18](../research/feature_selection/hellinger_selection/experiment.py), [Hellinger_all](../research/feature_selection/hellinger_all/README.md) |
| G3 | [Оси, кодирование и восстановление](../research/feature_selection/local_coordinates/model.py), [словарь и декодер](../research/feature_selection/local_coordinates/codec.py) |
| X3 и проверка G3 | [Coordinates_final](../research/feature_selection/coordinates_final/README.md), [режимы проверки](../research/feature_selection/coordinates_final/check.py), [общая функция cv](../research/feature_selection/local_coordinates/audit.py) |

В режиме X все строки региона имеют один общий индекс при обучении координат. В G3 используются отдельные параметры макрогрупп. Состояния FIX, REFIT и CV разграничены в §9 методики. Входные блоки в заключительной проверке закреплены.

Сохранённые результаты доступны без переобучения. Для проверки целостности исходников из корня репозитория выполните `sha256sum -c FINAL/CODE.sha256`. Список охватывает исходники Python основных модулей и их непосредственных исследовательских зависимостей. Команды воспроизведения отдельных серий приведены в соответствующих каталогах. Их запуск может перезаписать результаты, поэтому для пересчёта используйте отдельную рабочую копию.
