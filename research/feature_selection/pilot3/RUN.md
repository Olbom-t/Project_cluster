# Воспроизведение

Из каталога research/feature_selection восстановить рабочие таблицы в отдельном каталоге и установить зависимости Python 3.12 из pilot2/requirements.txt. В эксперименте использовались NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0, Matplotlib 3.10.8 и XlsxWriter 3.2.9. Измерение максимального RSS в основном сценарии реализации использует Linux. Каждый процесс работает с одним полным файлом. В исходной копии уже сохранены все результаты. Для чистого повтора удобно использовать отдельный checkout и отдельный каталог исходных CSV.

```bash
python -m zipfile -e source_csv.zip raw
python audit.py --input raw --audit audit-out --working work-tables
cd pilot3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for dataset in altai rostov; do
  python study.py "$dataset" ../work-tables
  python diagnose.py objective "$dataset" ../work-tables
  python diagnose.py intensity "$dataset" ../work-tables
done
python limitations.py ../work-tables
python linkage_check.py ../work-tables
python transfer.py ../work-tables 01
python transfer.py ../work-tables 12
python run_holdout.py ../work-tables
python scales.py ../work-tables
python alternative.py ../work-tables
for dataset in 01 07 09 11; do python precision.py ../work-tables "$dataset"; done
python revision.py ../work-tables 01 02 03 04 05 06 07 08 09 10 11 12
python verify.py ../work-tables
python verify.py ../work-tables --revision
python profiles.py ../work-tables
python present.py
```

freeze.py сверяет зафиксированную версию правил и хеши исходной реализации. На уже сохранённой версии он использует исходный журнал фиксации. Воспроизводимый пересчёт в чистой копии создаёт его после готовности результатов двух пилотов и до расчётов на десяти других массивах. revision31/decision.json отдельно фиксирует переход с 20 на 80 повторов. Для сравнения времени рекомендуется запускать каждый файл в отдельном процессе, как при исходном расчёте. Дополнительная проверка готовой книги, ссылок и полноты таблиц выполняется командой python check_artifacts.py с openpyxl 3.1.5. PDF или средства визуализации для пересчёта показателей не требуются.

Файлы transfer/01 … transfer/12 содержат первичное сравнение. В revision31/transfer/01 … 12 лежат итоговые результаты по тем же массивам. Порядок соответствует inventory.csv. В labels.csv хранятся номера исходных строк и УИК, а в groups.csv — все группы исходного полного профиля, предварительного и итогового решения. В repeats.csv один ряд соответствует одному изменению голосов: доступны маска повторного выбора, совпадение долей, ARI фиксированного и заново выбранного состава. В summary.json указаны контрольные суммы рабочих таблиц, время и пиковая память. Числа TV в CSV и Excel даны в долях единицы, в Markdown-таблицах — в п. п. Рабочая книга содержит результаты проверки и исходные значения. График доступен в diagnostics.png.
