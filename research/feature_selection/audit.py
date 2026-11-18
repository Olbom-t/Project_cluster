"""Проверка двух известных схем приложений. Запуск описан в TASK.md."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from statistics import median

REGIONS = {
    'Алтайский край', 'Краснодарский край', 'Москва', 'Московская область',
    'Орловская область', 'Ростовская область',
}
ALIASES = {'город Москва': 'Москва', 'Красндарский край': 'Краснодарский край'}
MOSCOW_2021_HASH = '9969a66576c9107249176c46ccf50bf24e141cc168173c82d7e15cf2b75daa1f'


# Previously audited records of remote voting in this exact source snapshot.
ROSTOV_DUMA_HASH = 'f363089942299dcc18152caeab5374e80cca3786ae2ebd91010273ca5d594518'
ROSTOV_DUMA_REMOTE_LINES = {61, 544, 671, 1078, 1405, 1868, 2275}


def write_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit(path, region, election):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding='cp1251', newline='') as src:
        reader = csv.reader(src, delimiter=';')
        headers = next(reader)
        records = list(reader)
    start = headers.index('uik') + 1
    options = 14 if election == 'дума' else 4
    option_start = start + 12
    names = headers[option_start:option_start + options]
    if (len(headers) != option_start + options * (1 if election == 'дума' else 2)
            or len(set(names)) != options
            or 'действительных избирательных' not in headers[start + 9]
            or 'недействительных' not in headers[start + 8]):
        raise ValueError(f'{path.name}: неизвестная схема')
    if region == 'Москва' and election == 'дума' and digest != MOSCOW_2021_HASH:
        raise ValueError('Проверьте принадлежность московского файла к кампании 2021 года')
    result, excluded, valid_counts = [], [], []
    seen_uik = set()
    reasons = Counter()
    with_zero = 0
    max_pct_error = 0.0
    percent_failures = 0
    for line, row in enumerate(records, 2):
        if len(row) != len(headers):
            raise ValueError(f'{path.name}:{line}: число полей')
        counts = list(map(int, row[start:option_start]))
        votes = list(map(int, row[option_start:option_start + options]))
        invalid, valid = counts[8:10]
        ballots = invalid + valid
        if min(counts + votes) < 0 or sum(votes) != valid or sum(counts[6:8]) != ballots:
            raise ValueError(f'{path.name}:{line}: контроль счётчиков')
        uik = row[start-1].strip()
        oik = row[headers.index('oik')].strip() if 'oik' in headers else ''
        if election == 'президент':
            for cell, count in zip(row[-options:], votes, strict=True):
                if ballots:
                    diff = abs(float(cell.replace(',', '.')) - 100 * count / ballots)
                    max_pct_error = max(max_pct_error, diff)
                elif cell == '#ДЕЛ/0!':
                    percent_failures += 1
        ids = dict(source_line=line, uik=uik)
        cause = []
        if not valid:
            cause.append('zero_valid')
        if digest == ROSTOV_DUMA_HASH and line in ROSTOV_DUMA_REMOTE_LINES:
            cause.append('deg_verified_record')
        if digest == MOSCOW_2021_HASH and uik in MOSCOW_DEG:
            cause.append('deg_mgik_158_1')
        if cause:
            reasons.update(cause)
            excluded.append(dict(source=path.name, oik=oik, **ids, valid=valid, invalid=invalid,
                                 vote_sum=sum(votes), reason='+'.join(cause)))
            continue
        if not uik:
            raise ValueError(f'{path.name}:{line}: пустой идентификатор')
        if uik in seen_uik:
            raise ValueError(f'{path.name}:{line}: повтор номера УИК')
        seen_uik.add(uik)
        valid_counts.append(valid)
        with_zero += 0 in votes
        result.append(dict(**ids, valid=valid,
                           **{f'votes | {h}': c for h, c in zip(names, votes)},
                           **{f'share | {h}': c / valid for h, c in zip(names, votes)}))
    summary = dict(region=region, election=election, source=path.name, sha256=digest,
                   rows=len(records), columns=len(headers), parts=options,
                   zero_valid=reasons['zero_valid'], deg_verified_record=reasons['deg_verified_record'],
                   deg_moscow_2021=reasons['deg_mgik_158_1'], kept=len(result),
                   kept_with_zero_part=with_zero,
                   valid_min=min(valid_counts), valid_median=median(valid_counts),
                   valid_max=max(valid_counts), percent_error_cells=percent_failures,
                   max_abs_pct_rounding_pp=max_pct_error if election=='президент' else '')
    return summary, excluded, result


# Решение МГИК 158/1 применяется только к конкретным выборам и региону.
MOSCOW_DEG = {f'УИК №{i}' for i in range(5001, 5016)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('input', 'audit', 'working'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    src, out, work = (p.resolve() for p in (args.input, args.audit, args.working))
    if src == work or out == work or work.is_relative_to(src) or out.is_relative_to(src):
        parser.error('Разместите журнал и рабочие таблицы раздельно, вне каталога входных CSV.')
    files = {}
    for p in src.rglob('*.csv'):
        region, _, election = p.stem.rpartition('_')
        key = (ALIASES.get(region, region), election)
        if key[0] in REGIONS and election in ('дума', 'президент'):
            if key in files:
                raise ValueError(f'Два входных файла: {key}')
            files[key] = p
    if len(files) != 2 * len(REGIONS):
        parser.error('Ожидаются 12 приложенных CSV в каталоге входных данных.')
    summaries, excluded = [], []
    for (region, election), p in sorted(files.items()):
        summary, exceptions, working = audit(p, region, election)
        summaries.append(summary)
        excluded.extend(exceptions)
        work.mkdir(parents=True, exist_ok=True)
        write_rows(work / p.name, working)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / 'inventory.csv', summaries)
    write_rows(out / 'exclusions.csv', excluded)


if __name__ == '__main__':
    main()
