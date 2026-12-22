from collections import defaultdict
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from search_catalog_items import PipeSearch, SIZE, normalize


def normalize_sizes(text):
    def replace(match):
        return "x".join(v.replace(",", ".") for v in match.groups())
    return SIZE.sub(replace, normalize(text))


def references(catalog):
    names = dict(zip(catalog["ID записи"], catalog["Замены"]))
    sources = pd.read_excel(ROOT / "review/catalog_with_sources_review.xlsx",
                            sheet_name="Источники", dtype=str, keep_default_na=False)
    answers = defaultdict(set)
    for query, record_id in zip(sources["Исходный запрос"], sources["ID записи"]):
        answers[normalize(query)].add(names[record_id])
    return answers


def evaluate(engine, queries, answers):
    rows = []
    for query in queries:
        expected = answers[normalize(query)]
        if not expected:
            raise ValueError(f"Нет исторической замены для {query}")
        start = perf_counter()
        results, notice = engine.search(query)
        seconds = perf_counter() - start
        found = [result["name"] for result in results]
        hits = len(expected.intersection(found))
        normalized = set(map(normalize_sizes, expected)).intersection(map(normalize_sizes, found))
        rows.append({
            "Запрос": query, "Исторические замены": "\n\n".join(sorted(expected)),
            "Попадание": int(hits > 0), "С нормализацией": int(bool(normalized)),
            "Совпавших позиций": hits, "Выдано": len(found), "Секунды": round(seconds, 6),
            **{f"Вариант {i}": name for i, name in enumerate(found, 1)},
            "Примечание": notice,
        })
    return pd.DataFrame(rows)


def main():
    data = ROOT / "data"
    train = pd.read_csv(data / "finetuning_pairs.csv")["Полное наименование МТР"]
    train = train[~train.map(normalize).duplicated()]
    test = pd.read_csv(data / "test_queries_150.csv", keep_default_na=False,
                       skip_blank_lines=False)["Запрос"].str.strip()
    keys = set(test.map(normalize))
    if len(test) != 150 or len(keys) != 150 or "" in keys:
        raise ValueError("Нужно 150 разных непустых запросов.")
    if keys.intersection(train.map(normalize)):
        raise ValueError("В выборку попали запросы из пар дообучения.")

    engine = PipeSearch()
    answers = references(engine.catalog)
    folder = ROOT / "results" / datetime.now().strftime("search_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    summary = [f"Позиций каталога: {len(engine.names)}. Поиск на CPU после загрузки модели."]
    for name, queries, filename in [("Дообучение", train, "training.csv"),
                                    ("Проверка", test, "test.csv")]:
        frame = evaluate(engine, queries, answers)
        frame.to_csv(folder / filename, index=False, encoding="utf-8-sig")
        count = len(frame)
        same = frame["Совпавших позиций"].sum()
        total = frame["Выдано"].sum()
        summary.extend([
            f"\n{name}, запросов: {count}",
            f"Hit Rate@3: {frame['Попадание'].sum()}/{count} ({frame['Попадание'].mean():.2%})",
            f"С нормализацией: {frame['С нормализацией'].sum()}/{count} ({frame['С нормализацией'].mean():.2%})",
            f"Совпало с историческими заменами среди выданных позиций: {same}/{total}",
            f"Без ответа: {(frame['Выдано'] == 0).sum()}",
            f"Время поиска, с. Среднее {frame['Секунды'].mean():.4f}, максимум {frame['Секунды'].max():.4f}",
        ])
    summary.append("\nСравниваются полные записи каталога. Техническую пригодность оценивает специалист.")
    report = "\n".join(summary)
    (folder / "summary.txt").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"Отчёты: {folder}")


if __name__ == "__main__":
    main()
