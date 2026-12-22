"""Повторяет отбор исходных пар дообучения из двух книг Excel."""
from pathlib import Path
import random
import re
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from search_catalog_items import find_dimensions, find_pipe_type, find_strength_class, normalize

DATA = ROOT / "data"
QUERY = "Полное наименование МТР"
ANSWER = "Замены"


def training_example(query, answer):
    """Для дообучения отбираем простые пары с одним совпадающим размером."""
    if "\n" in answer or re.search(r"\s+или\s+", answer, re.I):
        return False
    if len(re.findall(r"труб[аы]", answer, re.I)) != 1:
        return False
    sizes = find_dimensions(query)
    if len(sizes) != 1 or sizes != find_dimensions(answer):
        return False
    for extract in (find_pipe_type, find_strength_class):
        left, right = extract(query), extract(answer)
        if len(left) == len(right) == 1 and left != right:
            return False
    return True


def main():
    sheets = {}
    for year in (2022, 2023):
        file = f"{year}год_НГП.xlsx"
        for sheet in ("НГП", "ОБС, НКТ"):
            sheets[file, sheet] = pd.read_excel(DATA / file, sheet_name=sheet,
                                                usecols=[QUERY, ANSWER])[[QUERY, ANSWER]]

    # Номера строк в Excel начинаются с 1, первая строка содержит заголовки.
    manual = pd.read_csv(DATA / "test_rows.csv")
    excluded = {normalize(sheets[file, sheet].at[row - 2, QUERY])
                for file, sheet, row in manual.itertuples(index=False, name=None)}
    pairs = pd.concat(sheets.values(), ignore_index=True).dropna().astype(str)
    for column in (QUERY, ANSWER):
        pairs[column] = pairs[column].str.strip()
    pairs = pairs[(pairs[QUERY] != "") & (pairs[ANSWER] != "")]
    pairs = pairs[~pairs.map(normalize).duplicated()]
    keys = pairs[QUERY].map(normalize)
    groups = sorted(set(keys) - excluded)
    random.Random(42).shuffle(groups)
    validation = set(groups[:round(len(groups) * 0.2)])
    train = pairs[~keys.isin(validation | excluded)]
    valid = pairs[keys.isin(validation)]
    selected = train[[training_example(q, a) for q, a in train.itertuples(index=False, name=None)]]

    for filename, frame in [("train.csv", train), ("validation.csv", valid),
                            ("finetuning_pairs.csv", selected)]:
        path = DATA / filename
        if path.exists():
            saved = pd.read_csv(path, dtype=str, keep_default_na=False)
            if not saved.equals(frame.reset_index(drop=True)):
                raise ValueError(f"{filename} отличается от расчёта. Файл не перезаписан.")
        else:
            frame.to_csv(path, mode="x", index=False, encoding="utf-8-sig")
        print(f"{filename} — {len(frame)} пар")


if __name__ == "__main__":
    main()
