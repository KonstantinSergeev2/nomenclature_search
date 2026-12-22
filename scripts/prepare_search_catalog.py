"""Восстанавливает поисковый каталог из сверенной книги без изменения источников."""
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    review = ROOT / "review/catalog_with_sources_review.xlsx"
    catalog = pd.read_excel(review, sheet_name="Каталог", keep_default_na=False)
    if not catalog["ID записи"].is_unique or catalog.empty:
        raise ValueError("Проверьте номера записей в книге сверки.")

    # В записи 253 за вторым вариантом повторён запрос клиента.
    proposed = catalog["Вставлено разделителей"].eq(1)
    repeated = catalog["ID записи"].eq(253)
    apply = proposed & ~repeated
    cleaned = catalog["После очистки запятых"]
    catalog["Замены"] = cleaned.where(~apply, catalog["Предлагаемый текст"])
    catalog["Решение по разделителю"] = "Разделитель не предлагался"
    catalog.loc[apply, "Решение по разделителю"] = "Предложенный разделитель применён для поиска"
    catalog.loc[repeated, "Решение по разделителю"] = "Предложенный разделитель не применён"
    if catalog["Замены"].str.strip().eq("").any():
        raise ValueError("В каталоге есть пустые замены.")

    columns = ["ID записи", "Замены", "Исходный текст", "После очистки запятых",
               "Решение по разделителю", "Отметки для проверки",
               "Комментарий пользователя", "Число источников"]
    output = ROOT / "data/catalog_search_prepared.csv"
    if output.exists():
        saved = pd.read_csv(output, dtype=str, keep_default_na=False)
        if not saved.equals(catalog[columns].astype(str)):
            raise ValueError("Каталог отличается от книги сверки. Файл оставлен без изменений.")
    else:
        catalog[columns].to_csv(output, mode="x", index=False, encoding="utf-8-sig")
    print(f"Проверено записей: {len(catalog)}. Восстановлено разделителей: {apply.sum()}.")


if __name__ == "__main__":
    main()
