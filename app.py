from html import escape

import streamlit as st

from search_catalog_items import CATALOG, DEMO_CATALOG, PipeSearch


@st.cache_resource(show_spinner="Готовим каталог для поиска…")
def load_search(catalog_path):
    return PipeSearch(catalog_path)


def results_table(results):
    """Показывает наименование целиком, включая условия из нескольких строк."""
    rows = []
    for result in results:
        matches = result["matches"]
        total = result["total"]
        score = f"{len(matches) / total:.0%} ({len(matches)} из {total})" if total else "Нет данных"
        notes = []
        if matches:
            notes.append("<b>Совпало</b><br>" + "<br>".join(map(escape, matches)))
        if result["warnings"]:
            issues = "<br>".join(map(escape, result["warnings"]))
            notes.append(f'<div style="color:#884210"><b>Проверить</b><br>{issues}</div>')
        if not notes:
            notes.append("Подобрано по смыслу запроса. Характеристики не распознаны.")
        rows.append(f"""
            <tr>
                <td style="white-space:pre-wrap">{escape(result['name'])}</td>
                <td>{result['similarity']:.3f}</td>
                <td>{score}</td>
                <td>{'<br>'.join(notes)}</td>
            </tr>""")
    st.html(f"""
        <style>
        .pipes {{width:100%; border-collapse:collapse; font-size:0.95rem}}
        .pipes th, .pipes td {{padding:12px; text-align:left; vertical-align:top;
                              border:1px solid #cde2da; overflow-wrap:anywhere}}
        .pipes th {{background:#e7f5ee}}
        </style>
        <div style="overflow-x:auto">
        <table class="pipes" style="min-width:700px">
        <thead><tr><th style="width:42%">Наименование МТР</th><th>Сходство</th>
        <th>Совпадение признаков</th><th style="width:32%">Обоснование</th></tr></thead>
        <tbody>{''.join(rows)}</tbody></table></div>""")


def main():
    st.set_page_config(page_title="Поиск труб", layout="wide")
    st.title("Поиск и сопоставление труб")
    catalog_path = CATALOG if CATALOG.is_file() else DEMO_CATALOG
    try:
        search = load_search(catalog_path)
    except (OSError, ValueError) as error:
        st.error(f"Не удалось открыть каталог или модель. {error}")
        return

    if catalog_path == DEMO_CATALOG:
        st.caption("Демонстрационный каталог с учебными примерами.")

    with st.form("search"):
        query = st.text_area("Запрос клиента", placeholder="Труба электросварная 219х8 К52")
        submitted = st.form_submit_button("Найти", type="primary")
    if not submitted:
        return

    results, notice = search.search(query)
    if notice:
        st.warning(notice)
    if results:
        results_table(results)
        st.caption(
            "Сходство показывает близость описаний по модели. Процент учитывает только "
            "распознанные признаки запроса. Допустимость замены проверяет специалист."
        )


if __name__ == "__main__":
    main()
