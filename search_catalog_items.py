from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "data" / "catalog_search_prepared.csv"
DEMO_CATALOG = ROOT / "data" / "catalog_demo.csv"
MODEL = ROOT / "models" / "e5-pipes-v1"
SIZE = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*[xх×*]\s*(\d+(?:[.,]\d+)?)(?!\d)", re.I)
STEEL = r"\b(?:09Г2С|13ХФА|17Г1С|10Г2ФБЮ|30ХГМА|18ХМФБ|09Г2ДТ|09Г2Т|09Г2|10Г2С)\b"
STANDARD = r"\b(ГОСТ(?:\s+Р)?|ТУ|ТТТ)\s*-?\s*(\d+(?:[.-][0-9А-Я]+)*[.-]\d+)"
GASES = {"H2S": r"[HН]\s*[2₂]\s*S", "CO2": r"[CС]\s*[OО]\s*[2₂]"}


def normalize(text):
    return " ".join(text.lower().split())


def find_dimensions(text):
    return {(float(d.replace(",", ".")), float(t.replace(",", ".")))
            for d, t in SIZE.findall(text)}


def find_pipe_type(text):
    types = set()
    if re.search(r"бесшовн|\bб/?ш\b", text, re.I):
        types.add("бесшовная")
    if re.search(r"электросварн|\bэ/?(?:св?|в)\b", text, re.I):
        types.add("электросварная")
    return types


def find_strength_class(text):
    return {"К" + n for n in re.findall(r"\b[КK]\s*(\d{2,3})(?!\d)", text, re.I)}


def attributes(text):
    text = normalize(text).upper().replace("–", "-").replace("Ё", "Е")
    text = re.sub(r"(?<=\d)\s*-\s*(?=\d)", "-", text)
    # Приводим размер после номера группы к виду «диаметр × толщина».
    text = re.sub(r"(ГРУППА\s+[1-4])-(\d{2,4})-(\d+(?:[.,]\d+)?)", r"\1 \2х\3", text)
    excluded = re.findall(r"\b(?:ИСКЛЮЧАЯ|КРОМЕ)\b[^)\n;]*", text)
    grades = set(re.findall(STEEL, text))
    forbidden = set(re.findall(STEEL, " ".join(excluded)))
    family = set()
    if re.search(r"\bНК[ТМ]\w*|НАСОСНО-КОМПРЕССОРН", text):
        family.add("НКТ")
    if "ОБСАДН" in text:
        family.add("обсадная")
    suffix = re.findall(r"\d\s*[XХ×*]\s*\d+(?:[.,]\d+)?-([ДЕЛКМБ])\b", text)
    return {
        "Прочность": set(suffix) if family else set(),
        "Размер": find_dimensions(text),
        "Тип": find_pipe_type(text),
        "Назначение": family,
        "Класс": find_strength_class(text),
        "Сталь": grades - forbidden,
        "Уточнение марки": {s for s in re.findall(STEEL + r"(?:-\d+)+\b", text)
                            if s.split("-")[0] not in forbidden},
        "Исключены": forbidden,
        "Группа": set(re.findall(r"\b(?:ГРУППА\s+|И|[KК]\d{2}-)([1-4])\b", text)),
        "Соединение": set(re.findall(r"\b(?:ОТТМ|ОТТГ|БАТРЕСС)\b", text)),
        "Покрытие": {kind for word, kind in [("НАРУЖН", "наружное"), ("ВНУТРЕНН", "внутреннее")]
                     if re.search(word + r"\w*\s+(?:[\w-]+\s+){0,3}ПОКРЫТИ", text)},
        "Стандарты": {f"{kind} {number}" for kind, number in re.findall(STANDARD, text)},
        "Среда": {gas for gas, pattern in GASES.items() if re.search(pattern, text)},
    }


def describe(values):
    return ", ".join(f"{v[0]:g}×{v[1]:g}" if isinstance(v, tuple) else v
                     for v in sorted(values))


def compare(request, item):
    """Одно и то же сравнение даёт пояснение и долю совпавших признаков."""
    matches, warnings = [], []
    total = 0
    for name, wanted in request.items():
        if not wanted:
            continue
        actual = item[name]
        if name == "Исключены":
            total += 1
            if item["Сталь"] and not wanted & item["Сталь"]:
                matches.append("Сталь вне списка исключений · " + describe(item["Сталь"]))
            else:
                warnings.append("Проверьте исключения по стали " + describe(wanted))
            continue
        if name == "Среда":
            for gas in sorted(wanted):
                total += 1
                warnings.append(f"Проверьте стойкость к {gas}" if gas in actual
                                else f"Стойкость к {gas} не указана")
            continue
        if name in ("Стандарты", "Покрытие"):
            for value in sorted(wanted):
                total += 1
                if value in actual:
                    matches.append(f"{name} · {value}")
                else:
                    warnings.append(f"{name} · не найдено обозначение «{value}»")
            continue
        if len(wanted) > 1:
            total += 1
            warnings.append(f"{name} · уточните запрос ({describe(wanted)})")
            continue
        total += 1
        if wanted == actual:
            matches.append(f"{name} · {describe(actual)}")
        elif not actual:
            warnings.append(f"{name} · нет данных для проверки ({describe(wanted)})")
        elif actual & wanted:
            warnings.append(f"{name} · несколько значений ({describe(actual)})")
        else:
            warnings.append(f"{name} · в каталоге {describe(actual)}, в запросе {describe(wanted)}")
    return matches, warnings, total


class PipeSearch:
    """Подготавливает векторы и признаки каталога один раз при запуске."""

    def __init__(self, catalog_path=CATALOG):
        from sentence_transformers import SentenceTransformer

        weights = MODEL / "model.safetensors"
        if not weights.is_file() or weights.stat().st_size < 1024:
            raise ValueError("Не загружены веса модели. Выполните git lfs pull.")
        self.catalog = pd.read_csv(catalog_path, dtype=str, keep_default_na=False)
        self.names = self.catalog["Замены"].drop_duplicates().tolist()
        self.items = [attributes(name) for name in self.names]
        self.model = SentenceTransformer(str(MODEL), device="cpu", local_files_only=True)
        self.vectors = self.model.encode(
            ["passage: " + name for name in self.names],
            normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False,
        )

    def search(self, query):
        query = " ".join(query.split())
        request = attributes(query)
        sizes = request["Размер"]
        if not query:
            return [], "Введите описание трубы."
        if len(sizes) > 1:
            return [], "Укажите один размер за один поиск."
        if sizes and min(next(iter(sizes))) <= 0:
            return [], "Диаметр и толщина должны быть больше нуля."

        vector = self.model.encode(["query: " + query], normalize_embeddings=True,
                                   convert_to_tensor=True, show_progress_bar=False)
        similarity = self.model.similarity(vector, self.vectors)[0].tolist()
        ranked = []
        for i, item in enumerate(self.items):
            if sizes and not sizes & item["Размер"]:
                continue
            if request["Назначение"] and not request["Назначение"] & item["Назначение"]:
                continue
            if request["Исключены"] & item["Сталь"]:
                continue
            conflicts = sum(
                len(request[k]) == len(item[k]) == 1 and request[k] != item[k]
                for k in ("Тип", "Класс", "Сталь", "Группа", "Прочность", "Соединение")
            )
            missing = len(request["Покрытие"] - item["Покрытие"])
            mixed = len(item["Размер"]) > 1
            ranked.append((mixed, conflicts, missing, -similarity[i], i))

        order = [row[-1] for row in sorted(ranked)]
        if not order:
            return [], "По указанным параметрам позиций не найдено. Проверьте описание."
        selected = order[:3]
        notice = ""
        # Лучший бесшовный вариант занимает одно из трёх мест.
        offer_seamless = (request["Тип"] == {"электросварная"} and len(sizes) == 1
                          and next(iter(sizes))[0] <= 530)
        if offer_seamless:
            alternative = next((i for i in order if self.items[i]["Тип"] == {"бесшовная"}), None)
            if alternative is None:
                notice = "Бесшовный аналог того же размера не найден."
            elif alternative not in selected:
                selected[-1] = alternative

        results = []
        for i in selected:
            item = self.items[i]
            matches, warnings, total = compare(request, item)
            if offer_seamless and item["Тип"] == {"бесшовная"} and len(item["Размер"]) == 1:
                warnings.append("Бесшовный вариант для диаметра до 530 мм. Проверьте допустимость замены.")
            results.append({
                "name": self.names[i], "similarity": similarity[i],
                "matches": matches, "warnings": warnings, "total": total,
            })
        return results, notice
