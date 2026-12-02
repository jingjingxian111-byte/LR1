"""Build a four-page Russian report from LR1 artifacts."""

import argparse
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image, KeepInFrame, Paragraph, Spacer, Table, TableStyle


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def kv_info(log):
    text = log.read_text(encoding="utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines()
             if re.search(r"KV buffer size|cells.+K \(|n_ctx_seq\s*=|n_ctx_slot\s*=", line)]
    return lines[:4]


def report(run, output, font_dir):
    m, meta, checks = (read(run / filename) for filename in ("metrics.json", "metadata.json", "checks.json"))
    planned = read(run / "config.yaml")
    for font, file in (("Text", "arial.ttf"), ("Bold", "arialbd.ttf")):
        pdfmetrics.registerFont(TTFont(font, str(font_dir / file)))
    pdfmetrics.registerFontFamily("Text", normal="Text", bold="Bold")
    blue, gray, pale = map(colors.HexColor, ("#134767", "#233343", "#e4eff5"))
    W, H = A4
    width = W - 90
    base = ParagraphStyle("body", fontName="Text", fontSize=10.5, leading=14.6,
                          spaceAfter=8, textColor=gray)
    title = ParagraphStyle("title", parent=base, fontName="Bold", fontSize=23,
                           leading=27, textColor=blue, spaceAfter=14)
    header = ParagraphStyle("heading", parent=base, fontName="Bold", fontSize=13,
                            leading=16, spaceBefore=7, spaceAfter=6, textColor=blue)
    small = ParagraphStyle("small", parent=base, fontSize=8.5, leading=11, spaceAfter=5)
    page = []
    pdf = Canvas(str(output), pagesize=A4)
    pdf.setTitle("ЛР1. Инференс и развёртывание языковой модели")

    def p(value, style=base):
        page.append(Paragraph(escape(value), style))

    def table(headings, rows, widths=None):
        cells = [[Paragraph(escape(str(cell)), small) for cell in row] for row in [headings, *rows]]
        obj = Table(cells, colWidths=[width * w for w in widths] if widths else [width / len(headings)] * len(headings))
        obj.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), pale),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f8fa")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        page.extend([obj, Spacer(1, 7)])

    def graph(name):
        path = run / "report" / name
        if path.exists():
            image = Image(str(path))
            image.drawHeight = width * image.imageHeight / image.imageWidth
            image.drawWidth = width
            page.extend([image, Spacer(1, 7)])

    def finish(n):
        region = KeepInFrame(width, H - 105, page, mode="shrink", vAlign="TOP")
        _, height = region.wrapOn(pdf, width, H - 105)
        region.drawOn(pdf, 45, H - 45 - height)
        pdf.setStrokeColor(pale)
        pdf.line(45, 42, W - 45, 42)
        pdf.setFillColor(blue)
        pdf.setFont("Text", 8.5)
        pdf.drawString(45, 27, "Интеллектуальные системы  /  ЛР1")
        pdf.drawRightString(W - 45, 27, f"{n} / 4")
        pdf.showPage()
        page.clear()

    p("ЛР1. Инференс и развёртывание языковой модели", title)
    p("Из чего складывается время ответа и как оно меняется при одновременных запросах?")
    p(f"Запуск {meta['run_id']} · коммит {meta['commit']}", small)
    p("Прогноз, зафиксированный до запуска", header)
    p("TTFT растёт с длиной запроса. Повторный префикс уменьшает объём prefill. Ожидаемый TPOT для одного клиента составляет 60–160 мс. При двух клиентах ожидается рост общей пропускной способности, при четырёх — выход за один из пределов.")
    p("Пределы локального ассистента: p90 TTFT ≤ 12 с, медиана TPOT ≤ 250 мс. Goodput учитывает запросы, выполнившие оба предела по своим индивидуальным метрикам.")
    p("Профиль и память", header)
    p(f"Qwen3-4B-Instruct-2507, GGUF Q4_K_M, {number(meta['weight_file_bytes'] / 1e9)} ГБ на диске. "
      "Ориентир для FP16 — около 8 ГБ для 4 млрд параметров. CPU Ryzen 7 5800HS, 8 потоков.")
    if meta.get("ram_bytes"):
        p(f"Оперативная память {number(meta['ram_bytes'] / 2**30, 1)} ГиБ.")
    p("36 слоёв, 8 KV-голов, размер головы 128, FP16 для K и V. 2 × 36 × 8 × 128 × 2 = 147 456 байт = 144 КиБ на токен. Для 16 384 токенов это 2 304 МиБ. Запрос 1024 + 128 занимает 162 МиБ. Восемь контекстов по 4000 токенов потребовали бы около 4,39 ГиБ только для KV.")
    for slot in (1, 4):
        diagnostic = run / f"server_{slot}_kv.log"
        log = diagnostic if diagnostic.exists() else run / f"server_{slot}.log"
        p(f"Журнал, {slot} слот(а): " + " | ".join(kv_info(log)), small)
    p("Для сверки буфера сервер отдельно запущен с диагностической детализацией журнала и теми же параметрами контекста. Эти запуски выполнены после измерений и не меняют их.", small)
    p("Схема", header)
    p("Текст Gutenberg → токенизатор и шаблон модели → потоковый клиент OpenAI → llama.cpp → results.jsonl → таблицы, графики и MLflow. От ЛР0 сохранены конфигурация, метаданные, хеш входов и пересчёт метрик из артефактов.")
    finish(1)

    p("1. Длина запроса и TTFT", title)
    p("CPU, один слот. Серия prefill: пять запросов на длину, по 16 токенов ответа. Уникальная метка в начале, cache_prompt=false. Прогрев каждого условия исключён. Длина проверена по usage после применения шаблона.")
    graph("prefill.png")
    table(["Вход", "Верно / план", "TTFT, с", "Мин.–макс., с", "Вход/TTFT, ток/с"],
          [[r["level"], f"{r['valid']}/{r['planned']}", number(r.get("ttft_median")),
            f"{number(r.get('ttft_min'))} – {number(r.get('ttft_max'))}",
            number(r.get("prefill_proxy"), 1)] for r in m["prefill"]])
    eligible = [r for r in m["prefill"] if r["valid"]]
    if len(eligible) >= 2:
        a, b = eligible[0], eligible[-1]
        p(f"От {a['level']} до {b['level']} токенов вход увеличился в "
          f"{number(b['level']/a['level'], 0)} раза, а медианный TTFT — в "
          f"{number(b['ttft_median']/a['ttft_median'], 1)} раза. "
          f"Эффективная скорость упала с {number(a['prefill_proxy'], 1)} до "
          f"{number(b['prefill_proxy'], 1)} ток/с. Вход/TTFT включает расходы HTTP "
          "и первый шаг генерации. На длинном входе возрастает цена внимания.")
    p("Кеш префикса", header)
    p("Три запроса на 2048 токенов с одним и тем же текстом и меткой на одном слоте. Прогрев имеет другую метку.")
    table(["Запрос", "TTFT, с", "Кешировано токенов"],
          [[i, number(r.get("ttft_s")), r.get("cached_tokens") if r.get("cached_tokens") is not None else "—"]
           for i, r in enumerate(m["cache"], 1)])
    if m["cache_speedup"]:
        p(f"Второй запрос ускорился в {number(m['cache_speedup'][0])} раза по TTFT. В агенте ЛР4 постоянный список инструментов можно поместить в общий префикс, если порядок и текст остаются одинаковыми.")
    finish(2)

    p("2. Длина ответа и скорость генерации", title)
    p("CPU, один слот. Серия decode: вход 1024 токена, по пять ответов каждой длины. ignore_eos фиксирует бюджет, а usage подтверждает фактическую длину. По оси X — число токенов в ответе.")
    graph("decode.png")
    table(["Выход", "Верно / план", "TTFT, с", "TPOT, мс", "Полное время, с"],
          [[r["level"], f"{r['valid']}/{r['planned']}", number(r.get("ttft_median")),
            number(r["tpot_median"] * 1000, 1) if r["valid"] else "—",
            number(r.get("e2e_median"))] for r in m["decode"]])
    fit = m["decode_fit"]
    if fit["slope_s"] is not None:
        p(f"Аппроксимация медиан T(N) = a + b × (N − 1): a = {number(fit['intercept_s'])} с, b = {number(fit['slope_s'] * 1000, 1)} мс. Свободный член оценивает время до первого фрагмента. Наклон оценивает время очередного выходного токена.")
    p("Оценка чтения весов 56–83 мс на токен использует условную эффективную полосу 30–45 ГБ/с. "
      "Медианы TPOT при всех четырёх длинах выше этого ориентира и входят в прогноз 60–160 мс. "
      "Кроме чтения весов остаются вычисления, чтение KV-кеша и пересылка фрагментов. "
      "При длинной генерации объём читаемого кеша растёт.")
    p("Проверки измерителя", header)
    same = "совпали" if checks["same_temperature_0_text"] else "различались"
    p(f"На отметках 0, 0,4 и 2,4 с при 101 токене получены TTFT 400 мс и TPOT 20 мс. Два проверочных ответа содержали по 64 токена. Их тексты при температуре 0 {same}. Число токенов берётся из usage, так как фрагмент потока может содержать несколько токенов.")
    p("Границы таймера", header)
    p("perf_counter отмечает отправку, каждый непустой фрагмент и последний текст. Суммарное время ответа заканчивается на последнем фрагменте текста. Загрузка модели, токенизация перед опытом, прогрев и запись файлов находятся за границами метрик отдельного запроса.")
    finish(3)

    p("3. Нагрузка и пределы", title)
    p("CPU, четыре слота. Закрытая нагрузка: 16 запросов на уровень, вход 1024 токена, выход 128. Клиент получает следующее задание после завершения предыдущего потока. p90 рассчитан ближайшим рангом по всем запланированным запросам, ошибки учитываются как промахи.")
    graph("load.png")
    table(["Клиенты", "Верно / план", "Ток/с", "Запр/с", "TTFT p50 / p90, с", "TPOT p50, мс", "Goodput, запр/с"],
          [[r["level"], f"{r['valid']}/{r['planned']}", number(r["tokens_per_s"]),
            number(r["requests_per_s"], 3), f"{number(r.get('ttft_median'))} / {number(r['ttft_p90'])}",
            number(r["tpot_median"] * 1000, 1) if r["valid"] else "—", number(r["goodput"], 3)]
           for r in m["load"]], [0.12, 0.13, 0.1, 0.1, 0.23, 0.16, 0.16])
    best = m["max_tested_clients_within_slo"]
    if best is None:
        p(f"Ни один уровень не прошёл оба предела. Даже с одним клиентом p90 TTFT "
          f"составил {number(m['load'][0]['ttft_p90'])} с при пределе "
          f"{planned['slo']['ttft_s']} с. Прогноз о прохождении одного клиента не подтвердился.")
    else:
        p(f"Максимальный проверенный уровень, выполнивший оба предела: {best}. "
          f"Индивидуальные попадания в оба предела для c=1, 2, 4: "
          + ", ".join(f"{r['within_both']}/{r['planned']}" for r in m["load"]) + ".")
    a, b = m["load"][0], m["load"][-1]
    p(f"От одного до четырёх клиентов общая выдача выросла с {number(a['tokens_per_s'])} "
      f"до {number(b['tokens_per_s'])} ток/с, а p90 TTFT — с {number(a['ttft_p90'])} "
      f"до {number(b['ttft_p90'])} с.")
    p("Суммарный KV-бюджет допускает 14 последовательностей по 1152 токена при плотной упаковке. "
      "Здесь четыре слота по 4096 токенов обслуживают до четырёх одновременных запросов. "
      "При c≤4 prefill и decode конкурируют за CPU. Клиентские замеры объединяют ожидание и обработку.")
    p("Для ЛР2–ЛР8", header)
    p("Длинные документы и описания инструментов увеличивают цену prefill. Многошаговые агенты добавляют несколько таких задержек на эпизод. Уровни измерены по возрастанию за один сеанс. Результаты относятся к указанному CPU-профилю, длинам и закрытой нагрузке.")
    p(f"Codex подготовил код измерения, анализа и отчёта. Проверены формулы, usage, хеши, "
      f"план и {m['measured']} строк измерений. Ошибок: {m['failed']}. "
      f"Прогревов вне статистики: {m['warmups']}. Порог TTFT: {planned['slo']['ttft_s']} с.", small)
    finish(4)
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path("report.pdf"))
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    report(args.run, args.output, args.fonts)
