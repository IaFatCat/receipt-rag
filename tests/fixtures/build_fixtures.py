"""Build the small fixture corpus used by tests (tests/fixtures/corpus). Run once; output is committed.

It imitates the real sources: kodeksy.com.ua pages with site chrome and amendment notes, ZIR answers
with a near-duplicate, a 2-page PDF with running headers, page numbers and hyphenation, plus the
synthetic internal DOCX/MD documents (two editions of one policy).
"""

from __future__ import annotations

import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus"
RAW = CORPUS / "raw"
INTERNAL = HERE.parent.parent / "data" / "raw" / "internal"

KODEKSY_CHROME_TOP = """<div class="top-bar"><a href="/">Kodeksy.com.ua</a></div>
<div class="ask"><button>Поставити питання юристу</button></div>"""
KODEKSY_NOTICE = """<div><p>Ця копія може бути застаріла. Актуальну редакцію перевіряйте в офіційному джерелі.</p>
<p>Документ на сайті Верховної Ради України</p><p>Як ми звіряємо тексти законодавства</p>"""


def kodeksy(title: str, body: str) -> str:
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{title} - Kodeksy.com.ua</title>
<script>window.dataLayer=[];</script></head><body>{KODEKSY_CHROME_TOP}
{KODEKSY_NOTICE}
{body}
</div><footer>© Kodeksy.com.ua 2026. Усі права захищено.</footer></body></html>"""


def zir(qid: int, question: str, answer: str) -> str:
    """Same markup as zir.tax.gov.ua: question and answer are sibling <fieldset>s, the answer has
    «Коротка:» / «Повна:» labels in <strong> followed by <br>."""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>База Знань</title></head><body>
<nav><a href="/">Головна</a> | <a href="/bz">База знань</a></nav>
<div id="cookie-consent">Ми використовуємо cookies. <button>Погоджуюсь</button></div>
<div id="bz_display_window"><div><div><button onclick="closeResult();">Повернутися назад</button></div>
<div id="bz_hide_window_content"><fieldset class="bz_hide_fieldset ques"><legend class="bz_hide_legend">Питання</legend>
<span id="eventName">{question}</span></fieldset><fieldset class="bz_hide_fieldset answ"><legend class="bz_hide_legend">Відповідь</legend>
<span id="eventName">{answer}</span></fieldset></div></div></div>
<p>Чи була корисна для Вас ця інформація?</p>
<footer>Державна податкова служба України, 2026</footer></body></html>"""


def build_pdf(path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    font = "DejaVuSans"
    for candidate in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(candidate).exists():
            pdfmetrics.registerFont(TTFont(font, candidate))
            break
    pages = [
        ["Пам'ятка ДПС: зміни до розрахункових документів",
         "1. З 1 березня 2025 року фіскальний чек має містити нові обов'язкові реквізити, затверд-",
         "жені наказом Мінфіну від 22.11.2024 № 601.",
         "2. До 1 березня 2025 року суб'єкти господарювання могли застосовувати попередні форми чеків."],
        ["3. У рядку «ФІСКАЛЬНИЙ ЧЕК» зазначається фіскальний номер чека, присвоєний фіскальним",
         "сервером контролюючого органу або реєстратором розрахункових операцій.",
         "4. Слип платіжного термінала не є розрахунковим документом."],
    ]
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle("Зміни до розрахункових документів")
    for n, lines in enumerate(pages, 1):
        c.setFont(font, 9)
        c.drawString(50, 810, "Головне управління ДПС — для платників податків")
        c.setFont(font, 11)
        y = 770
        for line in lines:
            c.drawString(50, y, line)
            y -= 18
        c.setFont(font, 9)
        c.drawString(270, 30, f"Сторінка {n} з {len(pages)}")
        c.showPage()
    c.save()


def main() -> None:
    if CORPUS.exists():
        shutil.rmtree(CORPUS)
    for sub in ("law", "zir", "pdf", "internal"):
        (RAW / sub).mkdir(parents=True)

    (RAW / "law/kmu_98.html").write_text(kodeksy(
        "Постанова КМУ 98-2011-п від 02.02.2011 редакція від 28.02.2013", """
<h1>Постанова КМУ № 98-2011-п від 02.02.2011 Про суми та склад витрат на відрядження</h1>
<p>Збережена редакція від 28.02.2013</p>
<p>КАБІНЕТ МІНІСТРІВ УКРАЇНИ<br>ПОСТАНОВА</p>
<p>{Із змінами, внесеними згідно з Постановами КМ № 411 від 13.04.2011 № 968 від 07.09.2011}</p>
<p>Відповідно до підпункту 140.1.7 пункту 140.1 статті 140 Податкового кодексу України Кабінет Міністрів України постановляє:</p>
<p>1. Затвердити суми витрат на відрядження державних службовців згідно з додатком 1.</p>
<p>2. Установити, що в разі коли працівники, відряджені за кордон, безоплатно забезпечуються харчуванням, добові витрати відшкодовуються у розмірах 80 відсотків при одноразовому, 55 відсотків - дворазовому, 35 відсотків - триразовому харчуванні.</p>
<p>Витрати на найм житлового приміщення під час відрядження відшкодовуються за наявності оригіналів підтвердних документів.</p>
<p>3. Для окремих категорій працівників встановлюється надбавка до затверджених сум добових витрат.</p>
<p>Додаток 1</p>
<table><tr><th>Держава</th><th>Добові, дол. США</th><th>Проживання, дол. США</th></tr>
<tr><td>Польща</td><td>40</td><td>180</td></tr><tr><td>Німеччина</td><td>50</td><td>200</td></tr></table>"""), encoding="utf-8")

    (RAW / "law/pku_170.html").write_text(kodeksy(
        "Ст. 170 ПКУ", """
<h1>Податковий кодекс України</h1><h2>Стаття 170. Особливості оподаткування окремих видів доходів</h2>
<p>170.9. Оподаткування сум, отриманих платником податку на відрядження або під звіт.</p>
<p>170.9.1. Не вважається доходом платника податку сума коштів, отримана ним на відрядження або під звіт, у разі якщо платник податку звітує про використання таких коштів у порядку, визначеному підпунктом 170.9.2.</p>
<p>а) добові витрати, але не більше 0,1 розміру мінімальної заробітної плати в разі відрядження в межах України;</p>
<p>б) не більше 80 євро за кожен день відрядження за кордон.</p>
<p>170.9.3. Не включаються до доходу витрати на відрядження, підтверджені документально, у разі відрядження:</p>
<p>до країн, в'їзд до яких здійснюється за наявності візи, – згідно з наказом про відрядження;</p>
<p>до інших країн – за наявності документальних доказів перебування особи у відрядженні.</p>
<p>170.9.2. Платник податку зобов'язаний подати звіт про використання коштів, виданих на відрядження або під звіт, до закінчення п'ятого банківського дня, що настає за днем, у якому він закінчує таке відрядження.</p>"""), encoding="utf-8")

    (RAW / "law/mfu_59.html").write_text(kodeksy(
        "Наказ МФУ 59", """
<h1>Інструкція про службові відрядження в межах України та за кордон</h1>
<p>Розділ I. Службові відрядження в межах України</p>
<p>1. Службовим відрядженням вважається поїздка працівника за розпорядженням керівника на певний строк до іншого населеного пункту для виконання службового доручення.</p>
<p>2. Строк відрядження визначається керівником, але не може перевищувати 30 календарних днів.</p>
<p>Розділ II. Службові відрядження за кордон</p>
<p>1. Відрядження працівника за кордон здійснюється за письмовим рішенням керівника.</p>"""), encoding="utf-8")

    (RAW / "law/rro_st3.html").write_text(kodeksy("Закон про РРО ст. 3", """
<h1>Про застосування реєстраторів розрахункових операцій<br/> Стаття 3. Обов'язки суб'єктів господарювання</h1>
<p>Суб'єкти господарювання, які здійснюють розрахункові операції, зобов'язані:</p>
<p>1) проводити розрахункові операції на повну суму покупки через зареєстровані реєстратори розрахункових операцій;</p>
<p>2) видавати особі, яка отримує або повертає товар, розрахунковий документ встановленої форми;</p>
<p>3) друкувати контрольну стрічку та зберігати її протягом трьох років."""), encoding="utf-8")

    zir_answer = ("<strong>Коротка:</strong> <br>&nbsp;&nbsp; Не більше 0,1 розміру мінімальної заробітної плати за день."
                  "<br>Детальніше в повній відповіді.<br><strong>Повна:</strong><br>"
                  "<p>Відповідно до підпункту 170.9.1 пункту 170.9 статті 170 Податкового кодексу України не вважається "
                  "доходом сума добових витрат, але не більше 0,1 розміру мінімальної заробітної плати, встановленої на "
                  "1 січня податкового (звітного) року, в розрахунку за кожен календарний день відрядження в межах "
                  "України.</p><p>Сума добових понад цю норму оподатковується як додаткове благо.</p>")
    (RAW / "zir/zir_1.html").write_text(zir(1, "Який розмір добових не включається до доходу?", zir_answer), encoding="utf-8")
    # zir_2: the same question republished later with one extra sentence -> near duplicate, the newer one is kept
    (RAW / "zir/zir_2.html").write_text(zir(2, "Який розмір добових не включається до доходу?",
                                            zir_answer + "<p>Відповідь актуалізовано у 2025 році.</p>"), encoding="utf-8")
    (RAW / "zir/zir_3.html").write_text(zir(3, "Чи приймається слип термінала як підтвердний документ?",
        "<p>Слип платіжного термінала не є розрахунковим документом у розумінні Закону про РРО.</p>"
        "<p>Для підтвердження витрат потрібен фіскальний чек.</p>"), encoding="utf-8")
    build_pdf(RAW / "pdf/pamiatka.pdf")
    for name in ("polozhennia_vidriadzhennia_2024.docx", "polozhennia_vidriadzhennia_2025.docx",
                 "nakaz_limity_kerivnykiv.docx", "faq_avansovyi_zvit.md"):
        shutil.copy(INTERNAL / name, RAW / "internal" / name)

    (CORPUS / "sources.yaml").write_text("""defaults:
  access: [all]
documents:
  - {id: kmu_98_ed2013, title: "Постанова КМУ № 98 (ред. 2013)", file: law/kmu_98.html, doc_type: regulation,
     url: "https://kodeksy.com.ua/print/kmu98.htm", work: kmu_98, is_current: false}
  - {id: pku_st170, title: "ПКУ, ст. 170", file: law/pku_170.html, doc_type: law, url: "https://kodeksy.com.ua/print/pku170.htm"}
  - {id: mfu_59, title: "Інструкція № 59", file: law/mfu_59.html, doc_type: order, url: "https://kodeksy.com.ua/print/mfu59.htm"}
  - {id: rro_st3, title: "Закон про РРО, ст. 3", file: law/rro_st3.html, doc_type: law, url: "https://kodeksy.com.ua/print/rro3.htm"}
  - {id: zir_1, title: "ZIR 1", file: zir/zir_1.html, doc_type: clarification, url: "https://zir.tax.gov.ua/view?id=1", valid_from: 2024-01-10}
  - {id: zir_2, title: "ZIR 2", file: zir/zir_2.html, doc_type: clarification, url: "https://zir.tax.gov.ua/view?id=2", valid_from: 2025-02-01}
  - {id: zir_3, title: "ZIR 3", file: zir/zir_3.html, doc_type: clarification, url: "https://zir.tax.gov.ua/view?id=3"}
  - {id: pamiatka, title: "Пам'ятка ДПС", file: pdf/pamiatka.pdf, doc_type: guidance, valid_from: 2025-03-01}
  - {id: pol_2024, title: "Положення 2024", file: internal/polozhennia_vidriadzhennia_2024.docx, doc_type: internal,
     work: polozhennia, valid_from: 2024-01-01}
  - {id: pol_2025, title: "Положення 2025", file: internal/polozhennia_vidriadzhennia_2025.docx, doc_type: internal,
     work: polozhennia, valid_from: 2025-07-01}
  - {id: limity, title: "Ліміти керівників", file: internal/nakaz_limity_kerivnykiv.docx, doc_type: internal,
     access: [accounting]}
  - {id: faq, title: "FAQ", file: internal/faq_avansovyi_zvit.md, doc_type: faq}
  - {id: missing_doc, title: "Not downloaded", file: law/missing.html, doc_type: law, url: "https://kodeksy.com.ua/x.htm"}
""", encoding="utf-8")
    print(f"fixture corpus written to {CORPUS}")


if __name__ == "__main__":
    main()
