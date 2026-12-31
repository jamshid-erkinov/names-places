const ROWS = (a, b) => `<table><tr><th>${a}</th><th>F1</th></tr><tr><td>${b[0]}</td><td>{base_f1:1}%</td></tr><tr><td>DistilBERT</td><td>{f1:1}%</td></tr>${["en", "de", "es", "fr", "ru"].map((l, i) => `<tr><td>${b[i + 1]}</td><td>{${l}:1}%</td></tr>`).join("")}</table>`;
const TEXT = {
en: {
  title: "Names and places", head: "Who and where?", own: "Write your own text", write: "English, German, Spanish, French or Russian text", check: "Mark it",
  PER: "Person", LOC: "Place", ORG: "Organisation", MISC: "Other name", none: "No names here.", right: "✓ the data says the same", wrong: "In the data: {name} = {kind}.",
  line: "DistilBERT for five languages, tested on {test} sentences: F1 {f1}%. Remembering every word's usual colour gives {base_f1}%.",
  notes: [
    ["The problem", "<p>Find who, where and which organisation a text speaks about. News search, archives and letters to a company all need it. A list of names is not enough: “Washington” is a man, a city and a government.</p>"],
    ["Data", "<p><a href='https://huggingface.co/datasets/Babelscape/wikineural'>WikiNEuRal</a>, Babelscape: sentences from Wikipedia. Licence CC BY-NC-SA 4.0, so this page is not for business. {train} sentences for training, {test} for the test, 1,000 per language.</p><p>The marks were made by a program and not by hand. Some of them are wrong. That limits the training and the test.</p>"],
    ["How it works", "<p>DistilBERT read a hundred languages before. I trained it more, so that it gives every word one of nine tags: start or middle of a person, a place, an organisation, another name, or nothing. Words with the same tag in a row become one marker line.</p><p>One model works for all five languages. It was made 8-bit: {mb} MB.</p>"],
    ["Results", ROWS("Test, {test} sentences", ["The most frequent tag of each word", "English", "German", "Spanish", "French", "Russian"]) + "<p>F1 counts a name only if its beginning, its end and its colour are all right. The model before 8-bit had {full_f1:1}%, so making it small cost about three points. Russian is the weakest.</p>"],
    ["Mistakes and limits", "<ul><li>It cuts long names: from “the State University of Louisiana” in French it takes the university and the state apart.</li><li>It mixes up a band and a person, a union of countries and a place.</li><li>Uzbek was not in the training. It finds some names there and gives the wrong colour to others.</li><li>Your text is not stored.</li></ul>"],
  ],
},
ru: {
  title: "Имена и места", head: "Кто и где?", own: "Написать свой текст", write: "Текст на английском, немецком, испанском, французском или русском", check: "Отметить",
  PER: "Человек", LOC: "Место", ORG: "Организация", MISC: "Другое имя", none: "Имён тут нет.", right: "✓ в разметке то же самое", wrong: "В разметке: {name} = {kind}.",
  line: "DistilBERT на пяти языках, проверка на {test} предложениях: F1 {f1}%. Если просто помнить обычный цвет каждого слова, будет {base_f1}%.",
  notes: [
    ["Задача", "<p>Найти, о ком, о каком месте и о какой организации говорит текст. Это нужно в поиске по новостям, в архивах, в письмах компании. Списка имён мало: «Вашингтон» это и человек, и город, и правительство.</p>"],
    ["Данные", "<p><a href='https://huggingface.co/datasets/Babelscape/wikineural'>WikiNEuRal</a>, Babelscape: предложения из Википедии. Лицензия CC BY-NC-SA 4.0, поэтому страница не для бизнеса. Для обучения {train} предложений, для проверки {test}, по 1 000 на язык.</p><p>Разметку делала программа, а не люди. Часть отметок неверна. Это ограничивает и обучение, и проверку.</p>"],
    ["Как это работает", "<p>DistilBERT раньше прочитал тексты на сотне языков. Я доучил его давать каждому слову одну из девяти меток: начало или середина имени человека, места, организации, другого имени или ничего. Соседние слова с одной меткой становятся одной полосой маркера.</p><p>Одна модель на все пять языков. Она сжата до 8 бит: {mb} МБ.</p>"],
    ["Результаты", ROWS("Проверка, {test} предложений", ["Самая частая метка слова", "Английский", "Немецкий", "Испанский", "Французский", "Русский"]) + "<p>F1 засчитывает имя, только если верны и начало, и конец, и цвет. До сжатия было {full_f1:1}%: маленький размер стоил около трёх пунктов. Слабее всего русский.</p>"],
    ["Ошибки и границы", "<ul><li>Режет длинные названия: из французского «университет штата Луизиана» делает отдельно университет и штат.</li><li>Путает группу с человеком, союз стран с местом.</li><li>Узбекского в обучении не было. Часть имён находит, часть красит не тем цветом.</li><li>Ваш текст не хранится.</li></ul>"],
  ],
},
uz: {
  title: "Ismlar va joylar", head: "Kim va qayerda?", own: "O'z matnimni yozaman", write: "Ingliz, nemis, ispan, fransuz yoki rus tilidagi matn", check: "Belgila",
  PER: "Odam", LOC: "Joy", ORG: "Tashkilot", MISC: "Boshqa nom", none: "Bu yerda nom yo'q.", right: "✓ ma'lumotda ham shunday", wrong: "Ma'lumotda: {name} = {kind}.",
  line: "DistilBERT, besh til, {test} ta gapda sinaldi: F1 {f1}%. Har bir so'zning odatdagi rangini eslab qolish {base_f1}% beradi.",
  notes: [
    ["Muammo", "<p>Matn kim, qaysi joy va qaysi tashkilot haqida ekanini topish. Bu yangilik qidirishda, arxivda, kompaniyaga kelgan xatlarda kerak. Ismlar ro'yxati yetmaydi: «Vashington» ham odam, ham shahar, ham hukumat.</p>"],
    ["Ma'lumot", "<p><a href='https://huggingface.co/datasets/Babelscape/wikineural'>WikiNEuRal</a>, Babelscape: Vikipediya gaplari. Litsenziya CC BY-NC-SA 4.0, shuning uchun sahifa biznes uchun emas. O'rgatishga {train} ta gap, sinovga {test} ta, har tildan 1 000 tadan.</p><p>Belgilarni odam emas, dastur qo'ygan. Ularning bir qismi xato. Bu o'rgatishga ham, sinovga ham ta'sir qiladi.</p>"],
    ["Qanday ishlaydi", "<p>DistilBERT avval yuzta tilda matn o'qigan. Men uni har bir so'zga to'qqizta belgidan bittasini berishga o'rgatdim: odam, joy, tashkilot yoki boshqa nomning boshi yoki davomi, yoki hech narsa. Yonma-yon turgan bir xil belgilar bitta marker chizig'i bo'ladi.</p><p>Besh tilga bitta model. U 8 bitga siqilgan: {mb} MB.</p>"],
    ["Natija", ROWS("Sinov, {test} ta gap", ["So'zning eng ko'p uchragan belgisi", "Inglizcha", "Nemischa", "Ispancha", "Fransuzcha", "Ruscha"]) + "<p>F1 nomni faqat boshi, oxiri va rangi to'g'ri bo'lsa hisoblaydi. Siqishdan oldin {full_f1:1}% edi: kichik hajm uch punktga yaqin turdi. Eng kuchsizi — ruscha.</p>"],
    ["Xatolar va chegaralar", "<ul><li>Uzun nomni bo'lib yuboradi: fransuzcha «Luiziana shtati universiteti»dan universitet va shtatni alohida oladi.</li><li>Guruhni odam bilan, davlatlar ittifoqini joy bilan adashtiradi.</li><li>O'zbekcha o'rgatilmagan. Ba'zi ismlarni topadi, ba'zisiga noto'g'ri rang beradi.</li><li>Matningiz saqlanmaydi.</li></ul>"],
  ],
},
};
