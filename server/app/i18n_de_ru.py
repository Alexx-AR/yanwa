"""3.7 - German (de) and Russian (ru): every fixed sentence Yanwa says, added in one place.

The other files keep their four original languages readable; this module adds "de" and "ru" to the same
tables at start-up (apply() is called by assistant.py). Questions in German/Russian go to the AI like
any other; these are only the sentences Yanwa says without the AI (guidance, stop, time, voice lock...).
Speech recognition accepts de/ru only when Whisper is quite sure (stt_worker.STRICT), voices are Azure's
free de-DE-KatjaNeural and ru-RU-SvetlanaNeural.
"""
from __future__ import annotations

GUIDE_CUES = {
    "stop": ("Stopp. {obj} vor dir, etwa {d}.", "Стоп. Впереди {obj}, примерно {d}."),
    "stop_only": ("Stopp.", "Стоп."),
    "stairs": ("Vorsicht, Treppe vor dir, etwa {d}. Bleib stehen und taste mit dem Fuß.",
               "Осторожно, впереди лестница, примерно {d}. Остановись и проверь ногой."),
    "raise": ("Stopp. Halte das Handy auf Brusthöhe, nach vorne gerichtet. Ich sehe den Weg nicht.",
              "Стоп. Держи телефон на уровне груди, камерой вперёд. Я не вижу дорогу."),
    "scan": ("Dreh dich langsam nach {side}, auf der Stelle. Ich sage Stopp, wenn ich {x} sehe.",
             "Медленно поворачивайся {side} на месте. Я скажу стоп, когда увижу {x}."),
    "look_ahead": ("{X} sollte vor dir sein. Halte das Handy gerade, ich schaue.",
                   "{X} должен быть впереди. Держи телефон прямо, я смотрю."),
    "found_go": ("Stopp. Ich sehe {x}{dist}. {move}", "Стоп. Я вижу {x}{dist}. {move}"),
    "move": ("{move}", "{move}"),
    "keep": ("Gut. Noch {n} Schritte.", "Хорошо. Ещё {n} шага."),
    "keep1": ("Gut. Noch ein Schritt.", "Хорошо. Ещё один шаг."),
    "left": ("Etwas nach links.", "Чуть левее."),
    "right": ("Etwas nach rechts.", "Чуть правее."),
    "lost": ("Stopp. Ich sehe {x} nicht mehr. Dreh dich langsam nach {side}, ich sage Stopp.",
             "Стоп. Я потерял {x} из виду. Медленно поворачивайся {side}, я скажу стоп."),
    "avoid": ("Dreh dich langsam nach {side}. Ich sage Stopp, wenn der Weg frei ist.",
              "Медленно поворачивайся {side}. Я скажу стоп, когда путь будет свободен."),
    "clear_walk": ("Stopp. Hier ist es etwa {n} Schritte frei. Geh langsam.",
                   "Стоп. Здесь свободно примерно на {n} шага. Иди медленно."),
    "door_here": ("Du bist an der Tür. Wenn sie zu ist, öffne sie. Dann geh langsam hindurch, etwa zwei Schritte.",
                  "Ты у двери. Если она закрыта, открой её. Потом медленно пройди, примерно два шага."),
    "next_door": ("Jetzt die nächste Tür.", "Теперь следующая дверь."),
    "now_target": ("Jetzt suche ich {x}.", "Теперь ищу {x}."),
    "face": ("Dreh dich langsam nach {side}. Ich sage Stopp, wenn du richtig stehst.",
             "Медленно поворачивайся {side}. Я скажу стоп, когда будешь смотреть в нужную сторону."),
    "gps_walk": ("Stopp. {X} ist in dieser Richtung, etwa {m} Meter. Geh langsam, etwa {n} Schritte.",
                 "Стоп. {X} в этом направлении, примерно {m} метров. Иди медленно, примерно {n} шагов."),
    "near": ("{X} ist direkt vor dir, in Reichweite.", "{X} прямо перед тобой, можно дотянуться."),
    "not_found": ("Ich finde {x} von hier aus nicht. Bitte frag jemanden in der Nähe um Hilfe.",
                  "Я не могу найти {x} отсюда. Пожалуйста, попроси помощи у кого-нибудь рядом."),
    "no_sensors": ("Ich merke nicht, wenn du dich drehst: erlaube Bewegung und Ausrichtung auf dem Handy.",
                   "Я не понимаю, когда ты поворачиваешься: разреши «Движение и ориентация» на телефоне."),
    "no_depth": ("Bleib stehen und warte. Ich kann gerade keine Abstände messen.",
                 "Остановись и подожди. Я сейчас не могу измерять расстояния."),
    "keep_turning": ("Dreh dich weiter langsam. Ich suche noch {x}.", "Продолжай медленно поворачиваться. Я ещё ищу {x}."),
    "other_room": ("Ich sehe {obj} von hier nicht, wahrscheinlich in einem anderen Raum. Suchen wir zuerst die Tür.",
                   "Я не вижу {obj} отсюда, наверное, это в другой комнате. Сначала найдём дверь."),
    "found": ("Super.", "Отлично."),
    "timeout": ("Ich beende die Führung.", "Заканчиваю навигацию."),
}
GUIDE_MOVE = {
    "walk": ("Geh langsam, etwa {n} Schritte.", "Иди медленно, примерно {n} шага."),
    "walk1": ("Mach einen kleinen Schritt.", "Сделай один маленький шаг."),
    "turn_walk": ("Dreh dich etwas nach {side}, dann geh langsam, etwa {n} Schritte.",
                  "Повернись немного {side}, потом иди медленно, примерно {n} шага."),
    "turn_walk1": ("Dreh dich etwas nach {side}, dann mach einen kleinen Schritt.",
                   "Повернись немного {side}, потом сделай маленький шаг."),
}
GUIDE_DIST = (", etwa {d}", ", примерно {d}")
GUIDE_SIDE = {"left": ("links", "налево"), "right": ("rechts", "направо")}
GUIDE_DOOR = ("die Tür", "дверь")
GUIDE_SOMETHING = ("Etwas", "Что-то")
OBSTACLES = {
    "table": ("Ein Tisch", "стол"), "desk": ("Ein Schreibtisch", "письменный стол"), "chair": ("Ein Stuhl", "стул"),
    "couch": ("Ein Sofa", "диван"), "bed": ("Ein Bett", "кровать"), "door": ("Eine Tür", "дверь"),
    "person": ("Jemand", "человек"), "stairs": ("Eine Treppe", "лестница"), "shelf": ("Ein Regal", "полка"),
    "cabinet": ("Ein Schrank", "шкаф"), "potted plant": ("Eine Pflanze", "растение"),
    "trash can": ("Ein Mülleimer", "мусорка"), "pillar": ("Eine Säule", "колонна"), "pole": ("Ein Pfosten", "столб"),
    "car": ("Ein Auto", "машина"), "bench": ("Eine Bank", "скамейка"), "bicycle": ("Ein Fahrrad", "велосипед"),
    "wall": ("Eine Wand", "стена"), "counter": ("Eine Theke", "стойка"), "bag": ("Eine Tasche", "сумка"),
    "glass": ("Glas", "стекло"), "railing": ("Ein Geländer", "перила"),
}
GUIDE_START = {
    "see": ("{x} ist vor dir, {side}. Folge meinen Anweisungen.", "{x} перед тобой, {side}. Следуй моим указаниям."),
    "doors": ("Ich habe {x} {ago} gesehen. Du bist seitdem durch {n} gegangen, ich bringe dich Tür für Tür zurück. "
              "Sag Stopp, wann du willst.",
              "Я видел {x} {ago}. С тех пор ты прошёл через {n}, я отведу тебя обратно от двери к двери. "
              "Скажи стоп, когда захочешь."),
    "gps": ("Ich habe {x} {ago} gesehen, etwa {m} Meter von hier. Ich bringe dich mit GPS in die Nähe, dann mit der Kamera.",
            "Я видел {x} {ago}, примерно в {m} метрах отсюда. Сначала приведу тебя по GPS, потом по камере."),
    "turn": ("Ich habe {x} {ago} gesehen. Ich finde es mit der Kamera, Schritt für Schritt. Sag Stopp, wann du willst.",
             "Я видел {x} {ago}. Найду это камерой, шаг за шагом. Скажи стоп, когда захочешь."),
}
DOORS = {"de": ("eine Tür", "{n} Türen"), "ru": ("одну дверь", "{n} двери")}
SIDE = {"left": ("etwas links", "немного слева"), "right": ("etwas rechts", "немного справа"),
        "ahead": ("direkt vor dir", "прямо впереди")}
TURN_WORDS = {"ahead": ("direkt vor dir", "прямо перед тобой"), "slight_left": ("etwas links von dir", "чуть левее"),
              "slight_right": ("etwas rechts von dir", "чуть правее"), "left": ("links von dir", "слева"),
              "right": ("rechts von dir", "справа"), "behind": ("hinter dir", "сзади")}
LIGHT = {"on": ("Licht an.", "Включаю фонарик."), "off": ("Licht aus.", "Выключаю фонарик."),
         "none": ("Dieses Handy lässt mich das Licht nicht vom Browser aus steuern.",
                  "Этот телефон не даёт управлять фонариком из браузера.")}
ASSISTANT = {
    "SORRY_REPEAT": ("Entschuldigung, das habe ich nicht verstanden. Kannst du es wiederholen?",
                     "Извини, я не расслышал. Повтори, пожалуйста."),
    "LEARN_VOICE": ("Ich lerne deine Stimme, damit ich andere ignorieren kann. Lies nach dem Ton die Sätze auf dem Handy laut vor.",
                    "Я запомню твой голос, чтобы не слушать других. После сигнала прочитай вслух фразы на телефоне."),
    "ENROLLED_OK": ("Fertig. Ich kenne jetzt deine Stimme und ignoriere andere.",
                    "Готово. Теперь я знаю твой голос и не буду слушать других."),
    "ENROLLED_FAIL": ("Ich habe nicht genug gehört. Versuchen wir es an einem ruhigeren Ort: sag 'lerne meine Stimme'.",
                      "Я услышал слишком мало. Попробуем в месте потише: скажи «запомни мой голос»."),
    "FORGOT_VOICE": ("OK, ich habe deinen Stimmabdruck gelöscht. Ich höre wieder allen zu.",
                     "Хорошо, я удалил отпечаток голоса. Снова слушаю всех."),
    "STOPPED": ("OK, ich höre auf.", "Хорошо, останавливаюсь."),
    "OK": ("OK.", "Хорошо."),
}
ENROLL_LINES = {
    "de": ["Yanwa, was ist vor mir?", "Lies mir das Schild an der Tür vor.", "Bring mich zurück zu meinem Schreibtisch.",
           "Wo habe ich meine Schlüssel gelassen?", "Wie spät ist es?", "Mach bitte das Licht an."],
    "ru": ["Янва, что передо мной?", "Прочитай табличку на двери.", "Отведи меня обратно к столу.",
           "Где я оставил ключи?", "Который час?", "Включи, пожалуйста, фонарик."],
}
BRAIN = {
    "NOT_SURE": ("Ich bin mir nicht sicher.", "Я не уверен."),
    "CAUTION": ("Ich kann nicht versprechen, dass es sicher ist, bitte sei vorsichtig.",
                "Не могу обещать, что это безопасно, будь внимателен."),
    "FAILED": ("Entschuldigung, ich kann gerade nicht antworten.", "Извини, сейчас не могу ответить."),
}
DAYS = {"de": ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"],
        "ru": ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]}
MONTHS = {"de": ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
                 "November", "Dezember"],
          "ru": ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
                 "ноября", "декабря"]}
OBJECT_WORDS = {
    "laptop": ["Laptop", "Computer", "ноутбук", "ноутбука", "компьютер"], "door": ["Tür", "дверь", "двери"],
    "chair": ["Stuhl", "стул"], "desk": ["Schreibtisch", "стол", "стола"], "table": ["Tisch"],
    "wallet": ["Geldbörse", "Portemonnaie", "кошелёк", "кошелек"], "glasses": ["Brille", "очки"],
    "headphones": ["Kopfhörer", "наушники"], "keys": ["Schlüssel", "ключи", "ключей"],
    "cell phone": ["Handy", "Telefon", "телефон"], "bottle": ["Flasche", "бутылка"], "couch": ["Sofa", "диван"],
    "window": ["Fenster", "окно"], "bag": ["Tasche", "Rucksack", "сумка", "рюкзак"], "cup": ["Tasse", "чашка"],
    "stairs": ["Treppe", "лестница"], "bed": ["Bett", "кровать"], "refrigerator": ["Kühlschrank", "холодильник"],
    "potted plant": ["Pflanze", "растение"], "television": ["Fernseher", "телевизор"], "sink": ["Waschbecken", "раковина"],
}


def _add(table: dict, de: str, ru: str) -> None:
    table.setdefault("de", de)
    table.setdefault("ru", ru)


def apply() -> None:
    from . import assistant, brain, guide, intents, tts
    for k, (de, ru) in GUIDE_CUES.items():
        if k in guide.CUES:
            _add(guide.CUES[k], de, ru)
    for k, (de, ru) in GUIDE_MOVE.items():
        _add(guide.MOVE[k], de, ru)
    guide.DIST.setdefault("de", GUIDE_DIST[0]); guide.DIST.setdefault("ru", GUIDE_DIST[1])
    for k, (de, ru) in GUIDE_SIDE.items():
        _add(guide.SIDE_WORD[k], de, ru)
    _add(guide.DOOR_NAME, *GUIDE_DOOR)
    _add(guide.OBSTACLE_WORD, *GUIDE_SOMETHING)
    for k, (de, ru) in OBSTACLES.items():
        if k in guide.OBSTACLE_NAMES:
            _add(guide.OBSTACLE_NAMES[k], de, ru)
    for k, (de, ru) in GUIDE_START.items():
        _add(intents.GUIDE_START[k], de, ru)
    intents.DOORS.update({k: v for k, v in DOORS.items() if k not in intents.DOORS})
    for k, (de, ru) in SIDE.items():
        _add(intents.SIDE[k], de, ru)
    for k, (de, ru) in TURN_WORDS.items():
        _add(intents.TURN_WORDS[k], de, ru)
    for k, (de, ru) in LIGHT.items():
        _add(intents.LIGHT[k], de, ru)
    for name, (de, ru) in ASSISTANT.items():
        _add(getattr(assistant, name), de, ru)
    for k, v in ENROLL_LINES.items():
        assistant.ENROLL_LINES.setdefault(k, v)
    for name, (de, ru) in BRAIN.items():
        _add(getattr(brain, name), de, ru)
    brain.LANG_NAMES.setdefault("de", "German")
    brain.LANG_NAMES.setdefault("ru", "Russian")
    for k, v in DAYS.items():
        intents.DAYS.setdefault(k, v)
    for k, v in MONTHS.items():
        intents.MONTHS.setdefault(k, v)
    for k, words in OBJECT_WORDS.items():
        if k in intents.OBJECT_WORDS:
            intents.OBJECT_WORDS[k] += [w for w in words if w not in intents.OBJECT_WORDS[k]]
    tts.VOICES.setdefault("de", ("de-DE", "de-DE-KatjaNeural"))
    tts.VOICES.setdefault("ru", ("ru-RU", "ru-RU-SvetlanaNeural"))
    tts.PHONE_LANG.setdefault("de", "de-DE")
    tts.PHONE_LANG.setdefault("ru", "ru-RU")
