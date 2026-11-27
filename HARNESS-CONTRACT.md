# HARNESS-CONTRACT — контракт измерительной обвязки les.orchestra

Версия контракта: **0.3.0** · схемы: `orch-harness/1`, `orch-refs/1`,
`orch-render-audit/1`, `orch-realism/1` · владелец: команда les.orchestra.

Документ фиксирует, что именно обвязка `lab/harness` обещает остальному
проекту: форматы JSON-отчётов, имена проверок, правила рефов и рендеров,
коды выхода CLI. Код без контракта превращается в набор скриптов, которые
понимает только автор; контракт превращает его в инструмент.

```
python -m harness.audit   instruments/cello.orch.toml --run-rust   # аудит модели
python -m harness.refs    scan --family cello                     # реестр рефов
python -m harness.render_audit renders/les_orch.wav --family cello # аудит рендера плагина
cd lab && python -m pytest tests                                   # гейты обвязки
```

---

## 1. Что считается «обвязкой»

| модуль | роль | тяжёлые зависимости |
|---|---|---|
| `harness/wav_io.py` | RIFF WAVE: чтение/запись PCM 16/24/32, float 32/64, моно/стерео, EXTENSIBLE | `struct` + numpy |
| `harness/targets.py` | целевые коридоры метрик по семействам (cello, contrabass, bowed_string, voice + `RealismTargets`) | нет |
| `harness/refs.py` | реестр референсных записей: разбор имён, доступ, проверка высоты, замок sha256 | numpy |
| `harness/ref_compare.py` | сравнение синтеза с рефами: LTAS 20 полос, LSD, центроид, crest, атака | numpy, scipy (лениво) |
| `harness/audit.py` | аудит инструмента: паспорт → корпус → контакт → Rust-бенч → рефы → вердикт | numpy, scipy, `orch` |
| `harness/render_audit.py` | аудит внешнего рендера (плагин/DAW): уровень, полосы, атака, рефы | numpy |
| `harness/realism.py` | мультиосевая валидация реалистичности (`orch-realism/1`): 5 осей + каталог 12 моделей + neural/voicebook-критики | numpy, scipy, torch/faster_whisper (лениво), `orch` (лениво в `validate_instrument_realism`) |

Правило: `import harness` остаётся дешёвым — модули подгружаются лениво через
`harness.__getattr__`. Внутри `lab/harness` нельзя импортировать `orch` на
уровне модуля, кроме `audit.py` (он и есть аудитор модели).

---

## 2. Общий формат проверки (`checks[]`)

Каждая проверка — объект ровно с этими полями:

```json
{
  "id": "refs.registry",
  "section": "refs",
  "metric": "required_present",
  "value": 2.0,
  "target": "2 обязательных файла",
  "status": "PASS",
  "message": "реестр рефов `.../lab/refs/cello`: файлов 5, валидных 5, обязательных 2/2",
  "source": "refs"
}
```

* `value` — конечное число (`float`) или `null`; `NaN`/`Infinity` запрещены
  (JSON пишется с `allow_nan=False`).
* `status` ∈ `PASS | WARN | FAIL | SKIPPED`.
* `source` ∈ `python | rust | image | refs | wav`.
  * `python` — измерено эталонной Python-моделью;
  * `rust` — метрики `orch-bench/1` из настоящего ядра;
  * `image` — параметры скомпилированного `.orchimg` (то, что реально играет);
  * `refs` — данные реестра/замка рефов;
  * `wav` — измерено на внешнем WAV-рендере.

`SKIPPED` — не выполненная проверка (нет рефов, нет Rust-бенча, нет данных).
Она **не влияет на вердикт**, но остаётся в отчёте с причиной: отсутствие
данных не должно выглядеть ни как поломка, ни как успех.

`verdict`:

```json
{
  "status": "PASS | WARN | FAIL",
  "counts": {"pass": 0, "warn": 0, "fail": 0, "skipped": 0},
  "fail_ids": [], "warn_ids": [], "skipped_ids": []
}
```

Правило вердикта: есть `FAIL` → `FAIL`; иначе есть `WARN` → `WARN`; иначе
`PASS`. Сумма `counts` равна числу проверок.

---

## 3. Схема `orch-harness/1` — аудит инструмента

Пишет `harness.audit.run_audit` / `python -m harness.audit`.
Ключи верхнего уровня (стабильные, удалять нельзя):

`schema`, `instrument`, `generated_at`, `argv`, `fs`, `quick`,
`n_plate_modes`, `order`, `quad`, `timing`, `image`, `body`, `contact`,
`loss`, `synth`, `headroom`, `rust`, `refs`, `checks`, `root_causes`,
`recommendations`, `verdict`, `artifacts`.

Имена и артефакты: `<instrument-id>_report.json` и `<instrument-id>_report.md`
в `--out-dir` (по умолчанию `renders/harness`), где `instrument-id` — слаг из
имени паспорта, только ASCII.

### 3.1. Проверки: обязательный минимум

Без `--run-rust` и без рефов отчёт обязан содержать все id из
`REQUIRED_CHECK_IDS` (см. `lab/tests/test_harness.py`): `image.consistency`,
`body.a0/b1_minus/b1_plus/bridge_hill/max_mode_q/strong_bridge_mode_q/
crown_lever_ratio`, `body.band_60_250/250_800/800_2000/2000_5000`,
`contact.slips_per_period/stick_fraction/lock_time/hair_width`,
`string.pitch_error_12/19/attack_ms/loss_ratio`,
`phrase.short_to_steady_db/loudness_spread_db`, `headroom.peak_dbfs`,
`tail.residual_dbfs_1s/3s/5s`.

С `--run-rust` добавляются `rust.run`, `rust.schema` и метрики, которые без
бенча честно не измерить (атака, строй, потери петли, хвост).

С рефами добавляются `refs.registry`, `refs.lock` (если замок собран),
`refs.ltas` (если есть хотя бы одна сравнимая пара).

---

## 4. Схема `orch-refs/1` — референсные записи

### 4.1. Раскладка и имена файлов

```
lab/refs/
├── REFS.lock.json          # sha256 + происхождение; в git
├── README.md               # как добывать и что можно
├── cello/                  # в git НЕ попадает (см. .gitignore)
│   ├── open_C2_arco.wav
│   ├── open_A3_arco.wav
│   ├── phrase_detache.wav
│   └── ...
└── contrabass/
    ├── open_E1_arco.wav
    └── open_G2_arco.wav
```

Имя файла — это разметка, а не просто текст:
`<вид>_<нота>_<артикуляция>.wav`, где `вид` ∈ `open|phrase|note|long|short`,
`нота` — научная запись (`C2`, `A3`, `E1`, `Bb3`, `C#2`), `артикуляция` ∈
`arco|pizz|spicc|spiccato|staccato|marcato|detache|trem|harm|long|short`.
`phrase_*` — фраза без ноты; `open_*` — открытая струна (основной рабочий
случай).

### 4.2. Формат записи

RIFF WAVE; PCM 16/24/32 или IEEE float 32/64; моно или стерео; любая
`fs` (ресемплинг делает `ref_compare`); длительность 0.2–6 с; атака не
обрезана; без нормализации, компрессии и реверберации. Уровень записи не
важен — обе стороны нормируются по RMS к −20 dBFS.

### 4.3. Проверка (`refs.validate`)

Реф **невалиден**, если: не читается как WAV; `fs < 8000`; длительность
`< 0.2` с; пик `< −60` dBFS; у нотного рефа измеренная основная частота
отличается от заявленной более чем на **±50 центов** (перепутанная нота —
самая дорогая ошибка: сравнение молча покажет «дефект тембра», хотя на деле
сравнивались разные высоты).

Статус реестра: `FAIL` — есть невалидные; `WARN` — нет обязательных;
`PASS` — обязательные есть и всё валидно; `SKIPPED` — рефов нет.

Обязательный минимум по семейству (значение `EXPECTED` в `harness/refs.py`):

| семейство | required | recommended |
|---|---|---|
| `cello` | `open_C2_arco.wav`, `open_A3_arco.wav` | `open_G2_arco.wav`, `open_D3_arco.wav`, `phrase_detache.wav` |
| `contrabass` | `open_E1_arco.wav`, `open_G2_arco.wav` | `open_A1_arco.wav`, `phrase_detache.wav` |

### 4.4. Поиск каталога (`refs.resolve_dir`)

Порядок: CLI `--refs` → переменная окружения `ORCH_REFS_DIR` →
`<repo>/lab/refs/<семейство>` → `<repo>/lab/refs` (плоский каталог).
`--no-refs` в аудите отключает рефы полностью (герметичный прогон для CI).

### 4.5. Замок (`REFS.lock.json`)

Рефы не коммитятся: чужая лицензия и десятки мегабайт. В git лежит замок:
по каждому файлу — `sha256`, размер, измерения, `source_url`, `license`,
`commercial_ok`, `performer`. `refs.verify_lock` сверяет локальные файлы с
замком; расхождение sha256 = `FAIL` в проверке `refs.lock`.

Команды:

```
python -m harness.refs where  --family cello   # откуда берутся рефы
python -m harness.refs scan   --family cello   # реестр + проверка высоты
python -m harness.refs lock                    # пересобрать замок (метаданные сохраняются)
python -m harness.refs verify                  # сверить с замком
```

Коды выхода: `0` — PASS/OK/SKIPPED, `1` — WARN, `2` — FAIL/MISMATCH.

### 4.6. Сравнение (`ref_compare.compare_refs`)

Для каждого рефа с нотой и смычковой артикуляцией аудит **рендерит открытую
ноту той же струны** (допуск 3 % по частоте) и сравнивает «нота в ноту».
Рефы без синтеза (`phrase_*`, `pizz_*`) получают `SKIPPED_NO_SYNTH` и в
средний LSD не входят. Метрики: 20-полосный LTAS (50…12500 Гц), LSD, дельта
центроида, crest и атаки; знак всех дельт — `синтез − референс`.

Порог `refs.ltas`: `LSD ≤ 3 дБ` — PASS, `≤ 6 дБ` — WARN, больше — FAIL.
Это не «звучит/не звучит»: это расстояние спектральных огибающих. Решение о
тембре остаётся за композитором и арт-директором.

---

## 5. Схема `orch-render-audit/1` — аудит внешнего рендера

Пишет `harness.render_audit.run_audit` / `python -m harness.render_audit`.
Зачем: музыкант сдаёт не Python-модель, а WAV из DAW; до этого модуля обвязка
такой файл заверять не умела.

Ключи: `schema`, `generated_at`, `argv`, `file`, `family`, `measurements`,
`refs`, `checks`, `verdict`, `artifacts`, `timing_s`.

`measurements`: `fs`, `channels`, `duration_s`, `peak_dbfs`, `rms_dbfs`,
`clip_fraction` (доля |x| ≥ 0.999), `dc_offset`, `band_energy_pct` (5 полос
60 Гц…20 кГц), `spectral_centroid_hz`, `first_attack_ms` (10→90 % огибающей
первой ноты), `n_onsets`, `first_onsets_s`.

Проверки: `render.peak_dbfs`, `render.silence`, `render.clip_fraction`,
`render.dc_offset`, `render.band_60_250/250_800/800_2000/2000_5000`,
`render.attack_ms`, `render.refs.ltas`. Полосы рендера — `WARN` при выходе из
коридора (рендер может быть миксом/обработанным сигналом), клиппинг и тишина —
`FAIL`.

Отчёты: `<label>_render_report.json` / `.md` в `--out-dir`
(по умолчанию `renders/harness`). Коды выхода: `0` — отчёт собран, `1` —
`--strict` и есть FAIL, `2` — файл не читается.

---

### 5.1. Схема `orch-realism/1` — мультиосевая валидация реалистичности

Пишет `harness.realism` (`validate_wav_realism`,
`validate_instrument_realism`, `validate_project_suite`) и CLI
`python -m harness.realism`.

Зачем: `orch-harness/1` и `orch-render-audit/1` проверяют базовый баланс и
одиночные открытые ноты, но не отлавливают статичную «роботизированность»
сустейна, плоское M/S псевдо-стерео, синтетические импульсные щелчки в
kargyraa/subharmonics, провал ВЧ-воздуха (`hf_air_delta_db`), дисбаланс
излучения `radiation_hi_lo_ratio` и фразовую динамику `phrase_detache.wav`.

5 ортогональных осей (`compute_realism_score`):

* **timbre** (30 %): CPP (`realism.timbre.cpp_db`), Bark 24-band LSD
  (`realism.timbre.bark_lsd_db`), MR-STFT (`realism.timbre.mr_stft_db`),
  squillo (`realism.timbre.squillo_db`), перекос излучения
  (`realism.timbre.radiation_hi_lo_ratio`), Bark LSD до `voicebook`
  (`realism.timbre.voicebook_bark_lsd`);
* **texture** (20 %): ВЧ смычкового/дыхательного шума к гармоникам
  (`realism.texture.hf_noise_to_harmonic`), ВЧ-крест субгармонических щелчков
  (`realism.texture.kargyraa_click_crest`), дельта «воздуха» >8 кГц
  (`realism.texture.hf_air_delta_db`);
* **articulation** (15 %): время атаки (`realism.articulation.attack_ms`),
  фразовый динамический контраст (`realism.articulation.phrase_contrast_db`),
  сравнение с `phrase_detache.wav` (`realism.articulation.phrase_ref_bark_lsd`);
* **liveliness** (20 %): модуляция огибающей сустейна
  (`realism.liveliness.sustain_mod`), CV спектрального центроида
  (`realism.liveliness.centroid_cv`), питч-джиттер в центах
  (`realism.liveliness.pitch_jitter_cents`);
* **spatial** (15 %): число активных стерео-полос
  (`realism.spatial.stereo_bands`), IACC (`realism.spatial.iacc`), ранние
  отражения (`realism.spatial.early_reflections`).

Офлайн-правило и `SKIPPED`: `faster_whisper` (`local_files_only=True`) и
сравнение с `voicebook/voice_data_prepared` выполняются только при
`--run-neural` (или явном вызове); при отсутствии локального кэша/корпуса
выдают `SKIPPED` без сетевых обращений. Все числа в JSON строго конечны
(`allow_nan=False`).

Отчёты: `realism_suite_report.json` / `.md`, `<inst>_realism.json` / `.md`,
`<label>_realism_report.json` / `.md` в `--out-dir` (`renders/harness`).

---

## 6. CLI-матрица

| команда | что делает | коды |
|---|---|---|
| `python -m harness.audit <toml> [--run-rust] [--refs DIR] [--no-refs] [--strict]` | полный аудит инструмента, JSON+MD | 0 — ок, 1 — strict+FAIL, 2 — ошибка |
| `python -m harness.refs scan\|lock\|verify\|where [--family F]` | реестр рефов | 0/1/2 |
| `python -m harness.render_audit <wav> [--family F] [--refs DIR] [--strict]` | аудит рендера | 0/1/2 |
| `python -m harness.realism --suite\|--wav F\|--instrument T\|--models [--run-neural] [--quick] [--strict]` | валидация реалистичности (`orch-realism/1`), JSON+MD | 0 — ок, 1 — strict+FAIL, 2 — ошибка |
| `cd lab && python -m pytest tests` | гейты обвязки | 0/1 |

Аудит по умолчанию **не** запускает Rust-бенч (`--run-rust` явно) и **не**
падает на отсутствии рефов: обвязка должна работать на чистой машине и в CI
(там рефов нет — `refs: SKIPPED`, вердикт считается по остальным проверкам).

---

## 7. Правила расширения

1. Новые проверки — только с новым `id`; существующие id не переименовывать и
   не удалять (на них завязаны тесты и история отчётов).
2. Новые поля в отчёт — аддитивно; изменение смысла существующего поля — новый
   `schema`.
3. Любое число в отчёте обязано быть конечным; `null` — это «не измерено»,
   с причиной в `message`.
4. `skipped` не маскируется под `PASS`: если данных нет — `SKIPPED`.
5. Никаких сетевых вызовов и платных сервисов внутри обвязки. Рефы — файлами.
6. `lab/harness/*` не должен импортировать `orch` на уровне модуля (кроме
   `audit.py`).
7. Каждая новая проверка покрывается тестом в `lab/tests/` (в т.ч. «нет
   данных → SKIPPED/дефолт», а не исключение).

---

## 8. Changelog

**0.3.0 (2026-11-15)** — мультиосевая валидация реалистичности (`orch-realism/1`):

* `harness/targets.py`: добавлены `RealismTargets`, `REALISM_TARGETS`,
  `realism_targets_for` (включая семейство `voice`);
* `harness/realism.py`: 5-осевой валидатор реалистичности (`timbre`,
  `texture`, `articulation`, `liveliness`, `spatial`), `stack_models_catalog()`
  (разбор 12 моделей стека), Bark 24-band & MR-STFT, CPP/squillo, детектор
  щелчков kargyraa, сравнение с `phrase_detache.wav`, офлайн neural-критики
  (`voicebook` + `faster-whisper` с `local_files_only=True`), единый свит
  `validate_project_suite` и CLI `python -m harness.realism`;
* `lab/tests/test_realism.py`: модульные и интеграционные гейты для
  `orch-realism/1`.

**0.2.0 (2026-11-09)** — доступ к рефам и заверение рендеров:

* `harness/refs.py`: реестр, разбор имён, проверка высоты, автопоиск каталога,
  замок `REFS.lock.json` (sha256 + лицензии);
* `ref_compare.compare_refs`: сравнение «нота в ноту» вместо «один синтез на
  все рефы»; пары без синтеза честно `SKIPPED_NO_SYNTH`;
* `audit`: авто-поиск рефов, проверки `refs.registry` / `refs.lock` /
  `refs.ltas`, статус `SKIPPED` в проверках и вердикте, флаги `--refs` /
  `--no-refs`, расширенный раздел «Референсы» в Markdown;
* `harness/render_audit.py`: аудит внешнего WAV-рендера (плагин/DAW);
* `HARNESS-CONTRACT.md` — этот документ (на него ссылался код, но его не было).

**0.1.0 (2026-11-08)** — базовый пакет: `wav_io`, `targets`, `ref_compare`,
`audit`, `orch-bench` и тесты.
