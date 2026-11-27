# les.orchestra

Физически моделируемые инструменты: звук выводится из материала, геометрии и резонаторов,
а не из сэмплов. Первый инструмент — контрабас. Интеграция с Ableton Live и Blender.

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — архитектура и физика
- [docs/PLAN.md](docs/PLAN.md) — план работ по вехам, критерии готовности
- [docs/DECISIONS.md](docs/DECISIONS.md) — журнал решений: где и почему свернули с плана
- [docs/INTEROP.md](docs/INTEROP.md) — OSC-протокол, MPE-маппинг, обмен с Blender
- [docs/PLAYING.md](docs/PLAYING.md) — приёмы в плагине и что они на самом деле делают
- [docs/HUMAN-VOICE-AND-TECHNIQUES.md](docs/HUMAN-VOICE-AND-TECHNIQUES.md) — план голоса и приёмов
- [HARNESS-CONTRACT.md](HARNESS-CONTRACT.md) — контракт измерительной обвязки: схемы отчётов, рефы, рендеры
- [instruments/contrabass.orch.toml](instruments/contrabass.orch.toml) — паспорт контрабаса

## Коротко

Два контура: медленный **компилятор физики** (геометрия и материалы → моды, адмиттансы, фильтры)
и быстрый **движок звука** (волноводы струн + модель смычка + модальный банк корпуса).
Между ними — скомпилированный образ инструмента `.orchimg`.

Корпус один на все струны. В компиляторе струны и корпус — одна связанная задача,
и там симпатический резонанс проверяется. В плагине каждая струна ещё отражается
от подставки сама по себе, силы складываются потом: общей скорости моста нет,
и волчью ноту этого пути закрытой считать нельзя (docs/DECISIONS.md #22).

## Структура

```
core/           Rust: realtime-ядро (волновод, смычок, корпус, компилятор)
plugin/         Rust: обёртка nih-plug → VST3 и CLAP
lab/            Python: эталонная реализация, измерения, рендер
instruments/    паспорта .orch и скомпилированные образы .orchimg
docs/           архитектура, план, решения
```

## Собрать плагин

```bash
cargo build --release -p orch-plugin
```

Готовая библиотека кладётся в бандл VST3 (для Ableton нужен именно он — CLAP
там пока не поддерживается). Образ инструмента вшит в бинарь; свой задаётся
переменной `ORCH_IMAGE`. Один образ играет на 44.1, 48 и 96 кГц: моды корпуса
физические, а фильтр потерь ядро считает под частоту хоста.

Выход откалиброван по ВЕРХУ диапазона: самое громкое, что выжимается из ручек
(четыре струны, быстрый смычок у подставки, цепкая канифоль, звонкий корпус),
садится на −3 dBFS, и перегрузить плагин его собственными настройками нельзя.
Плата — тихая середина: штатная нота идёт около −27 dBFS. Так и выглядит
инструмент с тридцатью децибелами динамики; громкость поднимается ручкой.

Аккорд занимает разные струны: нота идёт на свободную, а не на «правильную»,
как и делает живой контрабасист. Больше четырёх нот контрабас не держит.

Волос — пружина k = 2.5e6 Н/м в эталоне и в ядре. Широкую ленту дальше 14 мм
всё ещё не разворачивали: дефолт остаётся `BOW_HAIR_WIDTH`. Атака с пружиной
быстрее, но не десятки миллисекунд (docs/DECISIONS.md #19).

Прижим задаётся положением в клине Шелленга (0 — нижний край, 1 — верхний), а
не множителем: клин узкий, и свободное умножение роняло режим (DECISIONS #15).
Вынесены физические ручки — канифоль (сцепление, скольжение, срыв по Штрибеку),
затухание корпуса, общий подстрой.

Крутилки контроллера назначаются сами: по умолчанию стоит заводская раскладка
Arturia KeyLab Essential mkII, переопределяется переменной `ORCH_CC_MAP` —
таблица в [docs/INTEROP.md](docs/INTEROP.md).

Выразительность: давление MPE идёт в прижим смычка, ось Y (она же CC74) — в
позицию между sul tasto и sul ponticello, подстрой ноты — в скольжение пальца
по грифу. Направление смычка чередуется от ноты к ноте.

## Послушать фразу без хоста

```bash
cargo run --release --bin play -- image=instruments/contrabass.orchimg out=phrase.f64 notes=28,35,40,45
```

## Проверка

CI: `.github/workflows/ci.yml` — clippy, `cargo test --workspace`, pytest.

```bash
cargo test                          # ядро
cd lab && python -m pytest tests    # эталон + сверка Rust с эталоном + обвязка
```

Сверка запускает `cargo build` и сравнивает рендер ядра с эталоном отсчёт в отсчёт.
Без `cargo` эти три теста пропускаются, остальные работают.

## Харнесс: измерительная обвязка

`lab/harness` — приёмочный харнесс: числа вместо «звучит вроде норм».
Контракт — [HARNESS-CONTRACT.md](HARNESS-CONTRACT.md).

```bash
# аудит инструмента: паспорт → корпус → смычок → Rust-ядро → рефы → вердикт
cd lab && python -m harness.audit ../instruments/cello.orch.toml --run-rust
# отчёт: renders/harness/cello-4-4-orchestral_report.{json,md}

# референсные записи настоящей виолончели/контрабаса (LTAS/LSD против живого звука)
python -m harness.refs scan --family cello     # проверка записей и высоты
python -m harness.refs verify                  # сверить с REFS.lock.json
python -m harness.refs lock                    # пересобрать замок

# аудит внешнего рендера (плагин/DAW): уровень, полосы, атака, рефы
python -m harness.render_audit renders/les_orch.wav --family cello
```

Рефы (`lab/refs/<семейство>/`) в git не коммитятся: в `REFS.lock.json` лежат
их sha256 и происхождение (Philharmonia Orchestra Sound Samples, коммерческое
использование разрешено). Нет рефов — аудит честно пишет `refs: SKIPPED` и
работает дальше; для CI есть `--no-refs`.

## Послушать

```bash
cd lab
python render.py ../instruments/contrabass.orch.toml out.wav --seconds 6
python render.py ../instruments/contrabass.orch.toml gliss.wav --string E1 --glide 12
python render.py ../instruments/contrabass.orch.toml body.wav --body --seconds 7
```

## Статус

**VERIFIED 2026-11-27:** `cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test --workspace` (89 core + 30 plugin), `cd lab && python -m pytest tests`
(158 passed, 3 xfailed, 4 xpassed).

**M0–M2 сделаны.** **M3 почти:** Гельмгольц, Шелленг, лента волоса и пружина в
ядре есть; атака и общая подставка (#22) открыты. **M4:** VST3/CLAP играет
контрабас и виолончель (arco / sul tasto / sul ponticello / pizzicato), egui-редактор,
MPE. Human Voice — экспериментальный source-filter (`docs/PLAYING.md`), не биомеханика.

**Harness:** `lab/harness` + `HARNESS-CONTRACT.md`. Аудит 2026-11-10: оба паспорта
`FAIL` по `refs.ltas` (контрабас LSD 15.9 дБ, виолончель 9.6 дБ при пороге WARN 6).
Индекс `orch-realism/1` от 2026-11-15 с оценкой 100/100 **не** отменяет этот FAIL —
пороги индекса завышены. Требования композитора: `docs/COMPOSER-NOTES.md`.

Демка в Ableton не записана. Следующий физический рычаг — тембр против рефов и
общая подставка, не новые оси индекса.
