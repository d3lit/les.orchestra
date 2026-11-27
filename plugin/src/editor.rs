//! Панель плагина: пять секций на тёмном дереве, крутилки как точёные диски.
//!
//! Редактор живёт в UI-потоке хоста и только показывает те же 11 параметров,
//! что видит Ableton. Автоматизация, пресеты и откат идут через `ParamSetter`.
//!
//! Вёрстка — сетка, не поток: каждая колонка три ячейки одной высоты, крутилки
//! соседних секций стоят на одной линии. Подписи рисуются в ячейке, не через
//! `ui.label`, чтобы ничего не переносилось и не разъезжалось.
use std::f32::consts::PI;
use std::sync::Arc;
use nih_plug::prelude::{Editor, Param, ParamSetter};
use nih_plug_egui::egui::{
    self, Align2, Color32, CornerRadius, FontId, Frame, Margin, Pos2, Rect, Sense, Stroke,
    TextFormat, Ui, Vec2,
};
use nih_plug_egui::{create_egui_editor, EguiState};
use crate::{InstrumentKind, OrchParams, Technique};
pub const WINDOW_WIDTH: u32 = 720;
pub const WINDOW_HEIGHT: u32 = 380;
const WOOD: Color32 = Color32::from_rgb(0x12, 0x0e, 0x0a);
const PANEL: Color32 = Color32::from_rgb(0x1d, 0x17, 0x12);
const FRAME: Color32 = Color32::from_rgb(0x3a, 0x2c, 0x1e);
const BRASS: Color32 = Color32::from_rgb(0xc9, 0x8a, 0x3d);
const BRASS_LIT: Color32 = Color32::from_rgb(0xe8, 0xc0, 0x78);
const TEXT: Color32 = Color32::from_rgb(0xcd, 0xb9, 0xa0);
const MUTED: Color32 = Color32::from_rgb(0x8a, 0x73, 0x60);
const WOOD_RING: Color32 = Color32::from_rgb(0x2a, 0x1f, 0x16);
const WOOD_CORE: Color32 = Color32::from_rgb(0x18, 0x12, 0x0d);
const OUTER_PAD: f32 = 12.0;
const COL_GAP: f32 = 8.0;
const HEADER_H: f32 = 32.0;
const TITLE_H: f32 = 22.0;
const ROWS: f32 = 3.0;
const KNOB_D: f32 = 52.0;
/// Семь часов → пять часов по часовой: полный ход крутилки.
const KNOB_START: f32 = PI * 0.75;
const KNOB_SWEEP: f32 = PI * 1.5;
pub fn default_state() -> Arc<EguiState> {
    EguiState::from_size(WINDOW_WIDTH, WINDOW_HEIGHT)
}
pub fn create(params: Arc<OrchParams>) -> Option<Box<dyn Editor>> {
    let state = params.editor_state.clone();
    create_egui_editor(
        state,
        (),
        |ctx, _| apply_theme(ctx),
        move |ctx, setter, _| draw(ctx, setter, &params),
    )
}
/// Угол указателя по нормализованному значению параметра.
pub(crate) fn knob_angle(normalized: f32) -> f32 {
    KNOB_START + KNOB_SWEEP * normalized.clamp(0.0, 1.0)
}
fn apply_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = WOOD;
    visuals.window_fill = WOOD;
    visuals.extreme_bg_color = WOOD;
    visuals.override_text_color = Some(TEXT);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, FRAME);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    visuals.selection.stroke = Stroke::new(1.0_f32, BRASS);
    ctx.set_visuals(visuals);
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::ZERO;
    style.spacing.window_margin = Margin::same(0);
    style.spacing.indent = 0.0;
    ctx.set_style(style);
}
fn draw(ctx: &egui::Context, setter: &ParamSetter, params: &OrchParams) {
    egui::CentralPanel::default()
        .frame(Frame::new().fill(WOOD).inner_margin(OUTER_PAD))
        .show(ctx, |ui| {
            header(ui, params.kind.value());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                for (kind, label) in [
                    (InstrumentKind::Contrabass, "Contrabass"),
                    (InstrumentKind::Cello, "Cello"),
                    (InstrumentKind::HumanVoice, "Human Voice · experimental"),
                ] {
                    if ui.selectable_label(params.kind.value() == kind, label).clicked() {
                        setter.begin_set_parameter(&params.kind);
                        setter.set_parameter(&params.kind, kind);
                        setter.end_set_parameter(&params.kind);
                    }
                }
            });
            if params.kind.value() == InstrumentKind::HumanVoice {
                voice_panel(ui, setter, params);
                return;
            }
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                ui.label("TECHNIQUE");
                for (technique, label, hint) in [
                    (Technique::Arco, "Arco", "Bowed sustain. Position controls contact along the string."),
                    (Technique::SulTasto, "Sul tasto", "Bow over the fingerboard: softer tone. Position fine-tunes contact."),
                    (Technique::SulPonticello, "Sul ponticello", "Bow near the bridge: brighter tone. Position fine-tunes contact."),
                    (Technique::Pizzicato, "Pizzicato", "Pull and release the string. Velocity scales strength; note-off damps the string. Applies to new notes."),
                ] {
                    if ui.selectable_label(params.technique.value() == technique, label).on_hover_text(hint).clicked() {
                        setter.begin_set_parameter(&params.technique);
                        setter.set_parameter(&params.technique, technique);
                        setter.end_set_parameter(&params.technique);
                    }
                }
            });
            let pizz = params.technique.value() == Technique::Pizzicato;
            ui.label(if pizz { "New note: pluck | Hold: natural decay | Note-off: damp | Velocity: strength" } else { "Hold notes to bow | Pressure: weight | Speed: energy | CC74/MPE Y: contact" });
            ui.add_space(10.0);
            let cols = 5.0;
            let col_w = ((ui.available_width() - COL_GAP * (cols - 1.0)) / cols).floor();
            let cell_h = ((ui.available_height() - TITLE_H) / ROWS).floor();
            let panel_h = TITLE_H + cell_h * ROWS;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = COL_GAP;
                panel(ui, col_w, panel_h, if pizz { "PLUCK" } else { "BOW" }, |ui| {
                    if pizz {
                        knob_cell(ui, cell_h, setter, &params.pluck_position, "position");
                        knob_cell(ui, cell_h, setter, &params.pluck_strength, "strength");
                        empty_cell(ui, cell_h);
                    } else {
                    knob_cell(ui, cell_h, setter, &params.bow_position, "position");
                    knob_cell(ui, cell_h, setter, &params.force_scale, "pressure");
                    knob_cell(ui, cell_h, setter, &params.bow_speed, "speed");
                    }
                });
                panel(ui, col_w, panel_h, "ROSIN", |ui| {
                    knob_cell(ui, cell_h, setter, &params.rosin_grip, "grip");
                    knob_cell(ui, cell_h, setter, &params.rosin_slip, "slip");
                    knob_cell(ui, cell_h, setter, &params.rosin_knee, "knee");
                });
                panel(ui, col_w, panel_h, "BODY", |ui| {
                    knob_cell(ui, cell_h, setter, &params.body_damping, "damping");
                    empty_cell(ui, cell_h);
                    empty_cell(ui, cell_h);
                });
                panel(ui, col_w, panel_h, "NOTE", |ui| {
                    knob_cell(ui, cell_h, setter, &params.attack, "attack");
                    knob_cell(ui, cell_h, setter, &params.release, "release");
                    empty_cell(ui, cell_h);
                });
                panel(ui, col_w, panel_h, "MASTER", |ui| {
                    knob_cell(ui, cell_h, setter, &params.master_tune, "tune");
                    knob_cell(ui, cell_h, setter, &params.gain, "gain");
                    empty_cell(ui, cell_h);
                });
            });
        });
}
fn voice_panel(ui: &mut Ui, setter: &ParamSetter, params: &OrchParams) {
    ui.label("Mono voice · MIDI pitch / velocity · A—E—I—O—U · Tract independent of pitch");
    egui::ScrollArea::vertical().show(ui, |ui| {
        for (label, param, hint) in [
            (
                "Vowel",
                &params.human.vowel,
                "Continuous A / E / I / O / U path",
            ),
            (
                "Tract scale",
                &params.human.tract,
                "Higher = smaller acoustic tract, higher formants",
            ),
            (
                "Breath",
                &params.human.breath,
                "Air turbulence mixed into the glottal source",
            ),
            (
                "Whisper",
                &params.human.whisper,
                "At 1 the periodic source is removed",
            ),
            (
                "Register shape",
                &params.human.register,
                "Modal-to-head pulse shape; no anatomical register simulation yet",
            ),
            (
                "Fry",
                &params.human.fry,
                "Irregular short pulses; not tissue and not a pitch drop",
            ),
            (
                "Vibrato",
                &params.human.vibrato,
                "Pitch modulation, up to 70 cents at 5.5 Hz",
            ),
            ("Tremor", &params.human.tremor, "Slow intensity modulation"),
            (
                "Roughness",
                &params.human.roughness,
                "Smoothed stochastic pitch variation",
            ),
            (
                "False folds",
                &params.human.folds,
                "70 Hz fold locked to every second glottal pulse; not a pitch drop",
            ),
            (
                "Kargyraa",
                &params.human.kargyraa,
                "Drone near 70 Hz under the played note; the note stays one locked partial",
            ),
            (
                "Nasal resonance",
                &params.human.nasality,
                "Additional nasal mode; full nasal branch is not implemented",
            ),
            (
                "Formant focus",
                &params.human.focus,
                "Narrower resonance bandwidths; not a validated sygyt model",
            ),
            (
                "Consonant burst",
                &params.human.consonant,
                "Onset click plus a held hiss; not text-to-speech",
            ),
            ("Attack", &params.attack, "Airflow onset time"),
            ("Release", &params.release, "Airflow release time"),
            ("Tune", &params.master_tune, "Pitch fine tuning in cents"),
            ("Gain", &params.gain, "Output level"),
        ] {
            ui.horizontal(|ui| {
                ui.add_sized([145.0, 20.0], egui::Label::new(label))
                    .on_hover_text(hint);
                ui.add(nih_plug_egui::widgets::ParamSlider::for_param(
                    param, setter,
                ))
                .on_hover_text(hint);
            });
        }
    });
}
fn header(ui: &mut Ui, kind: InstrumentKind) {
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), HEADER_H), Sense::hover());
    let painter = ui.painter_at(rect);
    let mut job = egui::text::LayoutJob::default();
    job.append(
        "ORCHESTRA",
        0.0,
        TextFormat {
            font_id: FontId::proportional(14.0),
            color: BRASS_LIT,
            extra_letter_spacing: 2.4,
            ..Default::default()
        },
    );
    let title = painter.layout_job(job);
    let title_pos = Pos2::new(rect.left(), rect.center().y - title.size().y * 0.5 - 1.0);
    painter.galley(title_pos, title, BRASS_LIT);
    let strings = Rect::from_center_size(
        Pos2::new(rect.right() - 22.0, rect.center().y),
        Vec2::new(40.0, 14.0),
    );
    painter.text(
        Pos2::new(strings.left() - 10.0, rect.center().y),
        Align2::RIGHT_CENTER,
        match kind {
            InstrumentKind::Contrabass => "contrabass",
            InstrumentKind::Cello => "cello",
            InstrumentKind::HumanVoice => "human voice",
        },
        FontId::proportional(11.0),
        MUTED,
    );
    if kind == InstrumentKind::Contrabass || kind == InstrumentKind::Cello {
        draw_strings(&painter, strings);
    }
    painter.hline(
        rect.left()..=rect.right(),
        rect.bottom() - 1.0,
        Stroke::new(1.0_f32, FRAME),
    );
}
/// Четыре струны в шапке — вид со стороны басиста: E A D G, слева направо.
fn draw_strings(painter: &egui::Painter, rect: Rect) {
    let thicknesses = [2.2_f32, 1.7, 1.3, 1.0];
    let n = thicknesses.len() as f32;
    for (i, w) in thicknesses.iter().enumerate() {
        let x = rect.left() + rect.width() * (i as f32 + 0.5) / n;
        painter.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            Stroke::new(*w, BRASS.gamma_multiply(0.55 + 0.1 * i as f32)),
        );
    }
}
fn panel(ui: &mut Ui, width: f32, height: f32, title: &str, add: impl FnOnce(&mut Ui)) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, height),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            Frame::new()
                .fill(PANEL)
                .stroke(Stroke::new(1.0_f32, FRAME))
                .inner_margin(Margin::symmetric(4, 0))
                .corner_radius(CornerRadius::same(2))
                .show(ui, |ui| {
                    let (title_rect, _) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), TITLE_H),
                        Sense::hover(),
                    );
                    ui.painter().text(
                        title_rect.center(),
                        Align2::CENTER_CENTER,
                        title,
                        FontId::proportional(10.0),
                        MUTED,
                    );
                    ui.painter().hline(
                        title_rect.x_range(),
                        title_rect.bottom() - 1.0,
                        Stroke::new(1.0_f32, FRAME.gamma_multiply(0.7)),
                    );
                    add(ui);
                });
        },
    );
}
fn empty_cell(ui: &mut Ui, height: f32) {
    ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
}
fn knob_cell(ui: &mut Ui, height: f32, setter: &ParamSetter, param: &impl Param, label: &str) {
    ui.add(ParamKnob {
        param,
        setter,
        label,
        size: Vec2::new(ui.available_width(), height),
    });
}
struct ParamKnob<'a, P: Param> {
    param: &'a P,
    setter: &'a ParamSetter<'a>,
    label: &'a str,
    size: Vec2,
}
impl<P: Param> ParamKnob<'_, P> {
    fn normalized(&self) -> f32 {
        self.param.modulated_normalized_value()
    }
    fn begin_drag(&self) {
        self.setter.begin_set_parameter(self.param);
    }
    fn end_drag(&self) {
        self.setter.end_set_parameter(self.param);
    }
    fn set_normalized(&self, normalized: f32) {
        let value = self.param.preview_plain(normalized);
        if value != self.param.modulated_plain_value() {
            self.setter.set_parameter(self.param, value);
        }
    }
    fn reset(&self) {
        self.setter
            .set_parameter(self.param, self.param.default_plain_value());
    }
}
impl<P: Param> egui::Widget for ParamKnob<'_, P> {
    fn ui(self, ui: &mut Ui) -> egui::Response {
        let (rect, mut response) = ui.allocate_exact_size(self.size, Sense::click_and_drag());
        let id = response.id;
        if response.drag_started() {
            self.begin_drag();
            ui.data_mut(|d| {
                d.insert_temp(id.with("start"), self.normalized());
                d.insert_temp(id.with("acc"), 0.0f32);
            });
        }
        if response.dragged() {
            let acc = ui.data(|d| d.get_temp::<f32>(id.with("acc")).unwrap_or(0.0))
                + response.drag_delta().y;
            ui.data_mut(|d| d.insert_temp(id.with("acc"), acc));
            let start = ui
                .data(|d| d.get_temp::<f32>(id.with("start")))
                .unwrap_or_else(|| self.normalized());
            let scale = if ui.input(|i| i.modifiers.shift) {
                0.0015
            } else {
                1.0 / 150.0
            };
            self.set_normalized((start - acc * scale).clamp(0.0, 1.0));
            response.mark_changed();
        }
        if response.drag_stopped() {
            self.end_drag();
        }
        if response.double_clicked() || (response.clicked() && ui.input(|i| i.modifiers.command)) {
            self.begin_drag();
            self.reset();
            self.end_drag();
            response.mark_changed();
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.begin_drag();
                let step = if ui.input(|i| i.modifiers.shift) {
                    0.002
                } else {
                    0.02
                };
                self.set_normalized((self.normalized() + scroll.signum() * step).clamp(0.0, 1.0));
                self.end_drag();
                response.mark_changed();
            }
        }
        if ui.is_rect_visible(rect) {
            let diameter = knob_diameter(rect.height());
            let disk = Rect::from_center_size(
                Pos2::new(rect.center().x, rect.top() + 8.0 + diameter * 0.5),
                Vec2::splat(diameter),
            );
            draw_knob(
                ui,
                disk,
                self.normalized(),
                response.hovered() || response.dragged(),
            );
            let painter = ui.painter();
            let label_y = disk.bottom() + 4.0;
            painter.text(
                Pos2::new(rect.center().x, label_y),
                Align2::CENTER_TOP,
                self.label,
                FontId::proportional(11.0),
                TEXT,
            );
            painter.text(
                Pos2::new(rect.center().x, label_y + 13.0),
                Align2::CENTER_TOP,
                self.param.to_string(),
                FontId::monospace(10.0),
                MUTED,
            );
        }
        response
    }
}
fn knob_diameter(cell_height: f32) -> f32 {
    (cell_height - 40.0).clamp(0.0, KNOB_D)
}
fn draw_knob(ui: &Ui, rect: Rect, normalized: f32, active: bool) {
    let painter = ui.painter();
    let center = rect.center();
    let radius = rect.width() * 0.46;
    painter.circle_filled(center, radius, WOOD_RING);
    painter.circle_filled(center, radius * 0.82, WOOD_CORE);
    painter.circle_stroke(
        center,
        radius,
        Stroke::new(1.0_f32, if active { BRASS } else { FRAME }),
    );
    let track = radius * 0.86;
    draw_arc(
        painter,
        center,
        track,
        KNOB_START,
        KNOB_START + KNOB_SWEEP,
        Stroke::new(1.4_f32, FRAME),
    );
    draw_arc(
        painter,
        center,
        track,
        KNOB_START,
        knob_angle(normalized),
        Stroke::new(1.6_f32, if active { BRASS_LIT } else { BRASS }),
    );
    let tip = center + Vec2::angled(knob_angle(normalized)) * (radius * 0.70);
    painter.line_segment([center, tip], Stroke::new(1.5_f32, BRASS_LIT));
    painter.circle_filled(center, 2.2, BRASS_LIT);
}
fn draw_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start: f32,
    end: f32,
    stroke: Stroke,
) {
    if (end - start).abs() < 1e-4 {
        return;
    }
    let steps = ((end - start).abs() / 0.08).ceil().max(4.0) as usize;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let a = start + (end - start) * t;
        pts.push(center + Vec2::angled(a) * radius);
    }
    painter.add(egui::Shape::line(pts, stroke));
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn knob_and_two_labels_fit_compact_rows() {
        for height in [70.0, 75.0, 90.0, 110.0] {
            assert!(8.0 + knob_diameter(height) + 4.0 + 13.0 + 12.0 <= height);
        }
    }
    #[test]
    fn panel_stacks_controls_inside_horizontal_parent() {
        let ctx = egui::Context::default();
        let mut cells = Vec::new();
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(720.0, 380.0))),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        panel(ui, 130.0, 270.0, "BOW", |ui| {
                            for _ in 0..3 {
                                cells.push(
                                    ui.allocate_exact_size(
                                        Vec2::new(ui.available_width(), 75.0),
                                        Sense::hover(),
                                    )
                                    .0,
                                );
                            }
                        });
                    });
                });
            },
        );
        assert_eq!(cells.len(), 3);
        for pair in cells.windows(2) {
            assert!(
                pair[0].bottom() <= pair[1].top(),
                "control rows overlap: {:?}",
                cells
            );
            assert!((pair[0].left() - pair[1].left()).abs() < 0.1);
        }
        assert!(cells.iter().all(|r| r.right() < 150.0));
    }
    #[test]
    fn knob_angle_runs_from_seven_to_five() {
        assert!((knob_angle(0.0) - KNOB_START).abs() < 1e-6);
        assert!((knob_angle(1.0) - (KNOB_START + KNOB_SWEEP)).abs() < 1e-6);
        assert!((knob_angle(0.5) - PI * 1.5).abs() < 1e-6);
    }
    #[test]
    fn editor_window_has_the_designed_size() {
        let state = default_state();
        assert_eq!(state.size(), (WINDOW_WIDTH, WINDOW_HEIGHT));
    }
    #[test]
    fn editor_builds() {
        let params = Arc::new(OrchParams::default());
        assert!(create(params).is_some());
    }
}
