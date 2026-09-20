//! Нелинейное трение смычка — единственное нелинейное место движка.
//!
//! Построение Фридлендера: скорость поверхности струны в точке контакта
//! складывается из свободного движения и отклика на силу того же отсчёта,
//! `v = v_free + f * Y`. Пересечение этой прямой нагрузки с гиперболической
//! характеристикой Штрибека сводится к КВАДРАТНОМУ уравнению и берётся точно,
//! без итераций — около шести операций на отсчёт.
//!
//! Порт `lab/orch/bow.py::solve_friction`; сверяется отсчёт в отсчёт.

/// Канифоль: характеристика трения волоса о струну.
#[derive(Clone, Copy, Debug)]
pub struct Rosin {
    /// Коэффициент покоя (сцепление).
    pub mu_s: f64,
    /// Коэффициент скольжения на большой скорости.
    pub mu_d: f64,
    /// Характерная скорость перехода, м/с.
    pub v0: f64,
}

impl Default for Rosin {
    fn default() -> Self {
        Self {
            mu_s: 0.85,
            mu_d: 0.28,
            v0: 0.02,
        }
    }
}

impl Rosin {
    /// Коэффициент трения от относительной скорости (закон Штрибека).
    pub fn mu(&self, v_rel: f64) -> f64 {
        self.mu_d + (self.mu_s - self.mu_d) / (1.0 + v_rel.abs() / self.v0)
    }
}

/// Результат решения контакта.
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    /// Сила трения, Н.
    pub force: f64,
    /// Относительная скорость смычок–струна, м/с. Ноль означает прилипание.
    pub v_rel: f64,
    pub sticking: bool,
}

/// Пересечение прямой нагрузки с кривой трения.
///
/// `dv` — разность скоростей смычка и свободного движения струны.
/// `admittance` — ПОЛНАЯ проводимость контакта (поперечная плюс торсионная).
/// `prev_v_rel` разрешает гистерезис, когда корней два.
pub fn solve(
    dv: f64,
    normal_force: f64,
    admittance: f64,
    rosin: &Rosin,
    prev_v_rel: f64,
) -> Contact {
    if admittance <= 0.0 {
        return Contact {
            force: 0.0,
            v_rel: 0.0,
            sticking: true,
        };
    }

    let f_stick = dv / admittance;
    if f_stick.abs() <= rosin.mu_s * normal_force {
        return Contact {
            force: f_stick,
            v_rel: 0.0,
            sticking: true,
        };
    }

    let s = if dv >= 0.0 { 1.0 } else { -1.0 };
    let d = dv.abs();

    // Подстановка u = 1 + x/v0 приводит пересечение к квадратному уравнению:
    //   v0 u^2 + u (Y F mu_d - D - v0) + Y F (mu_s - mu_d) = 0
    let v0 = rosin.v0;
    let a = v0;
    let b = admittance * normal_force * rosin.mu_d - d - v0;
    let c = admittance * normal_force * (rosin.mu_s - rosin.mu_d);
    let disc = b * b - 4.0 * a * c;

    let mut x = if disc < 0.0 {
        d
    } else {
        let root = disc.sqrt();
        let u1 = (-b + root) / (2.0 * a);
        let u2 = (-b - root) / (2.0 * a);
        let prev = prev_v_rel.abs();
        match (u1 >= 1.0, u2 >= 1.0) {
            (true, true) => {
                let x1 = v0 * (u1 - 1.0);
                let x2 = v0 * (u2 - 1.0);
                // Две ветви — гистерезис: остаёмся ближе к предыдущему состоянию.
                if (x1 - prev).abs() <= (x2 - prev).abs() {
                    x1
                } else {
                    x2
                }
            }
            (true, false) => v0 * (u1 - 1.0),
            (false, true) => v0 * (u2 - 1.0),
            (false, false) => d,
        }
    };

    x = x.clamp(0.0, d);
    Contact {
        force: (dv - s * x) / admittance,
        v_rel: s * x,
        sticking: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sticks_while_force_fits_under_the_static_limit() {
        let r = Rosin::default();
        let c = solve(0.05, 10.0, 0.144, &r, 0.0);
        assert!(c.sticking);
        assert_eq!(c.v_rel, 0.0);
        assert!((c.force - 0.05 / 0.144).abs() < 1e-12);
        assert!(c.force.abs() <= r.mu_s * 10.0);
    }

    #[test]
    fn slip_solution_lies_on_both_curves() {
        let r = Rosin::default();
        let y = 0.144;
        for dv in [0.3, 0.6, 1.2, -0.45] {
            let c = solve(dv, 1.0, y, &r, 0.0);
            assert!(!c.sticking, "dv = {dv}");
            let friction = r.mu(c.v_rel) * c.v_rel.signum();
            let load = (dv - c.v_rel) / y;
            assert!(
                (c.force - load).abs() < 1e-9,
                "не на прямой нагрузки при dv = {dv}"
            );
            assert!(
                (c.force - friction).abs() < 1e-6,
                "не на кривой трения при dv = {dv}"
            );
        }
    }

    #[test]
    fn slip_follows_the_bow_direction() {
        let r = Rosin::default();
        assert!(solve(0.8, 1.0, 0.144, &r, 0.0).v_rel > 0.0);
        assert!(solve(-0.8, 1.0, 0.144, &r, 0.0).v_rel < 0.0);
    }

    #[test]
    fn friction_curve_falls_with_speed() {
        let r = Rosin::default();
        assert!((r.mu(0.0) - r.mu_s).abs() < 1e-15);
        assert!(r.mu(0.1) < r.mu(0.01));
        assert!(r.mu(10.0) > r.mu_d);
    }
}
