//! Образ инструмента `.orchimg` — то, что компилятор физики отдаёт ядру.
//!
//! Между медленным контуром (геометрия, материалы, FEM, решатель пластин) и
//! быстрым (волноводы, модальный банк) лежит ровно этот файл. Ядро не знает ни
//! про породы дерева, ни про толщину дек: оно получает частоты, декременты,
//! коэффициенты и играет.
//!
//! Формат бинарный и плоский, чтобы загрузка не требовала ни парсера, ни
//! аллокаций сверх самих массивов.
//!
//! ```text
//! "ORCHIMG2"        8 байт
//! f64  fs                            частота, под которую считались таблицы
//! f64  body_area                     м², для модели излучения
//! u32  n_strings
//!   на струну:
//!     f64 f0, mu, tension, length, beta
//!     f64 damp_air, damp_int, q_floor   (q_floor <= 0 — порога нет)
//!     u32 n_taps, затем n_taps f64      — фильтр потерь; 0 значит «посчитай сам»
//!     u8  есть ли кручение
//!     f64 torsion_f0, torsion_z, torsion_q   (только если есть)
//! u32  n_body_modes
//!   f64[n] freqs, f64[n] alphas, f64[n] bridge_amp, f64[n] volume_weight
//! ```
//!
//! Почему в образе лежит и физика затухания, и готовые коэффициенты. Моды
//! корпуса ФИЗИЧЕСКИЕ и от частоты дискретизации не зависят — дискретизация
//! полюсов делается при загрузке. А вот фильтр потерь от неё зависит, и если бы
//! в образе были только коэффициенты, инструмент работал бы ровно на одной
//! частоте. Поэтому физика затухания едет с образом, и ядро пересчитывает
//! фильтр под хозяйскую частоту. Готовые коэффициенты нужны только сверке:
//! там надо сравнивать волновод, а не два независимых проектировщика КИХ.

use std::io::Read;

/// Одна струна в образе.
#[derive(Clone, Debug)]
pub struct StringImage {
    pub f0: f64,
    pub mu: f64,
    pub tension: f64,
    pub length: f64,
    pub beta: f64,
    pub damp_air: f64,
    pub damp_int: f64,
    /// Нижний порог добротности; `None` — порога нет.
    pub q_floor: Option<f64>,
    /// Готовые коэффициенты из образа. Пусто — считать при загрузке.
    pub loss_taps: Vec<f64>,
    pub torsion: Option<TorsionImage>,
}

#[derive(Clone, Copy, Debug)]
pub struct TorsionImage {
    pub f0: f64,
    pub impedance: f64,
    pub q: f64,
}

impl StringImage {
    /// Волновое сопротивление струны.
    pub fn z(&self) -> f64 {
        (self.tension * self.mu).sqrt()
    }

    /// Коэффициенты фильтра потерь для заданной частоты дискретизации.
    ///
    /// Если образ принёс готовые — берём их (режим сверки). Иначе считаем:
    /// порядок подбирается под период петли, чтобы задержка фильтра не съела
    /// саму петлю (docs/DECISIONS.md #11).
    pub fn loss_taps_for(&self, fs: f64) -> Result<Vec<f64>, &'static str> {
        if !self.loss_taps.is_empty() {
            return Ok(self.loss_taps.clone());
        }
        let numtaps = crate::compile::loss_taps_for(fs / self.f0, 0.22, 513);
        crate::compile::design_loop_loss(
            fs,
            self.f0,
            self.damp_air,
            self.damp_int,
            self.q_floor,
            numtaps,
        )
    }
}

/// Модальный банк корпуса в образе.
#[derive(Clone, Debug, Default)]
pub struct BodyImage {
    pub freqs: Vec<f64>,
    pub alphas: Vec<f64>,
    /// Амплитуда моды в точке опоры струн.
    pub bridge_amp: Vec<f64>,
    /// Объёмное смещение моды — монопольная составляющая излучения.
    pub volume_weight: Vec<f64>,
}

impl BodyImage {
    /// Только моды ниже Найквиста заданной частоты.
    ///
    /// Образ несёт физические моды; при игре на низкой частоте верхние просто
    /// не существуют, и оставить их значило бы получить алиасинг.
    pub fn below_nyquist(&self, fs: f64) -> Self {
        let limit = 0.49 * fs;
        let keep: Vec<usize> = self
            .freqs
            .iter()
            .enumerate()
            .filter(|(_, f)| **f > 0.0 && **f < limit)
            .map(|(i, _)| i)
            .collect();
        Self {
            freqs: keep.iter().map(|&i| self.freqs[i]).collect(),
            alphas: keep.iter().map(|&i| self.alphas[i]).collect(),
            bridge_amp: keep.iter().map(|&i| self.bridge_amp[i]).collect(),
            volume_weight: keep.iter().map(|&i| self.volume_weight[i]).collect(),
        }
    }
}

/// Скомпилированный инструмент целиком.
#[derive(Clone, Debug)]
pub struct InstrumentImage {
    pub fs: f64,
    pub body_area: f64,
    pub strings: Vec<StringImage>,
    pub body: BodyImage,
}

const MAGIC: &[u8; 8] = b"ORCHIMG2";

struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        if self.at + n > self.data.len() {
            return Err("образ инструмента оборван");
        }
        let s = &self.data[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }

    fn f64(&mut self) -> Result<f64, &'static str> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<usize, &'static str> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }

    fn u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(1)?[0])
    }

    fn f64s(&mut self, n: usize) -> Result<Vec<f64>, &'static str> {
        let raw = self.take(8 * n)?;
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect())
    }
}

impl InstrumentImage {
    pub fn from_bytes(data: &[u8]) -> Result<Self, &'static str> {
        let mut c = Cursor { data, at: 0 };
        if c.take(8)? != MAGIC {
            return Err("не образ инструмента: неверная сигнатура");
        }

        let fs = c.f64()?;
        let body_area = c.f64()?;
        let n_strings = c.u32()?;
        if n_strings == 0 || n_strings > 16 {
            return Err("неправдоподобное число струн");
        }

        let mut strings = Vec::with_capacity(n_strings);
        for _ in 0..n_strings {
            let f0 = c.f64()?;
            let mu = c.f64()?;
            let tension = c.f64()?;
            let length = c.f64()?;
            let beta = c.f64()?;
            let damp_air = c.f64()?;
            let damp_int = c.f64()?;
            let q_raw = c.f64()?;
            let q_floor = if q_raw > 0.0 { Some(q_raw) } else { None };
            let n_taps = c.u32()?;
            let loss_taps = c.f64s(n_taps)?;
            let torsion = if c.u8()? != 0 {
                Some(TorsionImage {
                    f0: c.f64()?,
                    impedance: c.f64()?,
                    q: c.f64()?,
                })
            } else {
                None
            };
            if !(f0 > 0.0 && mu > 0.0 && tension > 0.0 && length > 0.0) {
                return Err("струна с неположительными параметрами");
            }
            strings.push(StringImage {
                f0,
                mu,
                tension,
                length,
                beta,
                damp_air,
                damp_int,
                q_floor,
                loss_taps,
                torsion,
            });
        }

        let n_modes = c.u32()?;
        let body = BodyImage {
            freqs: c.f64s(n_modes)?,
            alphas: c.f64s(n_modes)?,
            bridge_amp: c.f64s(n_modes)?,
            volume_weight: c.f64s(n_modes)?,
        };
        // Моды корпуса физические; проверка по Найквисту делается при сборке
        // инструмента, потому что частота хоста может отличаться от образной.

        Ok(Self {
            fs,
            body_area,
            strings,
            body,
        })
    }

    pub fn from_file(path: &str) -> Result<Self, String> {
        let mut buf = Vec::new();
        std::fs::File::open(path)
            .map_err(|e| format!("не открыть {path}: {e}"))?
            .read_to_end(&mut buf)
            .map_err(|e| format!("не прочитать {path}: {e}"))?;
        Self::from_bytes(&buf).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal() -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(MAGIC);
        v.extend_from_slice(&48000.0f64.to_le_bytes());
        v.extend_from_slice(&0.5f64.to_le_bytes());
        v.extend_from_slice(&1u32.to_le_bytes());
        for x in [41.2f64, 0.0401, 300.0, 1.05, 0.09, 0.28, 2.8e-6, 0.0] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v.extend_from_slice(&3u32.to_le_bytes());
        for x in [0.1f64, 0.8, 0.1] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v.push(0);
        v.extend_from_slice(&2u32.to_le_bytes());
        for arr in [[100.0f64, 200.0], [1.0, 2.0], [0.5, 0.25], [0.3, 0.1]] {
            for x in arr {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
        v
    }

    #[test]
    fn reads_a_well_formed_image() {
        let img = InstrumentImage::from_bytes(&minimal()).unwrap();
        assert_eq!(img.fs, 48000.0);
        assert_eq!(img.strings.len(), 1);
        assert_eq!(img.strings[0].loss_taps.len(), 3);
        assert!(img.strings[0].torsion.is_none());
        assert_eq!(img.body.freqs.len(), 2);
        assert_eq!(img.body.volume_weight[1], 0.1);
        assert!((img.strings[0].z() - (300.0f64 * 0.0401).sqrt()).abs() < 1e-15);
    }

    #[test]
    fn rejects_a_foreign_file() {
        assert!(InstrumentImage::from_bytes(b"NOTANIMAGE").is_err());
    }

    #[test]
    fn rejects_a_truncated_file() {
        let full = minimal();
        assert!(InstrumentImage::from_bytes(&full[..full.len() - 9]).is_err());
    }

    #[test]
    fn body_drops_modes_above_the_host_nyquist() {
        let body = BodyImage {
            freqs: vec![100.0, 8000.0, 20000.0],
            alphas: vec![1.0, 2.0, 3.0],
            bridge_amp: vec![0.5, 0.4, 0.3],
            volume_weight: vec![0.2, 0.1, 0.05],
        };
        assert_eq!(body.below_nyquist(48000.0).freqs.len(), 3);
        assert_eq!(body.below_nyquist(22050.0).freqs.len(), 2);
        assert_eq!(body.below_nyquist(8000.0).freqs.len(), 1);
    }

    #[test]
    fn carries_the_damping_physics() {
        let img = InstrumentImage::from_bytes(&minimal()).unwrap();
        let s = &img.strings[0];
        assert_eq!(s.damp_air, 0.28);
        assert_eq!(s.damp_int, 2.8e-6);
        assert!(
            s.q_floor.is_none(),
            "нулевой порог означает отсутствие порога"
        );
    }

    #[test]
    fn designs_its_own_filter_when_the_image_has_none() {
        let mut img = InstrumentImage::from_bytes(&minimal()).unwrap();
        img.strings[0].loss_taps.clear();
        // Под разные частоты — разный порядок: период петли другой.
        let a = img.strings[0].loss_taps_for(48000.0).unwrap();
        let b = img.strings[0].loss_taps_for(44100.0).unwrap();
        assert!(a.len() >= 33 && b.len() >= 33);
        assert!(b.len() <= a.len(), "на меньшей частоте петля короче");
    }

    #[test]
    fn ready_made_taps_win_over_designing() {
        let img = InstrumentImage::from_bytes(&minimal()).unwrap();
        let taps = img.strings[0].loss_taps_for(48000.0).unwrap();
        assert_eq!(
            taps.len(),
            3,
            "готовые коэффициенты обязаны браться как есть"
        );
    }
}
