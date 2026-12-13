pub struct MadScratch {
    e_sq: Vec<f32>,
    dot: Vec<f32>,
    norm2_sq: Vec<f32>,
    bc_num: Vec<f32>,
    bc_den: Vec<f32>,
}

impl MadScratch {
    pub fn new(time_steps: usize) -> Self {
        Self {
            e_sq: Vec::with_capacity(time_steps),
            dot: Vec::with_capacity(time_steps),
            norm2_sq: Vec::with_capacity(time_steps),
            bc_num: Vec::with_capacity(time_steps),
            bc_den: Vec::with_capacity(time_steps),
        }
    }
}

/// Compute `[emad, smad, bcmad]` in a single pass over SoA `data` (`[bands, n]`).
#[inline]
pub fn all_mads_soa(
    data: &[f32],
    bands: usize,
    n: usize,
    gm: &[f32],
    emad_scale: f32,
    scratch: &mut MadScratch,
) -> [f32; 3] {
    if bands == 0 || n == 0 {
        return [f32::NAN; 3];
    }

    assert!(data.len() >= bands * n && gm.len() >= bands);

    scratch.e_sq.resize(n, 0.0);
    scratch.dot.resize(n, 0.0);
    scratch.norm2_sq.resize(n, 0.0);
    scratch.bc_num.resize(n, 0.0);
    scratch.bc_den.resize(n, 0.0);

    let e_sq = &mut scratch.e_sq[..n];
    let dot = &mut scratch.dot[..n];
    let norm2_sq = &mut scratch.norm2_sq[..n];
    let bc_num = &mut scratch.bc_num[..n];
    let bc_den = &mut scratch.bc_den[..n];

    let g0 = gm[0];
    let mut norm_1_sq = g0 * g0;
    let row0 = &data[0..n];
    assert!(
        row0.len() == n
            && e_sq.len() == n
            && dot.len() == n
            && norm2_sq.len() == n
            && bc_num.len() == n
            && bc_den.len() == n
    );

    for t in 0..n {
        let x = row0[t];
        let diff = x - g0;
        e_sq[t] = diff * diff;
        dot[t] = x * g0;
        norm2_sq[t] = x * x;
        bc_num[t] = diff.abs();
        bc_den[t] = (x + g0).abs();
    }

    for b in 1..bands {
        let gb = gm[b];
        norm_1_sq += gb * gb;
        let row = &data[b * n..(b + 1) * n];
        assert!(row.len() == n);

        for t in 0..n {
            let x = row[t];
            let diff = x - gb;
            e_sq[t] += diff * diff;
            dot[t] += x * gb;
            norm2_sq[t] += x * x;
            bc_num[t] += diff.abs();
            bc_den[t] += (x + gb).abs();
        }
    }

    // Defer sqrt until after quickselect so only the 1-2 median elements need sqrt.
    let emad = match select_median_elements(e_sq) {
        Some((mid, Some(prev))) => 0.5 * (mid.sqrt() + prev.sqrt()) * emad_scale,
        Some((mid, None)) => mid.sqrt() * emad_scale,
        None => f32::NAN,
    };

    let norm_1 = norm_1_sq.sqrt();
    for t in 0..n {
        dot[t] = 1.0 - (dot[t] / (norm_1 * norm2_sq[t].sqrt()));
    }
    let smad = median_in_place(dot);

    for t in 0..n {
        bc_num[t] /= bc_den[t];
    }
    let bcmad = median_in_place(bc_num);

    [emad, smad, bcmad]
}

#[inline]
fn select_median_elements(buf: &mut [f32]) -> Option<(f32, Option<f32>)> {
    let mut len = 0;
    for i in 0..buf.len() {
        let v = buf[i];
        if !v.is_nan() {
            buf[len] = v;
            len += 1;
        }
    }
    if len == 0 {
        return None;
    }

    let slice = &mut buf[..len];
    let idx = len / 2;
    let (left, &mut mid, _) = slice.select_nth_unstable_by(idx, f32::total_cmp);
    if len % 2 == 0 {
        let prev = left.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        Some((mid, Some(prev)))
    } else {
        Some((mid, None))
    }
}

#[inline]
fn median_in_place(buf: &mut [f32]) -> f32 {
    match select_median_elements(buf) {
        Some((mid, Some(prev))) => 0.5 * (mid + prev),
        Some((mid, None)) => mid,
        None => f32::NAN,
    }
}
