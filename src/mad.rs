use ndarray::{ArrayView, Ix1, Ix2};

pub fn emad(data: ArrayView<f32, Ix2>, gm: ArrayView<f32, Ix1>, weights: Option<&[f32]>) -> f32 {
    let time_steps = data.shape()[0];
    let bands = data.shape()[1];
    let mut dists: Vec<f32> = vec![0.0; time_steps];

    for t in 0..time_steps {
        for band in 0..bands {
            dists[t] += (data[[t, band]] - gm[[band]]).powi(2);
        }
        dists[t] = dists[t].sqrt();
    }

    match weights {
        Some(w) => weighted_median(dists, w),
        None => median(dists),
    }
}

pub fn smad(data: ArrayView<f32, Ix2>, gm: ArrayView<f32, Ix1>, weights: Option<&[f32]>) -> f32 {
    let time_steps = data.shape()[0];
    let bands = data.shape()[1];
    let mut dists: Vec<f32> = vec![0.0; time_steps];

    let mut norm_1 = 0.0;
    for band in 0..bands {
        norm_1 += gm[[band]].powi(2);
    }
    norm_1 = norm_1.sqrt();

    for t in 0..time_steps {
        let mut norm_2 = 0.0;

        for band in 0..bands {
            norm_2 += data[[t, band]].powi(2);
            dists[t] += data[[t, band]] * gm[[band]];
        }
        norm_2 = norm_2.sqrt();
        dists[t] = 1.0 - (dists[t] / (norm_1 * norm_2));
    }

    match weights {
        Some(w) => weighted_median(dists, w),
        None => median(dists),
    }
}

pub fn bcmad(data: ArrayView<f32, Ix2>, gm: ArrayView<f32, Ix1>, weights: Option<&[f32]>) -> f32 {
    let time_steps = data.shape()[0];
    let bands = data.shape()[1];
    let mut dists: Vec<f32> = vec![0.0; time_steps];

    for t in 0..time_steps {
        let mut denom = 0.0;

        for band in 0..bands {
            dists[t] += (data[[t, band]] - gm[[band]]).abs();
            denom += (data[[t, band]] + gm[[band]]).abs();
        }
        dists[t] /= denom;
    }

    match weights {
        Some(w) => weighted_median(dists, w),
        None => median(dists),
    }
}

fn weighted_median(dists: Vec<f32>, weights: &[f32]) -> f32 {
    let mut pairs: Vec<(f32, f64)> = dists
        .into_iter()
        .zip(weights.iter().copied())
        .filter(|&(d, w)| !d.is_nan() && w.is_finite() && w > 0.0)
        .map(|(d, w)| (d, w as f64))
        .collect();

    if pairs.is_empty() {
        return std::f32::NAN;
    }

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let total_w: f64 = pairs.iter().map(|&(_, w)| w).sum();
    let half_w = 0.5 * total_w;
    let tol = 1e-12 * total_w;

    let mut cum_w = 0.0;
    for i in 0..pairs.len() {
        cum_w += pairs[i].1;
        if (cum_w - half_w).abs() <= tol {
            if i + 1 < pairs.len() {
                return 0.5 * (pairs[i].0 + pairs[i + 1].0);
            } else {
                return pairs[i].0;
            }
        } else if cum_w > half_w {
            return pairs[i].0;
        }
    }

    pairs.last().unwrap().0
}

fn median(mut data: Vec<f32>) -> f32 {
    // Filter out NaN values before sorting
    data.retain(|&x| !x.is_nan());

    // Return NaN if no valid values
    if data.len() == 0 {
        return std::f32::NAN;
    }

    data.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = data.len() / 2;

    if data.len() % 2 == 0 {
        return 0.5 * (data[idx] + data[idx - 1]);
    } else {
        return data[idx];
    }
}
