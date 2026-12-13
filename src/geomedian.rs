use ndarray::parallel::prelude::*;
use ndarray::{s, Array, ArrayBase, ArrayView, ArrayViewMut, Axis, Ix1, Ix2, Ix3, Ix4, Zip};
use num_traits::identities::Zero;

use crate::mad;
use rayon;

pub fn geomedian<'a>(
    in_array: ArrayView<'a, f32, Ix4>,
    maxiters: usize,
    eps: f32,
    num_threads: usize,
    scale: f32,
    offset: f32,
    weights: Option<ArrayView<'a, f32, Ix3>>,
) -> (Array<f32, Ix3>, Array<f32, Ix3>) {
    let rows = in_array.shape()[0];
    let columns = in_array.shape()[1];
    let bands = in_array.shape()[2];

    let mut gm: Array<f32, Ix3> = ArrayBase::zeros([rows, columns, bands]);
    let mut mads_array: Array<f32, Ix3> = ArrayBase::zeros([rows, columns, 3]);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .unwrap();
    pool.install(|| {
        if let Some(weights) = weights {
            let iter = Zip::from(gm.axis_iter_mut(Axis(0)))
                .and(in_array.axis_iter(Axis(0)))
                .and(mads_array.axis_iter_mut(Axis(0)))
                .and(weights.axis_iter(Axis(0)));
            iter.into_par_iter()
                .for_each(|(gm, in_arr, mads_arr, w_arr)| {
                    geomedian_column(
                        in_arr,
                        gm,
                        mads_arr,
                        maxiters,
                        eps,
                        scale,
                        offset,
                        Some(w_arr),
                    )
                });
        } else {
            let iter = Zip::from(gm.axis_iter_mut(Axis(0)))
                .and(in_array.axis_iter(Axis(0)))
                .and(mads_array.axis_iter_mut(Axis(0)));
            iter.into_par_iter()
                .for_each(|(gm, in_arr, mads_arr)| {
                    geomedian_column(in_arr, gm, mads_arr, maxiters, eps, scale, offset, None)
                });
        }
    });

    (gm, mads_array)
}

fn geomedian_column<'a>(
    in_array: ArrayView<'a, f32, Ix3>,
    mut gm: ArrayViewMut<f32, Ix2>,
    mut mads_array: ArrayViewMut<f32, Ix2>,
    maxiters: usize,
    eps: f32,
    scale: f32,
    offset: f32,
    weights: Option<ArrayView<'a, f32, Ix2>>,
) {
    let shape = in_array.shape();
    let columns = shape[0];
    let bands = shape[1];
    let time_steps = shape[2];

    let mut data: Array<f32, Ix2> = ArrayBase::zeros([time_steps, bands]);
    let mut valid_weights: Vec<f32> = Vec::with_capacity(time_steps);

    for column in 0..columns {
        let in_array = in_array.index_axis(Axis(0), column);
        let mut gm = gm.index_axis_mut(Axis(0), column);
        let mut mads_array = mads_array.index_axis_mut(Axis(0), column);
        let col_weights = weights.as_ref().map(|w| w.index_axis(Axis(0), column));

        valid_weights.clear();
        let mut data: ArrayViewMut<f32, Ix2> = get_valid_data(
            in_array,
            &mut data,
            scale,
            offset,
            col_weights,
            &mut valid_weights,
        );

        if data.shape()[0] == 0 {
            gm.fill(f32::NAN);
            mads_array.fill(f32::NAN);
            continue;
        }

        if col_weights.is_some() {
            weighted_geomedian_pixel(data.view(), &valid_weights, &mut gm, maxiters, eps);
        } else {
            // seed initialization
            gm.assign(&data.mean_axis(Axis(0)).unwrap());
            geomedian_pixel(data.view(), &mut gm, maxiters, eps);
        }

        let inv_scale = 1.0 / scale;

        for band in 0..bands {
            gm[[band]] = inv_scale * (gm[[band]] - offset);
        }

        for t in 0..data.shape()[0] {
            for band in 0..bands {
                data[[t, band]] = inv_scale * (data[[t, band]] - offset);
            }
        }

        // Set MADs to NaN for a single observation because the stability is unknown
        if data.shape()[0] == 1 {
            mads_array.fill(f32::NAN);
            continue;
        }

        // make immutable view of `gm` (implements `Copy` trait)
        let gm = gm.view();
        let data = data.view();
        let w_slice = if col_weights.is_some() {
            Some(valid_weights.as_slice())
        } else {
            None
        };
        mads_array[[0]] = mad::emad(data, gm, w_slice);
        mads_array[[1]] = mad::smad(data, gm, w_slice);
        mads_array[[2]] = mad::bcmad(data, gm, w_slice);
    }
}

fn get_valid_data<'a>(
    in_array: ArrayView<f32, Ix2>,
    data: &'a mut Array<f32, Ix2>,
    scale: f32,
    offset: f32,
    col_weights: Option<ArrayView<f32, Ix1>>,
    valid_weights: &mut Vec<f32>,
) -> ArrayViewMut<'a, f32, Ix2> {
    // copies the valid data for each (row, column) data from `in_array` to `valid_data
    // and tranposes the band and time dimensions for better cache perfomance

    let bands = in_array.shape()[0];
    let time_steps = in_array.shape()[1];
    let mut idx: usize = 0;

    for t in 0..time_steps {
        let mut w_val = 0.0f32;
        if let Some(w_arr) = col_weights {
            w_val = w_arr[[t]];
            if !w_val.is_finite() || w_val <= 0.0 {
                continue;
            }
        }

        let mut valid = true;
        for band in 0..bands {
            valid &= !in_array[[band, t]].is_nan();
            if !valid {
                break;
            }
            data[[idx, band]] = scale * in_array[[band, t]] + offset;
        }

        if valid {
            if col_weights.is_some() {
                valid_weights.push(w_val);
            }
            idx += 1;
        }
    }

    data.slice_mut(s![0..idx, ..])
}

pub fn geomedian_int<'a, T: NumericTools + std::cmp::PartialEq + Clone + Copy + Zero + Sync + Send>(
    in_array: ArrayView<'a, T, Ix4>,
    maxiters: usize,
    eps: f32,
    num_threads: usize,
    nodata: T,
    scale: f32,
    offset: f32,
    weights: Option<ArrayView<'a, f32, Ix3>>,
) -> (Array<T, Ix3>, Array<f32, Ix3>) {
    let rows = in_array.shape()[0];
    let columns = in_array.shape()[1];
    let bands = in_array.shape()[2];

    let mut gm: Array<T, Ix3> = ArrayBase::zeros([rows, columns, bands]);
    let mut mads_array: Array<f32, Ix3> = ArrayBase::zeros([rows, columns, 3]);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .unwrap();
    pool.install(|| {
        if let Some(weights) = weights {
            let iter = Zip::from(gm.axis_iter_mut(Axis(0)))
                .and(in_array.axis_iter(Axis(0)))
                .and(mads_array.axis_iter_mut(Axis(0)))
                .and(weights.axis_iter(Axis(0)));
            iter.into_par_iter()
                .for_each(|(gm, in_arr, mads_arr, w_arr)| {
                    geomedian_column_int(
                        in_arr,
                        gm,
                        mads_arr,
                        maxiters,
                        eps,
                        nodata,
                        scale,
                        offset,
                        Some(w_arr),
                    )
                });
        } else {
            let iter = Zip::from(gm.axis_iter_mut(Axis(0)))
                .and(in_array.axis_iter(Axis(0)))
                .and(mads_array.axis_iter_mut(Axis(0)));
            iter.into_par_iter().for_each(|(gm, in_arr, mads_arr)| {
                geomedian_column_int(
                    in_arr, gm, mads_arr, maxiters, eps, nodata, scale, offset, None,
                )
            });
        }
    });

    (gm, mads_array)
}

fn geomedian_column_int<'a, T: NumericTools + std::cmp::PartialEq + Clone + Copy>(
    in_array: ArrayView<'a, T, Ix3>,
    mut gm: ArrayViewMut<T, Ix2>,
    mut mads_array: ArrayViewMut<f32, Ix2>,
    maxiters: usize,
    eps: f32,
    nodata: T,
    scale: f32,
    offset: f32,
    weights: Option<ArrayView<'a, f32, Ix2>>,
) {
    let shape = in_array.shape();
    let columns = shape[0];
    let bands = shape[1];
    let time_steps = shape[2];

    let mut gm_f32: Array<f32, Ix1> = ArrayBase::zeros([bands]);
    let mut data: Array<f32, Ix2> = ArrayBase::zeros([time_steps, bands]);
    let mut valid_weights: Vec<f32> = Vec::with_capacity(time_steps);

    for column in 0..columns {
        let in_array = in_array.index_axis(Axis(0), column);
        let mut gm = gm.index_axis_mut(Axis(0), column);
        let mut mads_array = mads_array.index_axis_mut(Axis(0), column);
        let col_weights = weights.as_ref().map(|w| w.index_axis(Axis(0), column));

        valid_weights.clear();
        let mut data: ArrayViewMut<f32, Ix2> = get_valid_data_int(
            in_array,
            &mut data,
            nodata,
            scale,
            offset,
            col_weights,
            &mut valid_weights,
        );

        if data.shape()[0] == 0 {
            gm.fill(nodata);
            mads_array.fill(f32::NAN);
            continue;
        }

        if col_weights.is_some() {
            weighted_geomedian_pixel(
                data.view(),
                &valid_weights,
                &mut gm_f32.view_mut(),
                maxiters,
                eps,
            );
        } else {
            // seed initialization
            gm_f32.assign(&data.mean_axis(Axis(0)).unwrap());
            geomedian_pixel(data.view(), &mut gm_f32.view_mut(), maxiters, eps);
        }

        let inv_scale = 1.0 / scale;
        for band in 0..bands {
            let val = (gm_f32[[band]] - offset) * inv_scale;
            gm_f32[[band]] = val; // should this value be rounded?
            gm[[band]] = T::from_f32(val.round());
        }

        for t in 0..data.shape()[0] {
            for band in 0..bands {
                data[[t, band]] = (data[[t, band]] - offset) * inv_scale;
            }
        }

        // Set MADs to NaN for a single observation because the stability is unknown
        if data.shape()[0] == 1 {
            mads_array.fill(f32::NAN);
            continue;
        }

        // make immutable view of `gm` (implementds `Copy` trait)
        let gm_f32 = gm_f32.view();
        let data = data.view();
        let w_slice = if col_weights.is_some() {
            Some(valid_weights.as_slice())
        } else {
            None
        };
        mads_array[[0]] = mad::emad(data, gm_f32, w_slice);
        mads_array[[1]] = mad::smad(data, gm_f32, w_slice);
        mads_array[[2]] = mad::bcmad(data, gm_f32, w_slice);
    }
}

fn get_valid_data_int<'a, T: NumericTools + Copy + std::cmp::PartialEq>(
    in_array: ArrayView<T, Ix2>,
    data: &'a mut Array<f32, Ix2>,
    nodata: T,
    scale: f32,
    offset: f32,
    col_weights: Option<ArrayView<f32, Ix1>>,
    valid_weights: &mut Vec<f32>,
) -> ArrayViewMut<'a, f32, Ix2> {
    // copies the valid data for each (row, column) data from `in_array` to `valid_data
    // and tranposes the band and time dimensions for better cache perfomance

    let bands = in_array.shape()[0];
    let time_steps = in_array.shape()[1];
    let mut idx: usize = 0;

    for t in 0..time_steps {
        let mut w_val = 0.0f32;
        if let Some(w_arr) = col_weights {
            w_val = w_arr[[t]];
            if !w_val.is_finite() || w_val <= 0.0 {
                continue;
            }
        }

        let mut valid = true;
        for band in 0..bands {
            valid &= in_array[[band, t]] != nodata;
            if !valid {
                break;
            }
            data[[idx, band]] = scale * NumericTools::to_f32(in_array[[band, t]]) + offset;
        }

        if valid {
            if col_weights.is_some() {
                valid_weights.push(w_val);
            }
            idx += 1;
        }
    }

    data.slice_mut(s![0..idx, ..])
}


fn geomedian_pixel(
    data: ArrayView<f32, Ix2>,
    gm: &mut ArrayViewMut<f32, Ix1>,
    maxiters: usize,
    eps: f32,
) {
    let time_steps = data.shape()[0];
    let bands = data.shape()[1];
    let mut temp_median: Vec<f32> = vec![0.0; bands];

    // main loop
    for _ in 0..maxiters {
        temp_median.iter_mut().for_each(|x| *x = 0.0);
        let mut inv_dist_sum: f32 = 0.0;

        for t in 0..time_steps {
            let mut dist: f32 = 0.0;
            for band in 0..bands {
                dist += (gm[[band]] - data[[t, band]]).powi(2);
            }

            dist = dist.sqrt();

            let mut inv_dist: f32 = 0.0;
            if dist > 0.0 {
                inv_dist = 1.0 / dist;
            }

            inv_dist_sum += inv_dist;

            for band in 0..bands {
                temp_median[band] += data[[t, band]] * inv_dist;
            }
        }

        // all observations coincide with gm (e.g. a single observation): gm is already the answer
        if inv_dist_sum == 0.0 {
            break;
        }

        // check improvement between iterations
        // exit if smaller than tolerance
        let mut change: f32 = 0.0;
        for band in 0..bands {
            temp_median[band] /= inv_dist_sum;
            change += (&temp_median[band] - gm[[band]]).powi(2);
            gm[[band]] = temp_median[band];
        }

        if change.sqrt() < eps {
            break;
        }
    }
}

fn weighted_geomedian_pixel(
    data: ArrayView<f32, Ix2>,
    weights: &[f32],
    gm: &mut ArrayViewMut<f32, Ix1>,
    maxiters: usize,
    eps: f32,
) {
    let time_steps = data.shape()[0];
    let bands = data.shape()[1];

    let mut total_w: f64 = 0.0;
    let mut max_w: f64 = 0.0;
    let mut max_idx: usize = 0;
    for (t, &w) in weights.iter().enumerate() {
        let w = w as f64;
        total_w += w;
        if w > max_w {
            max_w = w;
            max_idx = t;
        }
    }

    // Dominant weight fast path (strict > so 2 equal weights return their midpoint)
    if 2.0 * max_w > total_w {
        for b in 0..bands {
            gm[[b]] = data[[max_idx, b]];
        }
        return;
    }

    // Weighted mean initialization
    let mut cur: Vec<f64> = vec![0.0; bands];
    for t in 0..time_steps {
        let w = weights[t] as f64;
        for b in 0..bands {
            cur[b] += w * (data[[t, b]] as f64);
        }
    }
    for b in 0..bands {
        cur[b] /= total_w;
    }

    let mut temp_median: Vec<f64> = vec![0.0; bands];
    let mut r_vec: Vec<f64> = vec![0.0; bands];

    // Vardi & Zhang (2000) modified Weiszfeld iterations
    for _ in 0..maxiters {
        temp_median.iter_mut().for_each(|x| *x = 0.0);
        r_vec.iter_mut().for_each(|x| *x = 0.0);
        let mut w_inv_dist_sum: f64 = 0.0;
        let mut eta: f64 = 0.0;

        for t in 0..time_steps {
            let w = weights[t] as f64;
            let mut dist_sq: f64 = 0.0;
            for b in 0..bands {
                let d = (data[[t, b]] as f64) - cur[b];
                dist_sq += d * d;
            }
            let dist = dist_sq.sqrt();

            if dist <= 1e-15 {
                eta += w;
            } else {
                let wid = w / dist;
                w_inv_dist_sum += wid;
                for b in 0..bands {
                    let x = data[[t, b]] as f64;
                    temp_median[b] += x * wid;
                    r_vec[b] += (x - cur[b]) * wid;
                }
            }
        }

        if w_inv_dist_sum == 0.0 {
            break;
        }

        let gamma = if eta > 0.0 {
            let r_norm = r_vec.iter().map(|v| v * v).sum::<f64>().sqrt();
            if r_norm == 0.0 || eta >= r_norm {
                break;
            }
            eta / r_norm
        } else {
            0.0
        };

        let one_minus_gamma = 1.0 - gamma;
        let mut change_sq: f64 = 0.0;
        for b in 0..bands {
            let next = one_minus_gamma * (temp_median[b] / w_inv_dist_sum) + gamma * cur[b];
            let diff = next - cur[b];
            change_sq += diff * diff;
            cur[b] = next;
        }

        if change_sq.sqrt() < eps as f64 {
            break;
        }
    }

    for b in 0..bands {
        gm[[b]] = cur[b] as f32;
    }
}

pub trait NumericTools {
    fn to_f32(n: Self) -> f32;
    fn from_f32(n: f32) -> Self;
}

impl NumericTools for i16 {
    fn to_f32(n: i16) -> f32 {
        n as f32
    }
    fn from_f32(n: f32) -> i16 {
        n.round() as i16
    }

}

impl NumericTools for u16 {
    fn to_f32(n: u16) -> f32 {
        n as f32
    }
    fn from_f32(n: f32) -> u16 {
        n.round() as u16
    }
}
