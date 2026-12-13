use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use ndarray::parallel::prelude::*;
use ndarray::{s, Array, ArrayBase, ArrayView, ArrayViewMut, Axis, Ix1, Ix2, Ix3, Ix4, Zip};
use num_traits::identities::Zero;

use crate::mad;
use rayon;

const TILE_X: usize = 64;

static THREAD_POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

fn get_thread_pool(num_threads: usize) -> Arc<rayon::ThreadPool> {
    let map = THREAD_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap();
    if let Some(pool) = guard.get(&num_threads) {
        return Arc::clone(pool);
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap(),
    );
    guard.insert(num_threads, Arc::clone(&pool));
    pool
}

struct PixelScratch {
    /// Contiguous SoA buffer of valid scaled observations shaped `[bands, valid_t]`.
    data: Vec<f32>,
    valid_indices: Vec<usize>,
    dists: Vec<f32>,
    gm_buf: Vec<f32>,
    t_buf: Vec<f32>,
    mad: mad::MadScratch,
}

impl PixelScratch {
    fn new(bands: usize, time_steps: usize) -> Self {
        Self {
            data: vec![0.0; bands * time_steps],
            valid_indices: Vec::with_capacity(time_steps),
            dists: vec![0.0; time_steps],
            gm_buf: vec![0.0; bands],
            t_buf: vec![0.0; bands],
            mad: mad::MadScratch::new(time_steps),
        }
    }
}

struct BandTileScratch<T: NumericTools> {
    pixel: PixelScratch,
    tile_buf: Vec<T>,
    any_valid_t: Vec<u8>,
}

impl<T: NumericTools> BandTileScratch<T> {
    fn new(bands: usize, time_steps: usize) -> Self {
        Self {
            pixel: PixelScratch::new(bands, time_steps),
            tile_buf: vec![T::zero(); TILE_X * bands * time_steps],
            any_valid_t: vec![0; time_steps],
        }
    }
}

pub fn geomedian<'a>(
    in_array: ArrayView<'a, f32, Ix4>,
    maxiters: usize,
    eps: f32,
    num_threads: usize,
    scale: f32,
    offset: f32,
) -> (Array<f32, Ix3>, Array<f32, Ix3>) {
    geomedian_generic(in_array, maxiters, eps, num_threads, f32::NAN, scale, offset)
}

pub fn geomedian_int<'a, T: NumericTools>(
    in_array: ArrayView<'a, T, Ix4>,
    maxiters: usize,
    eps: f32,
    num_threads: usize,
    nodata: T,
    scale: f32,
    offset: f32,
) -> (Array<T, Ix3>, Array<f32, Ix3>) {
    geomedian_generic(in_array, maxiters, eps, num_threads, nodata, scale, offset)
}

pub fn geomedian_bands<'a>(
    bands_in: &[ArrayView<'a, f32, Ix3>],
    maxiters: usize,
    eps: f32,
    num_threads: usize,
    scale: f32,
    offset: f32,
) -> (Array<f32, Ix3>, Array<f32, Ix3>, Array<u16, Ix2>) {
    geomedian_bands_generic(bands_in, maxiters, eps, num_threads, f32::NAN, scale, offset)
}

pub fn geomedian_bands_int<'a, T: NumericTools>(
    bands_in: &[ArrayView<'a, T, Ix3>],
    maxiters: usize,
    eps: f32,
    num_threads: usize,
    nodata: T,
    scale: f32,
    offset: f32,
) -> (Array<T, Ix3>, Array<f32, Ix3>, Array<u16, Ix2>) {
    geomedian_bands_generic(bands_in, maxiters, eps, num_threads, nodata, scale, offset)
}

fn geomedian_generic<'a, T: NumericTools>(
    in_array: ArrayView<'a, T, Ix4>,
    maxiters: usize,
    eps: f32,
    num_threads: usize,
    nodata: T,
    scale: f32,
    offset: f32,
) -> (Array<T, Ix3>, Array<f32, Ix3>) {
    let rows = in_array.shape()[0];
    let columns = in_array.shape()[1];
    let bands = in_array.shape()[2];
    let time_steps = in_array.shape()[3];

    let mut gm: Array<T, Ix3> = ArrayBase::zeros([rows, columns, bands]);
    let mut mads_array: Array<f32, Ix3> = ArrayBase::zeros([rows, columns, 3]);

    let iter = Zip::from(gm.axis_iter_mut(Axis(0)))
        .and(in_array.axis_iter(Axis(0)))
        .and(mads_array.axis_iter_mut(Axis(0)));

    if num_threads <= 1 {
        let mut scratch = PixelScratch::new(bands, time_steps);
        iter.for_each(|gm, in_arr, mads_arr| {
            geomedian_column_generic(
                in_arr, gm, mads_arr, maxiters, eps, nodata, scale, offset, &mut scratch,
            )
        });
    } else {
        let pool = get_thread_pool(num_threads);
        pool.install(|| {
            iter.into_par_iter().for_each_init(
                || PixelScratch::new(bands, time_steps),
                |scratch, (gm, in_arr, mads_arr)| {
                    geomedian_column_generic(
                        in_arr, gm, mads_arr, maxiters, eps, nodata, scale, offset, scratch,
                    )
                },
            )
        });
    }

    (gm, mads_array)
}

fn geomedian_bands_generic<'a, T: NumericTools>(
    bands_in: &[ArrayView<'a, T, Ix3>],
    maxiters: usize,
    eps: f32,
    num_threads: usize,
    nodata: T,
    scale: f32,
    offset: f32,
) -> (Array<T, Ix3>, Array<f32, Ix3>, Array<u16, Ix2>) {
    assert!(!bands_in.is_empty(), "bands_in must not be empty");
    let bands = bands_in.len();
    let shape0 = bands_in[0].shape();
    let time_steps = shape0[0];
    let rows = shape0[1];
    let columns = shape0[2];

    for band in bands_in {
        assert_eq!(band.shape(), [time_steps, rows, columns]);
    }

    let mut gm: Array<T, Ix3> = ArrayBase::zeros([rows, columns, bands]);
    let mut mads_array: Array<f32, Ix3> = ArrayBase::zeros([rows, columns, 3]);
    let mut count_array: Array<u16, Ix2> = ArrayBase::zeros([rows, columns]);

    let iter = Zip::indexed(gm.axis_iter_mut(Axis(0)))
        .and(mads_array.axis_iter_mut(Axis(0)))
        .and(count_array.axis_iter_mut(Axis(0)));

    if num_threads <= 1 {
        let mut scratch = BandTileScratch::<T>::new(bands, time_steps);
        iter.for_each(|row, gm_row, mads_row, count_row| {
            geomedian_row_bands(
                row,
                bands_in,
                gm_row,
                mads_row,
                count_row,
                maxiters,
                eps,
                nodata,
                scale,
                offset,
                &mut scratch,
            )
        });
    } else {
        let pool = get_thread_pool(num_threads);
        pool.install(|| {
            iter.into_par_iter().for_each_init(
                || BandTileScratch::<T>::new(bands, time_steps),
                |scratch, (row, gm_row, mads_row, count_row)| {
                    geomedian_row_bands(
                        row, bands_in, gm_row, mads_row, count_row, maxiters, eps, nodata, scale,
                        offset, scratch,
                    )
                },
            )
        });
    }

    (gm, mads_array, count_array)
}

fn geomedian_row_bands<'a, T: NumericTools>(
    row: usize,
    bands_in: &[ArrayView<'a, T, Ix3>],
    mut gm_row: ArrayViewMut<T, Ix2>,
    mut mads_row: ArrayViewMut<f32, Ix2>,
    mut count_row: ArrayViewMut<u16, Ix1>,
    maxiters: usize,
    eps: f32,
    nodata: T,
    scale: f32,
    offset: f32,
    scratch: &mut BandTileScratch<T>,
) {
    let bands = bands_in.len();
    let time_steps = bands_in[0].shape()[0];
    let columns = bands_in[0].shape()[2];

    let identity_transform = scale == 1.0 && offset == 0.0;
    let zero_offset = offset == 0.0 && scale > 0.0;
    let inv_scale = 1.0 / scale;

    let mut x0 = 0;
    while x0 < columns {
        let tx = (columns - x0).min(TILE_X);
        let x1 = x0 + tx;

        scratch.any_valid_t[..time_steps].fill(0);

        // Copy band 0 first so masked timesteps skip bands 1..bands completely.
        let band0 = &bands_in[0];
        for t in 0..time_steps {
            let row_view = band0.slice(s![t, row, x0..x1]);
            let mut any = 0u8;
            if let Some(src) = row_view.as_slice() {
                for x_local in 0..tx {
                    let v = src[x_local];
                    scratch.tile_buf[x_local * bands * time_steps + t] = v;
                    any |= v.is_valid(nodata) as u8;
                }
            } else {
                for x_local in 0..tx {
                    let v = band0[[t, row, x0 + x_local]];
                    scratch.tile_buf[x_local * bands * time_steps + t] = v;
                    any |= v.is_valid(nodata) as u8;
                }
            }
            scratch.any_valid_t[t] = any;
        }

        for b in 1..bands {
            let band = &bands_in[b];
            for t in 0..time_steps {
                if scratch.any_valid_t[t] == 0 {
                    continue;
                }
                let row_view = band.slice(s![t, row, x0..x1]);
                let band_offset = b * time_steps + t;
                if let Some(src) = row_view.as_slice() {
                    for x_local in 0..tx {
                        scratch.tile_buf[x_local * bands * time_steps + band_offset] = src[x_local];
                    }
                } else {
                    for x_local in 0..tx {
                        scratch.tile_buf[x_local * bands * time_steps + band_offset] =
                            band[[t, row, x0 + x_local]];
                    }
                }
            }
        }

        let px_stride = bands * time_steps;
        for x_local in 0..tx {
            let col = x0 + x_local;
            let px_slice = &scratch.tile_buf[x_local * px_stride..(x_local + 1) * px_stride];
            let px = ArrayView::from_shape((bands, time_steps), px_slice).unwrap();
            let gm_px = gm_row.index_axis_mut(Axis(0), col);
            let mads_px = mads_row.index_axis_mut(Axis(0), col);
            let n = process_pixel(
                px,
                gm_px,
                mads_px,
                maxiters,
                eps,
                nodata,
                scale,
                offset,
                identity_transform,
                zero_offset,
                inv_scale,
                &mut scratch.pixel,
            );
            count_row[[col]] = n;
        }

        x0 = x1;
    }
}

fn geomedian_column_generic<'a, T: NumericTools>(
    in_array: ArrayView<'a, T, Ix3>,
    mut gm: ArrayViewMut<T, Ix2>,
    mut mads_array: ArrayViewMut<f32, Ix2>,
    maxiters: usize,
    eps: f32,
    nodata: T,
    scale: f32,
    offset: f32,
    scratch: &mut PixelScratch,
) {
    let columns = in_array.shape()[0];
    let identity_transform = scale == 1.0 && offset == 0.0;
    let zero_offset = offset == 0.0 && scale > 0.0;
    let inv_scale = 1.0 / scale;

    for column in 0..columns {
        let px = in_array.index_axis(Axis(0), column);
        let gm_px = gm.index_axis_mut(Axis(0), column);
        let mads_px = mads_array.index_axis_mut(Axis(0), column);
        process_pixel(
            px,
            gm_px,
            mads_px,
            maxiters,
            eps,
            nodata,
            scale,
            offset,
            identity_transform,
            zero_offset,
            inv_scale,
            scratch,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn process_pixel<T: NumericTools>(
    px: ArrayView<T, Ix2>,
    mut gm_px: ArrayViewMut<T, Ix1>,
    mut mads_px: ArrayViewMut<f32, Ix1>,
    maxiters: usize,
    eps: f32,
    nodata: T,
    scale: f32,
    offset: f32,
    identity_transform: bool,
    zero_offset: bool,
    inv_scale: f32,
    scratch: &mut PixelScratch,
) -> u16 {
    let bands = px.shape()[0];
    let n = extract_valid_soa(px, nodata, scale, offset, scratch);
    if n == 0 {
        gm_px.fill(nodata);
        mads_px.fill(f32::NAN);
        return 0;
    }

    let data_len = bands * n;
    if n > 1 {
        geomedian_pixel_soa(
            &scratch.data[..data_len],
            bands,
            n,
            &mut scratch.gm_buf[..bands],
            &mut scratch.dists[..n],
            &mut scratch.t_buf[..bands],
            maxiters,
            eps,
        );
    }

    let emad_scale = if identity_transform {
        for band in 0..bands {
            gm_px[[band]] = T::from_f32(scratch.gm_buf[band]);
        }
        1.0
    } else if zero_offset {
        // Leave `data` and `gm_buf` scaled; `smad` and `bcmad` are scale-invariant,
        // and `emad` only needs scalar rescaling by `inv_scale`.
        for band in 0..bands {
            gm_px[[band]] = T::from_f32(inv_scale * scratch.gm_buf[band]);
        }
        inv_scale
    } else {
        for band in 0..bands {
            let val = inv_scale * (scratch.gm_buf[band] - offset);
            scratch.gm_buf[band] = val;
            gm_px[[band]] = T::from_f32(val);
        }
        if n > 1 {
            for x in &mut scratch.data[..data_len] {
                *x = inv_scale * (*x - offset);
            }
        }
        1.0
    };

    if n == 1 {
        mads_px.fill(f32::NAN);
        return 1;
    }

    let mads = mad::all_mads_soa(
        &scratch.data[..data_len],
        bands,
        n,
        &scratch.gm_buf[..bands],
        emad_scale,
        &mut scratch.mad,
    );
    mads_px[[0]] = mads[0];
    mads_px[[1]] = mads[1];
    mads_px[[2]] = mads[2];
    n as u16
}

/// 4-way independent accumulators break float dependency chains so LLVM emits SIMD reductions.
#[inline]
fn sum_slice_4way(slice: &[f32]) -> f32 {
    let mut acc = [0.0f32; 4];
    let chunks = slice.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        acc[0] += c[0];
        acc[1] += c[1];
        acc[2] += c[2];
        acc[3] += c[3];
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for &x in rem {
        sum += x;
    }
    sum
}

/// 4-way dot product allowing LLVM to emit vector FMA without cross-lane stalls.
#[inline]
fn dot_4way(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 4];
    let a_chunks = a.chunks_exact(4);
    let b_chunks = b.chunks_exact(4);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();
    for (ac, bc) in a_chunks.zip(b_chunks) {
        acc[0] += ac[0] * bc[0];
        acc[1] += ac[1] * bc[1];
        acc[2] += ac[2] * bc[2];
        acc[3] += ac[3] * bc[3];
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn extract_valid_soa<T: NumericTools>(
    px: ArrayView<T, Ix2>,
    nodata: T,
    scale: f32,
    offset: f32,
    scratch: &mut PixelScratch,
) -> usize {
    let bands = px.shape()[0];
    let time_steps = px.shape()[1];
    if bands == 0 || time_steps == 0 {
        return 0;
    }

    // Seed valid_indices from band 0 so masked timesteps avoid touching bands 1..bands.
    scratch.valid_indices.clear();
    let band0 = px.index_axis(Axis(0), 0);
    if let Some(src0) = band0.as_slice() {
        for (t, &v) in src0.iter().enumerate() {
            if v.is_valid(nodata) {
                scratch.valid_indices.push(t);
            }
        }
    } else {
        for t in 0..time_steps {
            if px[[0, t]].is_valid(nodata) {
                scratch.valid_indices.push(t);
            }
        }
    }
    if scratch.valid_indices.is_empty() {
        return 0;
    }

    for b in 1..bands {
        let band_view = px.index_axis(Axis(0), b);
        if let Some(src) = band_view.as_slice() {
            scratch.valid_indices.retain(|&t| src[t].is_valid(nodata));
        } else {
            scratch
                .valid_indices
                .retain(|&t| px[[b, t]].is_valid(nodata));
        }
        if scratch.valid_indices.is_empty() {
            return 0;
        }
    }

    let n = scratch.valid_indices.len();
    let identity = scale == 1.0 && offset == 0.0;
    let inv_n = 1.0 / (n as f32);

    for b in 0..bands {
        let dst = &mut scratch.data[b * n..(b + 1) * n];
        let band_view = px.index_axis(Axis(0), b);

        if let Some(src) = band_view.as_slice() {
            if n == time_steps {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    let v = T::to_f32(s);
                    *d = if identity { v } else { scale * v + offset };
                }
            } else {
                for (d, &t) in dst.iter_mut().zip(scratch.valid_indices.iter()) {
                    let v = T::to_f32(src[t]);
                    *d = if identity { v } else { scale * v + offset };
                }
            }
        } else {
            for (d, &t) in dst.iter_mut().zip(scratch.valid_indices.iter()) {
                let v = T::to_f32(px[[b, t]]);
                *d = if identity { v } else { scale * v + offset };
            }
        }

        scratch.gm_buf[b] = sum_slice_4way(dst) * inv_n;
    }

    n
}

/// Weiszfeld iterations over contiguous SoA slices `[bands, n]` for unit-stride SIMD loops.
#[inline]
fn geomedian_pixel_soa(
    data: &[f32],
    bands: usize,
    n: usize,
    gm: &mut [f32],
    dists: &mut [f32],
    t_buf: &mut [f32],
    maxiters: usize,
    eps: f32,
) {
    if n <= 1 || bands == 0 {
        return;
    }

    assert!(
        data.len() >= bands * n && gm.len() >= bands && dists.len() >= n && t_buf.len() >= bands
    );
    let dists = &mut dists[..n];
    let eps_sq = eps * eps;

    for _ in 0..maxiters {
        let g0 = gm[0];
        let row0 = &data[0..n];
        for t in 0..n {
            let diff = g0 - row0[t];
            dists[t] = diff * diff;
        }
        for b in 1..bands {
            let gb = gm[b];
            let row = &data[b * n..(b + 1) * n];
            for t in 0..n {
                let diff = gb - row[t];
                dists[t] += diff * diff;
            }
        }

        for d in dists.iter_mut() {
            let dist = d.sqrt();
            *d = if dist > 0.0 { 1.0 / dist } else { 0.0 };
        }
        let inv_dist_sum = sum_slice_4way(dists);
        if inv_dist_sum == 0.0 {
            break;
        }

        let inv_sum = 1.0 / inv_dist_sum;
        let nzeros = dists.iter().fold(0usize, |acc, &w| acc + (w == 0.0) as usize);
        let mut change_sq = 0.0f32;

        if nzeros == 0 {
            for b in 0..bands {
                let row = &data[b * n..(b + 1) * n];
                let new_g = dot_4way(row, dists) * inv_sum;
                let diff = new_g - gm[b];
                change_sq += diff * diff;
                gm[b] = new_g;
            }
        } else {
            // Vardi & Zhang (2000) coinciding-point damping when iterate lands on >= 1 observation.
            let mut r_sq = 0.0f32;
            for b in 0..bands {
                let row = &data[b * n..(b + 1) * n];
                let t_b = dot_4way(row, dists) * inv_sum;
                t_buf[b] = t_b;
                let r_b = (t_b - gm[b]) * inv_dist_sum;
                r_sq += r_b * r_b;
            }
            let r = r_sq.sqrt();
            let eta = nzeros as f32;
            if r == 0.0 || eta >= r {
                break;
            }
            let gamma = eta / r;
            let one_minus_gamma = 1.0 - gamma;
            for b in 0..bands {
                let new_g = one_minus_gamma * t_buf[b] + gamma * gm[b];
                let diff = new_g - gm[b];
                change_sq += diff * diff;
                gm[b] = new_g;
            }
        }

        if change_sq < eps_sq {
            break;
        }
    }
}

pub trait NumericTools: Copy + PartialEq + Zero + Sync + Send {
    fn to_f32(n: Self) -> f32;
    fn from_f32(n: f32) -> Self;
    fn is_valid(self, nodata: Self) -> bool;
}

impl NumericTools for f32 {
    fn to_f32(n: f32) -> f32 {
        n
    }
    fn from_f32(n: f32) -> f32 {
        n
    }
    fn is_valid(self, _nodata: f32) -> bool {
        !self.is_nan()
    }
}

impl NumericTools for i16 {
    fn to_f32(n: i16) -> f32 {
        n as f32
    }
    fn from_f32(n: f32) -> i16 {
        n.round() as i16
    }
    fn is_valid(self, nodata: i16) -> bool {
        self != nodata
    }
}

impl NumericTools for u16 {
    fn to_f32(n: u16) -> f32 {
        n as f32
    }
    fn from_f32(n: f32) -> u16 {
        n.round() as u16
    }
    fn is_valid(self, nodata: u16) -> bool {
        self != nodata
    }
}
