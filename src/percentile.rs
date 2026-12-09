use ndarray::{Array, ArrayBase, ArrayView, Axis, Ix1, Ix2};
use num_traits::identities::Zero;

pub fn percentile<T: PartialOrd + Zero + Copy>(
    in_array: ArrayView<T, Ix2>,
    percentiles: ArrayView<f64, Ix1>,
    nodata: T,
) -> Array<T, Ix2> {
    let cols = in_array.shape()[1];
    let num_perc = percentiles.shape()[0];
    let mut out_array: Array<T, Ix2> = ArrayBase::zeros([num_perc, cols]);

    let mut data: Vec<T> = Vec::with_capacity(in_array.shape()[0]);

    let iter = in_array.axis_iter(Axis(1)).zip(out_array.axis_iter_mut(Axis(1)));

    for (in_array, mut out_array) in iter {
        data.clear();

        for &x in in_array.iter() {
            // `x == x` is false only for NaN, the nodata value for floats
            #[allow(clippy::eq_op)]
            if x == x && x != nodata {
                data.push(x);
            }
        }

        if data.len() >= 3 {
            data.sort_by(|a, b| a.partial_cmp(b).unwrap());

            for (y, p) in out_array.iter_mut().zip(percentiles.iter()) {
                let idx = (*p * ((data.len() - 1) as f64)).round() as usize;
                *y = data[idx];
            }
        } else {
            out_array.fill(nodata);
        }
    }

    out_array
}
