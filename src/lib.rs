use numpy::{
    PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray4, ToPyArray,
};
use pyo3::prelude::*;

mod geomedian;
mod mad;
mod percentile;

#[pyfunction]
fn _geomedian<'py>(
    py: Python<'py>,
    in_array: PyReadonlyArray4<'py, f32>,
    maxiters: usize,
    eps: f32,
    num_threads: usize,
    scale: f32,
    offset: f32,
) -> (Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>) {
    let in_array = in_array.as_array();
    let (gm, mads) = py.detach(|| {
        geomedian::geomedian(in_array, maxiters, eps, num_threads, scale, offset)
    });
    (gm.to_pyarray(py), mads.to_pyarray(py))
}

macro_rules! geomedian_int {
    ($name:ident, $t:ty) => {
        #[pyfunction]
        fn $name<'py>(
            py: Python<'py>,
            in_array: PyReadonlyArray4<'py, $t>,
            maxiters: usize,
            eps: f32,
            num_threads: usize,
            nodata: $t,
            scale: f32,
            offset: f32,
        ) -> (Bound<'py, PyArray3<$t>>, Bound<'py, PyArray3<f32>>) {
            let in_array = in_array.as_array();
            let (gm, mads) = py.detach(|| {
                geomedian::geomedian_int(
                    in_array, maxiters, eps, num_threads, nodata, scale, offset,
                )
            });
            (gm.to_pyarray(py), mads.to_pyarray(py))
        }
    };
}

geomedian_int!(_geomedian_int16, i16);
geomedian_int!(_geomedian_uint16, u16);

macro_rules! percentile_int {
    ($name:ident, $t:ty) => {
        #[pyfunction]
        fn $name<'py>(
            py: Python<'py>,
            in_array: PyReadonlyArray2<'py, $t>,
            percentiles: PyReadonlyArray1<'py, f64>,
            nodata: $t,
        ) -> Bound<'py, PyArray2<$t>> {
            let in_array = in_array.as_array();
            let percentiles = percentiles.as_array();
            let out = py.detach(|| percentile::percentile(in_array, percentiles, nodata));
            out.to_pyarray(py)
        }
    };
}

percentile_int!(_percentile_uint16, u16);
percentile_int!(_percentile_int16, i16);
percentile_int!(_percentile_uint8, u8);
percentile_int!(_percentile_int8, i8);

// floats always use NaN as nodata
macro_rules! percentile_float {
    ($name:ident, $t:ty) => {
        #[pyfunction]
        fn $name<'py>(
            py: Python<'py>,
            in_array: PyReadonlyArray2<'py, $t>,
            percentiles: PyReadonlyArray1<'py, f64>,
        ) -> Bound<'py, PyArray2<$t>> {
            let in_array = in_array.as_array();
            let percentiles = percentiles.as_array();
            let out = py.detach(|| percentile::percentile(in_array, percentiles, <$t>::NAN));
            out.to_pyarray(py)
        }
    };
}

percentile_float!(_percentile_f32, f32);
percentile_float!(_percentile_f64, f64);

#[pymodule]
fn backend(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_geomedian, m)?)?;
    m.add_function(wrap_pyfunction!(_geomedian_int16, m)?)?;
    m.add_function(wrap_pyfunction!(_geomedian_uint16, m)?)?;
    m.add_function(wrap_pyfunction!(_percentile_uint16, m)?)?;
    m.add_function(wrap_pyfunction!(_percentile_int16, m)?)?;
    m.add_function(wrap_pyfunction!(_percentile_uint8, m)?)?;
    m.add_function(wrap_pyfunction!(_percentile_int8, m)?)?;
    m.add_function(wrap_pyfunction!(_percentile_f32, m)?)?;
    m.add_function(wrap_pyfunction!(_percentile_f64, m)?)?;
    Ok(())
}
