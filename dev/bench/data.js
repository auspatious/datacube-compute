window.BENCHMARK_DATA = {
  "lastUpdate": 1797246850912,
  "repoUrl": "https://github.com/auspatious/datacube-compute",
  "entries": {
    "datacube-compute Benchmarks": [
      {
        "commit": {
          "author": {
            "email": "alex@auspatious.com",
            "name": "Alex Leith",
            "username": "alexgleith"
          },
          "committer": {
            "email": "alex@auspatious.com",
            "name": "Alex Leith",
            "username": "alexgleith"
          },
          "distinct": true,
          "id": "1ac9bef93c2e6529271666708479df8673096643",
          "message": "Add saved v0.1.0/v0.2.0 benchmarks and CI benchmark tracking",
          "timestamp": "2026-12-14T22:12:01+11:00",
          "tree_id": "e386fba37d39a1d17b6e1460400dbba060284b16",
          "url": "https://github.com/auspatious/datacube-compute/commit/1ac9bef93c2e6529271666708479df8673096643"
        },
        "date": 1797246850235,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32",
            "value": 1.2446266223349796,
            "unit": "iter/sec",
            "range": "stddev: 0.01885618274564731",
            "extra": "mean: 803.4538086000055 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32_parallel",
            "value": 3.012569966259631,
            "unit": "iter/sec",
            "range": "stddev: 0.0012651964173127806",
            "extra": "mean: 331.9424980000008 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16",
            "value": 1.2427683165634,
            "unit": "iter/sec",
            "range": "stddev: 0.008099500776389821",
            "extra": "mean: 804.6552093999935 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16_parallel",
            "value": 2.891073017072572,
            "unit": "iter/sec",
            "range": "stddev: 0.014072403143013402",
            "extra": "mean: 345.89233619999504 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32",
            "value": 14.695568772257333,
            "unit": "iter/sec",
            "range": "stddev: 0.00046544189600164623",
            "extra": "mean: 68.04772346667012 msec\nrounds: 15"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32_parallel",
            "value": 38.68254868565563,
            "unit": "iter/sec",
            "range": "stddev: 0.0007406186116168816",
            "extra": "mean: 25.851450692307218 msec\nrounds: 39"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16",
            "value": 14.631521603509464,
            "unit": "iter/sec",
            "range": "stddev: 0.0020996104775645925",
            "extra": "mean: 68.3455915999976 msec\nrounds: 15"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16_parallel",
            "value": 38.03330481419762,
            "unit": "iter/sec",
            "range": "stddev: 0.0005238216359146435",
            "extra": "mean: 26.292745394733767 msec\nrounds: 38"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor",
            "value": 15.87119954963633,
            "unit": "iter/sec",
            "range": "stddev: 0.00048548308494892614",
            "extra": "mean: 63.00720981250052 msec\nrounds: 16"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor_parallel",
            "value": 32.29208390099503,
            "unit": "iter/sec",
            "range": "stddev: 0.0003884462794643985",
            "extra": "mean: 30.967341812498717 msec\nrounds: 32"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous",
            "value": 22.699459765590344,
            "unit": "iter/sec",
            "range": "stddev: 0.0004391638991725729",
            "extra": "mean: 44.05391186956264 msec\nrounds: 23"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous_parallel",
            "value": 51.670046707480026,
            "unit": "iter/sec",
            "range": "stddev: 0.0004029931542633697",
            "extra": "mean: 19.353572596156273 msec\nrounds: 52"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark",
            "value": 33.6859667853868,
            "unit": "iter/sec",
            "range": "stddev: 0.0005585540789068469",
            "extra": "mean: 29.685952205884337 msec\nrounds: 34"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark_parallel",
            "value": 79.2276661654355,
            "unit": "iter/sec",
            "range": "stddev: 0.0004315621174502456",
            "extra": "mean: 12.621853556962002 msec\nrounds: 79"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_int16",
            "value": 32.996508078543364,
            "unit": "iter/sec",
            "range": "stddev: 0.0005833170114368648",
            "extra": "mean: 30.306237181814698 msec\nrounds: 33"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_parallel_int16",
            "value": 77.18252136523323,
            "unit": "iter/sec",
            "range": "stddev: 0.00016686165766707081",
            "extra": "mean: 12.956301275361662 msec\nrounds: 69"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_uint16",
            "value": 32.9826601446136,
            "unit": "iter/sec",
            "range": "stddev: 0.0004652222037406734",
            "extra": "mean: 30.31896140625001 msec\nrounds: 32"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_parallel_uint16",
            "value": 76.95631324671879,
            "unit": "iter/sec",
            "range": "stddev: 0.0003892781028721645",
            "extra": "mean: 12.994385487179473 msec\nrounds: 78"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int8]",
            "value": 58.41065758843891,
            "unit": "iter/sec",
            "range": "stddev: 0.0001060343991605206",
            "extra": "mean: 17.120163362069864 msec\nrounds: 58"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint8]",
            "value": 60.06511178247489,
            "unit": "iter/sec",
            "range": "stddev: 0.0001898387160938075",
            "extra": "mean: 16.64859966666654 msec\nrounds: 60"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int16]",
            "value": 58.775532069961486,
            "unit": "iter/sec",
            "range": "stddev: 0.00014149763459262807",
            "extra": "mean: 17.013882559322195 msec\nrounds: 59"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint16]",
            "value": 57.63889990045421,
            "unit": "iter/sec",
            "range": "stddev: 0.00020138225423072312",
            "extra": "mean: 17.349394275863336 msec\nrounds: 58"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float32]",
            "value": 31.361355198799608,
            "unit": "iter/sec",
            "range": "stddev: 0.0003655749377696768",
            "extra": "mean: 31.886377156248535 msec\nrounds: 32"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float64]",
            "value": 30.45187288658081,
            "unit": "iter/sec",
            "range": "stddev: 0.0025973705478225823",
            "extra": "mean: 32.838702687501 msec\nrounds: 32"
          }
        ]
      }
    ]
  }
}