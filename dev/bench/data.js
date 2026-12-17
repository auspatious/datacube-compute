window.BENCHMARK_DATA = {
  "lastUpdate": 1797500894722,
  "repoUrl": "https://github.com/opendatacube/datacube-compute",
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
      },
      {
        "commit": {
          "author": {
            "email": "will.jones@hotmail.co.nz",
            "name": "William Jones",
            "username": "willjnz"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2bae7dc5f13735d213f95723aa7a6a57a8294c07",
          "message": "Merge pull request #27 from auspatious/python-format-lint\n\n Add ruff lint/format. Add CI workflow",
          "timestamp": "2026-12-16T15:30:07+11:00",
          "tree_id": "278243c0dd73eecc296e38a998fe3e5fc738d64e",
          "url": "https://github.com/auspatious/datacube-compute/commit/2bae7dc5f13735d213f95723aa7a6a57a8294c07"
        },
        "date": 1797395541264,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32",
            "value": 0.8474800524463122,
            "unit": "iter/sec",
            "range": "stddev: 0.002058379568875036",
            "extra": "mean: 1.1799687758000061 sec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32_parallel",
            "value": 1.976531983504293,
            "unit": "iter/sec",
            "range": "stddev: 0.002174567816275772",
            "extra": "mean: 505.93666500000154 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16",
            "value": 0.8360055872941993,
            "unit": "iter/sec",
            "range": "stddev: 0.0005559838670262501",
            "extra": "mean: 1.1961642544 sec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16_parallel",
            "value": 1.9200101381450492,
            "unit": "iter/sec",
            "range": "stddev: 0.0010685363969149583",
            "extra": "mean: 520.8305832000008 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32",
            "value": 9.347132910691547,
            "unit": "iter/sec",
            "range": "stddev: 0.00009311231706144612",
            "extra": "mean: 106.98467750000304 msec\nrounds: 10"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32_parallel",
            "value": 24.583722369456503,
            "unit": "iter/sec",
            "range": "stddev: 0.0007045486830007335",
            "extra": "mean: 40.67732237500484 msec\nrounds: 24"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16",
            "value": 9.29772619949669,
            "unit": "iter/sec",
            "range": "stddev: 0.00012483740149499316",
            "extra": "mean: 107.55317790000447 msec\nrounds: 10"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16_parallel",
            "value": 24.174957966270785,
            "unit": "iter/sec",
            "range": "stddev: 0.0006099466684851882",
            "extra": "mean: 41.365118458332496 msec\nrounds: 24"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor",
            "value": 12.07217167963323,
            "unit": "iter/sec",
            "range": "stddev: 0.0001441573393992891",
            "extra": "mean: 82.83513741666582 msec\nrounds: 12"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor_parallel",
            "value": 22.36132090928747,
            "unit": "iter/sec",
            "range": "stddev: 0.0003567381056230053",
            "extra": "mean: 44.7200773181813 msec\nrounds: 22"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous",
            "value": 16.035808874313943,
            "unit": "iter/sec",
            "range": "stddev: 0.00032555866443943467",
            "extra": "mean: 62.36043394117734 msec\nrounds: 17"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous_parallel",
            "value": 34.15891567883237,
            "unit": "iter/sec",
            "range": "stddev: 0.00023527900961206098",
            "extra": "mean: 29.27493394117545 msec\nrounds: 34"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark",
            "value": 22.361415530726216,
            "unit": "iter/sec",
            "range": "stddev: 0.00021222837867362052",
            "extra": "mean: 44.71988808695617 msec\nrounds: 23"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark_parallel",
            "value": 51.817363859461075,
            "unit": "iter/sec",
            "range": "stddev: 0.00023466278145168977",
            "extra": "mean: 19.298550244898554 msec\nrounds: 49"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_int16",
            "value": 21.586282469312593,
            "unit": "iter/sec",
            "range": "stddev: 0.000513964459587323",
            "extra": "mean: 46.325716409095264 msec\nrounds: 22"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_parallel_int16",
            "value": 50.01606833925297,
            "unit": "iter/sec",
            "range": "stddev: 0.0002333358928283867",
            "extra": "mean: 19.993574729167445 msec\nrounds: 48"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_uint16",
            "value": 21.71487166161329,
            "unit": "iter/sec",
            "range": "stddev: 0.00037791281215992823",
            "extra": "mean: 46.05138890909318 msec\nrounds: 22"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_parallel_uint16",
            "value": 49.9349180008262,
            "unit": "iter/sec",
            "range": "stddev: 0.00046899849052195014",
            "extra": "mean: 20.02606672916644 msec\nrounds: 48"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int8]",
            "value": 55.84275824055824,
            "unit": "iter/sec",
            "range": "stddev: 0.000133227510457167",
            "extra": "mean: 17.90742491071486 msec\nrounds: 56"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint8]",
            "value": 56.87725263231138,
            "unit": "iter/sec",
            "range": "stddev: 0.0001852100916868802",
            "extra": "mean: 17.581721228073352 msec\nrounds: 57"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int16]",
            "value": 57.09643891932697,
            "unit": "iter/sec",
            "range": "stddev: 0.00016779894810721221",
            "extra": "mean: 17.514227137929314 msec\nrounds: 58"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint16]",
            "value": 56.25384383994928,
            "unit": "iter/sec",
            "range": "stddev: 0.0001683697998941003",
            "extra": "mean: 17.776563017545108 msec\nrounds: 57"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float32]",
            "value": 30.586264312921493,
            "unit": "iter/sec",
            "range": "stddev: 0.00024354017342843423",
            "extra": "mean: 32.69441438709923 msec\nrounds: 31"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float64]",
            "value": 30.727947504890874,
            "unit": "iter/sec",
            "range": "stddev: 0.0003171891316801801",
            "extra": "mean: 32.54366403225705 msec\nrounds: 31"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "alex@auspatious.com",
            "name": "Alex Leith",
            "username": "alexgleith"
          },
          "committer": {
            "email": "alexgleith@gmail.com",
            "name": "Alex Leith",
            "username": "alexgleith"
          },
          "distinct": true,
          "id": "b9324a2ca5f9074d6b10bd31efc7aae2653936af",
          "message": "Update repository and docs URLs to opendatacube",
          "timestamp": "2026-12-17T19:19:46+11:00",
          "tree_id": "b7daee1d0c5b53aa4dad089772a715e4a9f82803",
          "url": "https://github.com/opendatacube/datacube-compute/commit/b9324a2ca5f9074d6b10bd31efc7aae2653936af"
        },
        "date": 1797495724198,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32",
            "value": 0.8341647162492779,
            "unit": "iter/sec",
            "range": "stddev: 0.008074312162193849",
            "extra": "mean: 1.198804001800005 sec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32_parallel",
            "value": 2.206352020393617,
            "unit": "iter/sec",
            "range": "stddev: 0.008290080237543986",
            "extra": "mean: 453.2368319999989 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16",
            "value": 0.8399630711378092,
            "unit": "iter/sec",
            "range": "stddev: 0.0017918200316936724",
            "extra": "mean: 1.1905285296000045 sec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16_parallel",
            "value": 2.2344000500684214,
            "unit": "iter/sec",
            "range": "stddev: 0.004285166413146004",
            "extra": "mean: 447.54743000000303 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32",
            "value": 10.489170194956555,
            "unit": "iter/sec",
            "range": "stddev: 0.0006709145087676865",
            "extra": "mean: 95.33642618181788 msec\nrounds: 11"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32_parallel",
            "value": 28.225223225175267,
            "unit": "iter/sec",
            "range": "stddev: 0.0005353247338116514",
            "extra": "mean: 35.429303500000586 msec\nrounds: 28"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16",
            "value": 10.512835828968232,
            "unit": "iter/sec",
            "range": "stddev: 0.0008889946318697972",
            "extra": "mean: 95.1218126363668 msec\nrounds: 11"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16_parallel",
            "value": 28.130591743142674,
            "unit": "iter/sec",
            "range": "stddev: 0.0005996796673492271",
            "extra": "mean: 35.548487892856635 msec\nrounds: 28"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor",
            "value": 11.315993117884098,
            "unit": "iter/sec",
            "range": "stddev: 0.0010580201742657071",
            "extra": "mean: 88.37050266667035 msec\nrounds: 12"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor_parallel",
            "value": 23.772227566410848,
            "unit": "iter/sec",
            "range": "stddev: 0.0005762372469399098",
            "extra": "mean: 42.06589379166795 msec\nrounds: 24"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous",
            "value": 15.904901755715118,
            "unit": "iter/sec",
            "range": "stddev: 0.001099623922956041",
            "extra": "mean: 62.87369864706453 msec\nrounds: 17"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous_parallel",
            "value": 40.219469561286026,
            "unit": "iter/sec",
            "range": "stddev: 0.0005178360314168063",
            "extra": "mean: 24.863580024997844 msec\nrounds: 40"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark",
            "value": 22.331146607905225,
            "unit": "iter/sec",
            "range": "stddev: 0.00013331433831406428",
            "extra": "mean: 44.78050400000509 msec\nrounds: 23"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark_parallel",
            "value": 59.49411414595804,
            "unit": "iter/sec",
            "range": "stddev: 0.00036493933675883685",
            "extra": "mean: 16.80838540677622 msec\nrounds: 59"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_int16",
            "value": 21.87615388632516,
            "unit": "iter/sec",
            "range": "stddev: 0.0004922144542520876",
            "extra": "mean: 45.7118744545449 msec\nrounds: 22"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_parallel_int16",
            "value": 58.57062786750064,
            "unit": "iter/sec",
            "range": "stddev: 0.00028237625554958646",
            "extra": "mean: 17.07340413461531 msec\nrounds: 52"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_uint16",
            "value": 22.069621184304534,
            "unit": "iter/sec",
            "range": "stddev: 0.00012826921882703164",
            "extra": "mean: 45.31115380952618 msec\nrounds: 21"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_parallel_uint16",
            "value": 59.05109472330076,
            "unit": "iter/sec",
            "range": "stddev: 0.00031548492557844423",
            "extra": "mean: 16.93448706896561 msec\nrounds: 58"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int8]",
            "value": 61.159167344602686,
            "unit": "iter/sec",
            "range": "stddev: 0.00028083139320797686",
            "extra": "mean: 16.35077852459105 msec\nrounds: 61"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint8]",
            "value": 59.91320798941953,
            "unit": "iter/sec",
            "range": "stddev: 0.00021940562978109952",
            "extra": "mean: 16.690810483334435 msec\nrounds: 60"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int16]",
            "value": 59.04758260872445,
            "unit": "iter/sec",
            "range": "stddev: 0.00026852024923553955",
            "extra": "mean: 16.935494322035925 msec\nrounds: 59"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint16]",
            "value": 59.65032525601987,
            "unit": "iter/sec",
            "range": "stddev: 0.0002828453129568544",
            "extra": "mean: 16.76436793442431 msec\nrounds: 61"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float32]",
            "value": 27.9310978361304,
            "unit": "iter/sec",
            "range": "stddev: 0.00023544046545910527",
            "extra": "mean: 35.80238792857062 msec\nrounds: 28"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float64]",
            "value": 27.184793477409205,
            "unit": "iter/sec",
            "range": "stddev: 0.00011298309167441991",
            "extra": "mean: 36.785271178573 msec\nrounds: 28"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "alex@auspatious.com",
            "name": "Alex Leith",
            "username": "alexgleith"
          },
          "committer": {
            "email": "alexgleith@gmail.com",
            "name": "Alex Leith",
            "username": "alexgleith"
          },
          "distinct": true,
          "id": "1473a557d78e1d706dc15e6f9badb486dc7a00ac",
          "message": "ci: limit PR wheel matrix to ubuntu-latest and add workflow concurrency",
          "timestamp": "2026-12-17T20:17:11+11:00",
          "tree_id": "898b9f6d7f88e654f4b3c6b56778467853317173",
          "url": "https://github.com/opendatacube/datacube-compute/commit/1473a557d78e1d706dc15e6f9badb486dc7a00ac"
        },
        "date": 1797499146467,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32",
            "value": 1.5405383932548453,
            "unit": "iter/sec",
            "range": "stddev: 0.005743800440793206",
            "extra": "mean: 649.1237118000043 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32_parallel",
            "value": 3.887121819721931,
            "unit": "iter/sec",
            "range": "stddev: 0.0018370174369464604",
            "extra": "mean: 257.2597532000003 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16",
            "value": 1.5203386956300302,
            "unit": "iter/sec",
            "range": "stddev: 0.007076618214669434",
            "extra": "mean: 657.748173400006 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16_parallel",
            "value": 3.934777465548052,
            "unit": "iter/sec",
            "range": "stddev: 0.004912376567187395",
            "extra": "mean: 254.14397859999838 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32",
            "value": 19.043310779670524,
            "unit": "iter/sec",
            "range": "stddev: 0.0005519017014036528",
            "extra": "mean: 52.51187735000045 msec\nrounds: 20"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32_parallel",
            "value": 49.391665672859375,
            "unit": "iter/sec",
            "range": "stddev: 0.0003182455706796132",
            "extra": "mean: 20.24633075999901 msec\nrounds: 50"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16",
            "value": 18.13820714520071,
            "unit": "iter/sec",
            "range": "stddev: 0.003435152877348376",
            "extra": "mean: 55.13224057894804 msec\nrounds: 19"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16_parallel",
            "value": 46.50730442054841,
            "unit": "iter/sec",
            "range": "stddev: 0.0010659501424082364",
            "extra": "mean: 21.501998717392187 msec\nrounds: 46"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor",
            "value": 20.752613578446837,
            "unit": "iter/sec",
            "range": "stddev: 0.0005934335626163902",
            "extra": "mean: 48.18670170000061 msec\nrounds: 20"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor_parallel",
            "value": 42.422020509564526,
            "unit": "iter/sec",
            "range": "stddev: 0.0007488694213010254",
            "extra": "mean: 23.57266315909066 msec\nrounds: 44"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous",
            "value": 27.244868368714975,
            "unit": "iter/sec",
            "range": "stddev: 0.0005601767991272197",
            "extra": "mean: 36.70415971428552 msec\nrounds: 28"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous_parallel",
            "value": 67.99106289724843,
            "unit": "iter/sec",
            "range": "stddev: 0.00035457306205510965",
            "extra": "mean: 14.70781537142979 msec\nrounds: 70"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark",
            "value": 41.68291576013569,
            "unit": "iter/sec",
            "range": "stddev: 0.0004565034542614399",
            "extra": "mean: 23.990644170731706 msec\nrounds: 41"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark_parallel",
            "value": 102.9815426181282,
            "unit": "iter/sec",
            "range": "stddev: 0.00036157121559783525",
            "extra": "mean: 9.71047796116395 msec\nrounds: 103"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_int16",
            "value": 39.793965193247814,
            "unit": "iter/sec",
            "range": "stddev: 0.0005326040613586398",
            "extra": "mean: 25.129438474999688 msec\nrounds: 40"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_parallel_int16",
            "value": 98.70034582509196,
            "unit": "iter/sec",
            "range": "stddev: 0.00031647675632322925",
            "extra": "mean: 10.131676759999522 msec\nrounds: 100"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_uint16",
            "value": 40.77397132478996,
            "unit": "iter/sec",
            "range": "stddev: 0.0004473093720365625",
            "extra": "mean: 24.52545012195108 msec\nrounds: 41"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_parallel_uint16",
            "value": 102.18894398519065,
            "unit": "iter/sec",
            "range": "stddev: 0.0002634004493472937",
            "extra": "mean: 9.78579444117674 msec\nrounds: 102"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int8]",
            "value": 73.56542603422203,
            "unit": "iter/sec",
            "range": "stddev: 0.0006483753071367096",
            "extra": "mean: 13.593342061728945 msec\nrounds: 81"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint8]",
            "value": 74.60688247018084,
            "unit": "iter/sec",
            "range": "stddev: 0.00027546146619333585",
            "extra": "mean: 13.403589144737202 msec\nrounds: 76"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int16]",
            "value": 73.1799425632589,
            "unit": "iter/sec",
            "range": "stddev: 0.00031151418068020895",
            "extra": "mean: 13.664946499999921 msec\nrounds: 74"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint16]",
            "value": 71.77502782710496,
            "unit": "iter/sec",
            "range": "stddev: 0.0002705479472056159",
            "extra": "mean: 13.932422323943177 msec\nrounds: 71"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float32]",
            "value": 37.27946876521944,
            "unit": "iter/sec",
            "range": "stddev: 0.00034088686237775307",
            "extra": "mean: 26.824416578944607 msec\nrounds: 38"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float64]",
            "value": 36.5502721321601,
            "unit": "iter/sec",
            "range": "stddev: 0.0004927451689363563",
            "extra": "mean: 27.359577416664788 msec\nrounds: 36"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "will.jones@hotmail.co.nz",
            "name": "willjnz",
            "username": "willjnz"
          },
          "committer": {
            "email": "alexgleith@gmail.com",
            "name": "Alex Leith",
            "username": "alexgleith"
          },
          "distinct": true,
          "id": "862ceae8bf368c3f672656aeb54827266ad2fb71",
          "message": "Simplify test calls and add geomedian nodata tests\n\nCo-authored-by: Alex Leith <alex@auspatious.com>",
          "timestamp": "2026-12-17T20:46:02+11:00",
          "tree_id": "4e568486047e2a830d1afe7d1c94aaf54be5d3d4",
          "url": "https://github.com/opendatacube/datacube-compute/commit/862ceae8bf368c3f672656aeb54827266ad2fb71"
        },
        "date": 1797500894090,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32",
            "value": 1.004253140191409,
            "unit": "iter/sec",
            "range": "stddev: 0.0021018948554537196",
            "extra": "mean: 995.7648724000023 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_f32_parallel",
            "value": 2.637472877468574,
            "unit": "iter/sec",
            "range": "stddev: 0.002237158495354656",
            "extra": "mean: 379.15081839999516 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16",
            "value": 0.9822751461532329,
            "unit": "iter/sec",
            "range": "stddev: 0.005432822283264228",
            "extra": "mean: 1.0180446933999918 sec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_large_u16_parallel",
            "value": 2.6007364578248366,
            "unit": "iter/sec",
            "range": "stddev: 0.0015101760267028793",
            "extra": "mean: 384.5064719999982 msec\nrounds: 5"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32",
            "value": 12.333533386724291,
            "unit": "iter/sec",
            "range": "stddev: 0.00017664429908642828",
            "extra": "mean: 81.07976592307207 msec\nrounds: 13"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_f32_parallel",
            "value": 32.805690712906824,
            "unit": "iter/sec",
            "range": "stddev: 0.0004307498509356203",
            "extra": "mean: 30.482516242420324 msec\nrounds: 33"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16",
            "value": 12.327120549918044,
            "unit": "iter/sec",
            "range": "stddev: 0.0005699844571829115",
            "extra": "mean: 81.12194538461364 msec\nrounds: 13"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_realistic_u16_parallel",
            "value": 32.343327788179664,
            "unit": "iter/sec",
            "range": "stddev: 0.0005516064260273723",
            "extra": "mean: 30.91827799999802 msec\nrounds: 33"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor",
            "value": 14.680044970067861,
            "unit": "iter/sec",
            "range": "stddev: 0.0004177747862773645",
            "extra": "mean: 68.11968233332853 msec\nrounds: 15"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_block_processor_parallel",
            "value": 32.75890237342809,
            "unit": "iter/sec",
            "range": "stddev: 0.0005290853242668327",
            "extra": "mean: 30.52605330302933 msec\nrounds: 33"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous",
            "value": 19.371498904859102,
            "unit": "iter/sec",
            "range": "stddev: 0.0006920618305608788",
            "extra": "mean: 51.622231449997 msec\nrounds: 20"
          },
          {
            "name": "tests/test_benchmarks.py::test_benchmark_fiji_contiguous_parallel",
            "value": 48.235681517554575,
            "unit": "iter/sec",
            "range": "stddev: 0.000502766951313698",
            "extra": "mean: 20.731540812501354 msec\nrounds: 48"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark",
            "value": 26.25822841704066,
            "unit": "iter/sec",
            "range": "stddev: 0.0003414034787758658",
            "extra": "mean: 38.083300370372115 msec\nrounds: 27"
          },
          {
            "name": "tests/test_geomedian.py::test_benchmark_parallel",
            "value": 70.58950559676117,
            "unit": "iter/sec",
            "range": "stddev: 0.0002528823700244738",
            "extra": "mean: 14.166411728571202 msec\nrounds: 70"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_int16",
            "value": 25.934417469658584,
            "unit": "iter/sec",
            "range": "stddev: 0.0004596292146843129",
            "extra": "mean: 38.558799370370615 msec\nrounds: 27"
          },
          {
            "name": "tests/test_geomedian_int16.py::test_benchmark_parallel_int16",
            "value": 68.69914175384831,
            "unit": "iter/sec",
            "range": "stddev: 0.0003027105959731535",
            "extra": "mean: 14.556222602940787 msec\nrounds: 68"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_uint16",
            "value": 25.679154845144996,
            "unit": "iter/sec",
            "range": "stddev: 0.00031330408132497907",
            "extra": "mean: 38.942091592592426 msec\nrounds: 27"
          },
          {
            "name": "tests/test_geomedian_uint16.py::test_benchmark_parallel_uint16",
            "value": 68.45662981362334,
            "unit": "iter/sec",
            "range": "stddev: 0.00029269581830436203",
            "extra": "mean: 14.607788942028712 msec\nrounds: 69"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int8]",
            "value": 69.4205658358872,
            "unit": "iter/sec",
            "range": "stddev: 0.00004043779142018369",
            "extra": "mean: 14.404953171428149 msec\nrounds: 70"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint8]",
            "value": 70.50298469718823,
            "unit": "iter/sec",
            "range": "stddev: 0.000051843536557045564",
            "extra": "mean: 14.183796676055923 msec\nrounds: 71"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[int16]",
            "value": 70.20881580158105,
            "unit": "iter/sec",
            "range": "stddev: 0.000053145590564676114",
            "extra": "mean: 14.243225563384032 msec\nrounds: 71"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[uint16]",
            "value": 70.12208232805715,
            "unit": "iter/sec",
            "range": "stddev: 0.00017754158635705997",
            "extra": "mean: 14.260842901407699 msec\nrounds: 71"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float32]",
            "value": 31.343362817641733,
            "unit": "iter/sec",
            "range": "stddev: 0.00013260189253294757",
            "extra": "mean: 31.904681250001232 msec\nrounds: 32"
          },
          {
            "name": "tests/test_percentile.py::test_benchmark_percentile[float64]",
            "value": 30.679795192336616,
            "unit": "iter/sec",
            "range": "stddev: 0.00008291292131502317",
            "extra": "mean: 32.59474170967693 msec\nrounds: 31"
          }
        ]
      }
    ]
  }
}