# Real Go-ICP output fixture

`go_icp_output.txt` is the numeric output produced by the pinned Go-ICP
solver at commit `937f114590f7df8b003d05f594b55527e230fef0`, with only
trailing whitespace removed.
It contains one timing line, three rotation rows, and three single-value
translation rows.

To reproduce it, build the pinned sources and run the solver from
`py_simple_go_icp_interface/Go-ICP`:

```sh
g++ ConfigMap.cpp jly_3ddt.cpp jly_goicp.cpp jly_main.cpp matrix.cpp StringTokenizer.cpp -o GoIcp.out -std=c++17
./GoIcp.out demo/model_rand.txt demo/data_rand.txt 0 ../../tests/fixtures/go_icp_config.txt ../../tests/fixtures/go_icp_output.txt
```

`go_icp_config.txt` is `demo/config.txt` with `distTransSize` reduced from
300 to 50 so this parser-fixture generation is quick. The solver's matrix
writer uses `%12.7f`; the fixture deliberately preserves that actual output
precision and layout rather than substituting synthetic high-precision text.
