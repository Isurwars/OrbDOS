# OrbDOS C++ LibTorch Inference

Build against a LibTorch installation:

```bash
mkdir -p build && cd build
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
cmake --build . --config Release
./orbdos_inference ../../exported_models/bismuth/bismuth_full_heads.pt
```
