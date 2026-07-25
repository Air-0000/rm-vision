"""Build TensorRT engine from ONNX using Python API"""
import os, sys, time
os.add_dll_directory(r'E:\Download\Compressed\TensorRT-10.9.0.34.Windows.win10.cuda-12.8\TensorRT-10.9.0.34\lib')

import tensorrt as trt

ONNX_PATH = r'E:\Desktop\dev\sp_vision_25\assets\best2-sim.onnx'
ENGINE_PATH = r'E:\Desktop\dev\sp_vision_25\assets\best2-sim.engine'

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

print(f'Parsing {ONNX_PATH}...')
t0 = time.time()
with open(ONNX_PATH, 'rb') as f:
    if not parser.parse(f.read()):
        for e in range(parser.num_errors):
            print(f'  Parse error: {parser.get_error(e)}')
        sys.exit(1)
print(f'  Parsed in {time.time()-t0:.2f}s')
print(f'  Network: {network.num_layers} layers, {network.num_inputs} inputs, {network.num_outputs} outputs')

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2GB

if builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
    print('  FP16: enabled')
else:
    print('  FP16: NOT available, using FP32')

profile = builder.create_optimization_profile()
for i in range(network.num_inputs):
    inp = network.get_input(i)
    shape = inp.shape
    print(f'  Input "{inp.name}": shape={shape}')
    profile.set_shape(inp.name, shape, shape, shape)
config.add_optimization_profile(profile)

print(f'\nBuilding engine (this may take several minutes)...')
t0 = time.time()
serialized = builder.build_serialized_network(network, config)
if serialized is None:
    print('FAILED: engine build returned None')
    sys.exit(1)
build_time = time.time() - t0

with open(ENGINE_PATH, 'wb') as f:
    f.write(serialized)

size_mb = os.path.getsize(ENGINE_PATH) / 1024 / 1024
print(f'Done: {ENGINE_PATH} ({size_mb:.1f} MB) in {build_time:.0f}s')
