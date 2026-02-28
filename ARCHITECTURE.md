# MLC-LLM Architecture Guide

> A comprehensive guide for new contributors to understand the codebase and start contributing.
>
> MLC-LLM is a cross-platform LLM deployment engine that uses **ML compilation** (via Apache TVM/Relax) to run large language models natively on diverse hardware — CUDA, Metal, Vulkan, OpenCL, WebGPU, and CPU — with a single unified codebase.

---

## Table of Contents

1. [High-Level Architecture](#high-level-architecture)
2. [Calling Flow: Upper Layers to C++ Core](#calling-flow-upper-layers-to-c-core)
3. [Repository Structure](#repository-structure)
4. [C++ Core Runtime](#c-core-runtime)
5. [Python Package](#python-package)
6. [Compilation Pipeline](#compilation-pipeline)
7. [Serving Engine Deep Dive](#serving-engine-deep-dive)
8. [JSON FFI — The Universal SDK Interface](#json-ffi--the-universal-sdk-interface)
9. [Platform SDKs](#platform-sdks)
10. [Model System](#model-system)
11. [Quantization](#quantization)
12. [Build System](#build-system)
13. [Key Data Flows](#key-data-flows)
14. [Building a New Platform SDK (e.g., React Native)](#building-a-new-platform-sdk)
15. [Getting Started as a Contributor](#getting-started-as-a-contributor)

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Application Layer                            │
│  Python CLI / REST Server / iOS App / Android App / WebLLM / ...   │
├─────────────────────────────────────────────────────────────────────┤
│                     Platform SDK Layer                               │
│  MLCEngine (Python) │ MLCSwift (iOS) │ mlc4j (Android) │ WASM (Web)│
├─────────────────────────────────────────────────────────────────────┤
│                   JSON FFI Interface                                 │
│    OpenAI-compatible JSON in/out over TVM FFI function calls        │
├─────────────────────────────────────────────────────────────────────┤
│                   C++ Core Runtime                                   │
│  ThreadedEngine → Engine → EngineActions → Model (TVM Relax)       │
│  ┌────────────┬──────────┬───────────┬──────────┬────────────┐     │
│  │ KV Cache   │ Sampler  │ Tokenizer │ Logit    │ Prefix     │     │
│  │ (Paged)    │ CPU/GPU  │ (HF/SP)   │ Processor│ Cache      │     │
│  └────────────┴──────────┴───────────┴──────────┴────────────┘     │
├─────────────────────────────────────────────────────────────────────┤
│                   TVM Runtime                                        │
│  Hardware backends: CUDA │ Metal │ Vulkan │ OpenCL │ WebGPU │ CPU  │
└─────────────────────────────────────────────────────────────────────┘
```

**Key insight**: The JSON FFI layer is the universal boundary. Every platform SDK — Python, Swift, Kotlin, WASM — talks to the same C++ engine through JSON strings over TVM's FFI system. This means adding a new platform is a matter of bridging TVM FFI to that platform's native runtime.

---

## Calling Flow: Upper Layers to C++ Core

How application and SDK code reaches the C++ engine. **TVM FFI** is the bridge: C++ registers functions with TVM; Python (or other runtimes) call `tvm.get_global_func("...")` and invoke them. There are two main paths:

### Path A: Python engine (direct serve FFI)

Used by the Python `MLCEngine` / `AsyncMLCEngine`, REST server, and `sample_mlc_engine.py`. Python talks to the C++ engine via the **serve** FFI (no JSON on the boundary).

```
  Python application / REST server / sample_mlc_engine.py
           │
           ▼
  python/mlc_llm/serve/engine_base.py  (MLCEngineBase)
           │  tvm.get_global_func("mlc.serve.create_threaded_engine")()
           │  self._ffi["init_threaded_engine"](...)
           │  self._ffi["reload"](...)
           │  self._ffi["add_request"](...)
           ▼
  ┌─────────────────────────────────────────────────────────┐
  │  TVM FFI  (bridge: Python ↔ C++)                        │
  │  Registry: "mlc.serve.*"                                 │
  └─────────────────────────────────────────────────────────┘
           │
           ▼
  cpp/serve/  (C++ entry points registered with TVM)
  ThreadedEngine, init_threaded_engine, reload, add_request, ...
           │
           ▼
  cpp/serve/engine.cc  (EngineImpl, EngineState, Model, ...)
           │
           ▼
  C++ core  (KV cache, sampler, tokenizer, engine actions, Model/TVM)
```

### Path B: Mobile / JSON FFI (JSON in, JSON out)

Used by iOS (MLCSwift), Android (mlc4j), and the Python `json_ffi` module (e.g. chat CLI). The boundary is **JSON strings**; the C++ JSON FFI layer parses them and calls the same engine underneath.

```
  iOS app (Swift) / Android app (Kotlin) / Python json_ffi (chat CLI)
           │
           │  JSON request strings
           │  e.g. chat_completion(request_json, request_id)
           ▼
  Platform wrapper  (MLCSwift, mlc4j, or python/mlc_llm/json_ffi/engine.py)
           │  TVM: get "mlc.json_ffi.CreateJSONFFIEngine"
           │       then module["chat_completion"](json_str, id)
           │       module["reload"](engine_config_json)
           ▼
  ┌─────────────────────────────────────────────────────────┐
  │  TVM FFI  (bridge)                                       │
  │  Registry: "mlc.json_ffi.*"                              │
  └─────────────────────────────────────────────────────────┘
           │
           ▼
  cpp/json_ffi/json_ffi_engine.cc  (JSONFFIEngine)
  Parses JSON → builds Request → calls ThreadedEngine
           │
           ▼
  cpp/serve/threaded_engine  (same as Path A)
           │
           ▼
  C++ core  (EngineImpl, Model, KV cache, sampler, ...)
```

### Summary

| Path   | Entry from above        | TVM FFI namespace   | C++ boundary layer   | Then into        |
|--------|-------------------------|---------------------|------------------------|------------------|
| **A**  | Python engine_base.py   | `mlc.serve`         | cpp/serve (ThreadedEngine) | C++ core         |
| **B**  | iOS / Android / json_ffi | `mlc.json_ffi`    | cpp/json_ffi (JSONFFIEngine) | ThreadedEngine → C++ core |

Both paths end at the same **C++ core** (engine, model, KV cache, sampler). TVM FFI is what exposes that core to Python and to mobile runtimes.

---

## Repository Structure

```
mlc-llm/
├── cpp/                    # C++ core runtime (the engine)
├── python/                 # Python package (mlc_llm)
│   └── mlc_llm/
│       ├── serve/          # Serving engine (Python layer)
│       ├── model/          # 30+ model architecture definitions
│       ├── compiler_pass/  # TVM compilation passes
│       ├── quantization/   # Quantization algorithms
│       ├── cli/            # Command-line tools
│       ├── interface/      # High-level Python APIs
│       ├── protocol/       # OpenAI-compatible protocol types
│       ├── router/         # Multi-endpoint routing
│       └── json_ffi/       # Python JSON FFI engine wrapper
├── ios/                    # iOS SDK + example apps
│   ├── MLCSwift/           # Swift package (the SDK)
│   ├── MLCChat/            # Chat app example
│   └── MLCEngineExample/   # Minimal engine example
├── android/                # Android SDK + example apps
│   ├── mlc4j/              # Java/Kotlin library (the SDK)
│   ├── MLCChat/            # Chat app example
│   └── MLCEngineExample/   # Minimal engine example
├── web/                    # WebAssembly runtime (used by WebLLM)
├── 3rdparty/               # Git submodules
│   ├── tvm/                # Apache TVM/Relax compiler
│   ├── tokenizers-cpp/     # Tokenizer library
│   ├── xgrammar/           # Grammar-guided generation
│   ├── googletest/         # C++ test framework
│   ├── argparse/           # C++ argument parser
│   └── stb/                # Single-file C libraries
├── docs/                   # Sphinx documentation (llm.mlc.ai/docs)
├── tests/                  # Python + C++ tests
├── examples/               # Python + REST API examples
├── cmake/                  # CMake utilities
├── ci/                     # CI/CD configs (Jenkins + GitHub Actions)
├── scripts/                # Build & deployment scripts
└── site/                   # GitHub Pages site (Jekyll)
```

---

## C++ Core Runtime

**Location**: `cpp/`

The C++ runtime is the heart of MLC-LLM. It handles inference, batching, KV cache management, sampling, and streaming — all performance-critical work.

### Directory Layout

```
cpp/
├── base.h                      # DLL export macros
├── serve/                      # Core serving engine
│   ├── engine.h/cc             # Engine interface + implementation
│   ├── threaded_engine.h/cc    # Thread-safe engine wrapper
│   ├── engine_state.h/cc       # Request queues, state tracking
│   ├── request.h/cc            # Request data type
│   ├── request_state.h/cc      # Mutable request state
│   ├── model.h/cc              # Model runtime interface (TVM module)
│   ├── config.h/cc             # Engine/generation config
│   ├── data.h/cc               # Data types (text, token, image)
│   ├── metrics.h/cc            # Performance metrics
│   ├── prefix_cache.h/cc       # Prefix caching (radix tree)
│   ├── radix_tree.h/cc         # Paged radix tree implementation
│   ├── logit_processor.h/cc    # Penalties, bias, grammar masks
│   ├── function_table.h/cc     # TVM function dispatch table
│   ├── event_trace_recorder.h  # Chrome-format event tracing
│   ├── sampler/                # Token sampling
│   │   ├── sampler.h           # Sampler interface
│   │   ├── cpu_sampler.cc      # CPU fallback sampler
│   │   └── gpu_sampler.cc      # GPU sampler (CUDA/Metal/Vulkan)
│   └── engine_actions/         # Engine action state machine
│       ├── action.h                    # Action interface
│       ├── new_request_prefill.cc      # Prefill new requests
│       ├── batch_decode.cc             # Batch auto-regressive decode
│       ├── batch_draft.cc              # Speculative: draft tokens
│       ├── batch_verify.cc             # Speculative: verify drafts
│       ├── eagle_batch_draft.cc        # Eagle-style speculative
│       ├── eagle_batch_verify.cc       # Eagle verification
│       └── batch_jump_forward.cc       # Grammar-guided jump
├── json_ffi/                   # JSON FFI layer (universal API)
│   ├── json_ffi_engine.h/cc    # JSON wrapper around ThreadedEngine
│   ├── openai_api_protocol.h/cc# OpenAI request/response parsing
│   ├── conv_template.h/cc      # Conversation template handling
│   └── image_utils.h/cc        # Multi-modal image processing
├── tokenizers/                 # Tokenizer integration
│   ├── tokenizers.h/cc         # Tokenizer wrapper (HuggingFace/SentencePiece)
│   └── streamer.h/cc           # Text streaming + stop string detection
├── metadata/                   # Model metadata parsing
│   └── model.h/cc
├── multi_gpu/                  # Distributed inference
│   ├── multi_gpu_loader.cc     # Tensor-parallel parameter loading
│   └── builtin.cc              # Multi-GPU builtins
└── support/                    # Utilities
    ├── result.h                # Result<T, E> type
    ├── random.h                # Random number generator
    └── utils.h                 # General utilities
```

### Class Hierarchy

```
Engine (abstract interface)
├── EngineImpl
│   ├── Step()           — one iteration of the engine loop
│   ├── AddRequest()     — enqueue a new inference request
│   ├── AbortRequest()   — cancel a request
│   └── Uses: Model[], EngineState, EngineAction[], Tokenizer, Sampler
└── ThreadedEngine (thread-safe wrapper)
    ├── Background thread calls EngineImpl::Step() in a loop
    ├── Instruction queue protected by mutex
    └── Stream callback on separate thread

JSONFFIEngine (wraps ThreadedEngine)
├── All I/O is JSON strings
├── Registered as TVM module "mlc.json_ffi"
└── Functions: init_background_engine, reload, chat_completion, abort, reset, ...
```

### Request Lifecycle

```
1. JSON request string arrives (OpenAI chat/completion format)
2. JSONFFIEngine parses JSON → Request object
3. Request placed in EngineState.waiting_queue
4. Engine::Step() runs actions in order:

   ┌──────────────────────────────────┐
   │  NewRequestPrefillAction         │  Takes from waiting_queue
   │  • Match prefix cache            │  • Reuse KV cache for shared prefixes
   │  • Tokenize inputs               │
   │  • Batch prefill through model   │
   │  • Sample first token            │
   │  • Move to running_queue         │
   └──────────────┬───────────────────┘
                  ▼
   ┌──────────────────────────────────┐
   │  BatchDecodeAction               │  Process running_queue
   │  • Get last token embeddings     │
   │  • Batch decode through model    │
   │  • Apply logit processor         │
   │  • Sample next token             │
   │  • Check finish conditions       │
   │  • Stream delta tokens back      │
   └──────────────────────────────────┘

5. Stream callback fires with JSON response chunks
6. Finished requests removed from running_queue
```

---

## Python Package

**Location**: `python/mlc_llm/`

The Python package provides: (a) a high-level engine API, (b) an OpenAI-compatible REST server, (c) model compilation tools, and (d) CLI commands.

### Module Map

| Module | Purpose |
|---|---|
| `serve/` | Engine API (`MLCEngine`, `AsyncMLCEngine`), REST server, config |
| `model/` | 30+ model architectures (Llama, GPT, Mistral, Phi, Qwen, ...) |
| `compiler_pass/` | 24 TVM compilation passes |
| `quantization/` | Quantization algorithms (group, AWQ, FP8, block-scale) |
| `interface/` | High-level APIs: `compile()`, `convert_weight()`, `gen_config()` |
| `cli/` | CLI tools: `serve`, `chat`, `compile`, `convert_weight`, `bench` |
| `protocol/` | Pydantic models for OpenAI API protocol |
| `router/` | Multi-endpoint routing (round-robin, disaggregated serving) |
| `json_ffi/` | Python wrapper for JSON FFI engine |
| `loader/` | Weight loading from various formats |
| `nn/`, `op/` | Neural network and operator definitions for TVM |
| `support/` | Utilities, logging, config helpers |

### Python → C++ Binding

The binding uses TVM's FFI system:

```
Python                          C++
──────                          ───
tvm_ffi.init_ffi_api()    ←→   TVM_FFI_REGISTER_GLOBAL("mlc.serve.*")
tvm.runtime.Object         ←→   tvm::runtime::Object
TypedFunction<>            ←→   C++ functions with type-safe args
```

Library loading (`base.py`) finds `libmlc_llm.so` via multiple search paths including build directories, `MLC_LIBRARY_PATH` env var, and conda prefixes.

### Engine API

```python
# Synchronous
engine = MLCEngine(model="path/to/model", model_lib="path/to/lib.so")
response = engine.chat.completions.create(
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True
)
for chunk in response:
    print(chunk.choices[0].delta.content, end="")

# Asynchronous
async_engine = AsyncMLCEngine(model="path/to/model")
async for chunk in await async_engine.chat.completions.create(...):
    print(chunk.choices[0].delta.content, end="")
```

### REST Server

```bash
mlc_llm serve ./model --model-lib ./lib.so
# Starts FastAPI server at http://localhost:8000
# Endpoints: /v1/chat/completions, /v1/completions, /v1/models
# Compatible with OpenAI Python client
```

---

## Compilation Pipeline

MLC-LLM compiles models from framework weights (PyTorch/HuggingFace) into optimized, hardware-specific binaries using TVM Relax.

### Flow

```
HuggingFace Model
       │
       ▼
┌──────────────────┐
│  1. Load Config   │  model/llama/llama_model.py → LlamaConfig
│  2. Build IR      │  nn.Module → TVM Relax IR
│  3. Quantize      │  Apply quantization scheme (e.g., q4f16_1)
│  4. Export TVM    │  Export to TVM IRModule
└────────┬─────────┘
         ▼
┌──────────────────────────────────────────────┐
│  TVM Compilation Pipeline ("mlc_llm")         │
│                                               │
│  Phase 0: Attach metadata (KV cache, bounds)  │
│  Phase 1: Graph opts (fuse ops, BLAS dispatch) │
│  Phase 2: Lower to TIR (legalize, fuse TIR)   │
│  Phase 3: TIR opts (dequantize fusion)         │
│  Phase 4: Low-level opts (DLight schedules)    │
│  Phase 5: VM codegen (memory plan, CUDA graph) │
└────────┬─────────────────────────────────────┘
         ▼
   Compiled library (.so / .dylib / .dll / .wasm)
   + Converted weights (ndarray-cache)
```

### CLI

```bash
# Compile model
mlc_llm compile ./model-config.json \
  --quantization q4f16_1 \
  --target "cuda -arch=sm_80" \
  --output ./model-lib.so

# Convert weights
mlc_llm convert_weight ./hf-model-path \
  --quantization q4f16_1 \
  --output ./mlc-weights/
```

---

## Serving Engine Deep Dive

### Engine State

```cpp
EngineState {
  waiting_queue: vector<Request>     // Pending requests (not yet prefilled)
  running_queue: vector<Request>     // Active requests (generating tokens)
  request_states: map<id, State>     // Mutable state per request
  prefix_cache: PrefixCache          // Radix tree for KV reuse
  metrics: EngineMetrics             // Throughput, latency stats
}
```

### Paged KV Cache

The engine uses paged memory allocation for KV cache, similar to vLLM:
- Memory divided into fixed-size pages
- Pages allocated/freed per-sequence
- Enables efficient batching of variable-length sequences
- Prefix cache reuses pages across requests with shared prefixes

### Speculative Decoding

MLC-LLM supports multiple speculative decoding strategies:
- **Standard**: Small draft model generates candidates, large model verifies
- **Eagle**: Reuses hidden states from the main model for drafting
- **Medusa**: Tree-based multi-token prediction heads
- **Auto**: Dynamically switches between speculative and normal decoding

### Advanced Features

- **Grammar-guided generation**: Uses xgrammar to constrain outputs (JSON schema, etc.)
- **Disaggregated inference**: Separate prefill and decode instances for better GPU utilization
- **Multi-GPU**: Tensor parallelism and pipeline parallelism via TVM Disco
- **Prefix caching**: Radix tree for efficient KV cache reuse across requests

---

## JSON FFI — The Universal SDK Interface

This is the most important abstraction for building new SDKs. Every platform communicates with the engine through this layer.

### Registered Functions

The `JSONFFIEngine` C++ class registers itself as a TVM module with these functions:

| Function | Signature | Purpose |
|---|---|---|
| `init_background_engine` | `(device_type, device_id, callback) → void` | Initialize engine with stream callback |
| `reload` | `(engine_config_json) → void` | Load/reload a model |
| `chat_completion` | `(request_json, request_id) → bool` | Submit a chat completion request |
| `abort` | `(request_id) → void` | Cancel a request |
| `run_background_loop` | `() → void` | Start the inference loop (blocks) |
| `run_background_stream_back_loop` | `() → void` | Start the callback loop (blocks) |
| `exit_background_loop` | `() → void` | Signal shutdown |
| `reset` | `() → void` | Reset engine state |
| `unload` | `() → void` | Unload current model |

### Factory Function

```
TVM global function: "mlc.json_ffi.CreateJSONFFIEngine"
Returns: TVM Module with the above functions
```

### Protocol

- **Input**: OpenAI-compatible JSON strings
- **Output**: JSON arrays of `ChatCompletionStreamResponse` objects via callback
- **Streaming**: Callback fires repeatedly with delta chunks; final chunk includes `usage`

### Integration Pattern (Pseudocode)

```
module = tvm.get_global_func("mlc.json_ffi.CreateJSONFFIEngine")()
init   = module.get_function("init_background_engine")
reload = module.get_function("reload")
chat   = module.get_function("chat_completion")
loop   = module.get_function("run_background_loop")
stream = module.get_function("run_background_stream_back_loop")

init(device_type, device_id, callback_fn)
Thread.new { loop() }
Thread.new { stream() }
reload(engine_config_json)
chat(request_json, request_id)  // responses arrive via callback_fn
```

---

## Platform SDKs

### iOS (MLCSwift)

**Architecture**: Swift API → Objective-C++ bridge → C++ JSON FFI → TVM (Metal)

```
Swift: MLCEngine.chat.completions.create()
  └─→ ObjC++: JSONFFIEngine (LLMEngine.mm)
       └─→ C++: mlc.json_ffi.CreateJSONFFIEngine
            └─→ TVM Runtime (Metal GPU)
```

- **Streaming**: Swift `AsyncStream<ChatCompletionStreamResponse>`
- **Threading**: Two background threads (inference loop + callback loop)
- **GPU**: Metal backend
- **Build**: `prepare_libs.sh` → CMake → `libmlc_llm_static.a`

### Android (mlc4j)

**Architecture**: Kotlin API → Java FFI bridge → JNI → C++ JSON FFI → TVM (OpenCL)

```
Kotlin: MLCEngine.chat.completions.create()
  └─→ Java: JSONFFIEngine (TVM Function calls)
       └─→ JNI: tvm4j_runtime_packed.so
            └─→ C++: mlc.json_ffi.CreateJSONFFIEngine
                 └─→ TVM Runtime (OpenCL GPU)
```

- **Streaming**: Kotlin `ReceiveChannel<ChatCompletionStreamResponse>`
- **Threading**: Two background threads (same pattern as iOS)
- **GPU**: OpenCL backend
- **Build**: `prepare_libs.py` → CMake → `tvm4j_runtime_packed.so`

### Web (WASM)

**Architecture**: JavaScript (WebLLM) → WASM → C++ JSON FFI → TVM (WebGPU)

- MLC-LLM builds `mlc_wasm_runtime.bc` (LLVM bitcode)
- The full web SDK lives in the separate [WebLLM](https://github.com/mlc-ai/web-llm) project
- Uses Emscripten for compilation, WebGPU for GPU access

### Common Pattern Across All SDKs

Every SDK follows the same 5-step pattern:

1. **Get module**: Call `mlc.json_ffi.CreateJSONFFIEngine` via TVM FFI
2. **Set callback**: Pass a platform-native callback function for streaming
3. **Start threads**: Two background threads (inference + callbacks)
4. **Load model**: Call `reload` with engine config JSON
5. **Send requests**: Call `chat_completion` with OpenAI-format JSON

---

## Model System

### Supported Architectures (30+)

Models are defined in `python/mlc_llm/model/` with each having:
- `*_model.py` — Architecture definition (nn.Module subclass)
- `*_loader.py` — Weight mapping from HuggingFace format
- `*_quantization.py` — Quantization-specific modifications

Key supported model families:
Llama, Mistral, GPT-2, GPT-NeoX, Phi, Qwen, Gemma, Starcoder, RWKV, Orion, InternLM, Eagle, Medusa, DeepSeek, and more.

### Model Registry

```python
# python/mlc_llm/model/model.py
MODELS = {
    "llama": Model(
        model=llama_model.LlamaForCausalLM,
        config=llama_model.LlamaConfig,
        source={"huggingface-torch": llama_loader.huggingface, ...},
        quantize={"group-quant": llama_quantization.group_quant, ...},
    ),
    # ... 30+ more
}
```

### Adding a New Model

1. Create `python/mlc_llm/model/mymodel/` with `mymodel_model.py`, `mymodel_loader.py`
2. Define config dataclass and `nn.Module` architecture
3. Implement weight mapping in the loader
4. Register in `MODELS` dict
5. The compilation pipeline and serving engine handle the rest

---

## Quantization

**Location**: `python/mlc_llm/quantization/`

| Scheme | Description | Example Names |
|---|---|---|
| NoQuantize | FP16/BF16, no quantization | `q0f16`, `q0bf16` |
| GroupQuantize | Group-wise weight quantization | `q4f16_1`, `q3f16_0`, `q4f32_1` |
| AWQQuantize | Activation-aware weight quantization | `q4f16_awq` |
| FTQuantize | FasterTransformer-style | `q4f16_ft` |
| PerTensorQuantize | Per-tensor FP8 | `q4f16_fp8` |
| BlockScaleQuantize | Block-scale quantization | Various |

Quantization is applied during compilation, not at runtime. The compiler fuses dequantization with matrix multiplication for optimal performance.

---

## Build System

### CMake (C++ Core)

```bash
mkdir build && cd build
# Interactive config generator:
python ../cmake/gen_cmake_config.py
# OR manual config:
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DUSE_CUDA=ON          # or -DUSE_METAL=ON, -DUSE_VULKAN=ON, etc.
make -j$(nproc)
```

**Targets**:
- `mlc_llm` — Shared library
- `mlc_llm_static` — Static library (used by mobile SDKs)
- `mlc_llm_module` — TVM module
- `mlc_llm_cpp_tests` — C++ tests (optional, `-DBUILD_CPP_TEST=ON`)

### Python Package

```bash
pip install --no-build-isolation .
# OR for development:
pip install -e .
```

Uses `scikit-build-core` to invoke CMake during Python package build.

### Mobile Builds

```bash
# iOS
cd ios && ./prepare_libs.sh    # Builds libmlc_llm_static.a with Metal

# Android
cd android/mlc4j && python prepare_libs.py   # Builds .so with OpenCL
```

---

## Key Data Flows

### Chat Completion (End-to-End)

```
User sends: {"messages": [{"role": "user", "content": "Hi"}]}
    │
    ▼
Platform SDK serializes to JSON string
    │
    ▼
JSON FFI Engine receives JSON + request_id
    │
    ▼
Parse → ChatCompletionRequest → apply conversation template
    │
    ▼
Create Request object → add to waiting_queue
    │
    ▼
Engine::Step() — NewRequestPrefillAction:
  • Tokenize: "Hi" → [token_ids]
  • Check prefix cache for KV reuse
  • Prefill through model (batch matmul)
  • Sample first output token
  • Move request to running_queue
    │
    ▼
Engine::Step() — BatchDecodeAction (repeated):
  • Embed last token
  • Decode step through model
  • Apply logit processor (temperature, top_p, penalties)
  • Sample next token
  • Check stop conditions (EOS, max_tokens, stop strings)
  • Stream delta tokens via callback
    │
    ▼
Callback fires with JSON: [{"id":"req_1","choices":[{"delta":{"content":"Hello"}}]}]
    │
    ▼
Platform SDK parses JSON → yields to app
    │
    ▼
Final callback includes usage: {"prompt_tokens": 5, "completion_tokens": 12}
```

---

## Building a New Platform SDK

### What You Need

Building a React Native SDK (or any new platform SDK) requires:

1. **Native bridge to TVM FFI** — Call `mlc.json_ffi.CreateJSONFFIEngine` from your platform
2. **Stream callback adapter** — Convert your platform's callback mechanism to a TVM Function
3. **Two background threads** — One for inference, one for callbacks
4. **JSON serialization** — Convert requests/responses to/from OpenAI-format JSON
5. **High-level API** — Expose a developer-friendly interface

### React Native SDK Architecture

```
┌─────────────────────────────────────────┐
│  TypeScript: MLCEngine                   │
│  • chat.completions.create()            │
│  • NativeEventEmitter for streaming     │
├─────────────────────────────────────────┤
│  React Native Bridge                     │
├──────────────────┬──────────────────────┤
│  iOS Native Module│  Android Native Mod  │
│  (Obj-C/Swift)   │  (Kotlin/Java)       │
│  Wraps MLCSwift  │  Wraps mlc4j         │
├──────────────────┴──────────────────────┤
│  C++ JSON FFI Engine                     │
│  (libmlc_llm_static)                    │
├─────────────────────────────────────────┤
│  TVM Runtime (Metal / OpenCL)            │
└─────────────────────────────────────────┘
```

### Key Implementation Points

**iOS Native Module** (wraps existing MLCSwift):
- Create `RCTBridgeModule` subclass
- Forward calls to `MLCEngine` from MLCSwift
- Emit streaming events via `RCTEventEmitter`

**Android Native Module** (wraps existing mlc4j):
- Create `ReactContextBaseJavaModule` subclass
- Forward calls to `MLCEngine` from mlc4j
- Emit streaming events via `RCTDeviceEventEmitter`

**TypeScript Layer**:
- `MLCEngine` class wraps `NativeModules.MLCEngineModule`
- `NativeEventEmitter` receives streaming chunks
- Async iterators or callbacks for developer API
- TypeScript types matching OpenAI API

### Key Considerations

- **Model files**: Models are large (1-7GB+). Need a strategy for bundling, downloading, and caching on device.
- **Memory**: LLMs require significant RAM. Monitor and manage memory carefully on mobile.
- **Threading**: The two background threads are already handled by the underlying SDKs — the RN bridge just needs to forward calls.
- **GPU access**: iOS uses Metal, Android uses OpenCL — both handled by TVM runtime.
- **Build complexity**: Need to link `libmlc_llm_static` + TVM runtime into the native modules.

### Observability Hooks

For an observability platform, key metrics are available from:
- `EngineMetrics` (C++) — Throughput, latency, batch sizes
- `RequestMetrics` (C++) — Per-request timing (prefill, decode, total)
- `EventTraceRecorder` (C++) — Chrome-trace format event logs
- `usage` field in responses — Token counts per request
- Engine state — Queue depths, active requests, cache hit rates

These can be exposed through additional JSON FFI functions or by extending the stream callback to include telemetry data.

---

## Getting Started as a Contributor

### Prerequisites

- Python >= 3.9
- CMake >= 3.18
- C++17 compiler
- GPU SDK (CUDA Toolkit / Xcode with Metal / Vulkan SDK, depending on target)

### First Build

```bash
# Clone with submodules
git clone --recursive https://github.com/EdgeAI-DOS/mlc-llm.git
cd mlc-llm

# Build C++ core
mkdir build && cd build
python ../cmake/gen_cmake_config.py   # Interactive config
cmake .. && make -j$(nproc)
cd ..

# Install Python package (dev mode)
pip install -e ".[dev]"
```

### Running Tests

```bash
# Python tests
pytest tests/python/ -v

# C++ tests (if built with -DBUILD_CPP_TEST=ON)
cd build && ctest
```

### Code Quality

```bash
# Pre-commit hooks (auto-format)
pre-commit install
pre-commit run --all-files

# Individual tools
black python/          # Python formatting
isort python/          # Import sorting
clang-format -i cpp/   # C++ formatting
pylint python/mlc_llm/ # Python linting
mypy python/mlc_llm/   # Type checking
```

### Key Files to Read First

1. `cpp/json_ffi/json_ffi_engine.h` — The universal API boundary
2. `cpp/serve/engine.h` — Core engine interface
3. `cpp/serve/engine_actions/action.h` — Action pattern
4. `python/mlc_llm/serve/engine_base.py` — Python engine base class
5. `ios/MLCSwift/Sources/Swift/LLMEngine.swift` — iOS SDK (good reference for new SDKs)
6. `android/mlc4j/src/main/java/ai/mlc/mlcllm/MLCEngine.kt` — Android SDK

### Architecture Decision Records

- **Why TVM?** — Enables compilation to any hardware target from a single model definition
- **Why JSON FFI?** — Language-agnostic interface; any platform that can call C functions can use it
- **Why paged KV cache?** — Efficient memory use for variable-length sequences in batch serving
- **Why prefix caching?** — Reuse computation for common system prompts across requests
