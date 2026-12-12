# Neural Network Optimization & Benchmarking Framework

`nnbench` is a config-driven Python framework for applying model optimizations and comparing their accuracy, latency, size, and memory use under a consistent protocol.

## Development setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pre-commit install
```

## Foundation CLI

```powershell
nnbench --help
nnbench config-show configs/experiment/default.yaml
```

The initial config schema requires `seed`, `model`, `dataset`, and `optimizers`. The sample config is `configs/experiment/default.yaml`.

## Registry and baselines

The registry includes `mobilenet_v2`, `resnet18`, and `distilbert_sst2`, with `cifar10` and `sst2` data loaders. Install optional support with `python -m pip install -e ".[vision,nlp]"`. Pass `synthetic=True` to `get_dataloader` for deterministic, offline smoke tests. Train an image baseline with `python scripts/train_baseline.py --model mobilenet_v2 --epochs 3 --download`; the script stores a checkpoint and its measured validation accuracy in `artifacts/`.

To register another model, add a factory in `src/nnbench/registry/models.py` and expose its stable name through `MODEL_FACTORIES`. Add data loaders to `src/nnbench/registry/datasets.py`; keep synthetic inputs available for fast integration checks.

## Benchmarking

`BenchmarkRunner.run(model, dataloader, config)` evaluates accuracy and F1, times repeated inference with warm-up, reports p50/p95/p99 latency and throughput, measures serialized model size and parameter counts, and captures process/GPU memory. Set `max_eval_batches` for a short smoke run or `batch_sizes` for a latency sweep. FLOPs are populated when the optional `flops` extra is installed and the model can be traced by fvcore.

## Optimizer plugins

Built-ins are `ptq_dynamic_int8` (dynamic Linear/LSTM quantization), `ptq_static_int8` (calibrated FX conversion), `qat_int8` (fake-quant training then conversion), `fp16`, `prune_l1` (global weight sparsity), `prune_structured_l1` (output channel removal by masking), `torch_compile`, and `knowledge_distillation`. Each accepts its options from config through `get_optimizer(name, **params)` and returns a deep-copied model. Pruning removes the temporary masks after materializing zeros. FP16 inference requires model inputs with floating values; the benchmark runner casts floating inputs to the model's parameter dtype. Optimized checkpoints and metadata can be written with `save_optimized_model`.

## ONNX runtime

Install the `export` extra to enable ONNX and ONNX Runtime. `export_onnx` exports with a dynamic batch axis and validates with `onnx.checker`; `ORTModel` runs the graph with a selectable provider and graph optimization level. `quantize_onnx_dynamic` produces an INT8-weight graph. `ORTModel` can be passed directly to `BenchmarkRunner` and reports the ONNX file size.

## Results store and analysis

`ResultStore` creates the SQLite experiments/runs/metrics schema on first use and stores config hashes, hardware, library details, Git revision, and per-run metrics. Use `query_results` to filter saved runs, `export_csv`/`export_json` for files, `summary_table` for grouped metric averages, `compare_to_baseline` for speedup/compression/accuracy drop, and `pareto_front` or `plot_pareto` for trade-off analysis.

## CLI and dashboard

```powershell
nnbench run experiment=demo --synthetic
nnbench report --out reports
nnbench list-models
nnbench list-optimizers
nnbench recommend --max-latency-ms 20 --max-size-mb 10 --min-accuracy 0.8
streamlit run dashboard/app.py
```

Install the `dashboard` extra for Streamlit. Set `NNBENCH_DB` to point the dashboard at a different SQLite database. The demo config uses offline synthetic CIFAR-like samples so it runs without dataset downloads.

The recommender filters stored runs by latency, size, and accuracy constraints and ranks feasible optimizations by accuracy, then latency and size. It excludes baseline runs unless `--include-baseline` is passed.

## Evidence and benchmark limits

The [final report](docs/final-report.md) records the validation environment, test scope, and one synthetic smoke run. It reports 43 passing tests, 85.11% statement coverage, and CI checks that run an offline synthetic experiment. The report also records a successful CPU image build and dashboard health check.

The demo uses generated CIFAR-shaped inputs and labels; it does not measure a trained model's real-world quality. In the recorded smoke run, the baseline and 25% unstructured-pruning variant both had 0.125 accuracy and 9.17 MB serialized size; mean latency was 4.15 ms and 5.02 ms respectively. This is a short, five-repetition CPU smoke run, not evidence that pruning improves speed or accuracy. Run the demo locally to create machine-specific results:

```powershell
nnbench run experiment=demo --synthetic
nnbench report --out reports
```

Meaningful model-quality claims require trained or pretrained checkpoints and real datasets. Compare runs on the same host and data, and report the backend, device, warm-up, repetitions, batch size, and evaluation split. The documented runtime paths are PyTorch and ONNX Runtime; the repository does not currently document a TensorRT backend.

## Containers

```powershell
docker build -f docker/Dockerfile.cpu -t nnbench:cpu .
docker run --rm -v ${PWD}/artifacts:/app/artifacts nnbench:cpu
docker compose up dashboard
```

For an NVIDIA host, build `docker/Dockerfile.cuda` and run with `--gpus all`.

## Checks

```powershell
ruff check src tests scripts dashboard
black --check src tests scripts dashboard
pytest --cov=nnbench --cov-report=term-missing --cov-fail-under=80
```
