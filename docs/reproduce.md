# Explore and reproduce the benchmark

Open the dashboard at `http://localhost:8000/dashboard/` after starting the server from the project root. Select a workload and client to compare medians across the six measured modes.

```sh
python -m http.server 8000
```

Check the saved traces and recompute their metrics with Python alone.

```sh
python code/verify_results.py
```

To run new measurements on a CUDA machine:

```sh
python -m pip install -r requirements.txt
python code/test_scheduler.py
python code/benchmark.py --device cuda --output reproduced/measurements.json
python code/verify_results.py reproduced/measurements.json
```

The full and chunked policies give each ready request a decode step before running the next prefill work item. They use separate forward calls on a single GPU. Compression modes use FCFS. Recorded data retains checksums from the measurement run, while replay data records and verifies the checksums of the portable runners. The public release renames labels and paths while preserving the recorded numerical results and token traces.
