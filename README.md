# Chunked Prefill Benchmark

How does splitting a long prefill change the short request's decode pauses? This TinyLlama benchmark compares dense FCFS, decode-first scheduling with full prefill, and decode-first scheduling with 64-token chunks. It records 72 runs across six scheduling and cache configurations on one Tesla T4.

With simultaneous **135- and 567-token prompts**, chunking cut the short request's longest token gap from **141.3 to 71.6 ms** while increasing the long request's time to first token from **179.3 to 746.0 ms**. Values are medians of three repetitions.

[Measurements](results/measurements.json) · [Dashboard and reproduction](docs/reproduce.md)

Forrest Zhu · Columbia Networks for AI
