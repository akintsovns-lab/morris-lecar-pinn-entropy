# Sanitized run logs

In these run logs the repository root of the machine that ran the study was replaced by repository-relative paths
(for example `src/pinn_param.py` instead of the absolute path). No other content was modified: no numbers,
timestamps, seeds or warnings. The originals are kept privately by the authors and are not part of this package.
`results/large_files_sha256.txt` is a separate, historical list of the original trajectory archives and was not changed.

| File | Paths replaced | SHA-256 of the original | SHA-256 of the shipped copy |
|---|---|---|---|
| `results/log/odelsq.log` | 12 | b97d631d8207e1964f8566503aa235160226241d93bce11afcc77f43350fbd05 | c9a1a7795e275c6f32aa23b4ab337ed62536f73df6eb1f8386fbe7afd7c94626 |
| `results/log/param_a.log` | 1 | 4d1de331f123b9277544bb44fb3e3750d0264008552647b890699e446114c47e | 4193a02aa0077178124b8c865dcc40583cba73a8efc182e7be9dc12e9de87e5e |
| `results/log/param_b.log` | 1 | a6865473b6dea5db93e71c57e333295cb3b8b2fd1ffce496040fb1e120199487 | 4ddbb14d89c2a58a1c83d14d6304d18c22fcd555f811a3836f65a510c9351dfc |
| `results/log/pinn_timing_B005_r0.log` | 2 | 25014da41ee4c101b86673fe64d0c407d3b439281452911d259077d04520e6a6 | 050b683401e79d223e313e8c13452b99c8a4f18c403dd5e3f536d90fa7bc3472 |
| `results/log/queue_progress.jsonl` | 139 | 629a38ab8a25a149f1d66843fba6803ce0da08191423e3b109fe6bfb29c2644a | 0be094624416f22145f80ae7e63a1a497220781fb729d3b8bbbf3909074830f4 |
| `results/log/queue_w1.log` | 2 | f983aad6e6b8a0282b24550e9f1fb7fc048df63f52f40beceb39ebd2ae6bece8 | b64f8063b34c8f2488f5505baac84b863b768382cf69c3c0ffed6102e044bba1 |
| `results/log/queue_w2.log` | 2 | f983aad6e6b8a0282b24550e9f1fb7fc048df63f52f40beceb39ebd2ae6bece8 | b64f8063b34c8f2488f5505baac84b863b768382cf69c3c0ffed6102e044bba1 |
| `results/log/stage1_reference.log` | 15 | 978ccc35c6f1a39bb8b4a8cb0da4e1eec06b0821390ec4a72738f9e53d4c4ca6 | 633b1c39f05b648ced05272fd8bdfc4fdb823493d83a84e2673cf4e5bb810648 |
