# Паспорт сервера ЛР1

- Запуск: `lr1_20261202T105505885596Z`, коммит `53e06323309f161e9665f85f6818ee4d6e9a1725`.
- Endpoint: `http://127.0.0.1:18080/v1`, alias `Qwen3-4B-Instruct-2507`.
- Сервер: version: 1.1.0-dev (build 12921, commit 08dc1cea9).
- Веса: GGUF Q4_K_M, 2,497,280,736 байт.
- SHA-256 GGUF: `2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e`.
- Ревизия GGUF: `ae44f08e1392f39c0e474af10c3ff8355c8b6688`.
- AMD Ryzen 7 5800HS, 8 потоков. ОС: Windows-11-10.0.22631-SP0.
- Физическая память: 15.36 ГиБ.
- Контекст: 16 384 токена суммарно. При одном слоте доступно 16 384, при четырёх слотах доступно по 4096 токенов. K и V хранятся в FP16.
- Бюджет KV: 144 КиБ на токен и 2304 МиБ на 16 384 токена. Один запрос 1024 + 128 токенов использует 162 МиБ.

## Команды и журналы

### Слотов: 1

```powershell
.tools/llama/llama-server.exe -m .tools/model.gguf --alias Qwen3-4B-Instruct-2507 --host 127.0.0.1 --port 18080 -c 16384 -np 1 -t 8 -tb 8 -ngl 0 --cache-type-k f16 --cache-type-v f16 --no-kv-unified --metrics --jinja
```

Полный журнал в архиве: `runs/lr1_20261202T105505885596Z/server_1.log`.

Повторный запуск для диагностики, без измеряемых запросов: `runs/lr1_20261202T105505885596Z/server_1_kv.log` (`--verbosity 4`).

```text
0.02.600.933 I llama_context: n_ctx_seq             = 16384
0.02.816.379 I llama_kv_cache:        CPU KV buffer size =  2304.00 MiB
0.02.816.389 I llama_kv_cache: size = 2304.00 MiB ( 16384 cells,  36 layers,  1/1 seqs), K (f16): 1152.00 MiB, V (f16): 1152.00 MiB
0.03.338.066 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 16384, kv_unified = 'false'
```

### Слотов: 4

```powershell
.tools/llama/llama-server.exe -m .tools/model.gguf --alias Qwen3-4B-Instruct-2507 --host 127.0.0.1 --port 18080 -c 16384 -np 4 -t 8 -tb 8 -ngl 0 --cache-type-k f16 --cache-type-v f16 --no-kv-unified --metrics --jinja
```

Полный журнал в архиве: `runs/lr1_20261202T105505885596Z/server_4.log`.

Повторный запуск для диагностики, без измеряемых запросов: `runs/lr1_20261202T105505885596Z/server_4_kv.log` (`--verbosity 4`).

```text
0.02.632.145 I llama_context: n_ctx_seq             = 4096
0.02.849.232 I llama_kv_cache:        CPU KV buffer size =  2304.00 MiB
0.02.849.243 I llama_kv_cache: size = 2304.00 MiB (  4096 cells,  36 layers,  4/4 seqs), K (f16): 1152.00 MiB, V (f16): 1152.00 MiB
0.03.374.355 I srv    load_model: initializing, n_slots = 4, n_ctx_slot = 4096, kv_unified = 'false'
```
