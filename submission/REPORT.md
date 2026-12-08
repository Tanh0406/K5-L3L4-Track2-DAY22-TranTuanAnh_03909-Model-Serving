# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Trần Tuấn Anh (2A202603909), làm một mình · Máy: laptop Intel Core i7-10750H (6 nhân/12 luồng), RAM 16 GB, GPU NVIDIA GeForce GTX 1650 4 GB (driver 497.17), Windows 10 · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254), bản build sẵn `win-vulkan-x64`, chạy `llama-server`
Model: Qwen3-1.7B (tier 8gb của đề, không phải Qwen3-8B; lý do ở mục Giới hạn) · Ngày đo: 08–09/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b12977, Vulkan, `GGML_VK_DISABLE_F16=1`) với **Qwen3-1.7B-Q4_K_M** và **`-np 1`**, đặt khối system + tool cố định ở đầu prompt. Ở SLO TTFT p95 ≤ 2 s, knee của `-np 1` là **1.1** req/s (mức cao nhất đã đo, p95 1,71 s). Goodput tại đó là 1,05 req/s. `-np 2` chỉ có knee 0.45 và `-np 4` có knee 0.9; thêm slot chỉ làm decode chậm đi (ITL p50 15 → 24 → 93 ms). Q4_K_M **qua gate** (mean KLD 0,0180, trùng token đầu 91,18 %, 21/30 câu tiếng Việt, bằng BF16) và decode nhanh hơn Q8_0 65 % (85,7 so với 51,8 t/s).

Điều kiện bắt buộc: phải chạy với `GGML_VK_DISABLE_F16=1`. Với Vulkan mặc định (fp16 bật) trên GPU này, cả Q4_K_M (top-1 85,6 %) và Q8_0 (88,9 %) đều **trượt** cửa 1 (mục 3).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M (qua gate với Vulkan `GGML_VK_DISABLE_F16=1`) | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 1.1 (đỉnh thang đo; nên vận hành ≤ 0,9, xem mục 4) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

Thiết lập để người khác chạy lại: `LLAMA_BIN_DIR=<thư mục llama-b12977-bin-win-vulkan-x64>`, `GGML_VK_VISIBLE_DEVICES=0` (máy có thêm iGPU Intel; không đặt biến này thì llama.cpp chia model sang cả hai GPU), `PYTHONUTF8=1` (console Windows cp1252 không in được tiếng Việt). Mỗi file trong `results/` có ghi `env`, `machine` và `argv`, trừ `prompt_order.json` (xem mục 2).

## 1 · KV calculator

Công thức: bytes/token = 2 (K và V) × layers × kv_heads × head_dim × 2 byte (f16), đọc từ `config.json` (`servekit/kv.py`).

| config | layers × kv_heads × head_dim | B/token (f16) | MiB ở `-c 4096` |
|---|---|---|---|
| Qwen3-0.6B, Qwen3-1.7B | 28 × 8 × 128 | 114.688 | 448 |
| Qwen3-4B, Qwen3-8B | 36 × 8 × 128 | 147.456 | 576 |
| Qwen3-14B | 40 × 8 × 128 | 163.840 | 640 |

Đối chiếu với llama-server (`-v`, `-c 4096`, model Qwen3-1.7B-Q4_K_M, 29/29 layer trên GPU):

| KV | tính (MiB) | server (MiB) | lệch |
|---|---|---|---|
| f16 | 448.00 | 448.00 | 0,00 % |
| q8_0 (34/32 byte/phần tử) | 238.00 | 238.00 | 0,00 % |
| q4_0 (18/32 byte/phần tử) | 126.00 | 126.00 | 0,00 % |

Lệch 0 %. Qwen3 là attention chuẩn (GQA 8 KV head), không có sliding window, không có layer tuyến tính, nên công thức đúng nguyên. KV không phụ thuộc bản quant trọng số: Q4_K_M và BF16 của cùng model có KV bằng nhau. Hệ quả cho máy 4 GB VRAM: `-np 4` với `-c 16384` cần 1,75 GiB KV f16. Cộng 1,03 GiB trọng số Q4_K_M thì vẫn vừa GPU; với BF16 (3,21 GiB) thì không vừa.

## 2 · Thứ tự prompt

**Dự đoán (ghi lúc 23:15 ngày 08/12/2026, trước khi chạy; đã đọc README nên không "mù"):** A gần như chỉ tính lại ~40 token cuối (giờ + câu hỏi), nên TTFT A cỡ 50–100 ms. B đổi token giờ ở đầu nên mất toàn bộ prefix cache, mỗi lượt phải prefill lại ~3.000 token. Với prefill GTX 1650 cỡ 1.500–2.500 t/s thì B khoảng 1,2–2 s, tức chậm hơn A ~20 lần. `--cache-reuse 256` không cứu được B (cache_n của B ≈ vài token ở cả hai biến thể), vì token giờ khác nằm ở đầu chặn mọi khớp phía sau.

SLO cho task 4 (ghi cùng lúc, trước khi đo): TTFT p95 ≤ 2 s · ITL ≤ 100 ms (mặc định của đề). Dự đoán knee: `-np 2` cao nhất, như số GV trên M4.

**Kết quả** (Qwen3-1.7B-Q4_K_M, 20 lượt mỗi biến thể, `-np 1`, `-c 8192`, `n_predict 8`, có một lượt warm-up không tính):

| biến thể | TTFT trung vị | min–max | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|---|
| A · reuse 0 | **379 ms** | 375–1047 ms | 42 | 2.990 |
| B · reuse 0 | **18588 ms** | 18565–18743 ms | 3.018 | 14 |
| B · reuse 256 | **18559 ms** | 18550–20618 ms | 3.018 | 14 |

`timings` của server xác nhận cơ chế: ở A, mỗi lượt lấy 2.990 token từ cache và chỉ tính lại 42 token. Ở B chỉ khớp 14 token (`<|im_start|>system\nThời điểm hiện tại: ` cho tới chữ số giờ đầu tiên đổi), nên phải tính lại 3.018 token mỗi lượt. B chậm hơn A **49 lần**. `--cache-reuse 256` không đổi gì (cache_n vẫn 14): vòng reuse của b12977 chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt.

Thí nghiệm `--trim-demo` (prompt mới bỏ một đoạn ghi chú ở đầu thay vì đổi một token): với reuse 0, request mới mất 18507 ms (cache_n 3). Với reuse 256, chỉ mất 190 ms (cache_n 3.002, prompt_n 1). Reuse dùng cho trường hợp cắt lịch sử, không dùng cho token đã đổi.

So với dự đoán: đúng về cơ chế (A dùng cache, B mất cache, reuse không cứu B), sai về độ lớn. Dự đoán 20 lần, thực tế 49 lần, vì prefill trên máy này chỉ ~163 t/s chứ không phải 1.500–2.500 t/s. Driver 497.17 không cung cấp `int dot` và `matrix cores` cho Vulkan (`ggml_vulkan: ... int dot: 0 | matrix cores: none` trong log). Bài học: đưa phần thay đổi theo lượt (giờ, câu hỏi) xuống cuối là khác biệt giữa 0,4 s và 18,6 s cho mỗi câu của tài xế.

Ghi chú: task 2 chạy **trước** khi phát hiện vấn đề fp16 ở mục 3, nên dùng Vulkan mặc định (fp16 bật), và file `prompt_order.json` không có trường `env` (trường này được thêm vào `stamp()` sau đó). Kết luận về cache không phụ thuộc cờ này. Với fp16 tắt, mỗi lượt A còn ~0,2 s (`results/extra/diag_multiseq.json`), không thay đổi thứ tự A ≪ B.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc 23:06:49 ngày 08/12, trước lần đo đầu tiên (kết quả ghi lúc 23:27:45) và trước lần đo chính thức 23:37:38; ngưỡng **không đổi** giữa hai lần đo): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm % so với bản lớn nhất (BF16). Lý do: Trợ lý Vận hành đọc số đơn, biển số, giờ hẹn, nên một token đầu khác có thể thành một câu trả lời sai. Với 30 task, mỗi câu là 3,3 điểm, nên cho phép tụt tối đa một câu (mức nhiễu).

Base logits: không có file base 8B của GV, nên tự tính từ **Qwen3-1.7B-BF16.gguf** (unsloth, sha256 khớp HF) bằng `llama-perplexity --kl-divergence-base` trên **CPU** (`--device none`). Dùng `data/logix/kld_text.txt`, `-c 512`, 8 chunk (file 620 MB, không commit).

**Kết quả chính thức** (`results/quant.json`: Vulkan + `GGML_VK_DISABLE_F16=1`, llama-bench pp512/tg128 lặp 5 lần, mọi bản quant chạy 100 % trên GPU):

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | PPL(Q)/PPL(base) | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1.03 | **85.7 ± 0.2** | 214.4 ± 0.1 | 0.0180 | 91.18 | 1.014 | 21 | **qua** |
| Qwen3-1.7B-Q8_0 | 1.71 | 51.8 ± 0.1 | 222.7 ± 0.1 | 0.0012 | 98.33 | 1.002 | 22 | qua |
| Qwen3-1.7B-BF16 | 3.21 | 46.2 ± 0.0 | 435.1 ± 0.1 | 0.0001 | 99.71 | 1.000 | 21 | qua (tham chiếu) |

- **Quant tăng tốc pha nào:** chỉ tăng tốc decode (46,2 → 51,8 → 85,7 t/s). Decode bị giới hạn bởi băng thông bộ nhớ, nên trọng số nhỏ hơn thì đọc nhanh hơn. Prefill **không** nhanh hơn, thậm chí ngược lại: BF16 435 t/s, còn Q8_0 và Q4_K_M chỉ ~214–223 t/s. Prefill bị giới hạn bởi sức tính, và GPU này không có int-dot hay matrix core, nên bản quant còn phải tốn thêm công giải nén khối trọng số.
- **Cửa 3:** 30 câu không phân biệt được ba bản (21/22/21). Cả ba cùng sai các câu `cod_rule`, `medical`, `overload`, tức là lỗi của model 1.7B chứ không phải của quant. Q4_K_M sai thêm `phone3` (vi17) nhưng đúng vi27 mà BF16 sai.
- **Cửa 1:** Q4_K_M qua cửa nhưng sát ngưỡng (91,18 ± 0,63 % so với ngưỡng 90 %). Đuôi KLD dài (KLD 99 % = 0,24, so với 0,006 của Q8_0).
- **Cửa 2** (context dài): không đo.

**Lần đo đầu và vì sao phải đo lại** (giữ ở `results/extra/quant-run1-vulkan-base.json` và `results/extra/kld_backend_diag.json`). Lần 1 dùng Vulkan mặc định và base cũng tính trên Vulkan. Kết quả: Q4_K_M 0,0215 / 85,64 %, Q8_0 0,0054 / 88,92 %, cả hai **trượt** cửa 1. Top-1 88,9 % là quá thấp cho Q8_0, nên mình tách nguyên nhân bằng cách giữ nguyên file quant và chỉ đổi backend:

| cùng base CPU | mean KLD | top-1 % |
|---|---|---|
| BF16 trên Vulkan (fp16 bật) | 0.0001 | 99.61 |
| Q8_0 trên CPU (so với base Vulkan) | 0.0026 | 96.67 |
| Q8_0 trên Vulkan (fp16 bật) | 0.0051 | 89.02 |
| Q8_0 trên Vulkan, `GGML_VK_DISABLE_F16=1` | 0.0012 | 98.33 |
| Q4_K_M trên Vulkan, `GGML_VK_DISABLE_F16=1` | 0.0180 | 91.18 |

Phần lớn sai lệch ở lần 1 đến từ đường tính fp16 của Vulkan cho trọng số đã quant trên GPU này, không phải từ bản quant. Tắt fp16 đưa Q8_0 từ 89 % lên 98 %. Cái giá: prefill của bản quant chậm đi ~30 % (lần 1: 307 và 356 t/s; lần 2: 214 và 223 t/s). Decode gần như không đổi (83,9 → 85,7 và 51,7 → 51,8 t/s). Hai thay đổi giữa lần 1 và lần 2 (base trên CPU, cờ fp16) đều là sửa phép đo. Ngưỡng gate giữ nguyên. Kết luận vận hành: **gate phải đo trên đúng cấu hình serve**. Cùng file GGUF, đổi một cờ backend là đổi từ trượt sang qua.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Tải open-loop: Poisson, 20 request mỗi mức, cùng seed 22 cho mọi mức và mọi `-np`. Rate cố định 0,1 / 0,2 / 0,3 / 0,45 / 0,6 / 0,75 / 0,9 / 1,1 req/s. Prompt ~3.030 token với prefix chung đã warm-up vào mọi slot. `n_predict 32`, `ignore_eos`. Mỗi slot có `-c` 4096 (`-c = 4096 × -np`). Model Qwen3-1.7B-Q4_K_M, Vulkan, `GGML_VK_DISABLE_F16=1`. Mọi mức đều `stable`, không có lỗi.

p95 TTFT (s) theo rate:

| -np | 0.1 | 0.2 | 0.3 | 0.45 | 0.6 | 0.75 | 0.9 | 1.1 | knee | goodput max | ITL p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.72 | 0.86 | 1.02 | 1.24 | 1.31 | 1.50 | 1.62 | 1.71 | **1.1** | 1.05 | 15 ở mọi mức |
| 2 | 0.54 | 0.73 | 1.61 | 1.63 | **2.48** | 2.31 | 1.32 | 1.80 | **0.45** | 1.00 | 15 → 24 |
| 4 | 0.56 | 1.44 | 1.30 | 0.99 | 1.19 | 0.76 | 1.18 | **2.93** | **0.9** | 0.75 | 27 → 93 |

Đọc knee theo quy tắc: rate cao nhất còn dưới SLO, quét từ thấp lên và dừng ở lần vỡ đầu tiên.

- **`-np 1` = 1.1 req/s.** Đường p95 tăng đều, nhưng 1,1 là đỉnh thang đo nên knee thật có thể cao hơn một chút. Lần sweep 1 (`results/extra/sweep-run1-Q4_K_M-f16off.json`) ở 1,096 req/s lại cho p95 3,22 s. Vậy quanh 1,1 req/s, p95 của 20 request dao động từ 1,7 đến 3,2 s giữa hai lần chạy. Mức vận hành an toàn là ~0,9 req/s, nơi cả hai lần đều dưới SLO (lần 1: 0,73 req/s cho 1,42 s).
- **`-np 2` = 0.45 req/s.** Vỡ SLO ở 0,6 và 0,75 (2,48 và 2,31 s). Hai mức 0,9 và 1,1 lại dưới 2 s, nhưng đó là răng cưa của 20 request, không được tính.
- **`-np 4` = 0.9 req/s.** Ở 1,1 req/s cả TTFT (2,93 s) lẫn ITL (p95 107 ms) đều vỡ.
- **Giá của việc thêm slot:** ITL p50 tăng từ 15 ms (`-np 1`) lên 24 ms (`-np 2`) và 27 → 93 ms (`-np 4`), vì mỗi bước decode phải xử lý nhiều sequence hơn. Đổi lại, số request xong mỗi giây không tăng: goodput tối đa giảm 1,05 → 1,00 → 0,75 req/s.
- **Vì sao slot không giúp trên máy này:** `results/extra/diag_multiseq.json` đo trực tiếp. Hai request mới, mỗi cái ~48 token, nếu prefill lần lượt thì mất ~0,2 s mỗi cái. Nếu prefill **cùng một batch** thì mất ~1,0 s. Kết quả giống nhau ở cả 5 cấu hình (fp16 bật/tắt, `-fa` auto/off, `--kv-unified`). GPU đã bão hoà ở pha prefill, nên gộp request lại chỉ làm từng request chậm hơn. Ở sweep lần 1, các rate tự chọn (0,73–4,4 req/s) cao quá mức chịu được của `-np 2` và `-np 4`, nên cả hai vỡ ngay ở mức thấp nhất (p95 12,6 s và 16,0 s). Vì vậy mình chạy lại với thang rate thấp hơn.

Dự đoán trước khi đo (`-np 2` tốt nhất, như máy M4 của GV) **sai**. Trên GTX 1650 + driver này, `-np 1` có knee cao nhất và ITL thấp nhất.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề:** Qwen3-1.7B thay vì Qwen3-8B. GPU chỉ có 4 GB VRAM: 8B Q4_K_M (5,0 GB) không vừa, sẽ phải chia layer sang CPU, và mình không có file base logits 8B của GV. Với 8B, mỗi request chậm hơn nhiều, nên knee sẽ thấp hơn hẳn và thứ tự các `-np` có thể khác.
- **Driver cũ quyết định nhiều con số:** driver 497.17 chỉ hỗ trợ CUDA 11.5, nên không chạy được bản build CUDA 12.4/13.5 của b12977 và phải dùng Vulkan. Vulkan trên driver này không có int-dot hay matrix core, nên prefill chỉ ~160–440 t/s. Với driver mới và bản CUDA, prefill sẽ nhanh hơn nhiều lần, và knee, thứ tự `-np`, lẫn kết luận "tắt fp16" có thể khác hẳn. Chưa cập nhật driver vì đó là thay đổi hệ thống ngoài phạm vi bài.
- **Hai lần đo cho task 3 và task 4:** lần 1 của cả hai được giữ trong `results/extra/` và đã giải thích ở trên. Ngưỡng gate và SLO không đổi giữa các lần. Task 2 chạy với fp16 bật, task 3 và 4 chạy với fp16 tắt.
- **Ít mẫu:** p95 của 20 request là giá trị thứ 19. Đường `-np 2` và `-np 4` răng cưa rõ, và cùng mức ~1,1 req/s cho `-np 1` ra 1,71 s hoặc 3,22 s ở hai lần chạy. Mỗi mức rate chỉ chạy một lần, trừ phần so sánh hai sweep.
- **Laptop:** có quạt, nhưng trong lúc đo vẫn mở VS Code và các app nền khác. GPU 4 GB dùng chung với màn hình (134 MiB đã bị chiếm khi bắt đầu). Độ lệch llama-bench nhỏ (± 0,1–0,4 t/s), nhưng giữa các phiên vẫn có thể lệch vài %.
- **Gate:** tập văn bản KLD nhỏ (8 chunk × 512 token, văn bản LogiX tự sinh). Base logits tự tính từ BF16 trên CPU, không phải từ file GV phát. 30 task tiếng Việt chỉ thấy được chênh lệch lớn: ba bản cách nhau đúng một câu. Q4_K_M chỉ qua ngưỡng top-1 với biên 1,2 điểm (± 0,6). Cửa 2 (needle, context dài) chưa đo, nên chưa đủ để ship thật.
- **Không sweep Q8_0:** chỉ sweep Q4_K_M. Q8_0 cũng qua gate nhưng decode chậm hơn (51,8 so với 85,7 t/s), nên theo ước lượng (chưa đo) mỗi request lâu hơn ~0,25 s và knee sẽ thấp hơn.
- **Sửa code cho Windows** (không đổi logic đo): `servekit/server.py` dừng server bằng `terminate()` vì Python trên Windows không gửi được SIGINT, và tìm `llama-server.exe`. `steps/_common.py` ghi thêm RAM, GPU và biến môi trường `GGML_*` vào mỗi file kết quả. `tools/diag_multiseq.py` là script chẩn đoán thêm.
