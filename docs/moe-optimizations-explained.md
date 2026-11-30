# BitsAndBytes and experts optimization

## 1. BitsAndBytes patch (`--bnb-dequant-patch`, 4694bf98)
### 1.1. bnb dequantize fix

1. The original problem: x3 memory usage for experts weights in `bitsandbytes_npu_beta/backends/npu.py`:
```
absmax = absmax.to(torch.float32)
out = out.to(torch.float32)          # full-size fp32 allocation
lib.cdequantize_blockwise_fp32_nf4(...)
out = out.to(torch.bfloat16)         # full-size bf16 allocation
```
2. The idea is to iterate over weight chunks and apply dequantize kernel for small pieces, use small buffer that would store dequantization result and copy it directly to `out` `bfloat16` value without any type convertations. I implemented this idea and set 128 chunks, but faced with issues with memory leaks.
3. The problems arises for dequantization kernel `lib.cdequantize_blockwise_fp32_nf4` source code. In `bitsandbytes/csrc/npu_ops.cpp` there is hardcoded value `uint32_t blockDim = 40;` that means number of npu-level blocks to process. And also there is another value `coreNum` that means number of cores needed for processing:
```python
// n is size of input chunk
uint32_t coreNum = 40;
uint32_t totalPkgNum     = (n + blocksize - 1) / blocksize;     // P = ceil(n/blocksize=64) 
uint32_t singleCorePkgNum = (totalPkgNum + coreNum - 1) / coreNum;   // ceil(P/40)
coreNum = (totalPkgNum + singleCorePkgNum - 1) / singleCorePkgNum;   // can be < 40
```
The problem occurs when `coreNum < blockDim=40` because in `bitsandbytes/csrc/npu_kernels.cpp`:
```c++
uint32_t blockIdx = (uint32_t)GetBlockIdx();
if (coreNum - blockIdx == 1) {          // "am I the last core?"
    this->CurCoreFP16Num = singleCoreNumelTail;
} else {
    this->CurCoreFP16Num = singleCoreNumel;
}
```
There is no `if (coreNum <= blockIdx) return;`. For a block with `blockIdx >= coreNum`, (`blockIdx \in [0, blockDim)`) `coreNum - blockIdx` is unsigned — it's either 0 or a huge wrapped value, never 1 — so the ghost block falls into the else branch and processes a full singleCoreNumel tile and breakes pointers and etc.

4. So the fix is a sizing constraint chosen to keep `coreNum == blockDim == 40`, which is the only regime the prebuilt `libbitsandbytes_npu.so` is actually correct in (the original code process full weights at once and thus the inputs are big unough to get `coreNum=blockDim=40`):
```python
# n is size of weight matrix, chunk_numel will be size of kernel input
MIN_CHUNK = 102400
chunks = min(128, n // MIN_CHUNK) # number of chunks
chunk_numel = ((n + chunks - 1) // chunks + 2559) // 2560 * 2560 # number of elements in chuck
while chunks > 1 and n - chunk_numel * (chunks - 1) < MIN_CHUNK:
    # if tail is less that MIN_CHINK we make chunk_numel correction
    chunks -= 1
    ...

for start in range(0, n, chunk_numel):
    # iterate over chunks and apply dequantize kernel
    ...
```
* 2560 elements = 40 packages of blocksize=64, so any chunk that's a multiple of 2560 has P (i.e. `totalPkgNum`) divisible by 40, which makes `singleCorePkgNum = P/40` exact and **coreNum exactly 40**. This is the strong guarantee, and it covers every chunk except the last one.
* MIN_CHUNK = 102400 - minimal size of `chunk_numel` that let `coreNum = blockDim = 40`. The tail of tensor also should be > MIN_CHUNK
* The while loop drops a chunk and re-rounds until the tail size ≥ MIN_CHUNK, so there are never small tail calls.
* min(128, ...) caps at 128 chunks; for n ≤ MIN_CHUNK it degenerates to a single full-size call, exactly like stock.


### 1.2. target chucksize to staging budget
1. The idea to target chunk size to ~64 Mb of fp32 values:
```python
 MIN_CHUNK = 102400
+STAGING_BUDGET = 16 * 1024 * 1024
 if n <= MIN_CHUNK:
     chunks, chunk_numel = 1, n
 else:
-    chunks = min(128, n // MIN_CHUNK)
+    chunks = max(1, min(128, (n + STAGING_BUDGET - 1) // STAGING_BUDGET))
```

2. That leads to less python-level iterations steps. The overhead on python iterations is decreased.
3. The value is a wide plateau, not a tuned optimum: the floor is `MIN_CHUNK = 102400` elements (needed for `coreNum == blockDim == 40`). Thus there is no difference in which value we set here: 16Mb or 64Mb or 256Mb


#### Result (for small contexts, EP4PP2 full model on 1 node):
* Memory usage reduce by 2-3% 
* Training acceleration up to 11-16%


## 2. add experts weights dequantization per forward/backward (`--expert-dequant-recompute`, 5288a449)

* The problem: during training in `tasks/posttrain/lora/moe/experts.py` both full bf16 expert-weights copies were pinned in the autograd graph from MoE forward until backward. 
* In the patch `QuantizedExpertGMMFunction` autograd function was added to in `tasks/posttrain/lora/qlora.py`.
* The `LoraParallelGroupedMLP.forward` method (non-overlapping path, `tasks/posttrain/lora/moe/experts.py`) no longer performs full pre-dequantization of `w1`/`w2`. During forward and backward passes the dequantization occurs locally within the function.
* After this commit at most one full copy exists at any moment (max(w1, w2)). 

### Result:
* Separatelly, there is memory usage increase
* In tandem with bnb optimization may decrease memory usage up to 5% (bnb optim only 2-3%)



## 3. Add experts chunking (`--expert-chunk-size`, 1b37b182)
* Added new `quantized_expert_gmm(x, weight_q, tokens_per_expert)` dispatcher in `qlora.py`. 
* With `--expert-chunk-size E` the local experts are processed in chunks of E:
    * one host sync computes all token boundaries
    * per-chunk packed-data/absmax slices (experts are contiguous in both) get cheap per-chunk `QuantState`s, so each non-empty chunk is an independent and processed with `QuantizedExpertGMMFunction`.
    * Chunk outputs are `torch.cat`-ed back (tokens are permuted contiguously per expert, so order is preserved).
    * Without the arg (or E >= number of local experts) a single full-weight `QuantizedExpertGMMFunction` call is used.
    * Requires `--expert-dequant-recompute` (raises otherwise).

* Motivation: expert processing still stores one full dequantized expert weight per call. Chunking limits the transient at E/num_local_experts of it.
#### Result: 
* In combination with previous optimizations can decrease memory usage in 10-15%
* The training speed also reduced up to 5-6%


