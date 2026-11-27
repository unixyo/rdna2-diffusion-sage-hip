# GEMM LDS XOR swizzle candidate

Status: CPU build gate passed for all three candidates; GPU operator and E2E acceptance pending the owner queue.

## Hypothesis

The original double-buffered A/B tiles use a 132-word stride. At BK=64 their total LDS is 33,792 bytes, which exceeds half of a 64-KiB LDS allocation. Removing padding reduces this to exactly 32,768 bytes. A row permutation preserves the transposed tile while distributing global-to-LDS writes over all 32 banks.

For each packed feature index k and token/row index r:

```text
K_CHUNKS = BK / 16
row_swizzled = r XOR ((k >> 2) * (32 / K_CHUNKS))
```

The same permutation is used for both stores and reads. Both ordinary GEMM and Split-K partial GEMM are changed. Integer accumulation, reduction, output dtype conversion, fused/nonfused floating epilogues, and dispatch thresholds remain unchanged.

## Proof of the layout properties

For fixed k, XOR by a constant permutes the 128 rows bijectively. The largest mask is 24 for BK64 and 16 for BK32; the row range remains 0..127.

The mask is a multiple of eight. For every four-word-aligned row r and j=0..3:

```text
(r + j) XOR mask == (r XOR mask) + j
```

Thus the existing 16-byte int4 LDS loads remain aligned and contiguous.

For BK64, each wave's stores span r=0..7 and kchunk=0..3. Their bank indices are r XOR (8*kchunk), covering every bank exactly once. For BK32 the wave spans r=0..15 and kchunk=0..1; its mask must use 16*kchunk, not 8*kchunk. The generalized formula handles both cases. Exhaustive CPU enumeration checked all eight waves, both BK values, all packed feature indices, and all four-word read groups.

## Candidates and build evidence

- `swizzle.hip`: layout change, original inner-loop schedule.
- `swizzle_unroll2.hip`: identical layout with two-way unrolling.
- `swizzle_unroll4.hip`: identical layout with four-way unrolling.

`swizzle_build_results.json` records source/library hashes, full compiler commands, and elapsed times. All three compiled 51 kernels for gfx1030 with zero VGPR spills, zero SGPR spills, zero scratch, and zero warnings. Raw diagnostics are retained in the corresponding stdout/stderr logs.

The variants are not installed in production. The existing owner-run benchmark accepts `--include-swizzle` and checks all epilogue modes, K32, tail columns, Split-K, scalar scales, and 16-run bit repeatability before timing. Exact E2E latent/image hashes must still pass before any adoption. Higher occupancy is a design opportunity, not an E2E result.
