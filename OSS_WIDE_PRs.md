# Upstream Contribution Plan for `Lokathor/wide`

_Snapshot date: 2026-11-26 — compared `simd-lookup` (`wide = 0.8.3`) against `Lokathor/wide` (`v1.7.1` released, `main` unreleased, and active `generics` branch [PR #361](https://github.com/Lokathor/wide/pull/361))._

## Executive Summary

Since `simd-lookup` was built on `wide 0.8.3`, `Lokathor/wide` has shipped `1.0` through `1.7.1`, added dynamic runtime-index shuffles across all types ([PR #317](https://github.com/Lokathor/wide/pull/317)), `u8x64`/`i8x64` ([PR #318](https://github.com/Lokathor/wide/pull/318)), `bytemuck` re-exports ([PR #256](https://github.com/Lokathor/wide/pull/256)), native-intrinsic `From` conversions ([PR #290](https://github.com/Lokathor/wide/pull/290)), removed `safe_arch` on `main` ([PR #355](https://github.com/Lokathor/wide/pull/355)), and is actively migrating all types to generic `Simd<T, N>` ([PR #361](https://github.com/Lokathor/wide/pull/361)).

**Recommended upstream PRs (ranked by merge probability & ROI):**

1. **PR 1 (Quickest Win — `perf`):** Add an `avx512vbmi` fast path to `u8x16::shuffle_4_backend` (and `shuffle_3_backend`) in `src/u8x16_backend.rs`.
2. **PR 2 (Cleanest New API — `feat`):** Add `from_bitmask` across all SIMD types (exact inverse of `to_bitmask`, matching `std::simd::Mask::from_bitmask`).
3. **PR 3 (Highest Impact — RFC Issue then `feat`):** Add SIMD `compress` (stream compaction) across vector types after redesigning the LUT size and API for `wide`'s conventions.
4. **PR 4 (Community Assist):** Offer `u32 -> u64` widening backend arms (`_mm256_cvtepu32_epi64`, `_mm512_cvtepu32_epi64`, NEON `vmovl_u32`) on the already-approved casting design in [Issue #359](https://github.com/Lokathor/wide/issues/359).

**Keep in `simd-lookup` (do not upstream):** runtime CPU dispatch (`is_x86_feature_detected!`), `lookup_kernel`, `simd_gather`, `prefetch`, `Table64`/`Table2dU8xU8` wrappers, `eight_value_lookup`, `bulk_vec_extender`, and `entropy_map_lookup`.

---

## `Lokathor/wide` Maintenance & PR Acceptance Patterns (2026)

Based on all 142 PRs opened on `Lokathor/wide` between `2026-01-01` and `2026-11-26`:

- **Activity & merge rate:** 132 merged (99 into `main`, 33 into `generics`), 8 closed unmerged, 2 open ([PR #361](https://github.com/Lokathor/wide/pull/361), [PR #402](https://github.com/Lokathor/wide/pull/402)) — **94.3%** merge rate (`132 / 140`).
- **Maintainer dynamics:** `Noam2Stein` authored 114 of 142 PRs (80.3%) and drives architecture/refactors; `Lokathor` reviews API direction and merges/releases. Of the **28 external PRs** in 2026, **24 merged** and the 4 closed were self-closed or superseded by the same authors ([PR #250](https://github.com/Lokathor/wide/pull/250), [PR #251](https://github.com/Lokathor/wide/pull/251), [PR #293](https://github.com/Lokathor/wide/pull/293), [PR #314](https://github.com/Lokathor/wide/pull/314)).
- **What gets merged smoothly:**
  - Focused arch-specific perf patches with clean `pick!` branches ([PR #294](https://github.com/Lokathor/wide/pull/294), [PR #319](https://github.com/Lokathor/wide/pull/319), [PR #349](https://github.com/Lokathor/wide/pull/349), [PR #375](https://github.com/Lokathor/wide/pull/375)).
  - `std::simd`-aligned operations implemented consistently across **all** SIMD types ([PR #317](https://github.com/Lokathor/wide/pull/317), [PR #329](https://github.com/Lokathor/wide/pull/329), [PR #332](https://github.com/Lokathor/wide/pull/332)).
  - Specialized hardware operations when cleanly gated (e.g., `add_mul_lo/hi` with AVX-512 IFMA in [PR #305](https://github.com/Lokathor/wide/pull/305), where Lokathor merged noting unused methods do not hurt other users).
- **Hard invariants every upstream PR must respect:**
  - **Compile-time `#[cfg(target_feature)]` only** (`pick!` + `safe_target_feature!`). `wide` intentionally does not use runtime `is_x86_feature_detected!` (`README.md`, [Issue #238](https://github.com/Lokathor/wide/issues/238)).
  - **`#![no_std]` core**, **`#![forbid(missing_docs)]`**, **`#![forbid(unsafe_op_in_unsafe_fn)]`**, direct `core::arch` (no `safe_arch` on `main`), Rust Edition 2024, MSRV `1.90` on `main` (`1.89` on `1.7.1`).
  - **All-types consistency & generics awareness:** New public methods should work across all relevant SIMD types and fit `Simd<T, N>` ([PR #361](https://github.com/Lokathor/wide/pull/361)). Open a short design issue first to coordinate branch targeting (`main` vs. `generics`) with `Noam2Stein`.
  - **No hidden performance footguns:** [PR #260](https://github.com/Lokathor/wide/pull/260) (`Index`) was rejected because it disguised scalar work as cheap vector operations.
  - **CI matrix:** Must pass `i686-pc-windows-msvc`, `x86_64-unknown-linux-gnu` (default, SSSE3, SSE4.1, SSE4.2, native, plus Intel SDE Sapphire Rapids AVX-512), `aarch64-apple-darwin`, `wasm32-wasip1` (`+simd128` and `-simd128`), and `cargo check` on `riscv64gc`, `arm`, `armv7`, and `avx512f && !avx512dq`.

---

## Module-by-Module Comparison (`simd-lookup` vs. `wide 1.7.1+`)

| `simd-lookup` Module | Capability | Status in `wide` (`1.7.1` / `main` / `generics`) | Upstream Verdict |
|---|---|---|---|
| `small_table::Table64` | 64-byte LUT (`vqtbl4q_u8` / `vpermb`) | NEON `vqtbl4q_u8` is already in `[u8x16; 4]::shuffle`; `u8x64::shuffle` uses `vpermb`, **but** `[u8x16; 4]::shuffle` lacks an `avx512vbmi` branch | **PR 1:** Upstream `avx512vbmi` perf patch for `u8x16::shuffle_4`/`shuffle_3`; keep `Table64` wrapper here |
| `wide_utils::FromBitmask` | Scalar bitmask → SIMD lane mask | Absent (0 code matches across `main` & `generics`); `to_bitmask` exists on all types | **PR 2:** Propose & implement `from_bitmask` for all SIMD types |
| `simd_compress` | Stream compaction (`VCOMPRESS` / NEON TBL) | Absent (0 code, issue, or PR matches) | **PR 3:** Open RFC issue, redesign LUT + vector API, then PR |
| `wide_utils::widen_to_u64x8` | `u32x4 -> u64x4`, `u32x8 -> u64x8` | Absent today, but generic `cast<U>()` is already approved in [Issue #359](https://github.com/Lokathor/wide/issues/359) | **PR 4:** Coordinate on #359 to contribute `u32 -> u64` backends |
| `wide_utils::shuffle` | Runtime-index shuffle (`u8x16`, `u32x4`, `u32x8`) | Superseded in `wide 1.7.0` ([PR #317](https://github.com/Lokathor/wide/pull/317)) | **Skip** (already in `wide`; SVE `asm!` is not a `wide` CI target) |
| `wide_utils::SimdSplit` | Split `u32x16`/`u64x8` into halves | Idiomatic via `wide::bytemuck::cast::<u32x16, [u32x8; 2]>` ([PR #256](https://github.com/Lokathor/wide/pull/256)) | **Skip** (lane-count-changing APIs deferred in #359) |
| `wide_utils::double` | `self + self` | Trivial; `wide` avoids redundant aliases | **Skip** |
| `simd_gather` | Scaled AVX-512 `VGATHERDPS` + masked gather | Absent (only a scalar loop example in `tests/usefulness.rs`) | **Keep in `simd-lookup`** (bounds safety, no NEON/WASM HW support, post-GDS latency, x86 `scale` arg) |
| `lookup_kernel` | Columnar single/dual/pipelined/hash lookups | Out of scope (`Vec`/`FxHashMap`, domain kernels) | **Keep in `simd-lookup`** |
| `small_table::Table2dU8xU8` | 2D `u8 × u8` up to 64K gather table | Out of scope (`Vec`-backed struct) | **Keep in `simd-lookup`** |
| `eight_value_lookup` | ≤8-entry `u32` position lookup | Out of scope as a struct (simplifies to ~5 lines of `wide`) | **Keep in `simd-lookup`** |
| `prefetch` | L1/L2/L3/NTA single & masked 8-way prefetch | Out of scope (cache hints + aarch64 `prfm` inline `asm!`) | **Keep in `simd-lookup`** |
| `bulk_vec_extender`, `entropy_map_lookup` | `Vec` RAII write guard; `entropy-map` wrapper | Out of scope (`std`/`alloc`/external dep) | **Keep in `simd-lookup`** |

---

## Detailed Upstream PR Blueprints

### PR 1 (Quickest Win): `perf: Add AVX-512VBMI fast path to u8x16::shuffle_4` (and `shuffle_3`)

- **Why:** In `Lokathor/wide` `src/u8x16_backend.rs:499–518`, `shuffle_4_backend` only accelerates aarch64 NEON (`vqtbl4q_u8`). On x86_64 with `avx512vbmi`, it falls through to `[inputs[0], inputs[1]].shuffle_zeroing(indices) | [inputs[2], inputs[3]].shuffle_zeroing(indices - 32)` (multiple `vpermi2b`, comparisons, masks, subtract, OR). `i8x16` delegates to `u8x16`, so optimizing `u8x16` speeds up both automatically.
- **Implementation:**
  1. Under `#[cfg(target_feature = "avx512vbmi")]` in `u8x16::shuffle_4_backend`, cast `[u8x16; 4]` to `__m512i` via `bytemuck::cast`, widen `indices.0` via `_mm512_castsi128_si512`, call `_mm512_permutexvar_epi8(idx, table)`, and narrow with `_mm512_castsi512_si128`.
  2. Update `shuffle_zeroing_4_backend` under `avx512vbmi`: because `vpermb` wraps mod 64 instead of zeroing out-of-range indices, either mask `inputs.shuffle(indices) & indices.simd_lt(64)` or use `_mm512_maskz_permutexvar_epi8` (check `avx512bw` cfg availability — `avx512vbmi` implies `avx512bw`).
  3. Update `shuffle_wrapping_4_backend` under `avx512vbmi` to call `inputs.shuffle(indices)` directly (saving the `& 63`).
  4. Apply the same pattern to `shuffle_3_backend` (pad 4th vector with zero; `shuffle_zeroing_3_backend` masks `< 48`).
  5. **Pre-PR check:** Benchmark both memory-backed `[u8x16; 4]` (zero-cost ZMM load) and register-resident `[u8x16; 4]` (3× `vinserti32x4` + `vpermb`) against the current fallback on Ice Lake+ / Zen 4+ to confirm a net win. `wide`'s existing Intel SDE CI job already compiles with `+avx512vbmi`.

### PR 2 (Best New API): `feat: Add from_bitmask for all SIMD types`

- **Why:** `wide` has `to_bitmask` on every SIMD type and standardized `Simd::Bitmask` in [PR #408](https://github.com/Lokathor/wide/pull/408), yet has no inverse `from_bitmask`. Mirrors `std::simd::Mask::from_bitmask`.
- **Implementation:**
  1. Open a short issue first asking `Noam2Stein` / `Lokathor` whether to target `main` or wait for `generics` ([PR #361](https://github.com/Lokathor/wide/pull/361)) to merge.
  2. Implement across **all** SIMD types (`u8/i8`, `u16/i16`, `u32/i32/f32`, `u64/i64/f64` at all supported lane counts); signed and float types can delegate to unsigned via `cast_signed` / `from_bits`.
  3. Compile-time `pick!` backends:
     - **AVX-512:** `_mm*_maskz_set1_epi*` or `_mm*_movm_epi*` (carefully gating `avx512bw` for 8/16-bit, `avx512dq` for `movm`, `avx512vl` for 128/256-bit — watch `avx512f && !avx512dq` CI check!).
     - **AVX2 / SSE2:** Replace `simd-lookup`'s scalar AVX2 loop with branchless broadcast + bit-position AND + `cmpeq` (e.g., for `u32x8`: `_mm256_set1_epi32(mask as i32)`, `_mm256_and_si256` with `[1, 2, 4, 8, 16, 32, 64, 128]`, `_mm256_cmpeq_epi32`).
     - **ARM NEON:** Port `simd-lookup`'s branchless `vdup` + `vand` + `vceq` + signed `vmovl` widening chain.
     - **WASM `simd128`:** Equivalent splat + `v128_and` + `eq`.
     - **Scalar fallback:** Portable array expansion.
  4. Tests: Exhaustive or randomized roundtrip `T::from_bitmask(m).to_bitmask() == m` (modulo valid lane bits) plus edge masks (`0`, all-ones, single-bit, upper unused bits set) across all types.

### PR 3 (Highest Impact — Needs RFC): `feat: Add SIMD compress (stream compaction)`

- **Why:** Zero existing issues/PRs in `wide`; high demand for columnar filtering, parsers, and bioinformatics (matching active contributors like `RagnarGrootKoerkamp` and `nh13`).
- **RFC questions to settle in a GitHub Issue before coding:**
  1. **Mask input type:** Take a lane-mask vector `mask: Self` (consistent with `select` and `wide`'s mask model) or scalar `mask: Self::Bitmask` (avoids an extra `to_bitmask()` when caller already holds a bitmask, or provide both / `compress_bitmask`)?
  2. **Return shape & unused lanes:** `compress(self, mask) -> (Self, usize)` (leaving trailing lanes unspecified, matching `shuffle`) vs. `compress_zeroing(self, mask) -> (Self, usize)` (matching `shuffle_zeroing` and `_mm*_maskz_compress_*`)?
  3. **Store helper safety:** Decide whether to include `compress_store(self, mask, dest: &mut [T; N]) -> usize` (fixed-array reference avoids panicking slice checks and hides the AVX-512 vs. NEON over-write discrepancy: AVX-512 `vpcompress*` masked store does not write beyond `count` elements, whereas NEON `vst1q_u8` always writes all `N` elements).
- **Critical technical changes vs. `simd-lookup`:**
  - **Eliminate the 1 MiB static table:** `simd-lookup`'s `COMPRESS_BYTE_IDX_U8X16: [u8x16; 65536]` is `1,048,576` bytes (1 MiB) of `.rodata` — unacceptable for a `#![no_std]` crate. Replace with a 2-pass 8-bit LUT (`256 × 8B = 2 KiB`) or 4-bit nibble LUT (`16 × 4B = 64 B`) on NEON/SSSE3/WASM, or BMI2 `PEXT` on x86_64.
  - **Generalize across lane types:** Implement for unsigned ints (`u8x16/32/64`, `u16x8/16/32`, `u32x4/8/16`, `u64x2/4/8`) and delegate signed/float via `cast_unsigned`/`to_bits`.
  - **CI update:** Add `+avx512vbmi2` to `wide`'s Intel SDE CI workflow (`.github/workflows/rust.yml` already emulates Sapphire Rapids, which supports `avx512vbmi2`, needed for `vpcompressb`/`vpcompressw`).

### PR 4 (Community Assist): `u32 -> u64` widening inside [Issue #359](https://github.com/Lokathor/wide/issues/359)

- **Why:** `Lokathor` approved `Noam2Stein`'s generic `cast<U>()` design in [Issue #359](https://github.com/Lokathor/wide/issues/359), and `wide` currently lacks `u32x4 -> u64x4` and `u32x8 -> u64x8`.
- **Action:** Comment on #359 first to ask whether `Noam2Stein` wants help implementing the `u32 -> u64` AVX-512 (`_mm512_cvtepu32_epi64`), AVX2 (`_mm256_cvtepu32_epi64`), and NEON (`vmovl_u32`) backend arms once `generics` (#361) lands.

---

## Sequencing Recommendation

1. Upgrade `simd-lookup` to `wide 1.7.1` first (validates real-world usage of `wide 1.7`'s `shuffle`, `ShuffleExt`, `select`, `bytemuck::cast`, and `u8x64` before submitting upstream patches).
2. Submit **PR 1** (`u8x16::shuffle_4` AVX-512VBMI) to establish rapport with `Lokathor` and `Noam2Stein` via a small, low-risk `perf` patch.
3. Open design issues for **PR 2** (`from_bitmask`) and **PR 3** (`compress`) — and check in on [Issue #359](https://github.com/Lokathor/wide/issues/359) — timed around `generics` ([PR #361](https://github.com/Lokathor/wide/pull/361)) landing so you avoid rebasing across the macro-to-generics rewrite.
