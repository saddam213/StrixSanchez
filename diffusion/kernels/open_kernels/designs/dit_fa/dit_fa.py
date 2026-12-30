r"""dit_fa: flash attention at head dim 128 (or 256) for diffusion transformers (and their text encoder).

    O[t, h*D:(h+1)*D] = softmax(Q_h K_kv(h)^T / sqrt(D)) V_kv(h),   D = 128, or 256 in a DF_DFULL=256 build

Q, K, V and O are bf16, token-major ([tokens, ld] with head h at columns
col + h*D), which is what the QKV GEMM writes and the out-projection reads, so
no transpose is needed on either side. Q/K/V may be three views of ONE fused
buffer (pass it three times with different column offsets).

Topology (one xclbin; every shape is an instruction stream over it):

  * The 32 cores form two groups of 16 (columns 0-3 and 4-7). A group works on
    one head at a time; each of its cores owns TQ = 32 query rows, so a group
    covers QROWS_PASS = 512 query rows per pass and walks every key.
  * K and V reach a group through one memtile each, broadcast to all 16 cores
    (fifo A carries K, fifo B carries V). The Q tiles of a pass ride the same
    two broadcasts ahead of the keys -- 8 cores' worth on A, 8 on B -- and each
    core keeps only its own rows (whisper_fa's selective capture).
  * L3 -> memtile moves whole [64, D] row blocks (2-D/3-D patterns: a shim BD's
    outermost dimension wraps silently above 64, and splitting a stream over
    several fills per pass hung); the memtile emits each block as its D/DC
    [64, DC] head-dim chunks, block-transposed for the mmul.
  * No cascade: each core finishes its own online softmax, so there is no merge
    (upstream MLIR-AIR's head-spatial and temporal-causal designs drop it for
    the same reason).
  * The head dim is split into DC-wide chunks inside the core (DC = 64 at
    D = 128): Q is captured as D/DC [32, DC] A tiles, K and V arrive as
    [64 keys, DC] pieces, and the output accumulator is the whole [32, D]
    slab -- the acquired output element itself, so it costs no extra L1.

Why not whisper_fa's cascade topology: whisper_fa measured ~1.9 TFLOPS at its
own shape (20 x 1536^2 x 64, 2026-09-26, turbo), latency-bound on 60 serialized
6-chunk iterations with a full drain between each; it re-streams K and V once
per 256 query rows. Here a pass is 512 rows x all keys (72 chunks at 4608
tokens) and two passes are in flight.

L1 per core at D = 128: A and B fifos 2 x 8 KB each, the output 8 KB, q_saved
8 KB, G 4 KB, ~1 KB of state and the kernels' .bss, and the stack (~59 KB of
64).

Head dim 256 (DF_DFULL=256, a whole set's choice; the 128 build is unchanged):
the output accumulator is 16 KB, so the fifo elements are halved instead
(DC = 32: A and B 2 x 4 KB each) and TQ and the 512-row pass stay -- K and V
cross DDR as often per query row as at 128. Its core program (PIPE,
make_core_fn_pipe and fa_dit.cc's FA_PIPE kernels) differs in three ways:
  * Q K^T of chunk c and P V of chunk c - 1 alternate piece by piece, so both
    fifos drain together (a fifo holds 2 of a chunk's 8 pieces);
  * Q (per pass) and P (per chunk) are converted to bfp16 once and kept in L1
    (9 KB and 2.3 KB) for the native bfp16 mac, where the emulated bf16 mmul
    converted them for every mac;
  * fifo A's memtile emits key-block pieces, [8 keys, 256] (_row_block_dims),
    so a qk call computes 4 whole score tiles in registers (the scores are
    rounded to bf16 once, not once per head-dim chunk), and Q off A arrives as
    row blocks (capture_qa_c, two pieces at a time).
L1 at 256: A and B 2 x 4 KB each, the output 16 KB, Q 9 KB, G 4 KB, P 2.3 KB,
state, .bss and the 4 KB stack (~54 KB). Program memory is the tight one (16 KB
a core, ~15 KB used): DF_EXP_FIX does not fit at 256.

Runtime parameters (per core, RTP_*): heads per group, passes per head, key
chunks, valid key length (text-encoder padding), causal flag (text encoder),
the core's first query row within a pass, in a DF_GAP build the masked key
range, and in a DF_WIN build the window. Shape constraints (check_shape, the
same at both head dims): tokens % 512, keys % 64, heads % 2, heads % kv_heads;
a window is self attention (keys = tokens).

Sliding-window attention (DF_WIN=1, a whole set's choice like DF_GAP; ACE-Step's
DiT): key j is kept for query row i only when |i - j| <= window, the stream's
DF_WINDOW (0: no window, so one set serves its windowed, full and cross
attention). The window is a runtime parameter (RTP_WINDOW, written by every
stream of the set); a window stream also sends each pass only the key chunks
its rows' bands reach (_win_chunks: 12 of 64 at window 128 and 4096 tokens).

    DF_L=4608 DF_HEADS=24 python build_design.py designs/dit_fa/dit_fa.py <out>
    DF_DFULL=256 DF_L=4608 DF_HEADS=18 python build_design.py designs/dit_fa/dit_fa.py <out>
    DF_WIN=1 DF_WINDOW=128 DF_L=4096 DF_HEADS=16 DF_KV_HEADS=8 python build_design.py ...
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import (
    Buffer, CompileTime, ExternalFunction, In, Kernel, ObjectFifo, Out, Program, Runtime,
    TaskGroup, Worker, WorkerRuntimeBarrier,
)
from aie.iron.controlflow import range_
from aie.iron.device import Tile

HERE = Path(__file__).resolve().parent
KERNEL_SRC = str(HERE / "fa_dit.cc")

# The head dim (DF_DFULL, 128 unless set) is a build-wide choice like DF_GAP: every stream of a
# set shares one core program, and the core's tiles and the memtiles' block patterns are sized by
# it. At 256 the output accumulator takes twice the L1, so the pieces of K, V and Q a core
# receives are halved instead (DC 32): TQ and the 512-row pass stay what they are.
DFULL = int(os.environ.get("DF_DFULL") or 128)
assert DFULL in (128, 256), f"dit_fa: DF_DFULL is 128 or 256 (got {DFULL})"
TQ, LKP = 32, 64
DC = 64 if DFULL == 128 else 32
NDCH = DFULL // DC
# The 256 build's core program (make_core_fn_pipe, fa_dit.cc FA_PIPE): Q K^T of chunk c and
# P V of chunk c - 1 alternate piece by piece (a fifo holds 2 of a chunk's 8 pieces, so
# both fifos drain together), Q and P are kept in bfp16, and fifo A carries K as key-block
# pieces [8 keys, D] (qk_c computes whole score tiles).
PIPE = DFULL == 256
assert not PIPE or NDCH == LKP // 8, "PIPE walks K's key blocks and V's head-dim chunks in one loop"
assert not (PIPE and int(os.environ.get("DF_EXP_FIX", 0))), \
    "DF_EXP_FIX's softmax does not fit a DF_DFULL=256 core's 16 KB of program memory"
N_GROUPS, GROUP_COLS, N_ROWS = 2, 4, 4
CORES = GROUP_COLS * N_ROWS            # per group
QROWS_PASS = CORES * TQ                # 512
Q_ON_A = CORES // 2                    # Q tiles on fifo A; the rest ride B
MAX_INFLIGHT = 2                       # passes queued ahead
STACK = 0x1000                         # softmax_step with FA_EXP_FIX spills a 3 KB frame

RTP_HEADS, RTP_PASSES, RTP_CHUNKS, RTP_VALID, RTP_CAUSAL, RTP_ROW0 = range(6)
RTP_GAP_LO, RTP_GAP_HI = 6, 7                    # a DF_GAP build's masked key range (fa_dit.cc mask_gap)
RTP_WINDOW = 8                                   # a DF_WIN build's window (fa_dit.cc mask_band), 0: none
EXP_FIX = int(os.environ.get("DF_EXP_FIX", 0))   # fa_dit.cc FA_EXP_FIX (a build-wide choice)
# fa_dit.cc FA_GAP: keys in [gap_lo, gap_hi) are masked for every row (FLUX.3's joint sequence,
# whose text window ends before the image rows start). A build-wide choice: every stream of a
# DF_GAP set writes both slots, 0 and 0 where it has no gap (the RTPs outlive a dispatch).
GAP = int(os.environ.get("DF_GAP") or 0)
# fa_dit.cc FA_WIN: a banded mask, key j kept for row i only when |i - j| <= window (ACE-Step's
# sliding-window blocks). A build-wide choice like DF_GAP: every stream of a DF_WIN set writes
# the window slot, 0 where it has none (its full blocks and cross attention).
WIN = int(os.environ.get("DF_WIN") or 0)
RTP_LEN = 9 if WIN else 8
TAU = int(os.environ.get("DF_TAU", 32))          # fa_dit.cc FA_TAU, the lazy-rescale threshold
# fa_dit.cc FA_EXP_MATCH: -m*c formed with the same split c as G*c, so a row's maximum has an exp2
# argument of 0 at any score (the FLUX.1 VAE's mid attention: scores up to 5e8 overflow exp2 otherwise)
EXP_MATCH = int(os.environ.get("DF_EXP_MATCH") or 0)
# ablation builds only: noqk, nopv, nosm skip a kernel; prof (256 builds) writes each kernel's
# cycles per pass over the pass's output (fa_dit.cc FA_PROF)
_EXPT = os.environ.get("DF_EXPT", "").split(",")


def check_shape(L: int, heads: int, kv_heads: int, lk: int | None = None,
                head_dim: int | None = None, window: int = 0) -> str | None:
    """None if the shape runs, else why not. The rules are the same at head dim 128 and 256 (a
    DF_DFULL=256 build halves the pieces a core receives, not the rows of a pass). A window
    (a DF_WIN build's, 0 for none) is self attention: as many keys as tokens."""
    lk = L if lk is None else lk
    head_dim = DFULL if head_dim is None else head_dim
    if (L % QROWS_PASS or lk % LKP or heads % N_GROUPS or heads % kv_heads
            or head_dim not in (128, 256)):
        return (f"dit_fa needs tokens % {QROWS_PASS}, keys % {LKP}, heads % {N_GROUPS}, "
                f"heads % kv_heads, head dim 128 or 256 (got L={L} lk={lk} heads={heads} "
                f"kv_heads={kv_heads} head_dim={head_dim})")
    if window < 0 or (window and lk != L):
        return f"dit_fa: a window is >= 0 and self attention, keys = tokens (got L={L} lk={lk} window={window})"
    return None


def _win_chunks(window: int, L: int, lk: int):
    """(key chunks a pass gets, pass p -> its first chunk). Without a window every pass gets
    all lk / LKP. With one, pass p's rows reach keys [512p - w, 512p + 511 + w], the same
    number of chunks for every pass; the first and last passes' chunks are held inside the
    stream's (fa_dit.cc win_chunk0 computes the same first chunk)."""
    total = lk // LKP
    if not window:
        return total, lambda p: 0
    back = -(-window // LKP)                                  # chunks before the pass's row 0
    n = min(total, (QROWS_PASS - 1 + window) // LKP + back + 1)
    return n, lambda p: max(0, min(p * (QROWS_PASS // LKP) - back, total - n))


def _block_dims(rows, cols, blk=8):
    """Row-major [rows, cols] -> the 8x8-block column-major order the mmul reads
    ([col block][row block][8][8]). whisper_fa's _block_dims (attempt 21's order)."""
    return [(cols // blk, blk), (rows // blk, blk * cols), (blk, cols), (blk, 1)]


def _row_block_dims(rows, cols, blk=8):
    """Row-major [rows, cols] -> its 8-row blocks in turn, each as [col block][8][8]: PIPE's
    fifo A, so a piece is one key block of K across the whole head dim (fa_dit.cc qk_bfp)."""
    return [(rows // blk, blk * cols), (cols // blk, blk), (blk, cols), (blk, 1)]


@iron.jit(aiecc_flags=["--dynamic-objFifos", "--alloc-scheme=basic-sequential"])
def dit_fa(
    Q: In, K: In, V: In, O: Out, *,
    L: CompileTime[int], heads: CompileTime[int], kv_heads: CompileTime[int] = 0,
    lk: CompileTime[int] = 0,
    q_ld: CompileTime[int] = 0, k_ld: CompileTime[int] = 0, v_ld: CompileTime[int] = 0,
    o_ld: CompileTime[int] = 0,
    q_col: CompileTime[int] = 0, k_col: CompileTime[int] = 0, v_col: CompileTime[int] = 0,
    o_col: CompileTime[int] = 0, o_interleave: CompileTime[int] = 0,
    causal: CompileTime[int] = 0, valid_len: CompileTime[int] = 0,
    gap_lo: CompileTime[int] = 0, gap_hi: CompileTime[int] = 0,
    window: CompileTime[int] = 0,
):
    assert GAP or not (gap_lo or gap_hi), "a key gap needs a DF_GAP build"
    assert WIN or not window, "a window needs a DF_WIN build"
    kv_heads = kv_heads or heads
    lk = lk or L
    q_ld = q_ld or heads * DFULL
    o_ld = o_ld or heads * DFULL
    k_ld = k_ld or kv_heads * DFULL
    v_ld = v_ld or kv_heads * DFULL
    valid_len = valid_len or lk
    why = check_shape(L, heads, kv_heads, lk, window=window)
    assert why is None, why

    blk_ty = np.ndarray[(LKP, DFULL), np.dtype[bfloat16]]     # L2: 64 keys (or 2 cores' Q rows)
    elem_ty = np.ndarray[(LKP, DC), np.dtype[bfloat16]]       # L1: one head-dim chunk of it
    q_ty = np.ndarray[(NDCH * TQ * DC,), np.dtype[bfloat16]]
    g_ty = np.ndarray[(TQ * LKP,), np.dtype[bfloat16]]
    # PIPE: Q and P as bfp16 8x8 blocks (72 bytes each, packed: fa_dit.cc reads them with fifo
    # pops), Q for a pass (9 KB, not 16) and P for a chunk's P V
    qb_ty = np.ndarray[((DFULL // 8) * (TQ // 8) * 72,), np.dtype[np.int8]]
    pb_ty = np.ndarray[((LKP // 8) * (TQ // 8) * 72,), np.dtype[np.int8]]
    o_l1_ty = np.ndarray[(TQ * DFULL,), np.dtype[bfloat16]]
    o_l2_ty = np.ndarray[(N_ROWS * TQ * DFULL,), np.dtype[bfloat16]]
    up_ty = np.ndarray[(TQ,), np.dtype[bfloat16]]
    sp_ty = np.ndarray[(TQ * 8,), np.dtype[np.float32]]      # l, replicated per lane
    rtp_ty = np.ndarray[(RTP_LEN,), np.dtype[np.int32]]

    flags = [f"-DFA_TQ={TQ}", f"-DFA_LKP={LKP}", f"-DFA_DC={DC}", f"-DFA_DFULL={DFULL}",
             f"-DFA_QROWS_PASS={QROWS_PASS}", f"-DFA_EXP_FIX={EXP_FIX}", f"-DFA_TAU={TAU}",
             "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16",
             "-Wno-deprecated-declarations"] + (["-DFA_GAP"] if GAP else []) + \
        (["-DFA_PIPE=1"] if PIPE else []) + (["-DFA_PROF"] if PIPE and "prof" in _EXPT else []) + \
        (["-DFA_WIN"] if WIN else []) + (["-DFA_EXP_MATCH=1"] if EXP_MATCH else [])
    # One ExternalFunction compiles the file; every call goes through a plain Kernel
    # sibling (whisper_fa's note: ExternalFunction's arg check rejects acquired bf16
    # elements).
    _ef = ExternalFunction("zero_g", source_file=KERNEL_SRC, arg_types=[g_ty],
                           compile_flags=flags)
    obj = _ef.object_file_name
    if PIPE:   # fa_dit.cc FA_PIPE: Q and P in bfp16 (qk_bfp / pv_bfp); no zero_g (qk_c
        # writes whole tiles), so the third slot is Q's capture off B (head-dim chunks), the
        # first Q's capture off A (row-block pieces)
        k_capture = Kernel("capture_qa_c", obj, [elem_ty, elem_ty, qb_ty, np.int32])
        k_init = Kernel("pass_init_c", obj, [o_l1_ty, up_ty, sp_ty])
        k_zero_g = Kernel("capture_qb_c", obj, [elem_ty, qb_ty, np.int32, np.int32])
        k_qk = Kernel("qk_c", obj, [qb_ty, elem_ty, g_ty, np.int32])
        k_pv = Kernel("pv_c", obj, [pb_ty, elem_ty, o_l1_ty, np.int32])
        k_mask = Kernel("apply_mask_c", obj, [g_ty, rtp_ty, np.int32, np.int32])
        k_step = Kernel("softmax_step_c", obj, [g_ty, up_ty, sp_ty, o_l1_ty, pb_ty])
        k_fin = Kernel("finalize_c", obj, [sp_ty, o_l1_ty])
    else:
        k_capture = Kernel("capture_q", obj, [elem_ty, q_ty, np.int32, np.int32])
        k_init = Kernel("pass_init", obj, [o_l1_ty, up_ty, sp_ty])
        k_zero_g = Kernel("zero_g", obj, [g_ty])
        k_qk = Kernel("qk", obj, [q_ty, elem_ty, g_ty, np.int32])
        k_pv = Kernel("pv", obj, [g_ty, elem_ty, o_l1_ty, np.int32])
        k_mask = Kernel("apply_mask", obj, [g_ty, rtp_ty, np.int32, np.int32])
        k_step = Kernel("softmax_step", obj, [g_ty, up_ty, sp_ty, o_l1_ty])
        k_fin = Kernel("finalize", obj, [sp_ty, o_l1_ty])
    kernels = [k_capture, k_init, k_zero_g, k_qk, k_pv, k_mask, k_step, k_fin]

    def core_tile(g, i):
        return Tile(g * GROUP_COLS + i // N_ROWS, 2 + i % N_ROWS)

    # A (Q tiles 0-7, then K) and B (Q tiles 8-15, then V): L3 -> memtile -> the
    # group's 16 cores, block-transposed on the way out of the memtile.
    A_l3l2, B_l3l2, A_l1, B_l1 = [], [], [], []
    for g in range(N_GROUPS):
        fa = ObjectFifo(blk_ty, name=f"A_L3L2_{g}", depth=2)
        fb = ObjectFifo(blk_ty, name=f"B_L3L2_{g}", depth=2)
        A_l3l2.append(fa)
        B_l3l2.append(fb)
        # _block_dims over the whole [64, D] block is [d chunk][d block][key block]
        # [8][8]: the D/DC chunks leave back to back, each already in mmul order. PIPE's
        # A leaves as key blocks instead (_row_block_dims): [8 keys, D] a piece.
        a2 = fa.cons().forward(tile=Tile(g * GROUP_COLS, 1), obj_type=elem_ty, depth=2,
                               name=f"A_L2L1_{g}",
                               dims_to_stream=(_row_block_dims if PIPE else _block_dims)(LKP, DFULL))
        b2 = fb.cons().forward(tile=Tile(g * GROUP_COLS + 1, 1), obj_type=elem_ty, depth=2,
                               name=f"B_L2L1_{g}", dims_to_stream=_block_dims(LKP, DFULL))
        A_l1.append([a2.cons(depth=2) for _ in range(CORES)])
        B_l1.append([b2.cons(depth=2) for _ in range(CORES)])

    # O: a column's 4 cores (32 rows each, block layout) join at its memtile, which
    # streams each part out row-major (a join's output dims apply per part), so the
    # column's 128 rows leave in order.
    out_dims = [(TQ, 8), (DFULL // 8, TQ * 8), (8, 1)]
    O_l2l3, O_l1 = [], {}
    for c in range(N_GROUPS * GROUP_COLS):
        f = ObjectFifo(o_l2_ty, name=f"O_L2L3_{c}", depth=2, dims_to_stream=out_dims)
        O_l2l3.append(f)
        parts = f.prod().join([r * TQ * DFULL for r in range(N_ROWS)], tile=Tile(c, 1),
                              obj_types=[o_l1_ty] * N_ROWS,
                              names=[f"O_L1L2_{c}_{r}" for r in range(N_ROWS)],
                              depths=[1] * N_ROWS)
        for r in range(N_ROWS):
            O_l1[(c, r)] = parts[r]

    rtp = {}
    barriers = {}

    def make_core_fn(i):
        def core_fn(a_in, b_in, o_out, kern, q_saved, g_buf, up, sp, my_rtp, barrier):
            (capture, init, zero_g, qk, pv, mask, step, fin) = kern
            barrier.wait_for_value(1)
            n_heads = my_rtp[RTP_HEADS]
            n_pass = my_rtp[RTP_PASSES]
            n_chunks = my_rtp[RTP_CHUNKS]
            for _ in range_(n_heads):
                for p in range_(n_pass):
                    o = o_out.acquire(1)
                    # Q: a block is 2 cores' rows; its chunks arrive d-chunk by d-chunk.
                    for pair in range(CORES // 2):
                        fifo = a_in if pair < Q_ON_A // 2 else b_in
                        for d in range(NDCH):
                            e = fifo.acquire(1)
                            if pair == i // 2:
                                capture(e, q_saved, d, i % 2)
                            fifo.release(1)
                    init(o, up, sp)
                    for c in range_(n_chunks):
                        zero_g(g_buf)
                        for d in range(NDCH):
                            k = a_in.acquire(1)
                            if "noqk" not in _EXPT:
                                qk(q_saved, k, g_buf, d)
                            a_in.release(1)
                        mask(g_buf, my_rtp, p, c)
                        if "nosm" not in _EXPT:
                            step(g_buf, up, sp, o)
                        for d in range(NDCH):
                            v = b_in.acquire(1)
                            if "nopv" not in _EXPT:
                                pv(g_buf, v, o, d)
                            b_in.release(1)
                    fin(sp, o)
                    o_out.release(1)
            barrier.release_with_value(1)
        return core_fn

    def make_core_fn_pipe(i):
        """PIPE: chunk 0's scores; then for c = 1 .. n-1 chunk c's Q K^T (into G) and chunk
        c - 1's P V (out of P, bfp16) piece by piece -- a K piece off A, a V piece off B --
        then chunk c's mask and softmax step, which turns G into the next P; then chunk
        n - 1's P V. P V of chunk c - 1 is done before chunk c's softmax step rescales O,
        as in the plain loop. Q is kept in bfp16 (qb)."""
        # this core's Q pieces among a pass's: off A, the pair blocks' 8 row-block pieces taken
        # two at a time (16 steps; the core's are 2 of them), off B the pair blocks' NDCH
        # head-dim chunks (32 pieces; the core's are NDCH of them)
        pair, sub = i // 2, i % 2
        a_steps, b_pieces = (Q_ON_A // 2) * (LKP // 16), (CORES // 2 - Q_ON_A // 2) * NDCH
        a0 = pair * (LKP // 16) + sub * 2 if pair < Q_ON_A // 2 else a_steps
        b0 = (pair - Q_ON_A // 2) * NDCH if pair >= Q_ON_A // 2 else b_pieces

        def skip(fifo, n, k):
            if n:
                for _ in range_(n):
                    fifo.acquire(k)
                    fifo.release(k)

        def core_fn(a_in, b_in, o_out, kern, qb, g_buf, up, sp, my_rtp, barrier, pb):
            (capture_a, init, capture_b, qk, pv, mask, step, fin) = kern
            barrier.wait_for_value(1)
            n_heads = my_rtp[RTP_HEADS]
            n_pass = my_rtp[RTP_PASSES]
            n_chunks = my_rtp[RTP_CHUNKS]
            for _ in range_(n_heads):
                for p in range_(n_pass):
                    o = o_out.acquire(1)
                    # Q (loops, not unrolled: a core's program memory is 16 KB)
                    skip(a_in, a0, 2)
                    if a0 < a_steps:
                        for zp in range(2):
                            es = a_in.acquire(2)
                            capture_a(es[0], es[1], qb, zp)
                            a_in.release(2)
                    skip(a_in, a_steps - a0 - (2 if a0 < a_steps else 0), 2)
                    skip(b_in, b0, 1)
                    if b0 < b_pieces:
                        for d in range_(NDCH):
                            e = b_in.acquire(1)
                            capture_b(e, qb, d, sub)
                            b_in.release(1)
                    skip(b_in, b_pieces - b0 - (NDCH if b0 < b_pieces else 0), 1)
                    init(o, up, sp)
                    # a chunk's K arrives as its LKP / 8 key blocks; NDCH == LKP / 8 here, so
                    # one loop walks K's key blocks and V's head-dim chunks together
                    for d in range_(NDCH):
                        k = a_in.acquire(1)
                        if "noqk" not in _EXPT:
                            qk(qb, k, g_buf, d)
                        a_in.release(1)
                    mask(g_buf, my_rtp, p, 0)
                    if "nosm" not in _EXPT:
                        step(g_buf, up, sp, o, pb)
                    for c in range_(1, n_chunks):
                        for d in range_(NDCH):
                            k = a_in.acquire(1)
                            if "noqk" not in _EXPT:
                                qk(qb, k, g_buf, d)
                            a_in.release(1)
                            v = b_in.acquire(1)
                            if "nopv" not in _EXPT:
                                pv(pb, v, o, d)
                            b_in.release(1)
                        mask(g_buf, my_rtp, p, c)
                        if "nosm" not in _EXPT:
                            step(g_buf, up, sp, o, pb)
                    for d in range_(NDCH):
                        v = b_in.acquire(1)
                        if "nopv" not in _EXPT:
                            pv(pb, v, o, d)
                        b_in.release(1)
                    fin(sp, o)
                    o_out.release(1)
            barrier.release_with_value(1)
        return core_fn

    workers = []
    for g in range(N_GROUPS):
        for i in range(CORES):
            t = core_tile(g, i)
            c, r = t.col, t.row - 2
            rtp[(g, i)] = Buffer(rtp_ty, name=f"rtp_{g}_{i}",
                                 initial_value=np.zeros(RTP_LEN, dtype=np.int32),
                                 use_write_rtp=True)
            barriers[(g, i)] = WorkerRuntimeBarrier()
            args = [A_l1[g][i], B_l1[g][i], O_l1[(c, r)].prod(), kernels,
                    Buffer(qb_ty if PIPE else q_ty, name=f"q_saved_{g}_{i}"),
                    Buffer(g_ty, name=f"g_{g}_{i}"),
                    Buffer(up_ty, name=f"up_{g}_{i}"), Buffer(sp_ty, name=f"sp_{g}_{i}"),
                    rtp[(g, i)], barriers[(g, i)]]
            if PIPE:
                args.append(Buffer(pb_ty, name=f"pb_{g}_{i}"))
            workers.append(Worker((make_core_fn_pipe if PIPE else make_core_fn)(i), args, tile=t,
                                  stack_size=STACK))

    heads_local = heads // N_GROUPS
    n_pass = L // QROWS_PASS
    # the key chunks a pass gets (all lk / LKP without a window) and pass p's first
    n_chunks, chunk0 = _win_chunks(window, L, lk)
    gqa = heads // kv_heads

    Q_ty = np.ndarray[(L * q_ld,), np.dtype[bfloat16]]
    K_ty = np.ndarray[(lk * k_ld,), np.dtype[bfloat16]]
    V_ty = np.ndarray[(lk * v_ld,), np.dtype[bfloat16]]
    O_ty = np.ndarray[(L * o_ld,), np.dtype[bfloat16]]

    def row_split(ld):
        """Rows per block of a K/V fill: a divisor of LKP whose stride fits a BD (2^21 bf16)."""
        rs = LKP
        while rs * ld > (1 << 21):
            rs //= 2
        return rs

    rs_k, rs_v = row_split(k_ld), row_split(v_ld)

    def sequence(q, k, v, o, a_prods, b_prods, o_conses):
        if PIPE and "prof" in _EXPT:
            # profiling builds: the cores read their timer over the processor bus (fa_dit.cc
            # FA_PROF), which hangs a core unless it is enabled first
            from aie.dialects.aiex import npu_maskwrite32
            for g, i in rtp:
                t = core_tile(g, i)
                npu_maskwrite32(column=t.col, row=t.row, address=0x32038, value=1, mask=1)
        for (g, i), buf in rtp.items():
            buf[RTP_HEADS] = heads_local
            buf[RTP_PASSES] = n_pass
            buf[RTP_CHUNKS] = n_chunks
            buf[RTP_VALID] = valid_len
            buf[RTP_CAUSAL] = causal
            buf[RTP_ROW0] = i * TQ
            if GAP:
                buf[RTP_GAP_LO] = gap_lo
                buf[RTP_GAP_HI] = gap_hi
            if WIN:
                buf[RTP_WINDOW] = window
        for b in barriers.values():
            b.set(1)

        inflight: list[TaskGroup] = []
        for hl in range(heads_local):
            for p in range(n_pass):
                tg = TaskGroup()
                for g in range(N_GROUPS):
                    h = g * heads_local + hl
                    kvh = h // gqa
                    qbase = q_col + h * DFULL + p * QROWS_PASS * q_ld
                    for prods, first in ((a_prods, 0), (b_prods, Q_ON_A)):
                        prods[g].fill(q, offset=qbase + first * TQ * q_ld,
                                      sizes=[Q_ON_A * TQ, DFULL], strides=[q_ld, 1], group=tg)
                    # the keys as [lk/rs, rs, D] row blocks: a BD stride is at most
                    # 2^20 words, so rs rows of a wide fused buffer must stay under it
                    # (the fifo only sees rows in order; the grouping is free). A window
                    # stream sends the pass's n_chunks chunks from chunk0(p) only.
                    kr0, kn = chunk0(p) * LKP, n_chunks * LKP
                    a_prods[g].fill(k, offset=k_col + kvh * DFULL + kr0 * k_ld,
                                    sizes=[kn // rs_k, rs_k, DFULL],
                                    strides=[rs_k * k_ld, k_ld, 1], group=tg)
                    b_prods[g].fill(v, offset=v_col + kvh * DFULL + kr0 * v_ld,
                                    sizes=[kn // rs_v, rs_v, DFULL],
                                    strides=[rs_v * v_ld, v_ld, 1], group=tg)
                    for cc in range(GROUP_COLS):
                        col = g * GROUP_COLS + cc
                        row0 = p * QROWS_PASS + cc * N_ROWS * TQ
                        # interleaved: the heads' 64-column pieces 128 apart, head h's dims d
                        # at o_col + 2hD + 128(d//64) + d%64 (D = 128: o_col + 256h + ...)
                        if o_interleave:
                            o_conses[col].drain(o, offset=o_col + 2 * h * DFULL + row0 * o_ld,
                                                sizes=[N_ROWS * TQ, DFULL // 64, 64],
                                                strides=[o_ld, 128, 1], wait=True, group=tg)
                            continue
                        o_conses[col].drain(o, offset=o_col + h * DFULL + row0 * o_ld,
                                            sizes=[N_ROWS * TQ, DFULL], strides=[o_ld, 1],
                                            wait=True, group=tg)
                inflight.append(tg)
                if len(inflight) == MAX_INFLIGHT:
                    inflight.pop(0).finish()
        for tg in inflight:
            tg.finish()

    a_prods = [A_l3l2[g].prod(tile=Tile(g * GROUP_COLS, 0)) for g in range(N_GROUPS)]
    b_prods = [B_l3l2[g].prod(tile=Tile(g * GROUP_COLS + 1, 0)) for g in range(N_GROUPS)]
    o_conses = [O_l2l3[c].cons(tile=Tile(c, 0)) for c in range(N_GROUPS * GROUP_COLS)]
    rt = Runtime(sequence, [Q_ty, K_ty, V_ty, O_ty, a_prods, b_prods, o_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# build_design.py convention (DF_DFULL, DF_GAP, DF_WIN, DF_EXP_FIX, DF_EXP_MATCH and DF_TAU are read at import:
# the set's core program)
DESIGN = dit_fa
SPECIALIZE = dict(
    L=int(os.environ.get("DF_L", 4608)),
    heads=int(os.environ.get("DF_HEADS", 24)),
    kv_heads=int(os.environ.get("DF_KV_HEADS", 0)),
    causal=int(os.environ.get("DF_CAUSAL", 0)),
    valid_len=int(os.environ.get("DF_VALID_LEN", 0)),
    # Layout (0 = the default token-major [L, heads*128] per tensor). Q/K/V in one fused
    # buffer: DF_QKV_LD = its row stride, DF_K_COL / DF_V_COL their column offsets.
    # Cross attention: DF_LK key rows (0: the L query rows) out of K / V buffers of their own,
    # whose row strides are DF_K_LD / DF_V_LD where they are not Q's (DF_Q_LD, or the fused
    # buffer's DF_QKV_LD). The design always took them; these only expose them to a build.
    # as numbers: an exporter sets every one, "0" for not given, and the string "0" would count as given
    lk=int(os.environ.get("DF_LK") or 0),
    q_ld=int(os.environ.get("DF_Q_LD") or 0) or int(os.environ.get("DF_QKV_LD") or 0),
    k_ld=int(os.environ.get("DF_K_LD") or 0) or int(os.environ.get("DF_QKV_LD") or 0),
    v_ld=int(os.environ.get("DF_V_LD") or 0) or int(os.environ.get("DF_QKV_LD") or 0),
    # DF_Q_COL: Q's column offset in its buffer (Stable Audio 3 Medium's second map of the differential attention)
    q_col=int(os.environ.get("DF_Q_COL") or 0),
    k_col=int(os.environ.get("DF_K_COL", 0)),
    v_col=int(os.environ.get("DF_V_COL", 0)),
    o_ld=int(os.environ.get("DF_O_LD", 0)),
    o_col=int(os.environ.get("DF_O_COL", 0)),
    # O written 64-of-128 (each head's two halves 128 columns apart): the layout
    # dit_gemm's gathered A reads, for a single block's out-projection input.
    o_interleave=int(os.environ.get("DF_O_INTERLEAVE", 0)),
    # DF_GAP builds: the masked key range [DF_GAP_LO, DF_GAP_HI) (a runtime parameter; a head sets it)
    gap_lo=int(os.environ.get("DF_GAP_LO") or 0),
    gap_hi=int(os.environ.get("DF_GAP_HI") or 0),
    # DF_WIN builds: the stream's window, keys with |i - j| > DF_WINDOW masked (0: none)
    window=int(os.environ.get("DF_WINDOW") or 0),
)
