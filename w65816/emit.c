/*
 * QBE 65816 Backend - Code Emission
 *
 * Maps QBE's virtual registers R0-R7 to direct page $00-$0F.
 * Maps SSA temps to stack slots starting at $10.
 * Uses A as scratch for all ALU operations.
 *
 * For local variables (alloc), we track which temps hold stack addresses
 * and use direct stack-relative addressing for loads/stores through them.
 *
 * Alloc tracking is done in abi0 (before promote() removes alloc instructions)
 * and the results are stored in w65816_alloc_size[] and w65816_alloc_slots.
 */

#include "all.h"
#include <time.h>

/* Strip .L prefix from symbol names for WLA-DX compatibility.
 * WLA-DX doesn't support labels starting with '.'
 * e.g., ".Lstring.1" becomes "string.1"
 */
static char *
stripsym(char *name)
{
    if (name[0] == '.' && name[1] == 'L')
        return name + 2;
    return name;
}

static FILE *outf;
static int framesize;  /* Current function's frame size */
static int argbytes;   /* Bytes of arguments pushed for current call */

/* Large-frame addressing mode (chantier A6.8).
 *
 * The 65816's `lda <off>,s` addressing has an 8-bit offset (0-255).
 * For functions whose frame + param-access offsets exceed 255, the
 * assembler rejects the emission. Solution: copy SP into a DP slot
 * (tcc__fp) at prologue time, then access stack via
 * `ldy.w #N; lda [tcc__fp],y` — 24-bit indirect indexed, ignoring DBR.
 *
 * Set per function in emit_fn_header() based on max possible offset:
 * `framesize + PARAM_OFFSET + max_param_bytes + max_argbytes`. The
 * threshold leaves headroom because `argbytes` can grow during call
 * arg pushing — we conservatively switch to indirect mode if the
 * frame alone is already past LARGE_FRAME_THRESHOLD.
 *
 * Cost: ~5 cyc per stack access in indirect mode (4 for ldy + 7 for
 * lda [DP],y vs 5 for lda <N>,s). Only large-frame functions pay it.
 *
 * The bank byte at tcc__fp+2 is naturally zero from the WRAM zero-init
 * at boot (templates/crt0.asm:510-524). The stack lives in bank $00,
 * so the [tcc__fp],y access lands in the right bank regardless of DBR. */
#define LARGE_FRAME_THRESHOLD 200  /* switch to indirect when frame >= this */
static int large_frame_mode;       /* 1 = use indirect via tcc__fp */

/* Emit a load from the stack frame. Picks direct `lda <N>,s` or
 * indirect `ldy.w #frame_off; lda [tcc__fp],y` based on the access
 * offset and the function's large_frame_mode.
 *
 * frame_off:  byte offset within the function's frame as set by
 *             prologue (positive for local slots, includes
 *             framesize+PARAM_OFFSET for params).
 * sp_adjust:  bytes pushed since prologue (argbytes during call setup).
 *
 * In direct mode, the assembler's `<N>,s` addressing implicitly
 * tracks SP, so the emitted offset is frame_off + sp_adjust.
 *
 * In indirect mode, tcc__fp = SP-after-prologue (set ONCE), so the
 * Y-index is just frame_off. The pushed args are at SP positions
 * BELOW tcc__fp's reference and never need indirect access (they're
 * touched via PHA from accumulator only). */
/* S5 (2026-10-09): the frame of a leaf function in the direct page.
 * A function that calls nothing, has no stack-allocated object and needs
 * at most DPF_WORDS words keeps its temps at tcc__lf..tcc__lf+39 instead
 * of in a stack frame: no prologue, no epilogue, `lda.b` (3 cycles) for
 * `lda n,s` (4), and nothing on the stack below the return address.
 * Safe because a leaf cannot be re-entered: it calls nothing, the NMI
 * handler runs on its own direct page (tcc__nmi_registers, which mirrors
 * this block), and an IRQ handler is assembly that owns what it touches.
 * The runtime helpers (tcc_mul32, __div16...) use tcc__r0..r3, r9, r10 —
 * not this block. SOFF() turns a slot index into either a stack offset or
 * a marked direct-page offset; the three helpers below are the only
 * places that print an operand. Twenty words since 2026-11-13 (sixteen
 * before): measured on two games, four more words moved the temps of the
 * functions one to eight words short off the stack; the block and the
 * NMI mirror (templates/crt0.asm) grew by eight bytes. */
#define DPF_WORDS 20
/* The words the compiler uses, DPF_WORDS unless QBE_LF_WORDS asks for fewer
 * (a measurement of what the four words added on 2026-11-13 give: 16 is the
 * block as it was; the block itself stays DPF_WORDS words). */
static int
dpf_words(void)
{
    static int n = -1;

    if (n < 0) {
        const char *e = getenv("QBE_LF_WORDS");
        n = e ? atoi(e) : DPF_WORDS;
        if (n < 0 || n > DPF_WORDS)
            n = DPF_WORDS;
    }
    return n;
}
#define DPF_BASE 0x4000
static int dp_frame;
/* 2026-10-10 (issue #166): in a function that CALLS, a temp that is not
 * live across any call can live in that same direct-page block: whatever
 * the callee does with the block, the value is dead by then. Such a temp
 * is given a slot number at or above DPSLOT by color_slots() — DPSLOT + n
 * is word n of tcc__lf — and the temps that do cross a call keep a stack
 * slot. Measured on a real game before writing this: 59 % of its logic's
 * time was in functions that call, 145 of the 250 instructions of the
 * heaviest one stack-relative. QBE_NO_DP_TEMPS=1 turns it off. */
#define DPSLOT 8192
/* 2026-11-04: a leaf that needs more than DPF_WORDS words used to go
 * whole onto the stack — one word too many and every temp paid `lda n,s`,
 * a prologue and an epilogue, and lost the peephole's direct-page rules.
 * emitfn now colours such a leaf a second time with this flag set, and
 * color_slots() treats it as it treats a function that calls: every temp
 * is "not cross" (there is no call), so the costliest ones take the
 * DPF_WORDS words of tcc__lf (DPSLOT + n) and only the overflow keeps a
 * stack slot. Safe for the reason the all-in leaf frame is (see dp_frame
 * below). Not for a leaf with an object on the stack or a dynamic alloc:
 * those keep the stack frame they had. QBE_NO_LEAF_SPLIT=1 turns it off. */
static int leaf_split;

/* G1 probe (2026-11-13, `.claude/notes/chantiers/gap_lots/G1_ir_probe.md`):
 * a third colour, "lives in X / Y". A 16-bit temp, or a web of them joined
 * by phis and one-word copies, never live across a call, gets register X or
 * Y instead of its frame slot: its definition is `tax` / `tay`, a read
 * `txa` / `tya`, an index `sym,x` for nothing or `sym,y`. While a function
 * is emitted with the colour, each candidate's slot number is replaced by
 * XYSLOT + k, so that any emit path that would still read or write the slot
 * (an ALU operand, a high half, a phi cycle) reaches SOFF() with it and
 * refuses the candidate. The emission is the proof: every IR instruction's
 * text is read back, and a write of the register that is not the colour's
 * own while a value of that colour is live after it, or read by it, refuses
 * that value; so does a `tax` whose N / Z flags something reads. The
 * function is emitted again without the refused values until nothing is
 * refused. QBE_NO_XY_COLOUR=1 turns it off. */
#define XYSLOT 30000
#define XY_MAX 64
static int xy_n;                    /* candidates of this function */
static int xy_tmp[XY_MAX];          /* the temp of candidate k */
static int xy_reg[XY_MAX];          /* 1 = X, 2 = Y, 0 = not coloured */
static int xy_orig[XY_MAX];         /* its slot from color_slots */
static int xy_web[XY_MAX];          /* candidates of one web share a register */
static unsigned char xy_fail[XY_MAX]; /* 1 refused for any register, 2 for this one */
/* why, for QBE_XY_TRACE: 1 a slot path (an ALU operand, a high half...), 2 a
 * store with an 8-bit accumulator, 4 flags read after the `tax`, 8 two phi
 * moves on one edge, 16 the colour's own write over a live value, 32 the
 * emitter writes the register while the value lives, 64 an index read after
 * the colour changed it, 128 `sym,y` on a form without abs,y */
static unsigned char xy_why[XY_MAX];
static int xy_tried[XY_MAX];        /* registers refused (bit 0 X, bit 1 Y) */
static int xy_pref[XY_MAX];         /* the register to try first */
static int xy_ban0[XY_MAX];         /* registers not tried at all */
/* The loop rule's counters in the plain emission of the function (its
 * direct-page slot, the register it gave): a web on such a slot is given a
 * register first, preferring the rule's; if the colour cannot hold it, no
 * web that lives beside it takes that register, which the rule keeps */
static int xy_lr_off[XY_MAX], xy_lr_reg[XY_MAX], xy_nlr;
static int xy_rule_probe;           /* relax_branches stops after the loop rule */
static unsigned char xy_lrreg[XY_MAX];
static unsigned xy_wcost[XY_MAX];   /* the cost of candidate k's whole web */
static unsigned char xy_ubits[XY_MAX]; /* why its web is a candidate: 16 the merge
                                      * of an `if`, 32 an index, 64 a loop phi */
static int *xy_k_of;                /* temp -> candidate, -1 */
static int xy_ntmp;
static int xy_fn_regs;              /* registers the colour uses in this function */
/* where the colour's values live in the function's text, by register: byte
 * ranges of the accepted attempt (= the staged text the passes read), so
 * that the loop rule keeps X or Y wherever no coloured value of it lives */
static long *xy_occ[3];
static int xy_nocc[3], xy_capocc[3];
static const char *xy_text_base;
static long xy_text_size;

static void
xy_occ_add(int reg, long from, long to)
{
    if (xy_nocc[reg]) {
        long *last = &xy_occ[reg][2 * xy_nocc[reg] - 2];
        if (from <= last[1] && to >= last[0]) {
            /* touching the last range (the chunks come in either order):
             * one range */
            if (from < last[0])
                last[0] = from;
            if (to > last[1])
                last[1] = to;
            return;
        }
    }
    if (xy_nocc[reg] == xy_capocc[reg]) {
        xy_capocc[reg] = xy_capocc[reg] ? 2 * xy_capocc[reg] : 32;
        xy_occ[reg] = realloc(xy_occ[reg], 2 * xy_capocc[reg] * sizeof **xy_occ);
        if (!xy_occ[reg])
            die("out of memory");
    }
    xy_occ[reg][2 * xy_nocc[reg]] = from;
    xy_occ[reg][2 * xy_nocc[reg] + 1] = to;
    xy_nocc[reg]++;
}

/* Does a coloured value of reg (1 X, 2 Y) live on any of lines a..b? A
 * line a pass wrote anew (not in the staged text) is judged by the lines
 * around it, which are in the range too. */
static int
xy_region_busy(char **ln, int a, int b, int reg)
{
    int t, k;

    if (!xy_nocc[reg] || !xy_text_base)
        return 0;
    if (getenv("QBE_XY_FAULT") && atoi(getenv("QBE_XY_FAULT")) == 3)
        return 0;                   /* negative control: the loop rule blind */
    for (t = a; t <= b; t++) {
        long off;
        if (!ln[t] || ln[t] < xy_text_base || ln[t] >= xy_text_base + xy_text_size)
            continue;
        off = ln[t] - xy_text_base;
        for (k = 0; k < xy_nocc[reg]; k++)
            if (off >= xy_occ[reg][2 * k] && off < xy_occ[reg][2 * k + 1])
                return 1;
    }
    return 0;
}
static long *xy_own;                /* file positions of the colour's own writes */
static int xy_nown, xy_capown;
static long *xy_defpos;             /* positions of the definitions (flags check) */
static int *xy_defk;
static int xy_ndef, xy_capdef;
static int xy_trace;
static unsigned char xy_adj[XY_MAX][XY_MAX];   /* candidates that interfere */
static int xy_rec;                  /* chunks are recorded (an attempt) */
static void xy_chunk_open(Blk *b, int idx);

static int
xy_find(int *web, int v)
{
    while (web[v] != v)
        v = web[v];
    return v;
}

static int
soff(int slot)
{
    if (slot >= XYSLOT && slot < XYSLOT + XY_MAX) {
        xy_fail[slot - XYSLOT] |= 1, xy_why[slot - XYSLOT] |= 1;
        slot = xy_orig[slot - XYSLOT];
    }
    return dp_frame ? DPF_BASE + slot * 2
        : slot >= DPSLOT ? DPF_BASE + (slot - DPSLOT) * 2 : (slot + 1) * 2;
}
#define SOFF(slot) soff(slot)

/* The register of a coloured temp (1 X, 2 Y), 0 for anything else. */
static int
xy_of(Ref r)
{
    int k;

    if (rtype(r) != RTmp || r.val < Tmp0 || (int)r.val >= xy_ntmp || !xy_k_of)
        return 0;
    k = xy_k_of[r.val];
    return k >= 0 ? xy_reg[k] : 0;
}

static FILE *xy_att;                /* the attempt's text */

/* The next line written is the colour's own. Not while a jump table's
 * moves are captured apart (emit_jt): there the write counts as anyone's,
 * which can only refuse more. Returns whether it was noted. */
static int
xy_note_own(void)
{
    if (outf != xy_att)
        return 0;
    if (xy_nown == xy_capown) {
        xy_capown = xy_capown ? 2 * xy_capown : 64;
        xy_own = realloc(xy_own, xy_capown * sizeof *xy_own);
        if (!xy_own)
            die("out of memory");
    }
    fflush(outf);
    xy_own[xy_nown++] = ftell(outf);
    return 1;
}

/* A write of the colour's register that defines temp r: noted as the
 * colour's own, and as a definition whose flags are checked. */
static void
xy_note_def(Ref r)
{
    if (xy_ndef == xy_capdef) {
        xy_capdef = xy_capdef ? 2 * xy_capdef : 64;
        xy_defpos = realloc(xy_defpos, xy_capdef * sizeof *xy_defpos);
        xy_defk = realloc(xy_defk, xy_capdef * sizeof *xy_defk);
        if (!xy_defpos || !xy_defk)
            die("out of memory");
    }
    if (!xy_note_own())
        return;
    xy_defpos[xy_ndef] = xy_own[xy_nown - 1];
    xy_defk[xy_ndef++] = xy_k_of[r.val];
}

/* QBE_XY_ASSERT=1: the check of the colour that does not rest on the
 * interference graph. Every coloured value is also stored in its own slot
 * (its shadow) where it is defined, and the register is compared with the
 * shadow wherever the value is used: `stp` on a difference, so a value the
 * emitted text lets another write overwrite stops the program, whatever
 * the proof believed. A value whose slot is on the stack is not coloured
 * in this mode (`stx` has no stack-relative form). */
static int xy_assert_on = -1;

static int
xy_asserting(void)
{
    if (xy_assert_on < 0)
        xy_assert_on = getenv("QBE_XY_ASSERT") != 0;
    return xy_assert_on;
}

static int
xy_shadow(Ref r, char *buf)
{
    int k = xy_k_of[r.val], sl = xy_orig[k];
    int off = dp_frame ? sl * 2 : sl >= DPSLOT ? (sl - DPSLOT) * 2 : -1;

    if (off < 0) {
        xy_fail[k] |= 1, xy_why[k] |= 1;
        return 0;
    }
    sprintf(buf, "tcc__lf+%d", off);
    return 1;
}

static void
xy_shadow_store(Ref r)
{
    char b[32];

    if (xy_asserting() && xy_of(r) && xy_shadow(r, b))
        fprintf(outf, "\tst%c.b %s\n", xy_of(r) == 1 ? 'x' : 'y', b);
}

static void
xy_assert_use(Ref r)
{
    char b[32];
    static int seq;     /* a named label: an anonymous `+` would capture the
                         * `bxx +` of a branch whose phi moves the check sits among */

    if (xy_asserting() && xy_of(r) && xy_shadow(r, b))
        seq++, fprintf(outf, "\tphp\n\tcp%c.b %s\n\tbeq @xya.%d\n\tstp\n@xya.%d:\n\tplp\n",
                xy_of(r) == 1 ? 'x' : 'y', b, seq, seq);
}

/* G1 probe: `%t = add %u, k` (k = +-1, +-2), %t and %u in one register:
 * `inx` / `iny` / `dex` / `dey`, the N and Z of the result as `tax` would
 * leave them. */
static void x_invalidate(void);

static int
xy_step(Ins *i, Fn *fn)
{
    int rg = xy_of(i->to), v, n;
    Ref u = i->arg[0], k = i->arg[1];

    if (!rg || (i->op != Oadd && i->op != Osub))
        return 0;
    if (i->op == Oadd && xy_of(k) == rg && rtype(u) == RCon) {
        u = i->arg[1];
        k = i->arg[0];
    }
    if (xy_of(u) != rg || rtype(k) != RCon || fn->con[k.val].type != CBits)
        return 0;
    v = (int)(fn->con[k.val].bits.i & 0xFFFF);
    if (i->op == Osub)
        v = (-v) & 0xFFFF;
    if (v == 1 || v == 2)
        n = v;
    else if (v == 0xFFFF || v == 0xFFFE)
        n = v - 0x10000;
    else
        return 0;
    xy_assert_use(u);
    for (; n; n += n > 0 ? -1 : 1) {
        if (n == 1 || n == -1)
            xy_note_def(i->to);
        else
            xy_note_own();
        fprintf(outf, "\t%s%c\n", n > 0 ? "in" : "de", rg == 1 ? 'x' : 'y');
    }
    xy_shadow_store(i->to);
    if (rg == 1)
        x_invalidate();
    return 1;
}

/* G1 probe: a value X or Y holds against a constant, `cpx` / `cpy` (the
 * same N, Z and C as `lda / cmp`). */
static int
xy_cmp_imm(Ref r, Ref k, Fn *fn)
{
    if (!xy_of(r) || rtype(k) != RCon || fn->con[k.val].type != CBits)
        return 0;
    xy_assert_use(r);
    fprintf(outf, "\tcp%c.w #%d\n", xy_of(r) == 1 ? 'x' : 'y',
            (int)(fn->con[k.val].bits.i & 0xFFFF));
    return 1;
}

static void
emit_stack_load(int frame_off, int sp_adjust)
{
    int direct_off = frame_off + sp_adjust;
    if (frame_off >= DPF_BASE) {
        fprintf(outf, "\tlda.b tcc__lf+%d\n", frame_off - DPF_BASE);
        return;
    }
    if (!large_frame_mode || direct_off <= 255) {
        fprintf(outf, "\tlda %d,s\n", direct_off);
    } else {
        fprintf(outf, "\tldy.w #%d\n", frame_off);
        fprintf(outf, "\tlda [tcc__fp],y\n");
    }
}

static void
emit_stack_store(int frame_off, int sp_adjust)
{
    int direct_off = frame_off + sp_adjust;
    if (frame_off >= DPF_BASE) {
        fprintf(outf, "\tsta.b tcc__lf+%d\n", frame_off - DPF_BASE);
        return;
    }
    if (!large_frame_mode || direct_off <= 255) {
        fprintf(outf, "\tsta %d,s\n", direct_off);
    } else {
        fprintf(outf, "\tldy.w #%d\n", frame_off);
        fprintf(outf, "\tsta [tcc__fp],y\n");
    }
}

static void
emit_stack_op(const char *op, int frame_off, int sp_adjust)
{
    int direct_off = frame_off + sp_adjust;
    if (frame_off >= DPF_BASE) {
        fprintf(outf, "\t%s.b tcc__lf+%d\n", op, frame_off - DPF_BASE);
        return;
    }
    if (!large_frame_mode || direct_off <= 255) {
        fprintf(outf, "\t%s %d,s\n", op, direct_off);
    } else {
        fprintf(outf, "\tldy.w #%d\n", frame_off);
        fprintf(outf, "\t%s [tcc__fp],y\n", op);
    }
}

/* Offset from SP to caller's parameter area, past local frame + JSL return address.
 * Stack layout after prologue (framesize F):
 *   S+1 to S+F:   local frame (F bytes)
 *   S+F+1:        PCL  }
 *   S+F+2:        PCH  } JSL return address (3 bytes)
 *   S+F+3:        PBR  }
 *   S+F+4:        first param low byte
 * Param slot=-2 (first) -> offset = F + 2 + (-slot) = F + 4
 */
#define PARAM_OFFSET 2  /* framesize + PARAM_OFFSET + (-slot) */

/* Forward declaration — acache_invalidate is defined just below the Kl
 * helpers but the helpers call it on high-half load. */
static void acache_invalidate(void);
static void note_high_written(Ref r);
static int high_written(Ref r);
static void check_high_read(Ref r, Fn *fn);
static void slot_wrote(Ref r, int half);
static void slot_read(Ref r, int half, Fn *fn);

/* 32-bit temps that take ONE word of frame (S5, see emitfn) */
static unsigned char temp_narrow[MAX_ALLOC_TEMPS];

/* === Kl-class high-half helpers (chantiers A6 + A7) ===
 *
 * A Kl temp owns 2 consecutive slots: low 16 at byte (slot+1)*2, high 16 at
 * (slot+1)*2 + 2. These helpers operate on the high half so the Kl pair
 * lowering paths (Oload Kl, Ostorel, Oadd/Osub Kl, Oarg Kl push, indirect
 * call bank) stay readable. */
static void
emit_load_high(Ref r, Fn *fn, int sp_adjust)
{
    Con *c;
    int slot;

    /* High half is a different value from low — invalidate A-cache. */
    acache_invalidate();

    switch (rtype(r)) {
    case RTmp:
        if (r.val >= Tmp0) {
            /* Kw/Kh/Kb temps occupy a SINGLE 2-byte slot, not a Kl pair —
             * the byte at (slot+1)*2+2 belongs to the NEXT temp (or is
             * uninitialised). When such a temp is used in a Kl context
             * (e.g. `%kl_dest =l mul %kw_op, N` for array indexing, where
             * cproc emits a Kw operand into a Kl result), the high half
             * is *implicitly* zero by zero-extension semantics — emit a
             * literal #0 instead of reading the bogus slot. Was the root
             * cause of tetris's intermittent corruption post-A1-followup:
             * every `board[r][c]` indexing triggered `__mul32(garbage, 10)`
             * because the high half came from the next slot. */
            if (fn->tmp[r.val].cls != Kl) {
                fprintf(outf, "\tlda.w #0\n");
                break;
            }
            check_high_read(r, fn);
            slot_read(r, 1, fn);
            slot = fn->tmp[r.val].slot;
            if (slot >= 0)
                emit_stack_load(SOFF(slot) + 2, sp_adjust);
            else
                fprintf(outf, "\t; unallocated temp high %u\n", r.val);
        } else {
            /* R0-R7 vregs are 16-bit only — no high half to load. */
            fprintf(outf, "\tlda.w #0\n");
        }
        break;
    case RCon:
        c = &fn->con[r.val];
        if (c->type == CBits) {
            fprintf(outf, "\tlda.w #%d\n", (int)((c->bits.i >> 16) & 0xFFFF));
        } else if (c->type == CAddr) {
            /* Bank byte of a 24-bit symbol — `:sym` resolves to 8-bit bank. */
            fprintf(outf, "\tlda.w #:%s\n", stripsym(str(c->sym.id)));
        }
        break;
    case RSlot:
        slot = rsval(r);
        if (slot < 0)
            emit_stack_load(framesize + PARAM_OFFSET + (-slot) + 2, sp_adjust);
        else
            emit_stack_load(SOFF(slot) + 2, sp_adjust);
        break;
    default:
        fprintf(outf, "\t; emit_load_high: unknown ref type %d\n", rtype(r));
        break;
    }
}

/* Store A to the high half of a Kl-class ref. RTmp/RSlot only — high half
 * for RCon would be meaningless. */
static void
emit_store_high(Ref r, Fn *fn)
{
    int slot;

    if (req(r, R))
        return;

    /* A6+A7 invariant: by the time we write the HIGH half, A holds the
     * high-half value (not the low half that a prior emitstore(r) may have
     * tagged in the acache). Drop the cache to avoid the next emitload(r)
     * thinking A still contains r's low half — the bug that froze the
     * `message[i]` loop in hello_world on the 2026-05-11 attempt. */
    acache_invalidate();

    if (rtype(r) == RTmp && r.val >= Tmp0) {
        /* a narrow temp has no high word on the stack: the word after its
         * slot belongs to another temp */
        if (r.val - Tmp0 < MAX_ALLOC_TEMPS && temp_narrow[r.val - Tmp0])
            return;
        note_high_written(r);
        slot_wrote(r, 1);
        slot = fn->tmp[r.val].slot;
        if (slot >= 0)
            emit_stack_store(SOFF(slot) + 2, 0);
    } else if (rtype(r) == RSlot) {
        slot = rsval(r);
        if (slot < 0)
            emit_stack_store(framesize + PARAM_OFFSET + (-slot) + 2, 0);
        else
            emit_stack_store(SOFF(slot) + 2, 0);
    }
}

/* Emit ALU op2 on the high half of a Kl-class ref. Mirrors emitop2. */
static void
emitop2_high(char *op, Ref r, Fn *fn)
{
    Con *c;
    int slot;

    switch (rtype(r)) {
    case RTmp:
        if (r.val >= Tmp0) {
            /* A Kw temp used as a Kl operand is zero-extended and owns one
             * slot word only (see emit_load_high): its high half is the
             * literal 0, not the next temp's slot. The optimizer puts a Kw
             * temp there when it replaces a Kl phi of 0 and 1 by the
             * condition it copies — `(c ? 1 : x) > y` then compared a
             * neighbour's slot. (difftest_stmt, seed 2630, 2026-10-08) */
            if (fn->tmp[r.val].cls != Kl) {
                fprintf(outf, "\t%s.w #0\n", op);
                break;
            }
            check_high_read(r, fn);
            slot_read(r, 1, fn);
            slot = fn->tmp[r.val].slot;
            if (slot >= 0)
                emit_stack_op(op, SOFF(slot) + 2, 0);
        } else {
            /* R0-R7 vregs are 16-bit only */
            fprintf(outf, "\t%s.w #0\n", op);
        }
        break;
    case RCon:
        c = &fn->con[r.val];
        if (c->type == CBits) {
            fprintf(outf, "\t%s.w #%d\n", op, (int)((c->bits.i >> 16) & 0xFFFF));
        } else if (c->type == CAddr) {
            /* Bank byte of a 24-bit symbol. */
            fprintf(outf, "\t%s.w #:%s\n", op, stripsym(str(c->sym.id)));
        }
        break;
    case RSlot:
        slot = rsval(r);
        if (slot < 0)
            emit_stack_op(op, framesize + PARAM_OFFSET + (-slot) + 2, 0);
        else
            emit_stack_op(op, SOFF(slot) + 2, 0);
        break;
    default:
        break;
    }
}

/* A-register cache: track which Ref is currently in A to skip redundant loads */
static int var_shift_seq = 0;   /* @vsh_*.N labels of variable-count Kl shifts */
static int scmp_seq = 0;        /* @scmp.N labels of signed compares */

/* A Kl comparison must not be fused with the branch: cmp_branch_info's
 * single load+cmp sees the low words only (c_features ROM, 2026-09-13). */
static int
is_kl_cmp(int op)
{
    switch (op) {
    case Oceql: case Ocnel:
    case Ocsltl: case Ocsgtl: case Ocslel: case Ocsgel:
    case Ocultl: case Ocugtl: case Oculel: case Ocugel:
        return 1;
    default:
        return 0;
    }
}

/* Signed 16-bit compare: leave N = (a < b). `cmp` alone is wrong when the
 * subtraction overflows (-30000 < 30000 gave N = 0), so subtract and fold
 * V into N. Clobbers A; Z is NOT meaningful afterwards. */
static void emitload(Ref, Fn *);
static void emitop2(char *, Ref, Fn *);
static void acache_invalidate(void);
static int last_load_emitted;
static void
emit_scmp_w(Ref a, Ref b, Fn *fn)
{
    int lbl;

    /* Against the constant 0 the sign of `a - 0` is the sign of a and
     * cannot overflow: N after the load is the answer (`cmp #0` sets it
     * when the A-cache spared the load). Was sec / sbc #0 / bvc / eor
     * #$8000 for every `x < 0` and `x >= 0`. (2026-10-08) */
    if (rtype(b) == RCon && fn->con[b.val].type == CBits
        && (fn->con[b.val].bits.i & 0xFFFF) == 0) {
        emitload(a, fn);
        if (!last_load_emitted)
            fprintf(outf, "\tcmp.w #0\n");
        return;
    }
    lbl = ++scmp_seq;
    emitload(a, fn);
    fprintf(outf, "\tsec\n");
    emitop2("sbc", b, fn);
    fprintf(outf, "\tbvc @scmp.%d\n", lbl);
    fprintf(outf, "\teor.w #$8000\n");
    fprintf(outf, "@scmp.%d:\n", lbl);
    acache_invalidate();
}

/* Signed high-half compare of a Kl pair: on return Z = (high halves
 * equal) is only valid at the `beq` the caller emits FIRST; after that
 * N = (a_high < b_high) with overflow folded in. The caller's sequence
 * must be: this, then `beq <low-compare>`, then the N-based branch — so
 * the overflow fix-up is emitted here BETWEEN a Z test and the N test. */
static void
emit_scmp_high(Ref a, Ref b, Fn *fn, const char *eq_label)
{
    int lbl = ++scmp_seq;
    emit_load_high(a, fn, 0);
    fprintf(outf, "\tsec\n");
    emitop2_high("sbc", b, fn);
    fprintf(outf, "\tbeq %s\n", eq_label);
    fprintf(outf, "\tbvc @scmp.%d\n", lbl);
    fprintf(outf, "\teor.w #$8000\n");
    fprintf(outf, "@scmp.%d:\n", lbl);
    acache_invalidate();
}
static int acache_valid;
static Ref acache_ref;

static void acache_set(Ref r) { acache_valid = 1; acache_ref = r; }
static void acache_invalidate(void) { acache_valid = 0; }
static int acache_has(Ref r) { return acache_valid && req(acache_ref, r); }

/* An equality compares its operands either way round (2026-11-18). The
 * compare of `a == b` was emitted `lda a / cmp b` whatever A held, so
 * when the instruction just before had left b in A (the second operand
 * computed last, `lda.w g / and.w #$00FF / sta T0`), A was saved, a
 * reloaded, and b compared from its slot:
 *     sta T0 / lda T4 / cmp T0       instead of       cmp T4
 * None of the text rules can take that pair: `peephole` removes
 * `sta S / lda S` for one slot S only, and `fuse_indexed` keeps the
 * place of a compare's operands (an ordered compare is not reversed) and
 * wants `lda SYM,x / sta T` adjacent, which the mask of a byte read
 * (`and.w #$00FF`) breaks. The A-cache knows at emission, so the swap is
 * made there, as `and` / `or` already do: for `ceqw` / `cnew` only, when
 * A holds b and not a, `cmp a` (the load of b is the cache hit). Z is the
 * same either way; C and N differ only when the operands differ, where
 * nothing could know them (equal: C = 1, N = 0 in both orders), and the
 * branch of an equality reads Z alone. Not when either operand lives in
 * X or Y (`xy_cmp_imm` keeps its `cpx #k`). Then T0 is read by nothing
 * and `peephole_slotdead` drops its store.
 * Not either when b is a 16-bit load (or a copy or one-word extension of
 * one): it is emitted `lda SRC / sta T1`, and the fuse rules already make
 * `lda SRC / sta T1 / lda a / cmp T1` into `lda a / cmp SRC`, the reload
 * of a then going too (`sta a / lda a`) — one `cmp` where the swap would
 * leave `lda SRC / cmp a` (measured on the corpus: aim_target,
 * rooftop_run, the audio module). A byte load is not refused: its mask
 * stands between the `lda` and the `sta`, and nothing fuses it.
 * QBE_NO_EQ_SWAP=1 turns it off (the output is the one without the
 * rule); QBE_EQ_SWAP_FAULT=1 also swaps an unsigned `<` / `>=` (wrong:
 * the provoked fault fixture compiler/eq_swap must catch). */
static int eq_swap_mode = -1;   /* -1 unread, 0 off, 1 on, 2 fault */

static Fn *eq_swap_fn;          /* the function being emitted (emitfn) */

static int
eq_word_load(Ref r, int depth)
{
    Blk *b;
    Ins *i;

    if (!eq_swap_fn || rtype(r) != RTmp || r.val < Tmp0)
        return 0;
    for (b = eq_swap_fn->start; b; b = b->link)
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (!req(i->to, r))
                continue;
            switch (i->op) {
            case Oloadsh: case Oloaduh: case Oloadsw: case Oloaduw: case Oload:
                return 1;
            case Ocopy: case Oextsh: case Oextuh: case Oextsw: case Oextuw:
                return depth < 4 && eq_word_load(i->arg[0], depth + 1);
            default:
                return 0;
            }
        }
    return 0;
}

static int
eq_swap(int op, Ref r0, Ref r1)
{
    if (eq_swap_mode < 0) {
        const char *f = getenv("QBE_EQ_SWAP_FAULT");
        eq_swap_mode = getenv("QBE_NO_EQ_SWAP") ? 0 : (f && atoi(f) == 1) ? 2 : 1;
    }
    if (!eq_swap_mode)
        return 0;
    if (op != Oceqw && op != Ocnew
        && !(eq_swap_mode == 2 && (op == Ocultw || op == Ocugew)))
        return 0;
    return acache_has(r1) && !acache_has(r0) && !xy_of(r0) && !xy_of(r1)
           && !eq_word_load(r1, 0);
}

/* 8/16-bit A-mode tracking: avoid redundant sep #$20 / rep #$20 */
static int amode_8bit;  /* 0 = 16-bit (default), 1 = 8-bit */

/* Tracks whether the last emitload call actually emitted an lda instruction.
 * When true, N and Z flags reflect the loaded value (no cmp.w #0 needed).
 * When false (A-cache hit), flags are stale and cmp.w #0 is required. */
static int last_load_emitted;

static void emit_sep20(void) {
    if (!amode_8bit) {
        fprintf(outf, "\tsep #$20\n");
        amode_8bit = 1;
    }
    /* 8-bit mode changes A semantics — invalidate cache */
    acache_invalidate();
}

static void emit_rep20(void) {
    if (amode_8bit) {
        fprintf(outf, "\trep #$20\n");
        amode_8bit = 0;
    }
}

/* Emit PLX-based stack cleanup: pops N bytes (must be even) using PLX.
 * PLX is 5 cycles on 65816 with 16-bit X and does NOT clobber A.
 * For non-void calls with small cleanup, this avoids the expensive
 * tax/tsa/clc/adc/tas/txa sequence (13 cycles).
 * Threshold: PLX for ≤ 4 bytes (non-void) or ≤ 2 bytes (void).
 */
static void
emit_plx_cleanup(int nbytes)
{
    int nplx = nbytes / 2;
    for (int j = 0; j < nplx; j++)
        fprintf(outf, "\tplx\n");
}

/* Check if opcode is a word/long comparison */
static int
is_cmp_op(int op)
{
    return (op >= Ocmpw && op <= Ocmpw1)
        || (op >= Ocmpl && op <= Ocmpl1);
}

/* Check if opcode is a commutative ALU operation.
 * Used by dead store analysis (Case 3) and operand swap optimization. */
static int
is_commutative_op(int op)
{
    return op == Oadd || op == Oand || op == Oor || op == Oxor;
}

/*
 * For a comparison opcode, determine:
 * - swap: whether to swap operands before comparing
 * - bt: branch instruction name when condition is TRUE
 * - bf: branch instruction name when condition is FALSE
 *
 * Mapping is derived from existing boolean materialization code:
 *  ceq: load a, cmp b → Z=1 means TRUE → beq/bne
 *  cne: load a, cmp b → Z=0 means TRUE → bne/beq
 *  cslt: load a, cmp b → N=1 means TRUE → bmi/bpl
 *  csge: load a, cmp b → N=0 means TRUE → bpl/bmi
 *  csgt: swap, load b, cmp a → N=1 means TRUE → bmi/bpl
 *  csle: swap, load b, cmp a → N=0 means TRUE → bpl/bmi
 *  cult: load a, cmp b → C=0 means TRUE → bcc/bcs
 *  cuge: load a, cmp b → C=1 means TRUE → bcs/bcc
 *  cugt: swap, load b, cmp a → C=0 means TRUE → bcc/bcs
 *  cule: swap, load b, cmp a → C=1 means TRUE → bcs/bcc
 */
static void
cmp_branch_info(int op, int *swap, const char **bt, const char **bf)
{
    *swap = 0;
    switch (op) {
    case Oceqw: case Oceql:
        *bt = "beq"; *bf = "bne"; break;
    case Ocnew: case Ocnel:
        *bt = "bne"; *bf = "beq"; break;
    case Ocsltw: case Ocsltl:
        *bt = "bmi"; *bf = "bpl"; break;
    case Ocsgew: case Ocsgel:
        *bt = "bpl"; *bf = "bmi"; break;
    case Ocsgtw: case Ocsgtl:
        *swap = 1; *bt = "bmi"; *bf = "bpl"; break;
    case Ocslew: case Ocslel:
        *swap = 1; *bt = "bpl"; *bf = "bmi"; break;
    case Ocultw: case Ocultl:
        *bt = "bcc"; *bf = "bcs"; break;
    case Ocugew: case Ocugel:
        *bt = "bcs"; *bf = "bcc"; break;
    case Ocugtw: case Ocugtl:
        *swap = 1; *bt = "bcc"; *bf = "bcs"; break;
    case Oculew: case Oculel:
        *swap = 1; *bt = "bcs"; *bf = "bcc"; break;
    default:
        *bt = "bne"; *bf = "beq"; break;
    }
}

/* Leaf function optimization: parameter alias propagation + dead return store */
#define MAX_ALIAS_TEMPS MAX_ALLOC_TEMPS   /* one limit, checked: see all.h */
static int temp_alias[MAX_ALIAS_TEMPS];    /* 0 = no alias, negative = param slot */
static int alloc_param[MAX_ALIAS_TEMPS];   /* 0 = no param, negative = param slot for alloc */
static int leaf_opt;                        /* 1 = leaf optimizations active */
/* S5 (2026-10-08): parameter ALIASING — a temp that is just a parameter is
 * read from the caller's argument area instead of being copied into the
 * frame — does not need a leaf: the argument area lies above the frame and
 * no call this function makes writes it (a tail call does, and
 * detect_block_tail_call only accepts one whose arguments are already in
 * place, or a single argument). leaf_opt keeps the two things that do need
 * one: going frameless, and skipping the store before a return. */
static int alias_opt;
/* temps that get no stack slot (see emitfn): reading one from the stack is
 * an internal error, never a silent read of nothing */
static unsigned char temp_noslot[MAX_ALLOC_TEMPS];


/* Dead return store elimination */
static int temp_use_count[MAX_ALIAS_TEMPS];
static int temp_is_retval[MAX_ALIAS_TEMPS];
static int skip_dead_retstore_temp;  /* temp index to skip store, or -1 */

/* Dead store elimination: temps whose stack slot stores can be skipped */
static int temp_is_dead_store[MAX_ALIAS_TEMPS];

/* Kl temps whose high half is statically zero. Set when the temp's
 * defining instruction is Oextuw (zero-extend word to long): cproc
 * emits this for every `arr[idx]` where idx is u8/u16/int, so the
 * Omul Kl pow2 / Oshl Kl paths can skip the cross-half asl+rol pattern
 * and use a narrower "shift low + carry into high" sequence instead. */
static int temp_high_zero[MAX_ALIAS_TEMPS];

/* Kl temps whose high half is never read by a consumer that cares about
 * the bank byte. Set by mark_addr_only_kl when ALL uses of the temp are
 * arg[0] of Oload{w,sh,uh,sb,ub} or arg[1] of Ostore{b,h,w} — all of
 * which currently codegen as `lda.l $0000,x` (bank-0-hardcoded), so the
 * temp's bank byte is dead at every consumer.
 *
 * When set, Oadd Kl / Omul Kl pow2 emitting this temp skip the high-half
 * computation entirely — saving ~25 cycles per array indexing site. */
static int temp_addr_only[MAX_ALIAS_TEMPS];

/* Kl high-half invariant (2026-09-26). A Kl temp owns two words; every
 * producer must write both, except the addr_only ones whose consumers
 * never read the high word. Four silent bugs in three months (DL fields
 * cut to 24 bits, #132 const struct banks, the Kl phi, `&local`) were a
 * producer writing only the low word, each found downstream by a
 * consumer. So the emitter now checks the class itself: a high-word
 * write marks the temp, a high-word read of an unmarked Kl temp stops
 * compilation. Emission follows the block order, where a def precedes
 * its uses and a phi's entry-edge copy precedes the loop body. */
static unsigned char temp_high_written[MAX_ALIAS_TEMPS];

static void
note_high_written(Ref r)
{
    int idx;
    if (rtype(r) != RTmp || r.val < Tmp0)
        return;
    idx = r.val - Tmp0;
    if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
        temp_high_written[idx] = 1;
}

static int
high_written(Ref r)
{
    int idx = r.val - Tmp0;
    return idx < 0 || idx >= MAX_ALIAS_TEMPS || temp_high_written[idx];
}

static void
check_high_read(Ref r, Fn *fn)
{
    if (rtype(r) != RTmp || r.val < Tmp0 || fn->tmp[r.val].cls != Kl)
        return;
    if (fn->tmp[r.val].slot < 0 || high_written(r))
        return;
    if (getenv("QBE_KL_CHECK_WARN")) {
        fprintf(stderr, "qbe: Kl high half of %%%s read before any write in %s\n",
                fn->tmp[r.val].name, fn->name);
        return;
    }
    err("internal compiler error: the high word of the 32-bit value %%%s "
        "is read in %s but no instruction wrote it (Kl high-half invariant, "
        "compiler/qbe/w65816/emit.c)", fn->tmp[r.val].name, fn->name);
}

/* Slot-ownership check (2026-09-27), the net under the slot colouring:
 * temps with disjoint lives now share slots, so a read must find the slot
 * last written by the same temp. Tracked per slot word within a block in
 * emission order (reset at each block: across blocks, layout order is not
 * execution order). A mismatch means an operand was read after a
 * co-slotted temp overwrote it — a fold or deferral the interference graph
 * did not model. Internal compiler error; QBE_SLOT_CHECK_WARN=1 lists all. */
#define SLOT_OWN_MAX (8192 + 64)
static int slot_owner[SLOT_OWN_MAX];
static Fn *slot_fn;
/* color_slots: the temp each one-word copy copies. A copy and its source
 * may share a slot, and the same value has then two names. */
static int *slot_copyof;
static int slot_ncopyof;

static int
copy_root(int t)
{
    while (t < slot_ncopyof && slot_copyof[t])
        t = slot_copyof[t];
    return t;
}

static void
slot_owner_reset(void)
{
    int k;
    for (k = 0; k < SLOT_OWN_MAX; k++)
        slot_owner[k] = -1;
}

static void
slot_wrote(Ref r, int half)
{
    int s;
    if (!slot_fn || rtype(r) != RTmp || r.val < Tmp0)
        return;
    s = slot_fn->tmp[r.val].slot;
    if (s < 0 || s + half >= SLOT_OWN_MAX)
        return;
    slot_owner[s + half] = r.val;
}

static void
slot_read(Ref r, int half, Fn *fn)
{
    int s, o;
    if (rtype(r) != RTmp || r.val < Tmp0)
        return;
    s = fn->tmp[r.val].slot;
    if (s < 0 || s + half >= SLOT_OWN_MAX)
        return;
    o = slot_owner[s + half];
    if (o < 0 || copy_root(o) == copy_root(r.val))
        return;
    if (getenv("QBE_SLOT_CHECK_WARN")) {
        fprintf(stderr, "qbe: %%%s read from slot %d last written by %%%s in %s\n",
                fn->tmp[r.val].name, s + half, fn->tmp[o].name, fn->name);
        return;
    }
    err("internal compiler error: %%%s is read from stack slot %d, which %%%s "
        "overwrote in %s (slot-ownership check, compiler/qbe/w65816/emit.c)",
        fn->tmp[r.val].name, s + half, fn->tmp[o].name, fn->name);
}

/* #121 + B2: the access target's bank is not $00 — a const object (ROM,
 * access-flag bit 1, #121) or a `__far` object in bank $7E WRAM (bit 2,
 * B2). Every load/store path keyed on this predicate uses bank-honouring
 * addressing: `lda.l/sta.l sym` (the linker supplies the 24-bit address),
 * `lda.l/sta.l sym,x` (indexed long, bank carries included), or a
 * `[tcc__r9]` deref through the staged 24-bit pointer. Everything else
 * keeps the bank-$00-implicit forms. */
/* S4 (2026-10-08): ...and a NEAR access whose address is `$sym + index`
 * takes the same indexed-long form, `lda.l sym,x`: it is as right for a
 * bank-$00 symbol as for a far one (the linker supplies the bank), and it
 * replaces `clc / adc #sym / sta / lda / tax / lda.l $0000,x`. Such an
 * access is "far" for every path below. near_indexed[] is filled by
 * mark_near_indexed() before any other analysis of the function. */
enum { NEAR_SYM = 1, NEAR_PTR = 2, NEAR_DEREF = 3 };
static unsigned char near_indexed[MAX_ALLOC_TEMPS];

static int
is_far(Ins *i)
{
    Ref a;

    if ((i->volat & 6) != 0)
        return 1;
    switch (i->op) {
    case Oloadsb: case Oloadub: case Oloadsh: case Oloaduh:
    case Oloadsw: case Oloaduw: case Oload:
        a = i->arg[0];
        break;
    case Ostoreb: case Ostoreh: case Ostorew: case Ostorel:
        a = i->arg[1];
        break;
    default:
        return 0;
    }
    return rtype(a) == RTmp && a.val >= Tmp0
        && a.val - Tmp0 < MAX_ALLOC_TEMPS && near_indexed[a.val - Tmp0];
}

/* B2: far address decomposition. A far load/store whose address temp is
 * defined by a Kl `add` can use the add's OPERANDS directly instead of
 * the materialised 24-bit sum:
 *
 *   FAR_SYM_IDX   %a =l add $sym, %idx   → emitload(idx); tax;
 *                                          lda.l/sta.l sym+off,x
 *   FAR_BASE_CON  %a =l add %p, N        → stage p in tcc__r9;
 *                                          ldy #N; lda/sta [tcc__r9],y
 *   FAR_BASE_IDX  %a =l add %p, %idx     → stage p in tcc__r9;
 *                                          emitload(idx); tay; [tcc__r9],y
 *
 * Absolute long indexed and [dp],y both carry the bank, so every form is
 * bank-exact for any placement. When EVERY use of %a is such a far access
 * the add itself is not emitted at all (far_decomp_all): `far_arr[i]`
 * costs what the near form does, and a struct-field sequence `p->a; p->b`
 * through one far pointer stages tcc__r9 once (the r9 cache below). The
 * base of FAR_BASE_IDX must be unambiguous: when both operands are Kl,
 * the index is the one whose high half is statically zero
 * (temp_high_zero, i.e. an Oextuw result); otherwise no decomposition.
 * This generalises the #121 single-use indexed-long load fusion. */
enum { FAR_NONE = 0, FAR_SYM_IDX, FAR_BASE_CON, FAR_BASE_IDX,
       FAR_NEAR_DEREF /* S4: a near pointer in a temp, `$000000,x` */ };
static int far_decomp_kind[MAX_ALIAS_TEMPS];
static Ref far_decomp_base[MAX_ALIAS_TEMPS];   /* $sym con or base temp */
static Ref far_decomp_idx[MAX_ALIAS_TEMPS];    /* index temp or CBits con */
static int far_decomp_all[MAX_ALIAS_TEMPS];    /* every use is a far access */

/* tcc__r9 cache: which Kl ref is currently staged in tcc__r9 (24-bit).
 * Valid only within a block. The ops that write tcc__r9 — multiply bodies,
 * the runtime helpers of mul/div/rem, calls (an indirect call stages its
 * target there) — and an op defining the staged temp drop it in emitins();
 * every other op (arithmetic, logic, shifts, copies, compares) keeps it. */
static Ref r9_ref;
static int r9_valid;

static void
r9_invalidate(void)
{
    r9_valid = 0;
}

/* S4: which ref's low word X holds. Set only by x_load(); dropped at
 * every block label and before every instruction that is not an indexed
 * access (x_keeps() in the block loop of emitfn) — those are the only
 * instructions known not to write X. A temp is SSA, so while the entry
 * stands X is that temp's value: `p->a; p->b` loads X once. */
static Ref x_ref;
static int x_valid;
/* G1 probe: the last far operand took a Y-held index (`sym,y`) */
static int far_y_index;

static void
x_invalidate(void)
{
    x_valid = 0;
}

static int
far_addr_idx(Ref r)
{
    int idx;
    if (rtype(r) != RTmp || r.val < Tmp0)
        return -1;
    idx = r.val - Tmp0;
    if (idx < 0 || idx >= MAX_ALIAS_TEMPS)
        return -1;
    return idx;
}

/* Is instruction `i` a far access whose ADDRESS operand is ref r? */
static int
is_far_access_of(Ins *i, Ref r)
{
    if (!is_far(i))
        return 0;
    switch (i->op) {
    case Oloadsb: case Oloadub: case Oloadsh: case Oloaduh:
    case Oloadsw: case Oloaduw: case Oload:
        return req(i->arg[0], r);
    case Ostoreb: case Ostoreh: case Ostorew: case Ostorel:
        return req(i->arg[1], r);
    default:
        return 0;
    }
}

/* Is the 32-bit value of r known to be >= 0? The decomposed forms add
 * only the LOW word of the index, as an unsigned 16-bit offset, to a
 * 24-bit base (`sym,x` and `[tcc__r9],y` both carry into the bank byte):
 * right for an index in 0..65535, one bank too high for a negative one.
 * `(far_arr + 8)[j]` with j = -1 read bank $7F (2026-10-08; luna: 0x0000
 * for 0x1007). An index is non-negative when it comes from a zero
 * extension or a Kw temp (zero-extended where a Kl is expected), through
 * multiplications, shifts and additions by non-negative constants. */
static int
idx_nonneg(Fn *fn, Ref r, int depth)
{
    Blk *b;
    Ins *i;
    Con *c;

    if (rtype(r) == RCon) {
        c = &fn->con[r.val];
        return c->type == CBits && c->bits.i >= 0 && c->bits.i <= 0xFFFF;
    }
    if (rtype(r) != RTmp || r.val < Tmp0 || depth > 6)
        return 0;
    if (fn->tmp[r.val].cls == Kw)
        return 1;
    for (b = fn->start; b; b = b->link)
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (!req(i->to, r))
                continue;
            switch (i->op) {
            case Oextub: case Oextuh: case Oextuw:
                return 1;
            case Ocopy:
                return idx_nonneg(fn, i->arg[0], depth + 1);
            case Omul: case Oadd:
                return idx_nonneg(fn, i->arg[0], depth + 1)
                    && idx_nonneg(fn, i->arg[1], depth + 1);
            case Oshl:
                return idx_nonneg(fn, i->arg[0], depth + 1)
                    && rtype(i->arg[1]) == RCon
                    && fn->con[i->arg[1].val].type == CBits
                    && fn->con[i->arg[1].val].bits.i >= 0
                    && fn->con[i->arg[1].val].bits.i < 16;
            case Oand:
                return idx_nonneg(fn, i->arg[0], depth + 1)
                    || idx_nonneg(fn, i->arg[1], depth + 1);
            default:
                return 0;
            }
        }
    return 0;   /* a phi, a parameter: unknown */
}

/* The address operand of a load or store, R for anything else. */
static Ref
access_addr(Ins *i)
{
    switch (i->op) {
    case Oloadsb: case Oloadub: case Oloadsh: case Oloaduh:
    case Oloadsw: case Oloaduw: case Oload:
        return i->arg[0];
    case Ostoreb: case Ostoreh: case Ostorew: case Ostorel:
        return i->arg[1];
    default:
        return R;
    }
}

/* `%a =l add $sym, %idx` (either order) with an index the short form is
 * right for: returns 1 and sets base / idx. Shared by mark_near_indexed
 * and mark_far_decomp so that both always agree. */
static int
sym_idx_form(Fn *fn, Ins *i, Ref *base, Ref *idx)
{
    if (i->op != Oadd || i->cls != Kl || far_addr_idx(i->to) < 0)
        return 0;
    if (rtype(i->arg[0]) == RCon && fn->con[i->arg[0].val].type == CAddr
        && far_addr_idx(i->arg[1]) >= 0) {
        *base = i->arg[0]; *idx = i->arg[1];
    } else if (rtype(i->arg[1]) == RCon
               && fn->con[i->arg[1].val].type == CAddr
               && far_addr_idx(i->arg[0]) >= 0) {
        *base = i->arg[1]; *idx = i->arg[0];
    } else
        return 0;
    /* a possibly negative index needs the full sum — except straight off
     * a symbol with no offset, where it would be below the object */
    return idx_nonneg(fn, *idx, 0) || fn->con[base->val].bits.i == 0;
}

static void
mark_near_indexed(Fn *fn)
{
    Blk *b;
    Ins *i;
    Ref base, idx;

    memset(near_indexed, 0, sizeof(near_indexed));
    if (getenv("QBE_NO_NEAR_INDEXED"))
        return;
    for (b = fn->start; b; b = b->link)
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (sym_idx_form(fn, i, &base, &idx))
                near_indexed[far_addr_idx(i->to)] = NEAR_SYM;
            /* `%a =l add %p, N`: a field through a pointer. The same
             * test as mark_far_decomp's FAR_BASE_CON. */
            else if (i->op == Oadd && i->cls == Kl
                     && far_addr_idx(i->to) >= 0
                     && far_addr_idx(i->arg[0]) >= 0
                     && fn->tmp[i->arg[0].val].cls == Kl
                     && rtype(i->arg[1]) == RCon
                     && fn->con[i->arg[1].val].type == CBits
                     && fn->con[i->arg[1].val].bits.i >= 0
                     && fn->con[i->arg[1].val].bits.i < 0xFFFE
                     && !getenv("QBE_NO_NEAR_FIELD"))
                near_indexed[far_addr_idx(i->to)] = NEAR_PTR;
        }
    /* Any other address held in a temp: X = the address, `$000000,x`.
     * What the six `$0000,x` sites did, through the one path that knows
     * the X cache and loads a stored value AFTER the address. Not for
     * the address of a stack local (an alloc: direct stack access). */
    if (!getenv("QBE_NO_NEAR_DEREF")) {
        static unsigned char is_alloc[MAX_ALLOC_TEMPS];
        memset(is_alloc, 0, sizeof(is_alloc));
        for (b = fn->start; b; b = b->link)
            for (i = b->ins; i < &b->ins[b->nins]; i++)
                if ((i->op == Oalloc4 || i->op == Oalloc8 || i->op == Oalloc16)
                    && far_addr_idx(i->to) >= 0)
                    is_alloc[far_addr_idx(i->to)] = 1;
        for (b = fn->start; b; b = b->link)
            for (i = b->ins; i < &b->ins[b->nins]; i++) {
                Ref a = access_addr(i);
                int x = far_addr_idx(a);
                if (x >= 0 && !near_indexed[x] && !is_alloc[x])
                    near_indexed[x] = NEAR_DEREF;
            }
    }
    /* NEAR_PTR and NEAR_DEREF address bank $00: not for an address that
     * a genuinely far access (const / FAR object) also goes through, nor
     * for one a 32-bit LOAD goes through — that load has always read
     * through the full 24-bit pointer (`lda [tcc__r9]`), and keeps to. */
    for (b = fn->start; b; b = b->link)
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            Ref a = access_addr(i);
            if ((i->volat & 6) == 0 && !(i->op == Oload && i->cls == Kl))
                continue;
            if (far_addr_idx(a) >= 0
                && near_indexed[far_addr_idx(a)] != NEAR_SYM)
                near_indexed[far_addr_idx(a)] = 0;
        }
}

static void
mark_far_decomp(Fn *fn)
{
    Blk *b;
    Ins *i;
    int aidx, k;
    Ref base, idx;

    memset(far_decomp_kind, 0, sizeof(far_decomp_kind));
    memset(far_decomp_all, 0, sizeof(far_decomp_all));

    for (b = fn->start; b; b = b->link) {
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (i->op != Oadd || i->cls != Kl)
                continue;
            aidx = far_addr_idx(i->to);
            if (aidx < 0)
                continue;
            k = FAR_NONE;
            base = R; idx = R;
            if (sym_idx_form(fn, i, &base, &idx)) {
                k = FAR_SYM_IDX;
            } else if ((rtype(i->arg[0]) == RCon
                        && fn->con[i->arg[0].val].type == CAddr)
                       || (rtype(i->arg[1]) == RCon
                           && fn->con[i->arg[1].val].type == CAddr)) {
                /* sym + a possibly negative index: no short form */
            } else if (far_addr_idx(i->arg[0]) >= 0
                       && fn->tmp[i->arg[0].val].cls == Kl
                       && rtype(i->arg[1]) == RCon
                       && fn->con[i->arg[1].val].type == CBits
                       && fn->con[i->arg[1].val].bits.i >= 0
                       && fn->con[i->arg[1].val].bits.i < 0xFFFE) {
                k = FAR_BASE_CON; base = i->arg[0]; idx = i->arg[1];
            } else if (far_addr_idx(i->arg[0]) >= 0
                       && far_addr_idx(i->arg[1]) >= 0) {
                int k0 = fn->tmp[i->arg[0].val].cls == Kl;
                int k1 = fn->tmp[i->arg[1].val].cls == Kl;
                int z0 = temp_high_zero[i->arg[0].val - Tmp0];
                int z1 = temp_high_zero[i->arg[1].val - Tmp0];
                if (k0 && (!k1 || z1) && !z0) {
                    k = FAR_BASE_IDX; base = i->arg[0]; idx = i->arg[1];
                } else if (k1 && (!k0 || z0) && !z1) {
                    k = FAR_BASE_IDX; base = i->arg[1]; idx = i->arg[0];
                }
            }
            if (k == FAR_NONE)
                continue;
            /* a possibly negative index needs the full 24-bit sum
             * (sym_idx_form has already decided for FAR_SYM_IDX) */
            if (k == FAR_BASE_IDX && !idx_nonneg(fn, idx, 0))
                continue;
            far_decomp_kind[aidx] = k;
            far_decomp_base[aidx] = base;
            far_decomp_idx[aidx] = idx;
        }
    }

    /* S4: an address temp marked NEAR_DEREF takes the `$000000,x` form
     * whatever an add that defines it looks like (a base + index add
     * would otherwise stage a near pointer's garbage bank in tcc__r9). */
    for (k = 0; k < MAX_ALIAS_TEMPS && k < MAX_ALLOC_TEMPS; k++)
        if (near_indexed[k] == NEAR_DEREF) {
            far_decomp_kind[k] = FAR_NEAR_DEREF;
            far_decomp_base[k] = TMP(Tmp0 + k);
        }

    /* far_decomp_all: every use of the add's result is a far access with
     * it as the address (then the add need not be emitted at all). */
    for (b = fn->start; b; b = b->link) {
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (i->op != Oadd || i->cls != Kl)
                continue;
            aidx = far_addr_idx(i->to);
            if (aidx < 0 || far_decomp_kind[aidx] == FAR_NONE
                || far_decomp_kind[aidx] == FAR_NEAR_DEREF)
                continue;   /* NEAR_DEREF reads the temp: the add stays */
            if (temp_is_retval[aidx] || temp_use_count[aidx] == 0)
                continue;
            {
                Blk *b2; Ins *i2; int n = 0;
                for (b2 = fn->start; b2; b2 = b2->link)
                    for (i2 = b2->ins; i2 < &b2->ins[b2->nins]; i2++)
                        if (is_far_access_of(i2, i->to))
                            n++;
                if (n == temp_use_count[aidx])
                    far_decomp_all[aidx] = 1;
            }
        }
    }
}

static int
far_decomp_of(Ref r)
{
    int idx = far_addr_idx(r);
    if (idx < 0)
        return FAR_NONE;
    return far_decomp_kind[idx];
}

/* Comparison+branch fusion state:
 * When a comparison instruction's result is used only by the block's jnz,
 * we skip boolean materialization (0/1) and emit a direct compare+branch.
 */
static int fused_cmp;       /* 1 if a fused comparison is pending */
static int fused_nz32;      /* 1 if a `cnel x, 0` is folded into the jnz (fused_cmp_r0 = x) */
static int fused_cmp_op;    /* the comparison opcode */
static Ref fused_cmp_r0;    /* first operand */
static Ref fused_cmp_r1;    /* second operand */

/* Lot A (2026-11-30): what A and the flags hold, kept where four rules
 * forgot it.
 *   (i)   `and x, K` whose only use is the block's jnz is emitted by
 *         emitjmp as `lda x / bit.w #K / beq|bne`: an immediate `bit` sets
 *         Z as `and` does and writes nothing else, so A still holds x on
 *         both ways out and peephole_xflow drops their reloads of it
 *         (QBE_NO_AND_BIT=1);
 *   (ii)  peephole_xflow keeps the slot A equals across `sep` / `rep` of
 *         the widths alone (QBE_NO_XFLOW_WIDTH=1);
 *   (iii) pp_nz_dead_after follows an unconditional `jmp @L` to L and
 *         walks over a `sep` / `rep` that leaves N and Z alone
 *         (QBE_NO_NZ_FOLLOW=1).
 * QBE_LOTA_COUNT=1 turns the four off and prints, on stderr, one line a
 * candidate (`lotA <rule> <function>`): what each would take, the code
 * unchanged. QBE_LOTA_FAULT=i|ii|iii|iv are the provoked faults: (i) fused
 * even when the and's result has another use, (ii) an 8-bit `lda` not
 * forgetting A, (iii) a conditional branch walked over as if it read no
 * flag, (iv) a branch to `+` bound past the `+<tab>` line it names.
 *   (iv)  peephole_xflow reads an instruction on a `+` line (`+<tab>lda.w
 *         #1`, a 0 / 1 made by a compare) as the label and the instruction
 *         it is, instead of leaving the whole function alone
 *         (QBE_NO_XFLOW_PLUS=1). Added during the lot: the count of step 1
 *         had assumed xflow ran on the bench's functions, and it did not. */
static int fused_bit;           /* 1 if an `and x, K` is folded into the jnz */
static Ref fused_bit_r;         /* x */
static unsigned fused_bit_k;    /* K, 16 bits */

static int
lota_env(const char *name, int *cache)
{
    if (*cache < 0)
        *cache = getenv(name) != 0;
    return *cache;
}

static int lota_count_c = -1, lota_no_i_c = -1, lota_no_ii_c = -1, lota_no_iii_c = -1;

static int lota_count(void) { return lota_env("QBE_LOTA_COUNT", &lota_count_c); }

static int
lota_fault(const char *rule)
{
    const char *f = getenv("QBE_LOTA_FAULT");
    return f && strcmp(f, rule) == 0;
}

/* the rule is on: its switch is not set, and the count mode is not asked */
static int lota_on_i(void) { return !lota_env("QBE_NO_AND_BIT", &lota_no_i_c) && !lota_count(); }
static int lota_on_ii(void) { return !lota_env("QBE_NO_XFLOW_WIDTH", &lota_no_ii_c) && !lota_count(); }
static int lota_on_iii(void) { return !lota_env("QBE_NO_NZ_FOLLOW", &lota_no_iii_c) && !lota_count(); }
static int lota_no_iv_c = -1;
static int lota_on_iv(void) { return !lota_env("QBE_NO_XFLOW_PLUS", &lota_no_iv_c) && !lota_count(); }

/* Tail call optimization state (per block) */
static Ins *tail_call_ins;        /* Pointer to the tail-call Ocall, or NULL */
static Ins *tail_call_first_arg;  /* Pointer to first Oarg of the tail call */
static int tail_call_nargs;       /* Number of args for the tail call */
static int tail_call_arg_idx;     /* Current arg index during emission */
static int caller_param_bytes;    /* Our function's total parameter bytes */
static int tail_call_all_args_same_pos;  /* 1 if all args are already at correct positions */

/* Pre-pass: count how many times each temp is used as an operand */
static void
count_temp_uses(Fn *fn)
{
    Blk *b;
    Ins *i;
    Phi *p;
    int a, n, idx;

    memset(temp_use_count, 0, sizeof(temp_use_count));
    memset(temp_is_retval, 0, sizeof(temp_is_retval));
    for (b = fn->start; b; b = b->link) {
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            for (a = 0; a < 2; a++) {
                if (rtype(i->arg[a]) == RTmp && i->arg[a].val >= Tmp0) {
                    idx = i->arg[a].val - Tmp0;
                    if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
                        temp_use_count[idx]++;
                }
            }
        }
        if (isret(b->jmp.type) && rtype(b->jmp.arg) == RTmp && b->jmp.arg.val >= Tmp0) {
            idx = b->jmp.arg.val - Tmp0;
            if (idx >= 0 && idx < MAX_ALIAS_TEMPS) {
                temp_use_count[idx]++;
                temp_is_retval[idx] = 1;
            }
        }
        for (p = b->phi; p; p = p->link)
            for (n = 0; n < (int)p->narg; n++)
                if (rtype(p->arg[n]) == RTmp && p->arg[n].val >= Tmp0) {
                    idx = p->arg[n].val - Tmp0;
                    if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
                        temp_use_count[idx]++;
                }
    }
}

/* Pre-pass: mark Kl temps whose high half is statically zero.
 *
 * Currently the only origin tracked is Oextuw (zero-extend word to long) —
 * that's the dominant pattern cproc emits for array indexing (`arr[i]`
 * lowers to `i =l extuw <i_kw>; offset =l mul i, sizeof(elem); ...`).
 *
 * The Oshl Kl handler reads this flag to emit a narrower codegen when
 * shifting a high-zero source by 1: instead of the cross-half asl+rol
 * bit-by-bit pattern (~36 cycles), we emit "asl <low>; lda #0; rol a"
 * (~18 cycles) — the high half just receives the carry-out from the low
 * shift, which is exactly what was discarded in the full Kl form too
 * (since the eventual deref via `lda.l \$0000,x` only uses the low 16
 * of the address anyway, in the typical bank-0 array case).
 *
 * No propagation through Ocopy / Ophi for the MVP — the pattern of
 * interest (Oextuw immediately consumed by Omul Kl pow2) doesn't pass
 * through copies. */
static void
mark_high_zero(Fn *fn)
{
    Blk *b;
    Ins *i;
    int idx;

    /* B2: `bits[idx]` = a proven upper bound (in bits) on the temp's
     * value, 0 = unknown. A zero-extension gives 8 (extub) or 16
     * (extuh/extuw); `shl`/`mul pow2` by cnt keeps the high half zero
     * while bits + cnt <= 16 — this is what makes `far_u16arr[u8 k]`
     * (index k*2) decomposable into a [tcc__r9],y walk. Instructions are
     * visited in order; cproc emits the ext before the scale. */
    static unsigned char bits[MAX_ALIAS_TEMPS];
    memset(temp_high_zero, 0, sizeof(temp_high_zero));
    memset(bits, 0, sizeof(bits));
    for (b = fn->start; b; b = b->link) {
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            int nb = 0;
            if (i->cls != Kl) continue;
            if (rtype(i->to) != RTmp || i->to.val < Tmp0) continue;
            idx = i->to.val - Tmp0;
            if (idx < 0 || idx >= MAX_ALIAS_TEMPS) continue;
            /* any zero-extension into Kl — cproc widens a u8/u16 index
             * with extub/extuh, not only extuw */
            if (i->op == Oextub || i->op == Oloadub)
                nb = 8;         /* a zero-extending byte load into Kl too:
                                 * QBE folds `loadub` + `extub` into it */
            else if (i->op == Oextuh || i->op == Oextuw || i->op == Oloaduh)
                nb = 16;
            else if ((i->op == Oshl || i->op == Omul)
                     && rtype(i->arg[0]) == RTmp && i->arg[0].val >= Tmp0
                     && i->arg[0].val - Tmp0 < MAX_ALIAS_TEMPS
                     && bits[i->arg[0].val - Tmp0] > 0
                     && rtype(i->arg[1]) == RCon
                     && fn->con[i->arg[1].val].type == CBits) {
                int64_t v = fn->con[i->arg[1].val].bits.i;
                int cnt = -1;
                if (i->op == Oshl && v >= 0 && v < 16)
                    cnt = (int)v;
                else if (i->op == Omul && v > 0 && v < 65536
                         && (v & (v - 1)) == 0) {
                    cnt = 0;
                    while ((1 << cnt) < v) cnt++;
                } else if (i->op == Omul && v > 0 && v < 65536) {
                    /* Any constant (2026-09-26): x < 2^b and v < 2^len
                     * give x*v < 2^(b+len). Lets `board[row][col]` with a
                     * byte row keep a zero high half, so the multiply by
                     * the row size inlines instead of calling tcc_mul32. */
                    cnt = 0;
                    while ((1LL << cnt) <= v) cnt++;
                }
                if (cnt >= 0 && bits[i->arg[0].val - Tmp0] + cnt <= 16)
                    nb = bits[i->arg[0].val - Tmp0] + cnt;
            }
            if (nb > 0) {
                bits[idx] = (unsigned char)nb;
                temp_high_zero[idx] = 1;
            }
        }
    }
}

/* Test whether a Ref's high half (when read in Kl context) is statically
 * known to be zero. Three sources qualify:
 *   1. RCon with high 16 bits == 0.
 *   2. RTmp whose underlying QBE class is Kw — by convention a Kw temp
 *      used as a Kl operand is zero-extended. Covers the dominant case
 *      cproc emits for `arr[i]`: `%.7 =w extuh %.6 ; %.8 =l mul %.7, 2`.
 *   3. RTmp marked by mark_high_zero (Kl temp defined by Oextuw).
 * Used by Oshl Kl / Omul Kl shortcuts. */
static int
ref_is_high_zero(Ref r, Fn *fn)
{
    int idx;
    if (rtype(r) == RCon) {
        Con *c = &fn->con[r.val];
        if (c->type == CBits)
            return ((c->bits.i >> 16) & 0xFFFF) == 0;
        return 0;
    }
    if (rtype(r) != RTmp || r.val < Tmp0)
        return 0;
    /* Kw class → high half is zero by Kl-widening convention. */
    if (fn->tmp[r.val].cls == Kw)
        return 1;
    idx = r.val - Tmp0;
    if (idx < 0 || idx >= MAX_ALIAS_TEMPS)
        return 0;
    return temp_high_zero[idx];
}

/* Test whether `ref` is a temp marked addr_only — i.e. its defining op
 * (typically Oadd Kl for a + offset) can skip the high-half computation
 * because every consumer is a bank-discarding load/store. */
static int
ref_to_is_addr_only(Ref r)
{
    int idx;
    if (rtype(r) != RTmp || r.val < Tmp0)
        return 0;
    idx = r.val - Tmp0;
    if (idx < 0 || idx >= MAX_ALIAS_TEMPS)
        return 0;
    return temp_addr_only[idx];
}

/* Pre-pass: mark Kl temps whose every use is the address operand of a
 * bank-discarding load/store opcode. In that case, the temp's high half
 * (bank byte, in post-A6+A7 Kl pointer storage) never reaches a consumer
 * that uses it — current load/store codegen hardcodes `lda.l $0000,x` /
 * `sta.l $0000,x` and ignores the bank byte of the address — so we can
 * skip computing it at the def site.
 *
 * Bank-discarding opcodes (per emit.c codegen as of 2026-05-18):
 *   - Oload{sb, ub, sh, uh}   always (16-bit result, address from temp
 *     uses `emitload; tax; lda.l \$0000,x`)
 *   - Oload{sw, uw}, Oload    when cls != Kl (the 16-bit-result variant
 *     on w65816; the Kl variant DOES use the bank byte for the second
 *     half of the 32-bit load and is excluded)
 *   - Ostore{b, h, w}         always (16-bit value, `sta.l \$0000,x`)
 *   - Ostorel                 always (32-bit value; the high half also
 *     uses `sta.l \$0002,x` with bank \$00 hardcoded)
 *
 * NOT included:
 *   - Phi args, ret arg, jnz arg, call args — these may consume the full
 *     Kl value including the bank byte.
 *   - Oadd/Osub Kl operands — these read both halves to compute the
 *     result; only addr_only's *result* skips its high half, not its
 *     operands' high halves. */
/* An op `i` whose dest is high_dead also has its operands' high halves
 * dead — for the binary ops that compute high = high(a) op high(b) + carry,
 * and the unary ops that compute high = f(high(a)). When the dest's high
 * is skipped, neither operand's high is needed. */
static int
is_high_dead_propagating(int op)
{
    switch (op) {
    case Oadd: case Osub:
    case Oand: case Oor:  case Oxor:
    case Oneg: case Ocopy:
        return 1;
    default:
        return 0;
    }
}

/* A 32-bit multiply by a constant power of two above 1 is a left shift:
 * when its result's high half is dead, the emitter computes the low half
 * from the operand's low half alone (Omul, the skip_high path), so the
 * operand's high half is dead too. `tab[i]` with a u16 i: the index is
 * widened to 32 bits, multiplied by the element size and used as a 16-bit
 * X; the widening's `lda #0 / sta hi` was written for nobody (point 4 of
 * .claude/notes/chantiers/loop_carried_u32.md, 2026-10-25). */
static int
is_pow2_mul(Ins *i, Fn *fn)
{
    int64_t v;

    if (i->op != Omul || i->cls != Kl || rtype(i->arg[1]) != RCon
        || fn->con[i->arg[1].val].type != CBits || getenv("QBE_NO_MUL_HIGH_DEAD"))
        return 0;
    v = fn->con[i->arg[1].val].bits.i;
    return v > 1 && v < (1LL << 31) && (v & (v - 1)) == 0;
}

static void
mark_addr_only_kl(Fn *fn)
{
    Blk *b;
    Ins *i;
    Phi *p;
    int idx, a, n, t;
    /* Per-temp use classification:
     *   addr_use[]  : count of direct bank-discarding load/store uses
     *   block_use[] : count of uses that DEFINITELY read the high half
     *                 (phi, ret, jnz, call args, Ostore* arg[0] value,
     *                  Oadd-on-non-addr-only-dest, etc.)
     *   prop_use[]  : count of uses that propagate (operand of a high-
     *                 dead-propagating op, e.g. Oadd Kl). These are
     *                 only "high-dead" if the propagating op's dest is
     *                 itself marked addr_only.
     *   prop_to_addr_only[] : count of prop uses where the dest IS
     *                 currently marked addr_only. Recomputed every
     *                 iteration of the fixed-point loop.
     *
     * A temp is addr_only iff: block_use == 0 AND prop_to_addr_only ==
     * prop_use AND (addr_use > 0 OR prop_use > 0). */
    static int addr_use[MAX_ALIAS_TEMPS];
    static int block_use[MAX_ALIAS_TEMPS];
    static int prop_use[MAX_ALIAS_TEMPS];
    static int prop_to_addr_only[MAX_ALIAS_TEMPS];

    memset(temp_addr_only, 0, sizeof(temp_addr_only));
    memset(addr_use, 0, sizeof(addr_use));
    memset(block_use, 0, sizeof(block_use));
    memset(prop_use, 0, sizeof(prop_use));

    /* Classify every operand use. */
    for (b = fn->start; b; b = b->link) {
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            for (a = 0; a < 2; a++) {
                Ref r = i->arg[a];
                if (rtype(r) != RTmp || r.val < Tmp0) continue;
                idx = r.val - Tmp0;
                if (idx < 0 || idx >= MAX_ALIAS_TEMPS) continue;

                /* Direct address use OR auto-high-dead consumer (Oextuw /
                 * Oextsw reads only the operand's low half — so the
                 * operand's high half is unconditionally dead at this site,
                 * independent of the consumer's own status). */
                int is_addr_use = 0;
                /* B2: a Kl add folded into its far accesses (far_decomp_all)
                 * is never emitted: its INDEX operand's high half is dead
                 * (X/Y are 16-bit), its BASE operand's high half is the
                 * bank byte staged in tcc__r9 — a blocking use. */
                if (i->op == Oadd && i->cls == Kl) {
                    int didx = far_addr_idx(i->to);
                    if (didx >= 0 && far_decomp_all[didx]) {
                        if (req(r, far_decomp_idx[didx]))
                            addr_use[idx]++;
                        else
                            block_use[idx]++;
                        continue;
                    }
                }
                if (a == 0) {
                    switch (i->op) {
                    case Oloadsb: case Oloadub:
                    case Oloadsh: case Oloaduh:
                        /* #121 / B2: a far-tainted load READS the
                         * address's bank byte ([tcc__r9] deref) — the
                         * high half is live, not discardable. */
                        if ((i->volat & 6) == 0)   /* near-indexed: X only */
                            is_addr_use = 1;
                        break;
                    case Oloadsw: case Oloaduw: case Oload:
                        if (i->cls != Kl && (i->volat & 6) == 0)
                            is_addr_use = 1;
                        break;
                    case Oextuw: case Oextsw:
                        /* high half of operand is never read */
                        is_addr_use = 1; break;
                    default: break;
                    }
                } else {
                    switch (i->op) {
                    case Ostoreb: case Ostoreh: case Ostorew:
                    case Ostorel:
                        /* B2: a far store goes through [tcc__r9] and
                         * needs the bank byte — a blocking use. */
                        if ((i->volat & 6) == 0)
                            is_addr_use = 1;
                        break;
                    default: break;
                    }
                }
                if (is_addr_use) {
                    addr_use[idx]++;
                    continue;
                }

                /* Propagating use? Op is one of the high-dead-propagating
                 * binary/unary ops AND the op produces Kl. */
                if (i->cls == Kl && (is_high_dead_propagating(i->op)
                                     || (a == 0 && is_pow2_mul(i, fn)))) {
                    prop_use[idx]++;
                    continue;
                }

                /* Otherwise: this use definitely reads the high half. */
                block_use[idx]++;
            }
        }
        /* Ret/jnz/phi args are blocking uses. */
        if (isret(b->jmp.type) && rtype(b->jmp.arg) == RTmp
            && b->jmp.arg.val >= Tmp0) {
            idx = b->jmp.arg.val - Tmp0;
            if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
                block_use[idx]++;
        }
        if (b->jmp.type == Jjnz && rtype(b->jmp.arg) == RTmp
            && b->jmp.arg.val >= Tmp0) {
            idx = b->jmp.arg.val - Tmp0;
            if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
                block_use[idx]++;
        }
        for (p = b->phi; p; p = p->link)
            for (n = 0; n < (int)p->narg; n++)
                if (rtype(p->arg[n]) == RTmp && p->arg[n].val >= Tmp0) {
                    idx = p->arg[n].val - Tmp0;
                    if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
                        block_use[idx]++;
                }
    }

    /* Fixed-point iteration: a temp qualifies once all its prop_uses
     * are to addr_only-tagged dest temps. Each iteration may unlock
     * more temps which in turn unlock more — typical chain depth in
     * cproc IR is 3-4 (mul → extuw → add → loadw). */
    int changed = 1;
    while (changed) {
        changed = 0;
        memset(prop_to_addr_only, 0, sizeof(prop_to_addr_only));

        for (b = fn->start; b; b = b->link) {
            for (i = b->ins; i < &b->ins[b->nins]; i++) {
                if (i->cls != Kl) continue;
                if (!is_high_dead_propagating(i->op) && !is_pow2_mul(i, fn)) continue;
                if (rtype(i->to) != RTmp || i->to.val < Tmp0) continue;
                int dst_idx = i->to.val - Tmp0;
                if (dst_idx < 0 || dst_idx >= MAX_ALIAS_TEMPS) continue;
                if (!temp_addr_only[dst_idx]) continue;
                /* A Kl add folded into its accesses was classified above
                 * operand by operand (index: address use, base: blocking)
                 * and added nothing to prop_use: it must add nothing
                 * here either. Since S4 its result can be addr_only (a
                 * near-indexed access does not read the bank), and
                 * counting it made an index that another 32-bit
                 * operation also reads lose its high half — the
                 * high-half invariant stopped the build (difftest_stmt
                 * seed 44157, 2026-10-08). */
                if (i->op == Oadd && far_decomp_all[dst_idx]) continue;
                /* dst is addr_only — its prop operands count toward
                 * prop_to_addr_only of their own indices. */
                for (a = 0; a < 2; a++) {
                    Ref r = i->arg[a];
                    if (rtype(r) != RTmp || r.val < Tmp0) continue;
                    int op_idx = r.val - Tmp0;
                    if (op_idx < 0 || op_idx >= MAX_ALIAS_TEMPS) continue;
                    prop_to_addr_only[op_idx]++;
                }
            }
        }

        /* New temps qualify? */
        for (t = Tmp0; t < fn->ntmp; t++) {
            idx = t - Tmp0;
            if (idx < 0 || idx >= MAX_ALIAS_TEMPS) continue;
            if (fn->tmp[t].cls != Kl) continue;
            if (temp_addr_only[idx]) continue;
            if (block_use[idx]) continue;
            if (addr_use[idx] == 0 && prop_use[idx] == 0) continue;
            /* Every prop_use must be to an addr_only dest. */
            if (prop_to_addr_only[idx] != prop_use[idx]) continue;
            temp_addr_only[idx] = 1;
            changed = 1;
        }
    }
}

/* Pre-scan: build alias table from param loads, storew into allocs, and copy chains */
static void
build_alias_table(Fn *fn)
{
    Blk *b;
    Ins *i;
    Ref r0, r1;
    int idx, src_idx, dst_idx;
    int alloc_store_count[MAX_ALIAS_TEMPS];  /* how many stores target each alloc */

    memset(temp_alias, 0, sizeof(temp_alias));
    memset(alloc_param, 0, sizeof(alloc_param));
    if (!alias_opt)
        return;

    /* First: count stores to each alloc slot.
     * Only allocs with EXACTLY 1 store are pure param shadows.
     * If a param is modified (e.g., count-- in a loop), the alloc
     * receives 2+ stores and must NOT be optimized away. */
    memset(alloc_store_count, 0, sizeof(alloc_store_count));
    for (b = fn->start; b; b = b->link)
        for (i = b->ins; i < &b->ins[b->nins]; i++)
            if (i->op == Ostorew || i->op == Ostoreh || i->op == Ostoreb
                || i->op == Ostorel) {
                r1 = i->arg[1];
                if (rtype(r1) == RTmp && r1.val >= Tmp0) {
                    dst_idx = r1.val - Tmp0;
                    if (dst_idx >= 0 && dst_idx < MAX_ALIAS_TEMPS
                        && w65816_alloc_size[dst_idx] > 0)
                        alloc_store_count[dst_idx]++;
                }
            }

    /* A param shadow is read back through the alias, never from its slot,
     * so its one store is not emitted. That only holds while EVERY use of
     * the alloc is that store's address or the address of a load the alias
     * rule below covers. Any other use — its address stored, added to,
     * passed, a `loadsh` / `loadub`, a phi or a jump argument — reads or
     * writes the slot itself: count it as a second store. (Added
     * 2026-10-08 while chasing a parameter read back as 0; that one turned
     * out to be the table limit, see MAX_ALLOC_TEMPS, but a parameter whose
     * address is taken must not depend on which other rule saves it.) */
    for (b = fn->start; b; b = b->link) {
        Phi *p;
        int a, n;
        for (i = b->ins; i < &b->ins[b->nins]; i++)
            for (a = 0; a < 2; a++) {
                Ref r = i->arg[a];
                if (rtype(r) != RTmp || r.val < Tmp0)
                    continue;
                idx = r.val - Tmp0;
                if (idx < 0 || idx >= MAX_ALIAS_TEMPS || w65816_alloc_size[idx] <= 0)
                    continue;
                if (a == 1 && (i->op == Ostorew || i->op == Ostoreh
                               || i->op == Ostoreb || i->op == Ostorel))
                    continue;
                /* a load widened into Kl (`=l loadsw`, what the optimizer
                 * makes of a load and its extension) reads the slot too */
                if (a == 0 && i->cls == Kw
                    && (i->op == Oloadsw || i->op == Oloaduw || i->op == Oload))
                    continue;
                alloc_store_count[idx] += 2;
            }
        for (p = b->phi; p; p = p->link)
            for (n = 0; n < (int)p->narg; n++)
                if (rtype(p->arg[n]) == RTmp && p->arg[n].val >= Tmp0) {
                    idx = p->arg[n].val - Tmp0;
                    if (idx >= 0 && idx < MAX_ALIAS_TEMPS && w65816_alloc_size[idx] > 0)
                        alloc_store_count[idx] += 2;
                }
        if (rtype(b->jmp.arg) == RTmp && b->jmp.arg.val >= Tmp0) {
            idx = b->jmp.arg.val - Tmp0;
            if (idx >= 0 && idx < MAX_ALIAS_TEMPS && w65816_alloc_size[idx] > 0)
                alloc_store_count[idx] += 2;
        }
    }

    for (b = fn->start; b; b = b->link) {
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            r0 = i->arg[0];
            r1 = i->arg[1];

            /* Oloadsw from negative slot (param) → alias result temp */
            if ((i->op == Oloadsw || i->op == Oloaduw || i->op == Oload)
                && rtype(r0) == RSlot && rsval(r0) < 0
                && rtype(i->to) == RTmp && i->to.val >= Tmp0) {
                idx = i->to.val - Tmp0;
                if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
                    temp_alias[idx] = rsval(r0);
            }
            /* storew <val>, <alloc_temp> — if val is param-aliased AND
             * alloc receives exactly 1 store, mark as param shadow */
            else if ((i->op == Ostorew || i->op == Ostoreh)
                && rtype(r0) == RTmp && r0.val >= Tmp0
                && rtype(r1) == RTmp && r1.val >= Tmp0) {
                src_idx = r0.val - Tmp0;
                dst_idx = r1.val - Tmp0;
                if (src_idx >= 0 && src_idx < MAX_ALIAS_TEMPS && temp_alias[src_idx] != 0
                    && dst_idx >= 0 && dst_idx < MAX_ALIAS_TEMPS
                    && w65816_alloc_size[dst_idx] > 0
                    && alloc_store_count[dst_idx] == 1) {
                    alloc_param[dst_idx] = temp_alias[src_idx];
                }
            }
            /* loadw <alloc_temp> — if alloc holds param, alias result */
            else if ((i->op == Oloadsw || i->op == Oloaduw || i->op == Oload)
                && rtype(r0) == RTmp && r0.val >= Tmp0
                && rtype(i->to) == RTmp && i->to.val >= Tmp0) {
                src_idx = r0.val - Tmp0;
                if (src_idx >= 0 && src_idx < MAX_ALIAS_TEMPS
                    && alloc_param[src_idx] != 0) {
                    idx = i->to.val - Tmp0;
                    if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
                        temp_alias[idx] = alloc_param[src_idx];
                }
            }
            /* Ocopy: propagate alias through copy chains */
            else if (i->op == Ocopy
                && rtype(r0) == RTmp && r0.val >= Tmp0
                && rtype(i->to) == RTmp && i->to.val >= Tmp0) {
                src_idx = r0.val - Tmp0;
                dst_idx = i->to.val - Tmp0;
                if (src_idx >= 0 && src_idx < MAX_ALIAS_TEMPS && temp_alias[src_idx] != 0
                    && dst_idx >= 0 && dst_idx < MAX_ALIAS_TEMPS)
                    temp_alias[dst_idx] = temp_alias[src_idx];
            }
            /* Oextuh/etc: propagate alias through no-op extensions.
             * NOTE: Oextub/Oextsb are NOT included — they perform real work
             * (AND #$00FF / sign-extend) and break the alias chain. */
            else if ((i->op == Oextuh || i->op == Oextsh
                      || i->op == Oextuw || i->op == Oextsw)
                && rtype(r0) == RTmp && r0.val >= Tmp0
                && rtype(i->to) == RTmp && i->to.val >= Tmp0) {
                src_idx = r0.val - Tmp0;
                dst_idx = i->to.val - Tmp0;
                if (src_idx >= 0 && src_idx < MAX_ALIAS_TEMPS && temp_alias[src_idx] != 0
                    && dst_idx >= 0 && dst_idx < MAX_ALIAS_TEMPS)
                    temp_alias[dst_idx] = temp_alias[src_idx];
            }
        }
    }
    if (getenv("QBE_DBG_ALIAS"))
        for (idx = 0; idx < MAX_ALIAS_TEMPS && Tmp0 + idx < fn->ntmp; idx++)
            if (w65816_alloc_size[idx] > 0)
                fprintf(stderr, "ALIAS %s: alloc %%%s uses=%d param=%d\n", fn->name,
                        fn->tmp[Tmp0 + idx].name, alloc_store_count[idx], alloc_param[idx]);
}

/* Check if instruction is a no-op (emits no real code) given current alias/param state.
 * Used by mark_dead_stores to skip over instructions that don't touch A. */
static int
is_nop_instruction(Ins *i)
{
    int idx;

    /* CRITICAL INVARIANT: every rule below must mirror its emission-side
     * skip condition EXACTLY (same op, same leaf_opt gate, same cls
     * restriction). An instruction the emitter actually emits clobbers A
     * and retags the A-cache; treating it as a nop lets mark_dead_stores
     * Case 2 elide the spill of a value whose slot the real consumer then
     * reads back — uninitialised. Caught 2026-07-19 (audio v2 chantier):
     * `extuw` producing Kl (a far-store pointer) is REAL code (the Kl
     * skip requires cls != Kl at emission) but was nop-listed here, so
     * the preceding loadw's spill was dropped and audioGetSampleInfo
     * stored garbage. When in doubt return 0 — a missed nop only costs
     * one redundant sta, a wrong nop miscompiles. */

    /* Alloc: the emission-side skip is `framesize == 0`, decided AFTER
     * this analysis runs (the frameless pass). Conservative: never a
     * nop. Allocs live in the entry-block prologue, so Case 2 patterns
     * (def immediately followed by consumer) span them essentially
     * never — measured zero corpus churn when this rule was dropped. */
    if (i->op == Oalloc4 || i->op == Oalloc8 || i->op == Oalloc16)
        return 0;

    /* Copy with aliased source → skipped at emission under leaf_opt. */
    if (alias_opt && i->op == Ocopy
        && rtype(i->arg[0]) == RTmp && i->arg[0].val >= Tmp0) {
        idx = i->arg[0].val - Tmp0;
        if (idx >= 0 && idx < MAX_ALIAS_TEMPS && temp_alias[idx] != 0)
            return 1;
    }

    /* Store into param-shadow alloc → skipped at emission under leaf_opt. */
    if (alias_opt && (i->op == Ostorew || i->op == Ostoreh)
        && rtype(i->arg[1]) == RTmp && i->arg[1].val >= Tmp0) {
        idx = i->arg[1].val - Tmp0;
        if (idx >= 0 && idx < MAX_ALIAS_TEMPS && alloc_param[idx] != 0)
            return 1;
    }

    /* Load from param slot or param-shadow alloc → aliased, skipped at
     * emission under leaf_opt. The Kl pair-load path (Oload with
     * cls == Kl) runs BEFORE the alias skips at emission and always
     * emits — exclude it. */
    if (alias_opt && (i->op == Oloadsw || i->op == Oloaduw
                     || (i->op == Oload && i->cls != Kl))) {
        if (rtype(i->arg[0]) == RSlot && rsval(i->arg[0]) < 0)
            return 1;
        if (rtype(i->arg[0]) == RTmp && i->arg[0].val >= Tmp0) {
            idx = i->arg[0].val - Tmp0;
            if (idx >= 0 && idx < MAX_ALIAS_TEMPS && alloc_param[idx] != 0)
                return 1;
        }
    }

    /* No-op extensions with aliased source → skipped at emission under
     * leaf_opt AND ONLY for non-Kl results (a Kl ext materialises the
     * low half + zero/sign high — real code). Oextub/Oextsb excluded —
     * they emit real code (AND/sign-extend) in every class. */
    if (alias_opt && i->cls != Kl
        && (i->op == Oextuh || i->op == Oextsh
            || i->op == Oextsw || i->op == Oextuw)
        && rtype(i->arg[0]) == RTmp && i->arg[0].val >= Tmp0) {
        idx = i->arg[0].val - Tmp0;
        if (idx >= 0 && idx < MAX_ALIAS_TEMPS && temp_alias[idx] != 0)
            return 1;
    }

    return 0;
}

/* Forward declarations for the byte-pair store fusion below (the
 * definitions live further down with the emission machinery). */
static void emitload(Ref r, Fn *fn);
static void emitstore(Ref r, Fn *fn);
static void emit_rep20(void);
static void emit_sep20(void);
static int getallocslot(Ref r, Fn *fn);
static int isvreg(Ref r);
static int far_store_via_ptr(Ins *i, Fn *fn);

/* Emit `sta` to a constant address (symbol or literal), 8-bit A assumed.
 * Shared by the byte-pair store fusion and mirrored on Ostoreb's forms. */
static void
emit_sta_conaddr(Fn *fn, Ref r, int far)
{
    Con *c = &fn->con[r.val];
    if (c->type == CAddr) {
        fprintf(outf, "\tsta.%c %s", far ? 'l' : 'w',
                stripsym(str(c->sym.id)));
        if (c->bits.i)
            fprintf(outf, "+%d", (int)c->bits.i);
        fprintf(outf, "\n");
    } else {
        fprintf(outf, "\tsta.l $%06lX\n", (unsigned long)c->bits.i);
    }
}

/* Lot E1 (2026-11-14): a pointer stepped on its low 16 bits.
 *
 * A data object this unit DEFINES is in a section of its own that the
 * linker never lets cross a bank (`.far.N` BANK $7E SLOT 2, `.bss.N` /
 * `.data.N` BANK 0 SLOT 1, `.rodata.N` in one ROM bank; wlalink refuses an
 * object that does not fit). A pointer computed from such an object alone,
 * by C's pointer arithmetic, points into it wherever C allows a dereference
 * — and so into its bank. Its value can therefore be kept as (the address
 * modulo 2^16, the root's bank): an `add` / `sub` of an integer computes the
 * low word only and the bank word is the operand's (nothing at all when the
 * two share a slot, as a loop's walked pointer and its step do).
 *
 * The one value this gets wrong is a pointer that leaves the bank: past the
 * end of an object that ends at $xx:FFFF (one past the end is valid C, and
 * an object can end there: measured, `$7E:FFF0-$FFFF`), or out of the object
 * (undefined). Dereferencing either is undefined; comparing, storing,
 * passing or converting the first is not. So a member is used ONLY as the
 * address of a load or a store, or as the pointer operand of another
 * member's definition, and the set is the greatest fixed point of:
 *
 *   root    $sym or $sym+k, sym a data object defined in this unit
 *           (datdef_has; an extern may be assembly's, across a bank)
 *   member  a Kl temp defined by copy or phi of members and roots, or by
 *           add / sub of exactly one member or root (sub: the first) and an
 *           integer (a constant, a 16-bit temp, an extension, a load of a
 *           byte or a half, a product or shift of one by a constant)
 *   uses    every use of a member is an access's address or the pointer
 *           operand of a member's definition (a compare, a call argument,
 *           a stored pointer, a return, a truncation: removed)
 *
 * Refused, therefore: a pointer from a parameter, a call, memory, an
 * extern object or a function; a pointer compared, tested, stored, passed or
 * returned. QBE_NO_FARPTR_DP=1 turns the step and the text rule
 * (peephole_dp_ptr) off; QBE_FARPTR_TRACE=1 names the members;
 * QBE_FARPTR_FAULT=1 accepts any symbol as a root, =2 skips the use rule
 * (the provoked faults: fixture farptr_dp must fail under each); =3 and =4
 * blind the text rule (tcc__r9 live after the line; the pointer's slot
 * written on it), which the differential tests must see. */
static unsigned char fp_mem[MAX_ALLOC_TEMPS];
static Ins **fp_def;
static int fp_ndef;

static int
fp_off(void)
{
    static int off = -1;

    if (off < 0)
        off = getenv("QBE_NO_FARPTR_DP") != 0;
    return off;
}

static int
fp_fault(void)
{
    static int f = -1;

    if (f < 0)
        f = getenv("QBE_FARPTR_FAULT") ? atoi(getenv("QBE_FARPTR_FAULT")) : 0;
    return f;
}

/* QBE_FARPTR_ASSERT=1: the text rule keeps every staging and checks, before
 * each access it rewrote, that the slot still holds the three bytes staged
 * (`stp` otherwise): the claim "nothing on the line moved the pointer"
 * checked on every access a program executes, not by the rule's reading. */
static int
fp_assert(void)
{
    static int a = -1;

    if (a < 0)
        a = getenv("QBE_FARPTR_ASSERT") != 0;
    return a;
}

static int
fp_is_mem(Ref r)
{
    return rtype(r) == RTmp && r.val >= Tmp0 && r.val - Tmp0 < MAX_ALLOC_TEMPS
        && fp_mem[r.val - Tmp0];
}

static int
fp_root(Fn *fn, Ref r)
{
    Con *c;

    if (rtype(r) != RCon)
        return 0;
    c = &fn->con[r.val];
    if (c->type != CAddr || c->sym.type != SGlo)
        return 0;
    return fp_fault() == 1 || datdef_has(c->sym.id);
}

static int
fp_int(Fn *fn, Ref r, int depth)
{
    Ins *d;

    if (rtype(r) == RCon)
        return fn->con[r.val].type == CBits;
    if (rtype(r) != RTmp || r.val < Tmp0 || depth > 4)
        return 0;
    if (fp_is_mem(r))
        return 0;
    if (fn->tmp[r.val].cls == Kw)
        return 1;
    if (fn->tmp[r.val].cls != Kl || (int)r.val >= fp_ndef || !(d = fp_def[r.val]))
        return 0;
    switch (d->op) {
    case Oextsb: case Oextub: case Oextsh: case Oextuh: case Oextsw: case Oextuw:
    case Oloadsb: case Oloadub: case Oloadsh: case Oloaduh:
        return 1;
    case Omul: case Oshl:
        return (rtype(d->arg[1]) == RCon && fn->con[d->arg[1].val].type == CBits
                && fp_int(fn, d->arg[0], depth + 1))
            || (d->op == Omul && rtype(d->arg[0]) == RCon
                && fn->con[d->arg[0].val].type == CBits
                && fp_int(fn, d->arg[1], depth + 1));
    default:
        return 0;
    }
}

static int
fp_ptr(Fn *fn, Ref r)
{
    return fp_is_mem(r) || fp_root(fn, r);
}

/* Is the definition of member t still one? */
static int
fp_def_ok(Fn *fn, Ins *i)
{
    switch (i->op) {
    case Ocopy:
        return fp_ptr(fn, i->arg[0]);
    case Oadd:
        if (fp_ptr(fn, i->arg[0]) && !fp_ptr(fn, i->arg[1]))
            return fp_int(fn, i->arg[1], 0);
        if (fp_ptr(fn, i->arg[1]) && !fp_ptr(fn, i->arg[0]))
            return fp_int(fn, i->arg[0], 0);
        return 0;
    case Osub:
        return fp_ptr(fn, i->arg[0]) && !fp_ptr(fn, i->arg[1])
            && fp_int(fn, i->arg[1], 0);
    default:
        return 0;
    }
}

/* May member r be the n-th argument of i? */
static int
fp_use_ok(Ins *i, int n)
{
    if (fp_fault() == 2)
        return 1;
    if (isload(i->op) && n == 0)
        return 1;
    if (isstore(i->op) && n == 1)
        return 1;
    if (fp_is_mem(i->to) && (i->op == Ocopy || i->op == Oadd || (i->op == Osub && n == 0)))
        return 1;
    return 0;
}

static void
farptr_web(Fn *fn)
{
    Blk *b;
    Ins *i;
    Phi *p;
    int t, n, changed, k;

    memset(fp_mem, 0, sizeof fp_mem);
    free(fp_def);
    fp_ndef = fn->ntmp;
    fp_def = calloc((size_t)fp_ndef + 1, sizeof *fp_def);
    if (!fp_def)
        die("out of memory");
    if (fp_off())
        return;
    for (b = fn->start; b; b = b->link) {
        for (p = b->phi; p; p = p->link)
            if (p->cls == Kl && rtype(p->to) == RTmp && p->to.val - Tmp0 < MAX_ALLOC_TEMPS)
                fp_mem[p->to.val - Tmp0] = 1;
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (rtype(i->to) != RTmp || i->to.val < Tmp0)
                continue;
            fp_def[i->to.val] = i;
            if (i->cls == Kl && i->to.val - Tmp0 < MAX_ALLOC_TEMPS
                && (i->op == Ocopy || i->op == Oadd || i->op == Osub))
                fp_mem[i->to.val - Tmp0] = 1;
        }
    }
    do {
        changed = 0;
        for (b = fn->start; b; b = b->link) {
            for (p = b->phi; p; p = p->link) {
                if (fp_is_mem(p->to))
                    for (n = 0; n < (int)p->narg; n++)
                        if (!fp_ptr(fn, p->arg[n])) {
                            fp_mem[p->to.val - Tmp0] = 0;
                            changed = 1;
                            break;
                        }
                if (!fp_is_mem(p->to) && fp_fault() != 2)
                    for (n = 0; n < (int)p->narg; n++)
                        if (fp_is_mem(p->arg[n])) {
                            fp_mem[p->arg[n].val - Tmp0] = 0;
                            changed = 1;
                        }
            }
            for (i = b->ins; i < &b->ins[b->nins]; i++) {
                if (fp_is_mem(i->to) && !fp_def_ok(fn, i)) {
                    fp_mem[i->to.val - Tmp0] = 0;
                    changed = 1;
                }
                for (n = 0; n < 2; n++)
                    if (fp_is_mem(i->arg[n]) && !fp_use_ok(i, n)) {
                        fp_mem[i->arg[n].val - Tmp0] = 0;
                        changed = 1;
                    }
            }
            if (fp_is_mem(b->jmp.arg) && fp_fault() != 2) {
                fp_mem[b->jmp.arg.val - Tmp0] = 0;
                changed = 1;
            }
        }
    } while (changed);
    if (getenv("QBE_FARPTR_TRACE")) {
        fprintf(stderr, "farptr %s:", fn->name);
        for (t = Tmp0, k = 0; t < fn->ntmp && t - Tmp0 < MAX_ALLOC_TEMPS; t++)
            if (fp_mem[t - Tmp0])
                fprintf(stderr, " %%%s", fn->tmp[t].name), k++;
        fprintf(stderr, " (%d)\n", k);
    }
}

/* Oadd / Osub of class Kl defining a member from a member TEMPORARY: the low
 * word computed, the bank word the operand's. Returns 0 when the normal
 * 32-bit form must be emitted. */
static int
farptr_step(Ins *i, Fn *fn)
{
    Ref pr, ri, to = i->to;
    Con *c;
    int v = -1, sp, st;

    if (fp_off() || !fp_is_mem(to))
        return 0;
    if (i->op == Oadd && fp_is_mem(i->arg[0]))
        pr = i->arg[0], ri = i->arg[1];
    else if (i->op == Oadd && fp_is_mem(i->arg[1]))
        pr = i->arg[1], ri = i->arg[0];
    else if (i->op == Osub && fp_is_mem(i->arg[0]))
        pr = i->arg[0], ri = i->arg[1];
    else
        return 0;
    if (rtype(ri) == RCon) {
        c = &fn->con[ri.val];
        v = (int)(c->bits.i & 0xFFFF);
        if (i->op == Osub)
            v = (-v) & 0xFFFF;
    }
    emitload(pr, fn);
    if (v == 1)
        fprintf(outf, "\tinc a\n");
    else if (v == 0xFFFF)
        fprintf(outf, "\tdec a\n");
    else if (i->op == Oadd) {
        fprintf(outf, "\tclc\n");
        emitop2("adc", ri, fn);
    } else {
        fprintf(outf, "\tsec\n");
        emitop2("sbc", ri, fn);
    }
    emitstore(to, fn);
    if (ref_to_is_addr_only(to))
        return 1;                       /* no high half at all (narrow) */
    sp = fn->tmp[pr.val].slot;
    st = fn->tmp[to.val].slot;
    if (sp >= 0 && sp == st && !temp_narrow[pr.val - Tmp0] && !temp_narrow[to.val - Tmp0]) {
        /* one slot: the bank word is already the operand's */
        check_high_read(pr, fn);
        slot_read(pr, 1, fn);
        note_high_written(to);
        slot_wrote(to, 1);
        return 1;
    }
    emit_load_high(pr, fn, 0);
    emit_store_high(to, fn);
    acache_invalidate();
    return 1;
}

/* #121: load a 24-bit pointer into tcc__r9 for a bank-honouring
 * [tcc__r9] dereference. Used by cst-marked loads (the C object is
 * const-qualified = ROM whose linked bank is unknown; the plain
 * paths' lda.l $0000,x / lda.w sym forms are bank-$00-implicit). */
static void
emit_cst_ptr_setup(Ref r0, Fn *fn)
{
    if (r9_valid && req(r9_ref, r0))
        return;                     /* B2: already staged (r9 cache) */
    emit_rep20();
    emitload(r0, fn);
    fprintf(outf, "\tsta.b tcc__r9\n");
    emit_load_high(r0, fn, 0);
    fprintf(outf, "\tsta.b tcc__r9+2\n");
    acache_invalidate();
    r9_ref = r0;
    r9_valid = 1;
}

/* B2: prepare the bank-honouring operand for a far access whose address
 * ref `a` is decomposed (see mark_far_decomp) and return it in buf. For
 * the indexed-long form X holds the index (the opcode needs `.l`); for
 * the [tcc__r9] forms Y holds the offset, or the operand is a plain
 * [tcc__r9] for offset 0. Index/offset loads run in 16-bit A; the
 * caller sets 8-bit afterwards if it needs to. Clobbers A — load the
 * stored value AFTER calling this. */
static void
x_load(Ref r, Fn *fn)
{
    if (x_valid && req(x_ref, r) && !getenv("QBE_NO_X_CACHE"))
        return;
    emit_rep20();
    if (xy_of(r)) {
        /* G1 probe: X holds it, or Y does (`tyx` leaves A alone) */
        if (xy_of(r) == 2) {
            xy_assert_use(r);
            fprintf(outf, "\ttyx\n");
        } else if (getenv("QBE_XY_FAULT")) {
            /* negative control: a `tax` too many overwrites the value X
             * holds. FAULT=1 declares it the colour's own (a proof that
             * trusts it: the differential tests must fail); FAULT=2 does
             * not (the emission's proof must refuse the value) */
            if (atoi(getenv("QBE_XY_FAULT")) == 1)
                xy_note_own();
            fprintf(outf, "\ttax\n");
            xy_assert_use(r);
        } else
            xy_assert_use(r);
        x_ref = r;
        x_valid = 1;
        return;
    }
    emitload(r, fn);
    fprintf(outf, "\ttax\n");
    acache_invalidate();
    x_ref = r;
    x_valid = 1;
}

/* Does emitting `i` leave X alone? Only an access that takes one of the
 * two X-indexed forms; everything else drops the X cache first. */
static int
x_keeps(Ins *i)
{
    Ref a;
    int k;

    switch (i->op) {
    case Oloadsb: case Oloadub: case Oloadsh: case Oloaduh:
    case Oloadsw: case Oloaduw: case Oload:
        a = i->arg[0]; break;
    case Ostoreb: case Ostoreh: case Ostorew: case Ostorel:
        a = i->arg[1]; break;
    case Onop:
        return 1;                       /* emits nothing */
    case Oadd:
        /* folded into its accesses: emits nothing */
        return i->cls == Kl && far_addr_idx(i->to) >= 0
            && far_decomp_all[far_addr_idx(i->to)];
    default:
        return 0;
    }
    if (!is_far(i) || far_addr_idx(a) < 0)
        return 0;
    k = far_decomp_kind[far_addr_idx(a)];
    return k == FAR_SYM_IDX || k == FAR_NEAR_DEREF
        || (k == FAR_BASE_CON && near_indexed[far_addr_idx(a)] == NEAR_PTR);
}

static void
emit_far_decomp_operand(Ref a, Fn *fn, char *buf, size_t n)
{
    int idx = far_addr_idx(a);
    Con *c;

    switch (far_decomp_kind[idx]) {
    case FAR_SYM_IDX:
        c = &fn->con[far_decomp_base[idx].val];
        x_load(far_decomp_idx[idx], fn);        /* low 16 bits of the index */
        if ((int)c->bits.i)
            snprintf(buf, n, "%s+%d,x", stripsym(str(c->sym.id)),
                     (int)c->bits.i);
        else
            snprintf(buf, n, "%s,x", stripsym(str(c->sym.id)));
        break;
    case FAR_BASE_CON:
        c = &fn->con[far_decomp_idx[idx].val];
        if (near_indexed[idx] == NEAR_PTR) {
            /* a near pointer's field: X = the pointer, the offset is
             * the operand (bank $00, as `$0000,x` was) */
            x_load(far_decomp_base[idx], fn);
            snprintf(buf, n, "$%06X,x", (unsigned)c->bits.i);
            break;
        }
        emit_cst_ptr_setup(far_decomp_base[idx], fn);
        if ((int)c->bits.i) {
            emit_rep20();
            fprintf(outf, "\tldy.w #%d\n", (int)c->bits.i);
            snprintf(buf, n, "[tcc__r9],y");
        } else {
            snprintf(buf, n, "[tcc__r9]");
        }
        break;
    case FAR_NEAR_DEREF:
        x_load(a, fn);
        snprintf(buf, n, "$000000,x");
        break;
    case FAR_BASE_IDX:
        emit_cst_ptr_setup(far_decomp_base[idx], fn);
        emit_rep20();
        if (xy_of(far_decomp_idx[idx]) == 2)
            xy_assert_use(far_decomp_idx[idx]);
        else {                                  /* G1 probe: Y holds it */
            emitload(far_decomp_idx[idx], fn);  /* low 16 bits of the index */
            fprintf(outf, "\ttay\n");
            acache_invalidate();
        }
        snprintf(buf, n, "[tcc__r9],y");
        break;
    default:
        die("emit_far_decomp_operand: no decomposition");
    }
}

/* B2: the operand for the +2 (high) half of a Kl far access, after
 * emit_far_decomp_operand prepared the low half. X/Y still hold the
 * index/offset (the value's high half is loaded with lda forms only). */
static void
emit_far_decomp_operand_hi(Ref a, Fn *fn, char *buf, size_t n)
{
    int idx = far_addr_idx(a);
    Con *c;

    switch (far_decomp_kind[idx]) {
    case FAR_SYM_IDX:
        c = &fn->con[far_decomp_base[idx].val];
        snprintf(buf, n, "%s+%d,%c", stripsym(str(c->sym.id)),
                 (int)c->bits.i + 2, far_y_index ? 'y' : 'x');
        break;
    case FAR_BASE_CON:
        c = &fn->con[far_decomp_idx[idx].val];
        if (near_indexed[idx] == NEAR_PTR) {
            snprintf(buf, n, "$%06X,x", (unsigned)c->bits.i + 2);
            break;
        }
        fprintf(outf, "\tldy.w #%d\n", (int)c->bits.i + 2);
        snprintf(buf, n, "[tcc__r9],y");
        break;
    case FAR_NEAR_DEREF:
        snprintf(buf, n, "$000002,x");
        break;
    case FAR_BASE_IDX:
        fprintf(outf, "\tiny\n");
        fprintf(outf, "\tiny\n");
        snprintf(buf, n, "[tcc__r9],y");
        break;
    default:
        die("emit_far_decomp_operand_hi: no decomposition");
    }
}

/* B2: operand for a far access through address ref `a` — decomposed when
 * possible, else the pointer staged in tcc__r9. Returns the decomposition
 * kind; `sfx` receives ".l" for the indexed-long form, "" otherwise. */
static int
emit_far_operand(Ins *ins, Ref a, Fn *fn, char *buf, size_t n, const char **sfx)
{
    int k = far_decomp_of(a);

    far_y_index = 0;
    if (k == FAR_SYM_IDX && near_indexed[far_addr_idx(a)] == NEAR_SYM
        && (ins->volat & 6) == 0 && !getenv("QBE_NO_NEAR_ABS")
        && xy_of(far_decomp_idx[far_addr_idx(a)]) == 2) {
        /* G1 probe: a plain object indexed by a value Y holds, `sym,y`
         * (absolute: abs,y exists for the loads, stores and ALU forms;
         * there is no long,y, so a FAR or const object takes `tyx`) */
        Con *c = &fn->con[far_decomp_base[far_addr_idx(a)].val];
        if ((int)c->bits.i)
            snprintf(buf, n, "%s+%d,y", stripsym(str(c->sym.id)), (int)c->bits.i);
        else
            snprintf(buf, n, "%s,y", stripsym(str(c->sym.id)));
        far_y_index = 1;
        *sfx = ".w";
        xy_assert_use(far_decomp_idx[far_addr_idx(a)]);
        return k;
    }
    if (k != FAR_NONE) {
        emit_far_decomp_operand(a, fn, buf, n);
    } else {
        emit_cst_ptr_setup(a, fn);
        snprintf(buf, n, "[tcc__r9]");
    }
    *sfx = (k == FAR_SYM_IDX || k == FAR_NEAR_DEREF
            || (k == FAR_BASE_CON
                && near_indexed[far_addr_idx(a)] == NEAR_PTR)) ? ".l" : "";
    /* A plain object indexed (`sym,x`, NEAR_SYM): absolute, not long. The
     * data bank reaches plain RAM — it is what `lda.w sym` on a scalar has
     * always relied on — and abs,x is a byte and a cycle less than long,x
     * (issue #166, pattern 3). A FAR or const object keeps `.l`: its bank
     * is in the label. NEAR_PTR and NEAR_DEREF keep `.l` too: a plain
     * pointer may hold an I/O address, which only bank $00 maps, and code
     * may run with the data bank on $7E (the object engine's callbacks).
     * QBE_NO_NEAR_ABS=1 turns it off for an A/B. */
    if (k == FAR_SYM_IDX && near_indexed[far_addr_idx(a)] == NEAR_SYM
        && (ins->volat & 6) == 0     /* the access itself is not far: the
                                      * same `$sym + idx` also serves the
                                      * FAR and const objects */
        && !getenv("QBE_NO_NEAR_ABS"))
        *sfx = ".w";
    return k;
}

static void
emit_far_operand_hi(Ref a, Fn *fn, int k, char *buf, size_t n)
{
    if (k != FAR_NONE) {
        emit_far_decomp_operand_hi(a, fn, buf, n);
    } else {
        fprintf(outf, "\tldy.w #2\n");
        snprintf(buf, n, "[tcc__r9],y");
    }
}

/* B2: store the value r0 through the 24-bit pointer r1 (a temp, a param
 * slot or an alloc'd local holding a pointer), bank-honouring. The
 * pointer is staged in tcc__r9 FIRST (it goes through A), then the value
 * is loaded and written with `sta [tcc__r9]` (+`,y` = 2 for the Kl high
 * half). Byte stores switch to 8-bit for the store only. */
static void
emit_far_ptr_store(Ins *i, Fn *fn)
{
    Ref r0 = i->arg[0], r1 = i->arg[1];
    char opnd[96];
    const char *sfx;
    int k;

    k = emit_far_operand(i, r1, fn, opnd, sizeof opnd, &sfx);
    if (i->op == Ostoreb) {
        if (rtype(r0) == RCon && fn->con[r0.val].type == CBits) {
            emit_sep20();
            fprintf(outf, "\tlda #%d\n", (int)(fn->con[r0.val].bits.i & 0xFF));
        } else {
            emit_rep20();
            emitload(r0, fn);
            emit_sep20();
        }
        fprintf(outf, "\tsta%s %s\n", sfx, opnd);
        /* stay in 8-bit like Ostoreb does — emitins re-reps as needed */
    } else {
        emit_rep20();
        emitload(r0, fn);
        fprintf(outf, "\tsta%s %s\n", sfx, opnd);
        if (i->op == Ostorel) {
            /* high half: same base, +2. emit_load_high only does lda
             * forms, so X/Y survive it. */
            emit_load_high(r0, fn, 0);
            emit_far_operand_hi(r1, fn, k, opnd, sizeof opnd);
            fprintf(outf, "\tsta%s %s\n", sfx, opnd);
        }
    }
    acache_invalidate();
}

/* A6a R1: may this byte load read a word and keep its low byte? A 16-bit
 * read costs one memory cycle more than an 8-bit one and saves the
 * `sep #$20` / `rep #$20` around it (6 cycles, 4 bytes). The byte above
 * the one wanted is read too: harmless on RAM and ROM (the 24-bit address
 * carries into the next bank, which is RAM, a mirror or ROM on every map
 * the SDK ships), harmful on a hardware register with a read side effect
 * ($2137-$213F, $2180, $4016/7, $4210/1, a coprocessor's registers). So:
 *
 *   - never for a volatile access (`volat` bit 0): a register is read
 *     through a volatile lvalue (`REG_*` in snes/registers.h, `vu8`);
 *   - yes for a named symbol (plain, const or FAR, indexed or not), a frame
 *     slot or a stack local, and a pointer known only at run time;
 *   - for an address with a compile-time constant part (`*(u8 *)0x2138`,
 *     `((u8 *)0x4210)[i]`): only when that constant is below $2000 (a
 *     field offset, low RAM) or in banks $7E/$7F. Everything else that may
 *     be an I/O address — $2000-$7FFF and the coprocessor windows — keeps
 *     the 8-bit read even though the access is not volatile.
 *
 * QBE_NO_BYTE_WORD=1 turns it off. */
static int
byte_con_safe(Fn *fn, Ref r)
{
    Con *c;
    long long v;

    if (rtype(r) != RCon)
        return 1;
    c = &fn->con[r.val];
    if (c->type != CBits)
        return 1;                       /* a symbol: an object of ours */
    v = c->bits.i;
    return (v & 0xFFFF) < 0x2000
        || ((v >> 16) & 0xFF) == 0x7E || ((v >> 16) & 0xFF) == 0x7F;
}

static int
byte_load_as_word(Ins *i, Fn *fn)
{
    Ref a = i->arg[0];
    int idx;

    if (i->volat & 1)
        return 0;
    if (getenv("QBE_NO_BYTE_WORD"))
        return 0;
    if (!byte_con_safe(fn, a))
        return 0;
    idx = far_addr_idx(a);
    if (idx >= 0 && far_decomp_kind[idx] != FAR_NONE
        && (!byte_con_safe(fn, far_decomp_base[idx])
            || !byte_con_safe(fn, far_decomp_idx[idx])))
        return 0;
    return 1;
}

/* B2: far LOAD through a runtime pointer (word or byte; the Kl case is
 * emit_far_ptr_load_kl). Loads into A; the caller does the extend/store.
 * `byte` selects 8-bit A for the load itself. */
static void
emit_far_ptr_load(Ins *i, Fn *fn, int byte)
{
    char opnd[96];
    const char *sfx;

    emit_far_operand(i, i->arg[0], fn, opnd, sizeof opnd, &sfx);
    if (byte)
        emit_sep20();
    else
        emit_rep20();
    fprintf(outf, "\tlda%s %s\n", sfx, opnd);
    if (byte)
        emit_rep20();
    acache_invalidate();
}

/* B2: far Kl (32-bit) load through a runtime pointer: low half, then
 * the high half at +2 through the same base. Stores both halves. */
static void
emit_far_ptr_load_kl(Ins *i, Fn *fn, int skip_high)
{
    char opnd[96];
    const char *sfx;
    int k;

    k = emit_far_operand(i, i->arg[0], fn, opnd, sizeof opnd, &sfx);
    fprintf(outf, "\tlda%s %s\n", sfx, opnd);
    emitstore(i->to, fn);
    if (skip_high)
        return;
    emit_far_operand_hi(i->arg[0], fn, k, opnd, sizeof opnd);
    fprintf(outf, "\tlda%s %s\n", sfx, opnd);
    emit_store_high(i->to, fn);
    acache_invalidate();
}

/* B2: does this store's address need the far path? Symbol-direct
 * addresses take `sta.l sym` inline in each Ostore* case; this is the
 * runtime-pointer test (temp / param slot / alloc'd local, not a DP
 * vreg, not a constant). */
static int
far_store_via_ptr(Ins *i, Fn *fn)
{
    Ref r1 = i->arg[1];
    if (!is_far(i))
        return 0;
    if (isvreg(r1) || rtype(r1) == RCon)
        return 0;
    if (getallocslot(r1, fn) >= 0)
        return 0;   /* the address IS a stack local — bank 0 by construction */
    return 1;
}

/* A 32-bit far load whose only use is the 32-bit add right after it
 * (2026-10-25, point 3 of .claude/notes/chantiers/loop_carried_u32.md):
 *     %v =l load [far]          lda.l tab,x / sta v / lda.l tab+2,x / sta v+2
 *     %s =l add %v, %w          lda v / clc / adc w / sta s / lda v+2 / ...
 * becomes `lda.l tab,x / clc / adc w / sta s / lda.l tab+2,x / adc w+2 /
 * sta s+2`: the value goes from the table to the adc, not through a slot.
 * Between the two halves only stores and the other operand's `adc` run,
 * which leave X, Y, tcc__r9 and the carry alone (the high half's operand
 * is ldy / iny at most). The other operand is a slotted temp or a
 * constant; the loaded value has no other use. QBE_NO_LOAD_ADD_FUSE=1. */
static int
try_fuse_kl_load_add(Ins *i, Blk *b, Fn *fn)
{
    Ins *a;
    Ref v, w;
    char opnd[96];
    const char *sfx;
    int k, vidx, skip_high, aidx;

    if (i->op != Oload || i->cls != Kl || !is_far(i) || i + 1 >= &b->ins[b->nins]
        || getenv("QBE_NO_LOAD_ADD_FUSE"))
        return 0;
    v = i->to;
    if (rtype(v) != RTmp || v.val < Tmp0 || ref_to_is_addr_only(v))
        return 0;
    vidx = v.val - Tmp0;
    if (vidx >= MAX_ALIAS_TEMPS || temp_use_count[vidx] != 1)
        return 0;
    a = i + 1;
    if (a->op != Oadd || a->cls != Kl || rtype(a->to) != RTmp || a->to.val < Tmp0)
        return 0;
    aidx = far_addr_idx(a->to);
    if (aidx >= 0 && far_decomp_all[aidx])
        return 0;                       /* folded into its accesses: not emitted */
    if (req(a->arg[0], v) && !req(a->arg[1], v))
        w = a->arg[1];
    else if (req(a->arg[1], v) && !req(a->arg[0], v))
        w = a->arg[0];
    else
        return 0;
    if (rtype(w) == RCon) {
        if (fn->con[w.val].type != CBits)
            return 0;
    } else if (rtype(w) != RTmp || w.val < Tmp0 || fn->tmp[w.val].slot < 0
               || fn->tmp[w.val].cls != Kl
               || (w.val - Tmp0 < MAX_ALLOC_TEMPS && temp_narrow[w.val - Tmp0])
               || (alias_opt && w.val - Tmp0 < MAX_ALIAS_TEMPS && temp_alias[w.val - Tmp0]))
        return 0;
    skip_high = ref_to_is_addr_only(a->to);
    emit_rep20();
    k = emit_far_operand(i, i->arg[0], fn, opnd, sizeof opnd, &sfx);
    fprintf(outf, "	lda%s %s\n", sfx, opnd);
    fprintf(outf, "	clc\n");
    emitop2("adc", w, fn);
    emitstore(a->to, fn);
    if (!skip_high) {
        emit_far_operand_hi(i->arg[0], fn, k, opnd, sizeof opnd);
        fprintf(outf, "	lda%s %s\n", sfx, opnd);
        emitop2_high("adc", w, fn);      /* no clc: the carry of the low half */
        emit_store_high(a->to, fn);
    }
    acache_invalidate();
    return 1;
}

/* The byte swap of a 16-bit word is one `xba` (2026-11-18). The C of
 * `(u16)((w << 8) | (w >> 8))`, in either order, reaches the emitter as
 *     %a =w shl %x, 8
 *     %b =w shr %x, 8
 *     %t =w or %a, %b
 * and was emitted as two `xba` with a mask each and an `ora`. The three
 * instructions compute, on 16 bits and for every x, the exchange of the
 * two bytes of x, which is what `xba` does to a 16-bit accumulator: `or`
 * becomes `%t =w bswap %x` (an op of this emitter alone), and a shift
 * read by nothing else becomes a nop. No range fact is used. Refused:
 * `sar` (a signed `w >> 8` fills the high byte with the sign: not a
 * swap), any 32-bit operand or result (Kl: the shifts move bits across
 * the halves), a count other than 8. x keeps its own definition, which
 * dominates the shifts and so the `or` (SSA). Runs before every analysis
 * of the emitter (they see a unary op that reads x). xba sets N and Z
 * from the low byte only; no rule reads them from it (pp_sets_nz_of_a
 * does not list it, and the A-cache hit of a following compare keeps its
 * `cmp`, last_load_emitted).
 * QBE_NO_BSWAP=1 turns it off (the output is the one without the rule);
 * QBE_BSWAP_FAULT=1 also takes a `sar` (wrong for a negative s16): the
 * provoked fault fixture compiler/bswap must catch. */
static int
bswap_shift(Fn *fn, Ins *d, int op, int fault)
{
    Con *c;

    if (!d || !(d->op == op || (op == Oshr && fault == 1 && d->op == Osar)))
        return 0;
    if (d->cls != Kw || rtype(d->arg[0]) != RTmp || d->arg[0].val < Tmp0
        || fn->tmp[d->arg[0].val].cls != Kw)
        return 0;
    if (rtype(d->arg[1]) != RCon)
        return 0;
    c = &fn->con[d->arg[1].val];
    return c->type == CBits && c->bits.i == 8;
}

static void
mark_bswap(Fn *fn)
{
    Blk *b;
    Ins *i, **def;
    Phi *p;
    int *use, a, n, t, fault, nnop = 0;
    const char *fe;

    if (getenv("QBE_NO_BSWAP"))
        return;
    fe = getenv("QBE_BSWAP_FAULT");
    fault = fe ? atoi(fe) : 0;
    def = calloc((size_t)fn->ntmp, sizeof *def);
    use = calloc((size_t)fn->ntmp, sizeof *use);
    if (!def || !use)
        die("out of memory");
    for (b = fn->start; b; b = b->link) {
        for (p = b->phi; p; p = p->link)
            for (n = 0; n < (int)p->narg; n++)
                if (rtype(p->arg[n]) == RTmp)
                    use[p->arg[n].val]++;
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (rtype(i->to) == RTmp)
                def[i->to.val] = i;
            for (a = 0; a < 2; a++)
                if (rtype(i->arg[a]) == RTmp)
                    use[i->arg[a].val]++;
        }
        if (rtype(b->jmp.arg) == RTmp)
            use[b->jmp.arg.val]++;
    }
    for (b = fn->start; b; b = b->link)
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            Ins *dl, *dr;
            Ref x;

            if (i->op != Oor || i->cls != Kw
                || rtype(i->arg[0]) != RTmp || rtype(i->arg[1]) != RTmp
                || i->arg[0].val < Tmp0 || i->arg[1].val < Tmp0)
                continue;
            dl = def[i->arg[0].val];
            dr = def[i->arg[1].val];
            if (bswap_shift(fn, dl, Oshr, fault)
                && bswap_shift(fn, dr, Oshl, fault)) {
                Ins *s = dl;
                dl = dr;
                dr = s;
            }
            if (!bswap_shift(fn, dl, Oshl, fault)
                || !bswap_shift(fn, dr, Oshr, fault)
                || !req(dl->arg[0], dr->arg[0]))
                continue;
            x = dl->arg[0];
            if (getenv("QBE_DBG_BSWAP"))
                fprintf(stderr, "BSWAP %s: %%%s = bswap %%%s\n", fn->name,
                        fn->tmp[i->to.val].name, fn->tmp[x.val].name);
            for (a = 0; a < 2; a++) {
                t = i->arg[a].val;
                if (--use[t] == 0) {
                    Ins *d = def[t];
                    use[d->arg[0].val]--;
                    *d = (Ins){.op = Onop};
                    def[t] = 0;
                }
            }
            i->op = Obswap;
            i->arg[0] = x;
            i->arg[1] = R;
            use[x.val]++;
            nnop++;
        }
    /* the emitter lowers no nop: the dead shifts leave their block */
    if (nnop)
        for (b = fn->start; b; b = b->link) {
            Ins *w = b->ins;
            for (i = b->ins; i < &b->ins[b->nins]; i++)
                if (i->op != Onop)
                    *w++ = *i;
            b->nins = (uint)(w - b->ins);
        }
    free(def);
    free(use);
}

/* Two bytes packed into a word in five instructions (2026-12-11). The C of
 * `(u8)a | (b << 8)` (or `(a & 0xFF) | (b << 8)`), either order, reaches
 * the emitter as
 *     %l =w extub %a          (or  %l =w and %a, 255)
 *     %h =w shl %b, 8
 *     %t =w or %l, %h
 * and was emitted as `lda a / and.w #$00FF / sta T / lda b / xba /
 * and.w #$FF00 / ora T` (seven, and a scratch slot). On 16 bits the three
 * compute, for every a and b, a word whose low byte is a's low byte and
 * whose high byte is b's low byte (`shl` by 8 drops b's high byte). `or`
 * becomes `%t =w pack %b, %a` (an op of this emitter alone): b loaded on
 * 16 bits, `xba` (b's low byte goes to B), `sep #$20`, a loaded on 8 bits
 * (A's low byte only; B is kept), `rep #$20`: A = b_lo:a_lo. b is arg[0],
 * the operand loaded first, as for every binary op the dead-store and
 * slot analyses know (consumes_r0_via_emitload); a is read from its slot,
 * a register colour or a parameter, never from A. Only when the mask and
 * the shift are read by the `or` alone (both become nops): with a piece
 * kept for another use the old form reuses it and is no longer, one
 * instruction shorter where the mask's value was in A. No range fact is
 * used. Refused: any Kl
 * (operands, result or the pieces), a shift other than `shl` by 8, a mask
 * other than 255, `extsb`. N and Z after it are the 8-bit load's (a's low
 * byte): nothing reads them from it (the A-cache hit of a following test
 * keeps its `cmp.w #0`, last_load_emitted; the text rule that drops that
 * compare walks back over stores only, and stops at `rep`).
 * QBE_NO_PACK=1 turns it off (the output is the one without the rule);
 * QBE_PACK_FAULT=1 also takes `and %a, K` for any constant K (wrong for
 * K != 255): the provoked fault fixture compiler/pack must catch;
 * QBE_DBG_PACK=1 names each rewrite. */
static int
pack_low(Fn *fn, Ins *d, int fault)
{
    Ref k;

    if (!d || d->cls != Kw)
        return 0;
    if (d->op == Oextub)
        k = R;
    else if (d->op == Oand) {
        if (rtype(d->arg[1]) == RCon && rtype(d->arg[0]) == RTmp)
            k = d->arg[1];
        else
            return 0;
        if (fn->con[k.val].type != CBits)
            return 0;
        if ((fn->con[k.val].bits.i & 0xFFFF) != 0xFF && fault != 1)
            return 0;
    } else
        return 0;
    return rtype(d->arg[0]) == RTmp && d->arg[0].val >= Tmp0
        && fn->tmp[d->arg[0].val].cls == Kw;
}

static int
pack_high(Fn *fn, Ins *d)
{
    Con *c;

    if (!d || d->op != Oshl || d->cls != Kw || rtype(d->arg[0]) != RTmp
        || d->arg[0].val < Tmp0 || fn->tmp[d->arg[0].val].cls != Kw
        || rtype(d->arg[1]) != RCon)
        return 0;
    c = &fn->con[d->arg[1].val];
    return c->type == CBits && c->bits.i == 8;
}

static void
mark_pack(Fn *fn)
{
    Blk *b;
    Ins *i, **def;
    Phi *p;
    int *use, a, n, t, fault, nnop = 0;
    const char *fe;

    if (getenv("QBE_NO_PACK"))
        return;
    fe = getenv("QBE_PACK_FAULT");
    fault = fe ? atoi(fe) : 0;
    def = calloc((size_t)fn->ntmp, sizeof *def);
    use = calloc((size_t)fn->ntmp, sizeof *use);
    if (!def || !use)
        die("out of memory");
    for (b = fn->start; b; b = b->link) {
        for (p = b->phi; p; p = p->link)
            for (n = 0; n < (int)p->narg; n++)
                if (rtype(p->arg[n]) == RTmp)
                    use[p->arg[n].val]++;
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (rtype(i->to) == RTmp)
                def[i->to.val] = i;
            for (a = 0; a < 2; a++)
                if (rtype(i->arg[a]) == RTmp)
                    use[i->arg[a].val]++;
        }
        if (rtype(b->jmp.arg) == RTmp)
            use[b->jmp.arg.val]++;
    }
    for (b = fn->start; b; b = b->link)
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            Ins *dl, *dh;
            Ref lo, hi;

            if (i->op != Oor || i->cls != Kw
                || rtype(i->to) != RTmp
                || rtype(i->arg[0]) != RTmp || rtype(i->arg[1]) != RTmp
                || i->arg[0].val < Tmp0 || i->arg[1].val < Tmp0
                || req(i->arg[0], i->arg[1]))
                continue;
            dl = def[i->arg[0].val];
            dh = def[i->arg[1].val];
            if (!(pack_low(fn, dl, fault) && pack_high(fn, dh))) {
                Ins *s = dl;
                dl = dh;
                dh = s;
                if (!(pack_low(fn, dl, fault) && pack_high(fn, dh)))
                    continue;
            }
            /* both pieces read by the `or` alone: a mask or a shift kept
             * for another use leaves its value in A for the old form, which
             * then costs no more (audioSetVoiceVolume: one instruction more
             * with a piece kept) */
            if (use[i->arg[0].val] != 1 || use[i->arg[1].val] != 1)
                continue;
            lo = dl->arg[0];
            hi = dh->arg[0];
            if (getenv("QBE_DBG_PACK"))
                fprintf(stderr, "PACK %s: %%%s = pack %%%s, %%%s\n", fn->name,
                        fn->tmp[i->to.val].name, fn->tmp[hi.val].name,
                        fn->tmp[lo.val].name);
            for (a = 0; a < 2; a++) {
                t = i->arg[a].val;
                if (--use[t] == 0) {
                    Ins *d = def[t];
                    use[d->arg[0].val]--;
                    *d = (Ins){.op = Onop};
                    def[t] = 0;
                }
            }
            i->op = Opack;
            i->arg[0] = hi;
            i->arg[1] = lo;
            use[hi.val]++;
            use[lo.val]++;
            nnop++;
        }
    /* the emitter lowers no nop: the dead pieces leave their block */
    if (nnop)
        for (b = fn->start; b; b = b->link) {
            Ins *w = b->ins;
            for (i = b->ins; i < &b->ins[b->nins]; i++)
                if (i->op != Onop)
                    *w++ = *i;
            b->nins = (uint)(w - b->ins);
        }
    free(def);
    free(use);
}

/* Byte-pair store fusion (C1 audit, 2026-07-19). The C idiom for a
 * 16-bit value written to 8-bit MMIO as two bytes —
 *     storeb %v, [constA]
 *     %h =w shr %v, 8        (single use)
 *     storeb %h, [constB]
 * — otherwise emits two independent byte stores with a rep / lda /
 * xba / and re-materialisation of the high byte in between (~39
 * cycles). Fused: ONE 16-bit load, sep, sta, xba, sta (~21 cycles),
 * the whole pair in a single 8-bit stretch. This is the PPU
 * double-write pattern (M7x, M7HOFS, VRAM port pairs...), so it fires
 * across every MMIO-heavy module.
 *
 * Returns 1 (and emits the fused sequence) when the triple matches;
 * the caller then skips the two consumed instructions. Constraints:
 * const store addresses only, shift amount exactly 8, non-Kl, and the
 * high-byte temp used exactly once (by the second store). */
static int
try_fuse_bytepair_store(Ins *i, Blk *b, Fn *fn)
{
    Ins *i1, *i2;
    Con *c;
    int hidx;

    if (i + 2 >= &b->ins[b->nins])
        return 0;
    i1 = i + 1;
    i2 = i + 2;

    if (i->op != Ostoreb || rtype(i->arg[1]) != RCon)
        return 0;
    if (rtype(i->arg[0]) != RTmp && rtype(i->arg[0]) != RSlot)
        return 0;

    if ((i1->op != Oshr && i1->op != Osar) || i1->cls == Kl)
        return 0;
    if (!req(i1->arg[0], i->arg[0]))
        return 0;
    if (rtype(i1->arg[1]) != RCon)
        return 0;
    c = &fn->con[i1->arg[1].val];
    if (c->type != CBits || c->bits.i != 8)
        return 0;
    if (rtype(i1->to) != RTmp || i1->to.val < Tmp0)
        return 0;

    if (i2->op != Ostoreb || rtype(i2->arg[1]) != RCon)
        return 0;
    if (!req(i2->arg[0], i1->to))
        return 0;

    hidx = i1->to.val - Tmp0;
    if (hidx < 0 || hidx >= MAX_ALIAS_TEMPS)
        return 0;
    if (temp_use_count[hidx] != 1 || temp_is_retval[hidx])
        return 0;

    if (getenv("QBE_DBG_DEAD"))
        fprintf(stderr, "FUSE bytepair store (tmp%d)\n", hidx);

    emit_rep20();
    emitload(i->arg[0], fn);    /* 16-bit value (acache hit if fresh) */
    emit_sep20();
    emit_sta_conaddr(fn, i->arg[1], is_far(i));    /* low byte */
    fprintf(outf, "\txba\n");
    emit_sta_conaddr(fn, i2->arg[1], is_far(i2));  /* high byte */
    /* stay in 8-bit like Ostoreb does — emitins re-reps as needed */
    acache_invalidate();
    return 1;
}

/* Check if a constant multiply value will be inlined (emitload(r0) first).
 * Returns 1 for values handled by shift-add patterns and composite decomposition.
 * Returns 0 for values that fall through to __mul16 (loads r1 first). */
static int
is_inline_mul_const(int val)
{
    int k, base;
    /* A Kw constant can arrive wider than 16 bits (a narrowed long
     * literal): `1 << k` below then ran past bit 30 and the loop never
     * ended — qbe hung on `(s16)2141188073UL * x`. Such a value is not
     * inlined; the __mul16 path masks it. (difftest, 2026-10-08) */
    if (val <= 0 || val > 65535) return 0;
    if (val >= 1 && val <= 15) return 1;
    /* Powers of 2 up to 16384 */
    if (val > 0 && (val & (val - 1)) == 0 && val <= 16384) return 1;
    /* Composite: base * 2^k where base in [3..15] */
    for (k = 1; (1 << k) <= val; k++)
        if (val % (1 << k) == 0) {
            base = val / (1 << k);
            if (base >= 3 && base <= 15) return 1;
        }
    return 0;
}

/* Check if instruction consumes arg[0] via emitload (A-cache hit possible).
 * Instructions that load r1 first (swapped cmp) or use emitload_adj with
 * sp_adjust > 0 (Oarg) cannot benefit from A-cache for r0. */
static int
consumes_r0_via_emitload(Ins *i, Fn *fn)
{
    /* Every 32-bit compare loads the HIGH half of r0 first (which drops
     * the A-cache), then reads the low half from the slot. With a Kw
     * temp as r0 — `cnel %w, 0`, which gvn makes of a boolean compared
     * again — the store of that temp was skipped as dead and the compare
     * read another temp's value; the slot-ownership check stopped the
     * build (difftest_stmt seed 19645, 2026-10-08). */
    if (is_kl_cmp(i->op))
        return 0;
    switch (i->op) {
    /* Swapped comparisons: r0 goes through emitop2 (slot read, not A-cache) */
    case Ocsgtw: case Ocsgtl:
    case Ocslew: case Ocslel:
    case Ocugtw: case Ocugtl:
    case Oculew: case Oculel:
        return 0;
    /* Arg push: uses emitload_adj which checks A-cache (hits if just produced) */
    case Oarg: case Oargsb: case Oargub: case Oargsh: case Oarguh:
        return 1;
    case Ocall:
        return 0;
    /* Alloc: doesn't load arg[0] value */
    case Oalloc4: case Oalloc8: case Oalloc16:
        return 0;
    /* B2: a far store through a runtime pointer prepares the ADDRESS
     * first (stages tcc__r9 / loads the index into X or Y — all through
     * A), then loads the value from its slot. The slot must exist.
     * Symbol-direct far stores load the value first like near ones. */
    case Ostoreb: case Ostoreh: case Ostorew: case Ostorel:
        return !far_store_via_ptr(i, fn);
    /* Mul: inline constant multiplies load r0 first (A-cache hit);
     * variable*variable and __mul16 fallback load r1 first (no A-cache for r0).
     *
     * Kl mul has its own codegen path: only constants 0, 1, and pow2 are
     * inlined (and emit via emitload(r0), A-cache compatible). All other
     * Kl mul cases go through __mul32, which pushes the operands onto the
     * stack via emitload_adj — that reads the operand's slot, NOT A-cache.
     * Treating non-inlined Kl mul as A-cache-consuming would cause
     * `mark_dead_stores` to skip the operand's slot store, and __mul32
     * would multiply uninitialised stack garbage. This was the root cause
     * of tetris's broken `board[r][c]` indexing post-A1-followup (every
     * Kl mul of a Kw temp by non-pow2 sizeof). */
    case Omul:
        if (i->cls == Kl) {
            if (rtype(i->arg[1]) == RCon) {
                Con *c = &fn->con[i->arg[1].val];
                if (c->type == CBits) {
                    int64_t val = c->bits.i;
                    /* Match the Kl mul emit's own fast paths: 0, 1, pow2 (< 16). */
                    if (val == 0 || val == 1)
                        return 1;
                    if (val > 0 && val < (1LL << 16) && (val & (val - 1)) == 0)
                        return 1;
                }
            }
            return 0;
        }
        if (rtype(i->arg[1]) == RCon) {
            Con *c = &fn->con[i->arg[1].val];
            return is_inline_mul_const(c->bits.i);
        }
        return 0;
    /* A 32-bit divide or remainder pushes r1 first, then reads r0 from its
     * slot. With a Kw temp as r0 — the condition gvn puts in place of
     * `c ? 1L : 0L` — the store was skipped and the read stopped the build
     * (`(!g ? 1L : 0L) % d`; difftest_stmt seed 364296, 2026-10-11). */
    case Odiv: case Oudiv: case Orem: case Ourem:
        return i->cls != Kl;
    default:
        return 1;
    }
}

/* Mark temps whose stack slot stores can be safely skipped.
 * A temp is a dead store if:
 *  Case 1: use_count==0 and not a jnz/ret arg → truly unused
 *  Case 2: use_count==1, used as arg[0] of immediately next real instruction
 *           in the same block, and that instruction loads r0 via emitload
 *           → A-cache serves the value, slot never read
 * Exclusions: aliased temps, alloc instructions, phi args, jnz args */
static void
mark_dead_stores(Fn *fn)
{
    Blk *b;
    Ins *i, *next;
    Phi *p;
    int idx, n;
    int is_phi_arg[MAX_ALIAS_TEMPS];
    int is_jnz_arg[MAX_ALIAS_TEMPS];

    memset(temp_is_dead_store, 0, sizeof(temp_is_dead_store));
    memset(is_phi_arg, 0, sizeof(is_phi_arg));
    memset(is_jnz_arg, 0, sizeof(is_jnz_arg));

    /* Identify phi args and jnz args (both need their slots) */
    for (b = fn->start; b; b = b->link) {
        for (p = b->phi; p; p = p->link)
            for (n = 0; n < (int)p->narg; n++)
                if (rtype(p->arg[n]) == RTmp && p->arg[n].val >= Tmp0) {
                    idx = p->arg[n].val - Tmp0;
                    if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
                        is_phi_arg[idx] = 1;
                }
        if (b->jmp.type == Jjnz && rtype(b->jmp.arg) == RTmp
            && b->jmp.arg.val >= Tmp0) {
            idx = b->jmp.arg.val - Tmp0;
            if (idx >= 0 && idx < MAX_ALIAS_TEMPS)
                is_jnz_arg[idx] = 1;
        }
    }

    for (b = fn->start; b; b = b->link) {
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (rtype(i->to) != RTmp || i->to.val < Tmp0)
                continue;
            idx = i->to.val - Tmp0;
            if (idx < 0 || idx >= MAX_ALIAS_TEMPS)
                continue;

            /* Exclude aliased temps (already optimized) */
            if (temp_alias[idx] != 0)
                continue;
            /* Exclude alloc instructions (produce addresses, not values) */
            if (i->op == Oalloc4 || i->op == Oalloc8 || i->op == Oalloc16)
                continue;
            /* Exclude phi args (need slot for inter-block moves) */
            if (is_phi_arg[idx])
                continue;
            /* Exclude jnz args — UNLESS the temp is a fusable comparison.
             * When comparison+branch fusion fires (is_cmp_op, last in block,
             * use_count==0), emitjmp re-emits the comparison from operands
             * and never reads the result from its stack slot → dead store. */
            if (is_jnz_arg[idx]) {
                int fusable = (is_cmp_op(i->op)
                    && temp_use_count[idx] == 0
                    && i == &b->ins[b->nins] - 1);
                if (!fusable)
                    continue;
            }

            /* Case 1: never used as operand (jnz/ret not counted here) */
            if (temp_use_count[idx] == 0 && !temp_is_retval[idx]) {
                if (getenv("QBE_DBG_DEAD")) fprintf(stderr, "DEADSTORE case1 tmp%d\n", idx);
                temp_is_dead_store[idx] = 1;
                continue;
            }

            /* Case 2: used once as arg[0] of immediately next real instruction */
            if (temp_use_count[idx] == 1 && !temp_is_retval[idx]) {
                next = i + 1;
                while (next < &b->ins[b->nins] && is_nop_instruction(next))
                    next++;

                if (next < &b->ins[b->nins]
                    && rtype(next->arg[0]) == RTmp
                    && next->arg[0].val >= Tmp0
                    && (next->arg[0].val - Tmp0) == idx
                    && consumes_r0_via_emitload(next, fn)) {
                    if (getenv("QBE_DBG_DEAD")) fprintf(stderr, "DEADSTORE case2 tmp%d (next op %u)\n", idx, next->op);
                    temp_is_dead_store[idx] = 1;
                }
            }

            /* Case R (S5, 2026-10-08): the value a block returns, produced
             * by the block's last instruction. The return takes it from A;
             * the slot is never read. This was done at emission time and
             * for leaf functions only (skip_dead_retstore_temp), which left
             * the slot in the frame; decided here, the temp gets none, in
             * any function. Kl excluded: the high half goes through the
             * slot. */
            if (temp_use_count[idx] == 1 && temp_is_retval[idx]
                && !temp_is_dead_store[idx]
                && i == &b->ins[b->nins] - 1 && isret(b->jmp.type)
                && req(i->to, b->jmp.arg)
                && fn->tmp[i->to.val].cls != Kl
                && !getenv("QBE_NO_RETSTORE_ALL")) {
                if (getenv("QBE_DBG_DEAD")) fprintf(stderr, "DEADSTORE caseR tmp%d\n", idx);
                temp_is_dead_store[idx] = 1;
            }

            /* Case 3: used once as arg[1] of immediately next commutative instruction.
             * The commutative swap will load r1 from A-cache (since we just produced it)
             * and use r0 as the emitop2 operand, so the slot store is never read. */
            if (temp_use_count[idx] == 1 && !temp_is_retval[idx]
                && !temp_is_dead_store[idx]) {
                next = i + 1;
                while (next < &b->ins[b->nins] && is_nop_instruction(next))
                    next++;

                /* Not for a 32-bit operation: its pair path loads r0 and
                 * reads r1 from its slot, low half then high half (no
                 * swap). A 16-bit compare of 0/1 xored into a 32-bit
                 * accumulator lost its slot here and stopped the build
                 * ("has no stack slot", difftest_stmt seed 9922, I1 S4;
                 * the same with `static inline` on the step before). */
                if (next < &b->ins[b->nins]
                    && next->cls != Kl
                    && rtype(next->arg[1]) == RTmp
                    && next->arg[1].val >= Tmp0
                    && (next->arg[1].val - Tmp0) == idx
                    && is_commutative_op(next->op)) {
                    temp_is_dead_store[idx] = 1;
                }
            }

            /* Case 4: used once as arg[1] of immediately next indirect store.
             * The A-cache optimization transfers address to X via tax, so the
             * slot store is never read. Only for Ostorew/Ostoreh (not Ostoreb
             * which has different 8-bit mode handling). */
            if (temp_use_count[idx] == 1 && !temp_is_retval[idx]
                && !temp_is_dead_store[idx]) {
                next = i + 1;
                while (next < &b->ins[b->nins] && is_nop_instruction(next))
                    next++;

                if (next < &b->ins[b->nins]
                    && (next->op == Ostorew || next->op == Ostoreh)
                    && rtype(next->arg[1]) == RTmp
                    && next->arg[1].val >= Tmp0
                    && (next->arg[1].val - Tmp0) == idx) {
                    /* Verify not an alloc slot (would use stack-relative store) */
                    int a1idx = next->arg[1].val - Tmp0;
                    if (a1idx < 0 || a1idx >= MAX_ALLOC_TEMPS
                        || w65816_alloc_size[a1idx] <= 0) {
                        temp_is_dead_store[idx] = 1;
                    }
                }
            }
        }
    }
}

/* Check if a leaf function can be frameless (no real stack slots needed) */
static int
can_be_frameless(Fn *fn)
{
    Blk *b;
    Ins *i;
    int a, idx, t;

    if (fn->dynalloc) return 0;

    /* A1-followup: any Kl temp forces a real frame. Kl needs 4 bytes per
     * slot and the param-shadow / dead-store / dead-retval shortcuts that
     * keep leaf_opt frameless were all designed for 2-byte Kw values —
     * they can't represent a Kl pair, so the high half would land in the
     * caller's JSL return address. Bail before the per-temp walk. */
    for (t = Tmp0; t < fn->ntmp; t++) {
        if (fn->tmp[t].cls == Kl)
            return 0;
    }

    /* A phi result always owns a slot (coalescephi) and every edge into its
     * block stores to it (emitphimoves). The walk below only sees temps an
     * instruction defines; when the phi's arguments are all constants —
     * `return 1 && 1;` after folding — no instruction is left, the function
     * went frameless and the edge store landed on the return address
     * (`sta 2,s` with no frame: the function never came back).
     * (difftest, 2026-10-08) */
    for (b = fn->start; b; b = b->link)
        if (b->phi)
            return 0;

    /* Check alloc slots: allow param-shadow allocs (fully optimized away),
     * but reject allocs used for other purposes */
    if (w65816_alloc_slots > 0) {
        for (b = fn->start; b; b = b->link)
            for (i = b->ins; i < &b->ins[b->nins]; i++)
                for (a = 0; a < 2; a++) {
                    Ref r = i->arg[a];
                    if (rtype(r) == RTmp && r.val >= Tmp0) {
                        idx = r.val - Tmp0;
                        if (idx >= 0 && idx < MAX_ALLOC_TEMPS
                            && w65816_alloc_size[idx] > 0
                            && alloc_param[idx] == 0)
                            return 0;  /* non-param alloc used as operand */
                    }
                }
    }

    /* Check that all non-aliased, non-dead-retval temps are absent */
    for (b = fn->start; b; b = b->link) {
        int is_ret_block = isret(b->jmp.type);
        Ins *last = (b->nins > 0) ? &b->ins[b->nins - 1] : NULL;
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (rtype(i->to) != RTmp || i->to.val < Tmp0) continue;
            idx = i->to.val - Tmp0;
            if (idx < 0 || idx >= MAX_ALIAS_TEMPS) continue;

            /* Skip alloc instructions — handled above */
            if (i->op == Oalloc4 || i->op == Oalloc8 || i->op == Oalloc16) continue;

            /* Skip storew/storeh into param-shadow alloc slots */
            if ((i->op == Ostorew || i->op == Ostoreh) && !rtype(i->to)) continue;

            /* Skip aliased temps (param copies / copy chains) */
            if (temp_alias[idx] != 0) continue;

            /* Skip dead store temps (slot never read, A-cache serves value).
             * Disabled for Kl — emitstore() does NOT honor temp_is_dead_store
             * for Kl temps (it stores both halves; A is clobbered between low
             * and high), so a Kl temp marked dead-store STILL writes to its
             * slot. Treating it as "absent" here makes can_be_frameless wrongly
             * return true and the slot ends up in caller's frame, where the
             * leaf's write clobbers the caller's locals (chantier A6+A7
             * rectInit/rectSetPos residuals — see
             * .claude/notes/chantiers/a6_a7_leaf_opt_slot_overlap.md). */
            if (idx >= 0 && idx < MAX_ALIAS_TEMPS && temp_is_dead_store[idx]
                && fn->tmp[i->to.val].cls != Kl) continue;

            /* Skip dead return stores */
            if (is_ret_block && i == last && req(i->to, b->jmp.arg)
                && temp_use_count[idx] == 1 && temp_is_retval[idx]) continue;

            /* This temp needs a real stack slot → can't go frameless */
            return 0;
        }
    }
    return 1;
}

/*
 * Count the function's incoming parameter bytes.
 *
 * In leaf_opt mode, alloc_param[]/temp_alias[] hold the per-param negative
 * slot offsets; the "most negative slot" gives us the deepest param and so
 * the total. That path is the original behaviour and still works for
 * frameless wrappers.
 *
 * In non-leaf mode (where leaf_opt is off and the alias tables are empty),
 * fall back to walking Opar* instructions in the start block — those are
 * QBE's canonical representation of incoming parameters and their count is
 * authoritative regardless of whether aliasing got computed. Each param
 * occupies 2 bytes on this target's 16-bit stack.
 *
 * Slots: -2 = first param, -4 = second, etc.
 * Returns total param bytes: e.g. 2 params → 4 bytes.
 */
/* w65816_abi() rewrites every Opar* into an `Oloadsw SLOT(-paroff)`
 * (paroff = 2, 4, 6, ...) at line ~188 of abi.c. By the time emit runs
 * there is no Opar left, so we recover the param count from the most
 * negative slot referenced anywhere in the function. The deepest param
 * dominates the count whether the value was actually used or not — the
 * abi pass emits the load unconditionally and the slot survives DCE
 * because of the implicit ABI contract. */
static int
count_fn_param_bytes_via_slots(Fn *fn)
{
    Blk *b;
    Ins *i;
    int min_slot = 0;
    int a;

    for (b = fn->start; b; b = b->link) {
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            for (a = 0; a < 2; a++) {
                Ref r = i->arg[a];
                if (rtype(r) == RSlot) {
                    int s = rsval(r);
                    if (s < min_slot)
                        min_slot = s;
                }
            }
            if (rtype(i->to) == RSlot) {
                int s = rsval(i->to);
                if (s < min_slot)
                    min_slot = s;
            }
        }
    }
    return min_slot < 0 ? -min_slot : 0;
}

static int
count_fn_param_bytes(Fn *fn)
{
    int min_slot = 0;
    for (int i = 0; i < MAX_ALIAS_TEMPS; i++) {
        if (alloc_param[i] < min_slot)
            min_slot = alloc_param[i];
    }
    for (int i = 0; i < MAX_ALIAS_TEMPS; i++) {
        if (temp_alias[i] < min_slot)
            min_slot = temp_alias[i];
    }
    if (min_slot < 0)
        return -min_slot;
    /* Aliases gave us nothing — this is the non-leaf path where Opar
     * has already been lowered to slot loads. Recover from the
     * negative-slot references the abi pass emits. */
    return count_fn_param_bytes_via_slots(fn);
}

/*
 * Conservative whole-function check: every Ocall in this function lives
 * at the end of a return block, with the call's result being the returned
 * value (or the function returns void).
 *
 * Used as the relaxed leaf_opt gate (see assignment site for the safety
 * argument). We do NOT call detect_block_tail_call here because that
 * function consults framesize and other per-block state which is set
 * later in the pipeline; this is a structural check only.
 *
 * Returns 0 as soon as a non-tail Ocall is found.
 */
static int
all_calls_are_tail(Fn *fn)
{
    Blk *b;
    Ins *i;
    Ins *last;
    int saw_call = 0;

    for (b = fn->start; b; b = b->link) {
        if (b->nins == 0)
            continue;
        last = &b->ins[b->nins - 1];
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (i->op != Ocall)
                continue;
            saw_call = 1;
            /* Must be the very last instruction in its block — anything
             * after it would mean code runs past the call's return. */
            if (i != last)
                return 0;
            /* The block must terminate with a return jump. */
            if (!isret(b->jmp.type))
                return 0;
            /* For non-void returns, the call's result must be the
             * value the block returns. If the function discards the
             * call's result and returns something else, the call's
             * temp is live across "exit" — not actually a tail call. */
            if (b->jmp.type != Jret0 && !req(i->to, b->jmp.arg))
                return 0;
        }
    }
    /* A function with zero Ocalls is a leaf — fn->leaf already covers it,
     * but returning 1 here is harmless (the caller still ANDs with the
     * leaf check). Treat zero-call as a degenerate "all tail" too. */
    (void)saw_call;
    return 1;
}

/*
 * Detect if a block ends with a tail call pattern.
 * Requirements: last instruction is Ocall, block returns the call result
 * (or void), function is frameless, direct call, same arg byte count.
 * Sets tail_call_ins, tail_call_first_arg, tail_call_nargs on success.
 */
static void
detect_block_tail_call(Blk *b, Fn *fn)
{
    Ins *i;
    int nargs, k, callee_bytes, is_same;
    /* C.0 diagnostic: when CC_TRACE_TCO=1, log the gate that rejected
     * each block so we can see exactly why TCO didn't fire. fn->name and
     * b->name uniquely identify the location. No runtime impact when the
     * env var is unset. */
#define TCO_REJECT(reason) do { \
        if (getenv("CC_TRACE_TCO")) \
            fprintf(stderr, "[tco] %s/%s: reject (" reason ")\n", \
                    fn->name, b->name); \
    } while (0)

    tail_call_ins = NULL;
    tail_call_first_arg = NULL;
    tail_call_nargs = 0;
    tail_call_arg_idx = 0;
    tail_call_all_args_same_pos = 0;

    /* Must be a return block */
    if (!isret(b->jmp.type)) {
        TCO_REJECT("not a return block");
        return;
    }

    /* The framesize check that gates emission lives at the very bottom
     * (just before we set tail_call_ins). Running it last lets the
     * earlier rejection messages — "indirect call", "arg not at slot",
     * "callee_bytes mismatch" — fire even on functions that have a
     * frame, which is exactly the population chantier C.2 needs to
     * catalogue. The actual TCO emission still requires framesize=0
     * until C.2.1 lands. */

    /* Find the last instruction — must be Ocall */
    if (b->nins == 0) {
        TCO_REJECT("empty block");
        return;
    }
    i = &b->ins[b->nins - 1];
    if (i->op != Ocall) {
        TCO_REJECT("last insn is not Ocall");
        return;
    }

    /* For non-void returns: call result must be the return value */
    if (b->jmp.type != Jret0) {
        if (!req(i->to, b->jmp.arg)) {
            TCO_REJECT("call result is not the return value");
            return;
        }
    }

    /* Direct call only (not indirect — jml [addr] not safe for TCO) */
    if (rtype(i->arg[0]) != RCon) {
        TCO_REJECT("indirect call (target is not RCon)");
        return;
    }
    {
        Con *c = &fn->con[i->arg[0].val];
        if (c->type != CAddr) {
            TCO_REJECT("call target is not address-typed");
            return;
        }
    }

    /* Count Oarg instructions immediately before the Ocall */
    nargs = 0;
    tail_call_first_arg = &b->ins[b->nins - 1];  /* points to Ocall initially */
    if (b->nins >= 2) {
        for (i = &b->ins[b->nins - 2]; i >= b->ins; i--) {
            if (i->op == Oarg || i->op == Oargsb || i->op == Oargub
                || i->op == Oargsh || i->op == Oarguh) {
                nargs++;
                tail_call_first_arg = i;
            } else {
                break;
            }
        }
    }

    /* TCO byte-position logic assumes 2-byte args. Reject if any arg is
     * Kl (4 bytes) — it'd shift target offsets and we don't lower the
     * 4-byte stack write here. The normal push path handles it. */
    for (i = tail_call_first_arg; i < &b->ins[b->nins - 1]; i++) {
        if ((i->op == Oarg || i->op == Oargsb || i->op == Oargub
             || i->op == Oargsh || i->op == Oarguh) && i->cls == Kl) {
            TCO_REJECT("Kl arg — TCO position logic assumes 2-byte stride");
            return;
        }
    }

    /* Check: callee arg bytes == our param bytes */
    callee_bytes = nargs * 2;
    if (callee_bytes != caller_param_bytes) {
        if (getenv("CC_TRACE_TCO"))
            fprintf(stderr, "[tco] %s/%s: reject "
                    "(callee_bytes=%d != caller_param_bytes=%d)\n",
                    fn->name, b->name, callee_bytes, caller_param_bytes);
        return;
    }

    /* For nargs >= 2: verify all args are already at correct stack positions
     * (no stores needed → no overlap risk). For nargs 0-1: always safe. */
    if (nargs >= 2) {
        k = 0;
        for (i = tail_call_first_arg; i < &b->ins[b->nins - 1]; i++) {
            if (i->op != Oarg && i->op != Oargsb && i->op != Oargub
                && i->op != Oargsh && i->op != Oarguh)
                continue;
            {
                int target_offset = 4 + (nargs - 1 - k) * 2;
                Ref arg_ref = i->arg[0];
                is_same = 0;
                if (rtype(arg_ref) == RTmp && arg_ref.val >= Tmp0) {
                    int idx = arg_ref.val - Tmp0;
                    if (idx >= 0 && idx < MAX_ALIAS_TEMPS && temp_alias[idx] != 0) {
                        int param_offset = PARAM_OFFSET + (-temp_alias[idx]);
                        if (param_offset == target_offset)
                            is_same = 1;
                    }
                }
                if (!is_same) {
                    if (getenv("CC_TRACE_TCO"))
                        fprintf(stderr, "[tco] %s/%s: reject "
                                "(arg %d not at expected slot, target=%d)\n",
                                fn->name, b->name, k, target_offset);
                    return;  /* arg not at same position → overlap risk */
                }
            }
            k++;
        }
    }

    /* Determine if all args are at correct positions (for lazy rep #$20).
     * nargs >= 2: already verified above (would have returned otherwise).
     * nargs == 0: trivially true. nargs == 1: check the single arg. */
    tail_call_all_args_same_pos = 1;
    if (nargs == 1) {
        i = tail_call_first_arg;
        Ref arg_ref = i->arg[0];
        tail_call_all_args_same_pos = 0;
        if (rtype(arg_ref) == RTmp && arg_ref.val >= Tmp0) {
            int idx = arg_ref.val - Tmp0;
            if (idx >= 0 && idx < MAX_ALIAS_TEMPS && temp_alias[idx] != 0) {
                int param_offset = PARAM_OFFSET + (-temp_alias[idx]);
                if (param_offset == 4)  /* target offset for nargs=1: 4+(1-1-0)*2 = 4 */
                    tail_call_all_args_same_pos = 1;
            }
        }
    }

    /* All structural checks pass. The framesize/nargs combinations:
     *
     *   framesize == 0           → original C.1 path (frameless TCO).
     *   framesize > 0, nargs==0  → C.2.1: frame teardown before jml.
     *   framesize > 0, nargs>=1  → C.2.2: args stored to caller-slot at
     *                              `4 + framesize + ...` (still under the
     *                              frame), then teardown lifts SP so the
     *                              callee sees them at the canonical
     *                              `4`, `6`, ... offsets. The Oarg handler
     *                              picks up the framesize-aware target.
     *
     * C.2.2 alloc safety check: if the function contains an Oalloc* the
     * frame holds a local array (or other addressable storage). Any
     * pointer-to-local that the function passes as an outgoing arg
     * becomes a dangling pointer the moment we tear the frame down —
     * the callee may dereference it BEFORE its own pushes overwrite the
     * old frame area, but as soon as the callee or any sub-call pushes
     * deep enough the bytes get clobbered. Concrete victim caught while
     * implementing this: textPrintU16's `char buf[6]; ... textPrint(p)`
     * tail call lost characters mid-string because textPutChar's
     * push/jsl pair overwrote the buffer between successive iterations
     * inside textPrint. Until we add precise alloc-escape tracking
     * (chantier C.2.3 territory) the safe rule is: no C.2.2 if the
     * function has any local alloc. The leaf-level frameless C.1 path
     * is unaffected — it only fires when can_be_frameless() has already
     * vetted the alloc usage. */
    if (framesize > 0 && nargs > 0) {
        Blk *bb;
        Ins *ii;
        for (bb = fn->start; bb; bb = bb->link) {
            for (ii = bb->ins; ii < &bb->ins[bb->nins]; ii++) {
                if (ii->op == Oalloc4 || ii->op == Oalloc8
                    || ii->op == Oalloc16) {
                    if (getenv("CC_TRACE_TCO"))
                        fprintf(stderr, "[tco] %s/%s: c2-candidate "
                                "(framesize=%d, nargs=%d) — function has "
                                "local alloc, declined to avoid escaping "
                                "stack pointer\n",
                                fn->name, b->name, framesize, nargs);
                    return;
                }
            }
        }
    }

    /* Eligible: enable tail call. */
    tail_call_ins = &b->ins[b->nins - 1];
    tail_call_nargs = nargs;
    if (getenv("CC_TRACE_TCO"))
        fprintf(stderr, "[tco] %s/%s: ACCEPT "
                "(framesize=%d, nargs=%d, all_same_pos=%d)\n",
                fn->name, b->name, framesize, nargs,
                tail_call_all_args_same_pos);
#undef TCO_REJECT
}

/* Alloc slot offset tracking - computed from w65816_alloc_size */
static int allocslot[MAX_ALLOC_TEMPS];  /* stack offset for each alloc temp */

/*
 * Get the stack slot offset if this temp is from alloc, -1 otherwise.
 * The offset is into the alloc region of the frame.
 */
static int
getallocslot(Ref r, Fn *fn)
{
    (void)fn;
    if (rtype(r) != RTmp)
        return -1;
    int idx = r.val - Tmp0;
    if (idx >= 0 && idx < MAX_ALLOC_TEMPS && w65816_alloc_size[idx] > 0)
        return allocslot[idx];
    return -1;
}

/* Direct page address for register */
static int
regaddr(int r)
{
    if (r >= R0 && r <= R7)
        return (r - R0) * 2;
    return 0;
}

/* Check if ref is a virtual register (R0-R7) */
static int
isvreg(Ref r)
{
    return rtype(r) == RTmp && r.val >= R0 && r.val <= R7;
}

/*
 * Assign a slot to a temp if not already assigned.
 * Kl temps reserve 2 slots (4 bytes) — chantier A6.
 * Functions with many Kl temps may push framesize > 255; large_frame_mode
 * activates indirect addressing via tcc__fp (chantier A6.8).
 */
static int
maybeassign(Ref r, Fn *fn, int slot)
{
    if (rtype(r) == RTmp && r.val >= Tmp0) {
        if (fn->tmp[r.val].slot < 0) {
            fn->tmp[r.val].slot = slot++;
            if (fn->tmp[r.val].cls == Kl)
                slot++;
        }
    }
    return slot;
}

/*
 * Safe phi coalescing: Only coalesce if the phi argument is:
 * 1. Not used elsewhere in the block that defines it (would lose value)
 * 2. Not itself a phi result (avoid circular dependencies)
 *
 * For safety, we now only coalesce constants and single-use temps that
 * don't conflict with other phis in the same block.
 *
 * Actually, the safest approach is to NOT coalesce at all and rely on
 * explicit phi moves (emitphimoves). This is less efficient but correct.
 */
static void
coalescephi(Phi *p, Fn *fn)
{
    /* Just ensure the phi result has a slot */
    if (rtype(p->to) != RTmp || p->to.val < Tmp0)
        return;

    if (fn->tmp[p->to.val].slot < 0) {
        fn->tmp[p->to.val].slot = fn->slot++;
        if (p->cls == Kl)
            fn->slot++;
    }

    /* Don't coalesce phi arguments - let emitphimoves handle copies */
}

/*
 * Slot colouring (2026-09-27). Until then every temp owned its own slot for
 * the whole function, so a frame was the sum of every temp that ever
 * existed: median 38 bytes, sprite_swarm's main 518, six functions past the
 * 256-byte direct stack-relative reach (large_frame_mode). Temps whose live
 * ranges never overlap can share a slot.
 *
 * Interference, from QBE's liveness (filllive, run before emission):
 *   - a definition interferes with everything live after it;
 *   - and with its own operands: the Kl lowerings write the low half of
 *     the result, then read the operands' high halves (and several ops
 *     read an operand again after a partial write), so a result sharing
 *     an operand's slot would clobber it;
 *   - a phi result interferes with the other phis of its block and with
 *     everything live at the end of each predecessor, where the phi moves
 *     are emitted one after the other (no parallel-copy hazard; the moves
 *     are the same as before, never skipped by an accidental share);
 *   - a Kl add may be folded into its far accesses and not emitted
 *     (far_decomp_all): its operands are then read at the loads, after
 *     the point where the IR sees them die. Conservatively, the operands
 *     of every Kl add inherit all of the add's interferences.
 * Greedy first fit in definition order, Kl temps two slots wide.
 * QBE_NO_SLOT_COLOR=1 falls back to one slot per temp (A/B comparisons).
 */
static void
slot_edge(unsigned long long *adj, int words, int a, int b)
{
    if (a == b || a < Tmp0 || b < Tmp0)
        return;
    adj[(size_t)a * words + b / 64] |= 1ull << (b % 64);
    adj[(size_t)b * words + a / 64] |= 1ull << (a % 64);
}

/* Can the result of `op` be narrow? Only where the emitter never reads
 * back the high half of the temp it is defining: a right shift, a divide,
 * a remainder build their result in place over both halves and stay two
 * words wide (found by the high-half invariant on the first hunt). */
static int
narrow_ok(int op)
{
    switch (op) {
    case Oadd: case Osub: case Oand: case Oor: case Oxor: case Oneg:
    case Omul: case Oshl: case Ocopy:
    case Oextsb: case Oextub: case Oextsh: case Oextuh:
    case Oextsw: case Oextuw:
    case Oload: case Oloadsw: case Oloaduw:
        return 1;
    default:
        return 0;
    }
}

/* Is this instruction a one-word copy of a temp? The extensions that only
 * add a high half nobody reads, or that have none to add. */
static int
word_copy(Ins *i, Fn *fn)
{
    int t = i->to.val;

    if (rtype(i->arg[0]) != RTmp || i->arg[0].val < Tmp0
        || fn->tmp[i->arg[0].val].cls != Kw)
        return 0;
    switch (i->op) {
    case Oextsh: case Oextuh: case Oextsw: case Oextuw:
        break;
    default:
        return 0;
    }
    return i->cls == Kw
           || (t - Tmp0 < MAX_ALLOC_TEMPS && temp_narrow[t - Tmp0]);
}

/* words of frame a temp takes: 2 for a 32-bit one, unless narrow */
#define SLOT_WORDS(fn, t) ((fn)->tmp[t].cls == Kl \
    && !((t) - Tmp0 < MAX_ALLOC_TEMPS && temp_narrow[(t) - Tmp0]) ? 2 : 1)

static int
color_slots(Fn *fn, int base)
{
    int nt = fn->ntmp, words = (nt + 63) / 64;
    unsigned long long *adj;
    int *order, norder = 0, *start, maxslot = base;
    char *seen, *occ, *cross, *addr;
    BSet live[1];
    Blk *b, *pb;
    Ins *i;
    Phi *p, *q;
    int t, u, k, a, n, w, s, changed, pass;
    int mixed, ncalls = 0, want, npa = 0, n2;
    int phi_share = !getenv("QBE_NO_PHI_SHARE");
    int opnd_share = phi_share && !getenv("QBE_NO_OPND_SHARE");
    int *pref;                  /* an argument's phi result */
    struct { int to, arg, hdr; } *pa;   /* hdr: the phi is a loop header's */
    /* A 32-bit add, sub, and, or, xor or copy and an operand of it: the
     * same slot or apart, never half over each other (see below) */
    int kl_share = phi_share && !getenv("QBE_NO_KL_SHARE");
    /* An extension whose result is one word (a Kw, or a narrow Kl) is a
     * copy of its operand: see below. */
    int copy_share = phi_share && !getenv("QBE_NO_COPY_SHARE");
    int *copyof;                /* the temp this one is a copy of */
    struct { int to, arg; } *ex;
    int nex = 0, nins = 0;
    char dpocc[DPF_WORDS + 2];

    adj = calloc((size_t)nt * words, sizeof *adj);
    seen = calloc(nt, 1);
    order = calloc(nt, sizeof *order);
    start = calloc(nt, sizeof *start);
    cross = calloc(nt, 1);
    pref = calloc(nt, sizeof *pref);
    copyof = calloc(nt, sizeof *copyof);
    free(slot_copyof);
    slot_copyof = copyof;
    slot_ncopyof = nt;
    for (b = fn->start, n = 0; b; b = b->link)
        for (p = b->phi; p; p = p->link)
            n += p->narg;
    pa = calloc(n + 1, sizeof *pa);
    for (b = fn->start; b; b = b->link)
        nins += b->nins;
    ex = calloc(2 * (size_t)nins + 1, sizeof *ex);
    /* A 32-bit value that is, or leads by adds and copies to, the address
     * of a load or a store: its add may be folded into the access
     * (far_decomp_all), which then reads the operands where the access is,
     * after the result has been written. Such a result never shares its
     * operand's slot (`str += n; c = *str;` read str + n + n). */
    addr = calloc(nt, 1);
    if (!adj || !seen || !order || !start || !cross || !pref || !copyof || !pa || !ex || !addr)
        die("out of memory");
    for (b = fn->start; b; b = b->link)
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            if (isload(i->op) && rtype(i->arg[0]) == RTmp)
                addr[i->arg[0].val] = 1;
            if (isstore(i->op) && rtype(i->arg[1]) == RTmp)
                addr[i->arg[1].val] = 1;
            if ((i->op == Oblit0 || i->op == Oblit1) && rtype(i->arg[0]) == RTmp)
                addr[i->arg[0].val] = 1;
            if (i->op == Oblit0 && rtype(i->arg[1]) == RTmp)
                addr[i->arg[1].val] = 1;
        }
    for (changed = 1; changed;) {
        changed = 0;
        for (b = fn->start; b; b = b->link)
            for (i = b->ins; i < &b->ins[b->nins]; i++) {
                if (rtype(i->to) != RTmp || !addr[i->to.val]
                    || !(i->op == Oadd || i->op == Osub || i->op == Ocopy))
                    continue;
                for (k = 0; k < 2; k++)
                    if (rtype(i->arg[k]) == RTmp && !addr[i->arg[k].val]) {
                        addr[i->arg[k].val] = 1;
                        changed = 1;
                    }
            }
    }
    for (b = fn->start; b; b = b->link)
        for (p = b->phi; p; p = p->link) {
            int hdr = 0;
            uint q;
            if (rtype(p->to) != RTmp || p->to.val < Tmp0)
                continue;
            for (q = 0; q < b->npred; q++)
                if (b->pred[q]->id >= b->id)
                    hdr = 1;            /* a way in from below: a loop */
            for (n = 0; n < (int)p->narg; n++)
                if (rtype(p->arg[n]) == RTmp && p->arg[n].val >= Tmp0) {
                    pa[npa].to = p->to.val;
                    pa[npa].hdr = hdr;
                    pa[npa++].arg = p->arg[n].val;
                    if (!pref[p->arg[n].val])
                        pref[p->arg[n].val] = p->to.val;
                }
        }
    bsinit(live, nt);

#define NOTE(r) do { if (rtype(r) == RTmp && (r).val >= Tmp0 && !seen[(r).val] \
        && !((r).val - Tmp0 < MAX_ALLOC_TEMPS && temp_noslot[(r).val - Tmp0])) \
        { seen[(r).val] = 1; order[norder++] = (r).val; } } while (0)
    /* definition order, the order the old allocator used */
    for (b = fn->start; b; b = b->link) {
        for (p = b->phi; p; p = p->link) {
            NOTE(p->to);
            for (n = 0; n < (int)p->narg; n++)
                NOTE(p->arg[n]);
        }
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            NOTE(i->to);
            NOTE(i->arg[0]);
            NOTE(i->arg[1]);
        }
        NOTE(b->jmp.arg);
    }
#undef NOTE

    /* Costliest first: QBE's use count weighted by loop depth (fillcost).
     * First fit in definition order gave the direct-page words to
     * whatever a function computes first — its setup — and left the
     * temporaries of a loop further down on the stack. Stable, so that
     * equal costs keep the definition order. QBE_SLOT_ORDER=def restores
     * it. */
    if (!(getenv("QBE_SLOT_ORDER") && strcmp(getenv("QBE_SLOT_ORDER"), "def") == 0)) {
        int x, y;

        for (x = 1; x < norder; x++) {
            int v = order[x];
            unsigned cv = fn->tmp[v].cost;

            for (y = x; y > 0 && fn->tmp[order[y - 1]].cost < cv; y--)
                order[y] = order[y - 1];
            order[y] = v;
        }
    }

    for (b = fn->start; b; b = b->link) {
        bscopy(live, b->out);
        if (rtype(b->jmp.arg) == RTmp)
            bsset(live, b->jmp.arg.val);
        for (i = &b->ins[b->nins]; i != b->ins;) {
            i--;
            if (i->op == Ocall) {
                /* what is live after the call, its result apart, holds
                 * a value across it */
                ncalls++;
                for (u = 0; bsiter(live, &u); u++)
                    if (!(rtype(i->to) == RTmp && (int)i->to.val == u))
                        cross[u] = 1;
            }
            if (rtype(i->to) == RTmp && i->to.val >= Tmp0) {
                t = i->to.val;
                /* A copy interferes with nothing because of its source:
                 * while both live they hold one value, and in SSA neither
                 * is written again (the move that writes a phi source is
                 * on an edge its copy, defined after the phi, cannot be
                 * live across). Sharing the slot leaves `lda S / sta S`,
                 * and frees the slot the copy would have taken. */
                if (copy_share && word_copy(i, fn))
                    copyof[t] = i->arg[0].val;
                for (u = 0; bsiter(live, &u); u++)
                    if (u != copyof[t])
                        slot_edge(adj, words, t, u);
                if (copyof[t]) {
                    ex[nex].to = t;
                    ex[nex++].arg = copyof[t];
                    bsclr(live, t);
                    bsset(live, i->arg[0].val);
                    continue;
                }
                for (k = 0; k < 2; k++) {
                    int word_op = i->op == Oadd || i->op == Osub || i->op == Oand
                                  || i->op == Oor || i->op == Oxor || i->op == Ocopy;
                    if (rtype(i->arg[k]) != RTmp)
                        continue;
                    if (opnd_share && word_op && i->cls == Kw
                        && fn->tmp[i->arg[k].val].cls == Kw)
                        continue;
                    /* A 32-bit one reads each word of its operands before
                     * it writes the same word of its result (low, then
                     * high): the result may take an operand's slot
                     * exactly, which keeps a loop-carried value in place
                     * (the phi move becomes a copy onto itself). Half
                     * over it, it would overwrite the high word it has
                     * yet to read: the pair is kept apart or equal, as a
                     * phi and its argument are. The slot-ownership check
                     * stops the build if a lowering reads a word after
                     * writing it. QBE_NO_KL_SHARE=1 for an A/B. */
                    if (kl_share && word_op && i->cls == Kl && i->arg[k].val >= Tmp0
                        && fn->tmp[i->arg[k].val].cls == Kl && !addr[t]) {
                        ex[nex].to = t;
                        ex[nex++].arg = i->arg[k].val;
                        continue;
                    }
                    slot_edge(adj, words, t, i->arg[k].val);
                }
                bsclr(live, t);
            }
            for (k = 0; k < 2; k++)
                if (rtype(i->arg[k]) == RTmp)
                    bsset(live, i->arg[k].val);
        }
        /* live now holds what is live on entry, phi results included */
        for (p = b->phi; p; p = p->link) {
            if (rtype(p->to) != RTmp)
                continue;
            for (q = b->phi; q; q = q->link)
                if (rtype(q->to) == RTmp)
                    slot_edge(adj, words, p->to.val, q->to.val);
            for (u = 0; bsiter(live, &u); u++)
                slot_edge(adj, words, p->to.val, u);
            for (a = 0; a < (int)p->narg; a++) {
                pb = p->blk[a];
                for (u = 0; bsiter(pb->out, &u); u++) {
                    /* its own argument on this edge may share its slot:
                     * the move is then nothing. Any other reason for the
                     * two to interfere still adds the edge. */
                    if (phi_share && rtype(p->arg[a]) == RTmp
                        && (int)p->arg[a].val == u)
                        continue;
                    slot_edge(adj, words, p->to.val, u);
                }
            }
        }
    }

    /* Kl adds: operands inherit the add's interferences (folded far adds) */
    for (pass = 0, changed = 1; changed && pass < 8; pass++) {
        changed = 0;
        for (b = fn->start; b; b = b->link)
            for (i = b->ins; i < &b->ins[b->nins]; i++) {
                if (i->op != Oadd || i->cls != Kl || rtype(i->to) != RTmp
                    || i->to.val < Tmp0)
                    continue;
                t = i->to.val;
                for (k = 0; k < 2; k++) {
                    if (rtype(i->arg[k]) != RTmp || i->arg[k].val < Tmp0)
                        continue;
                    u = i->arg[k].val;
                    if (cross[t] && !cross[u]) {
                        /* read where the add is used, maybe after a call */
                        cross[u] = 1;
                        changed = 1;
                    }
                    for (n = 0; n < words; n++) {
                        unsigned long long add = adj[(size_t)t * words + n]
                                                 & ~adj[(size_t)u * words + n];
                        if (add) {
                            int x;
                            for (x = n * 64; x < n * 64 + 64 && x < nt; x++)
                                if ((add >> (x % 64) & 1) && x != copyof[u]) {
                                    slot_edge(adj, words, u, x);
                                    changed = 1;
                                }
                        }
                    }
                }
            }
    }

    /* A copy and its source are placed together: the source first, or the
     * copy takes a first-fit slot the source cannot join. */
    for (n = 0; n < norder; n++) {
        int y;

        if (!copyof[order[n]])
            continue;
        for (y = n + 1; y < norder && order[y] != copyof[order[n]]; y++)
            ;
        if (y < norder) {
            int v = order[y];

            memmove(order + n + 1, order + n, (size_t)(y - n) * sizeof *order);
            order[n] = v;
        }
    }

    occ = calloc((size_t)(base + 2 * nt + 4), 1);
    if (!occ)
        die("out of memory");
    /* direct-page temps for a function that calls, and for a leaf that
     * did not fit the direct page whole (leaf_split: emitfn colours it a
     * second time; a leaf that fits has the whole frame there, decided
     * after this), and only while a stack slot number cannot reach DPSLOT */
    mixed = ((ncalls > 0 && !fn->leaf) || leaf_split) && !fn->dynalloc
            && base + 2 * nt + 4 < DPSLOT && !getenv("QBE_NO_DP_TEMPS");
    for (n = 0; n < norder; n++) {
        t = order[n];
        if (fn->tmp[t].slot >= 0) {
            start[t] = fn->tmp[t].slot;
            continue;
        }
        w = SLOT_WORDS(fn, t);
        want = phi_share ? pref[t] : 0;
        memset(occ, 0, (size_t)(base + 2 * nt + 4));
        memset(dpocc, 0, sizeof dpocc);
        for (k = 0; k < n; k++) {
            u = order[k];
            if (adj[(size_t)t * words + u / 64] >> (u % 64) & 1) {
                int su = fn->tmp[u].slot, wu = SLOT_WORDS(fn, u);
                if (su >= DPSLOT) {
                    for (a = 0; a < wu && su - DPSLOT + a < DPF_WORDS; a++)
                        dpocc[su - DPSLOT + a] = 1;
                } else if (su >= 0)
                    for (a = 0; a < wu; a++)
                        occ[su + a] = 1;
            }
        }
        /* the slot of the phi it feeds, or of an argument already placed;
         * then that of an operand or result it may share exactly (ex) */
        for (k = 0; k < 2 + nex; k++) {
            int su;
            if (k < 2 && !want)
                continue;
            u = k == 0 ? want : 0;
            if (k >= 2) {
                if (ex[k - 2].to == t)
                    u = ex[k - 2].arg;
                else if (ex[k - 2].arg == t)
                    u = ex[k - 2].to;
                else
                    continue;
            }
            if (k == 0 && want && fn->tmp[want].slot < 0) {
                /* the phi is not placed yet: another of its arguments */
                for (a = 0; a < npa; a++)
                    if (pa[a].to == want && pa[a].arg != t
                        && fn->tmp[pa[a].arg].slot >= 0) {
                        u = pa[a].arg;
                        break;
                    }
            }
            if (k == 1) {
                /* a phi result: any coloured argument */
                for (a = 0; a < npa; a++)
                    if (pa[a].to == t && fn->tmp[pa[a].arg].slot >= 0) {
                        u = pa[a].arg;
                        break;
                    }
            }
            if (!u || u == t || fn->tmp[u].slot < 0 || SLOT_WORDS(fn, u) != w)
                continue;
            if (adj[(size_t)t * words + u / 64] >> (u % 64) & 1)
                continue;
            su = fn->tmp[u].slot;
            if (su >= DPSLOT) {
                if (!mixed || cross[t] || su - DPSLOT + w > dpf_words())
                    continue;
                for (a = 0; a < w && !dpocc[su - DPSLOT + a]; a++)
                    ;
            } else {
                if (su < base)
                    continue;
                for (a = 0; a < w && !occ[su + a]; a++)
                    ;
            }
            /* and no other partner of t half over it */
            for (n2 = 0; a == w && n2 < npa + nex; n2++) {
                int v, sv;
                int pto = n2 < npa ? pa[n2].to : ex[n2 - npa].to;
                int parg = n2 < npa ? pa[n2].arg : ex[n2 - npa].arg;
                if (pto == t)
                    v = parg;
                else if (parg == t)
                    v = pto;
                else
                    continue;
                sv = fn->tmp[v].slot;
                if (v == t || sv < 0 || (sv == su && SLOT_WORDS(fn, v) == w))
                    continue;
                if (sv < su + w && su < sv + SLOT_WORDS(fn, v))
                    a = -1;
            }
            if (a == w) {
                fn->tmp[t].slot = su;
                if (su < DPSLOT && su + w > maxslot)
                    maxslot = su + w;
                break;
            }
        }
        if (fn->tmp[t].slot >= 0)
            continue;
        /* Not the same slot, then not half of it either: a phi and its
         * argument have no edge between them, and first fit would let two
         * 32-bit ones overlap by one word. */
        for (a = 0; a < npa + nex; a++) {
            int su, wu;
            int pto = a < npa ? pa[a].to : ex[a - npa].to;
            int parg = a < npa ? pa[a].arg : ex[a - npa].arg;
            if (pto == t)
                u = parg;
            else if (parg == t)
                u = pto;
            else
                continue;
            su = fn->tmp[u].slot;
            wu = SLOT_WORDS(fn, u);
            if (u == t || su < 0 || (w == 1 && wu == 1))
                continue;           /* two single words: the same or apart */
            if (su >= DPSLOT) {
                for (k = 0; k < wu && su - DPSLOT + k < DPF_WORDS; k++)
                    dpocc[su - DPSLOT + k] = 1;
            } else
                for (k = 0; k < wu; k++)
                    occ[su + k] = 1;
        }
        if (mixed && !cross[t]) {
            /* first fit in the direct-page block; the stack when it is full */
            for (s = 0; s + w <= dpf_words(); s++)
                if (!dpocc[s] && (w == 1 || !dpocc[s + 1]))
                    break;
            if (s + w <= dpf_words()) {
                fn->tmp[t].slot = DPSLOT + s;
                continue;
            }
        }
        for (s = base; occ[s] || (w == 2 && occ[s + 1]); s++)
            ;
        fn->tmp[t].slot = s;
        if (s + w > maxslot)
            maxslot = s + w;
    }

    /* G1 probe: the candidates of the X/Y colour, by web (a phi and its
     * arguments, a one-word copy and its source), costliest first. A web
     * whose members interfere with one another would need a move: not a
     * candidate. emitfn gives the registers and proves them. */
    xy_n = 0;
    free(xy_k_of);
    xy_k_of = 0;
    xy_ntmp = 0;
    if (!getenv("QBE_NO_XY_COLOUR")) {
        int *web = calloc(nt, sizeof *web), *ok = calloc(nt, 1 + sizeof *ok);
        int *nxt = calloc(nt, sizeof *nxt), *tail = calloc(nt, sizeof *tail);
        int *roots = calloc(nt, sizeof *roots), nroots = 0;
        unsigned *wcost = calloc(nt, sizeof *wcost);
        int x, y, r;
        unsigned char *useful;

        xy_k_of = malloc(nt * sizeof *xy_k_of);
        if (!web || !ok || !wcost || !xy_k_of || !nxt || !tail || !roots)
            die("out of memory");
        xy_ntmp = nt;
        for (t = 0; t < nt; t++) {
            xy_k_of[t] = -1;
            web[t] = t;
            nxt[t] = -1;            /* a web's members, a list from its root */
            tail[t] = t;
            ok[t] = t >= Tmp0 && fn->tmp[t].slot >= 0 && !cross[t]
                    && (fn->tmp[t].cls == Kw
                        || (fn->tmp[t].cls == Kl && t - Tmp0 < MAX_ALLOC_TEMPS
                            && temp_narrow[t - Tmp0]))
                    && !(t - Tmp0 < MAX_ALLOC_TEMPS && temp_noslot[t - Tmp0]);
        }
#define XY_FIND(v) xy_find(web, (v))
        /* join a phi and its argument, a copy and its source, unless the
         * two sets would then hold values live together: one temp that is
         * the argument of two phis (`i + 1` feeding both `i` and the inner
         * `j = i + 1`) must not make the two counters one web; the pair
         * left apart is an ordinary move (emit_one_phimove) */
        for (a = 0; a < npa + nt; a++) {
            int pt, pg, ok2 = 1;
            if (a < npa) {
                pt = pa[a].to;
                pg = pa[a].arg;
            } else {
                pt = a - npa;
                if (pt < Tmp0 || !copyof[pt])
                    continue;
                pg = copyof[pt];
            }
            x = XY_FIND(pt); y = XY_FIND(pg);
            if (x == y)
                continue;
            for (t = x; ok2 && t >= 0; t = nxt[t])
                for (u = y; u >= 0; u = nxt[u])
                    if (adj[(size_t)t * words + u / 64] >> (u % 64) & 1) {
                        ok2 = 0;
                        break;
                    }
            if (ok2) {
                web[y] = x;
                nxt[tail[x]] = y;
                tail[x] = tail[y];
            }
        }
        /* a web is a candidate when every member is, no two interfere,
         * and one of them is what a register is for: carried round a loop
         * (a phi), or the index of an access (a value read once, right
         * after it is made, gains nothing in X) */
        useful = calloc(nt, 1);
        if (!useful)
            die("out of memory");
        /* a phi its web holds whole (no move); 16 when it is not a loop
         * header's (the merge of an `if`, `d = d < 0 ? -d : d`): in X it
         * would evict the index the text rules keep there (below) */
        for (a = 0; a < npa; a++)
            if (XY_FIND(pa[a].to) == XY_FIND(pa[a].arg)) {
                useful[pa[a].to] |= 1 | (pa[a].hdr ? 64 : 16);
                useful[pa[a].arg] |= 1 | (pa[a].hdr ? 64 : 16);
            }
        for (x = 0; x < nt - Tmp0 && x < MAX_ALIAS_TEMPS; x++) {
            Ref ri = far_decomp_idx[x];
            if (far_decomp_kind[x] == FAR_NONE)
                continue;
            if (far_decomp_kind[x] != FAR_SYM_IDX && far_decomp_kind[x] != FAR_BASE_IDX)
                ri = R;             /* the kinds that set an index temp */
            /* and which register it wants: Y for `[tcc__r9],y`, X for
             * a long-indexed or near-pointer access (no long,y) */
            if (far_decomp_kind[x] == FAR_NEAR_DEREF)
                useful[x + Tmp0] |= 1 | 4;
            if (rtype(ri) == RTmp && ri.val >= Tmp0 && (int)ri.val < nt)
                useful[ri.val] |= 1 | 32 | (far_decomp_kind[x] == FAR_BASE_IDX ? 8
                                            : far_decomp_kind[x] == FAR_SYM_IDX
                                              && near_indexed[x] != NEAR_SYM ? 4 : 0);
        }
        /* an access to a FAR or const object through `sym + index` is long
         * even when the address is a plain symbol's form (emit_far_operand) */
        for (b = fn->start; b; b = b->link)
            for (i = b->ins; i < &b->ins[b->nins]; i++) {
                Ref ad = isload(i->op) ? i->arg[0] : isstore(i->op) ? i->arg[1] : R;
                int ax = far_addr_idx(ad);
                if (ax < 0 || ax >= nt - Tmp0 || far_decomp_kind[ax] != FAR_SYM_IDX
                    || (near_indexed[ax] == NEAR_SYM && (i->volat & 6) == 0))
                    continue;
                if (rtype(far_decomp_idx[ax]) == RTmp && far_decomp_idx[ax].val >= Tmp0
                    && (int)far_decomp_idx[ax].val < nt)
                    useful[far_decomp_idx[ax].val] |= 4;
            }
        for (x = 0; x < nt - Tmp0 && x < MAX_ALIAS_TEMPS; x++) {
            Ref rb = far_decomp_base[x];
            if (far_decomp_kind[x] == FAR_NONE)
                continue;
            if (far_decomp_kind[x] == FAR_BASE_CON && near_indexed[x] == NEAR_PTR
                && rtype(rb) == RTmp && rb.val >= Tmp0 && (int)rb.val < nt)
                useful[rb.val] |= 1 | 4;
        }
        for (t = Tmp0; t < nt; t++) {
            r = XY_FIND(t);
            if (!ok[t])
                ok[r] = 0;
            if (useful[t])
                useful[r] |= 2 | (useful[t] & (12 | 16 | 32 | 64));
            wcost[r] += fn->tmp[t].cost;
        }
        for (t = Tmp0; t < nt; t++)
            if (XY_FIND(t) == t && ok[t] && (useful[t] & 2) && wcost[t] > 0)
                roots[nroots++] = t;
        /* costliest webs first (stable: equal costs in temp order), while
         * XY_MAX members fit; the members of a web never interfere (the
         * joins above refuse it) */
        for (x = 1; x < nroots; x++) {
            int v = roots[x];
            for (y = x; y > 0 && wcost[roots[y - 1]] < wcost[v]; y--)
                roots[y] = roots[y - 1];
            roots[y] = v;
        }
        for (r = 0; r < nroots; r++) {
            int best = roots[r], cnt = 0;
            for (t = best; t >= 0; t = nxt[t])
                cnt++;
            if (xy_n + cnt > XY_MAX)
                continue;
            for (t = best; t >= 0; t = nxt[t]) {
                    xy_tmp[xy_n] = t;
                    xy_web[xy_n] = best;
                    xy_orig[xy_n] = fn->tmp[t].slot;
                    xy_reg[xy_n] = 0;
                    xy_tried[xy_n] = 0;
                    xy_pref[xy_n] = (useful[best] & 12) == 8 ? 2 : 1;
                    /* a register that would only be copied into the other
                     * one at each access (`tyx` for a long index, `txy`
                     * for `[tcc__r9],y`) gains nothing over the slot the
                     * text rules already keep in X or Y: not tried */
                    xy_ban0[xy_n] = (useful[best] & 4 ? 2 : 0)
                                    | ((useful[best] & 12) == 8 ? 1 : 0);
                    xy_ubits[xy_n] = useful[best];
                    xy_k_of[t] = xy_n++;
                }
        }
#undef XY_FIND
        /* the interference the registers need: between candidates */
        for (x = 0; x < xy_n; x++)
            for (y = 0; y < xy_n; y++)
                xy_adj[x][y] = x != y && (adj[(size_t)xy_tmp[x] * words + xy_tmp[y] / 64]
                                          >> (xy_tmp[y] % 64) & 1);
        free(web);
        free(ok);
        free(wcost);
        free(useful);
        free(nxt);
        free(tail);
        free(roots);
    }
    free(occ);
    free(pref);
    free(pa);
    free(ex);
    free(addr);
    free(cross);
    free(adj);
    free(seen);
    free(order);
    free(start);
    return maxslot;
}

/*
 * Assign stack slots to all unassigned temps.
 * Called before emission when skiprega is set.
 * Must handle ALL refs (destinations and operands) since
 * optimization passes may create new temps.
 *
 * IMPORTANT: Process phi nodes first and coalesce their arguments
 * so that phi argument writes update the phi result directly.
 */
static int
assignslots(Fn *fn)
{
    Blk *b;
    Ins *i;
    Phi *p;
    int n;
    int maxslot = fn->slot;

    if (!getenv("QBE_NO_SLOT_COLOR"))
        return color_slots(fn, fn->slot);

    /* First pass: coalesce phi arguments with their results */
    for (b = fn->start; b; b = b->link) {
        for (p = b->phi; p; p = p->link) {
            coalescephi(p, fn);
        }
    }

    /* Update maxslot after phi coalescing */
    maxslot = fn->slot;

    /* Second pass: assign remaining slots */
    for (b = fn->start; b; b = b->link) {
        /* Process phi nodes - result already handled, check args */
        for (p = b->phi; p; p = p->link) {
            maxslot = maybeassign(p->to, fn, maxslot);
            for (n = 0; n < (int)p->narg; n++)
                maxslot = maybeassign(p->arg[n], fn, maxslot);
        }
        /* Process instructions */
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            maxslot = maybeassign(i->to, fn, maxslot);
            maxslot = maybeassign(i->arg[0], fn, maxslot);
            maxslot = maybeassign(i->arg[1], fn, maxslot);
        }
        /* Process jump arguments */
        maxslot = maybeassign(b->jmp.arg, fn, maxslot);
    }
    return maxslot;
}

/*
 * Load value into accumulator
 * sp_adjust: additional offset to add for stack-relative loads
 *            (used during argument pushing when SP has already changed)
 */
static void
emitload_adj(Ref r, Fn *fn, int sp_adjust)
{
    Con *c;
    int slot;

    if (acache_has(r)) {
        last_load_emitted = 0;
        return;
    }
    if (xy_of(r)) {
        /* G1 probe: N and Z of the value, as the load gave them; with an
         * 8-bit accumulator the low byte, as `lda` would */
        xy_assert_use(r);
        fprintf(outf, xy_of(r) == 1 ? "\ttxa\n" : "\ttya\n");
        last_load_emitted = 1;
        acache_invalidate();
        return;
    }

    switch (rtype(r)) {
    case RTmp:
        if (r.val >= R0 && r.val <= R7) {
            /* Virtual register - direct page */
            fprintf(outf, "\tlda.b $%02X\n", regaddr(r.val));
        } else if (r.val >= Tmp0) {
            /* Check for leaf-opt alias to param slot. Disabled for Kl —
             * the alias slot is 16-bit, can't carry the high half. */
            int idx = r.val - Tmp0;
            if (alias_opt && idx >= 0 && idx < MAX_ALIAS_TEMPS
                && temp_alias[idx] != 0 && fn->tmp[r.val].cls != Kl) {
                int neg_slot = temp_alias[idx];
                emit_stack_load(framesize + PARAM_OFFSET + (-neg_slot), sp_adjust);
            } else {
                /* Spilled temp */
                slot = fn->tmp[r.val].slot;
                slot_read(r, 0, fn);
                if (slot >= 0)
                    emit_stack_load(SOFF(slot), sp_adjust);
                else if (idx >= 0 && idx < MAX_ALLOC_TEMPS && temp_noslot[idx])
                    err("internal compiler error: %%%s has no stack slot and is "
                        "read from the stack in %s (its value was expected in A; "
                        "compiler/qbe/w65816/emit.c, temp_noslot)",
                        fn->tmp[r.val].name, fn->name);
                else
                    fprintf(outf, "\t; unallocated temp %u\n", r.val);
            }
        } else {
            fprintf(outf, "\t; unknown temp %u\n", r.val);
        }
        break;
    case RCon:
        c = &fn->con[r.val];
        if (amode_8bit && !getenv("QBE_WIDTH_FAULT")) {
            /* An immediate's size is the accumulator's: `lda.w #` with an
             * 8-bit A is two bytes the CPU reads as `lda #lo`, then the
             * high byte run as an opcode. The one caller with an 8-bit A
             * is a byte store after another (Ostoreb leaves A narrow), and
             * it stores the low byte: load that, as an 8-bit immediate.
             * QBE_WIDTH_FAULT=1 skips this (width_guard must stop it). */
            if (c->type == CBits)
                fprintf(outf, "\tlda #%d\n", (int)(c->bits.i & 0xFF));
            else if (c->type == CAddr) {
                fprintf(outf, "\tlda.b #<(%s", stripsym(str(c->sym.id)));
                if (c->bits.i)
                    fprintf(outf, "+%d", (int)c->bits.i);
                fprintf(outf, ")\n");
            }
        } else if (c->type == CBits) {
            fprintf(outf, "\tlda.w #%d\n", (int)(c->bits.i & 0xFFFF));
        } else if (c->type == CAddr) {
            fprintf(outf, "\tlda.w #%s", stripsym(str(c->sym.id)));
            if (c->bits.i)
                fprintf(outf, "+%d", (int)c->bits.i);
            fprintf(outf, "\n");
        }
        break;
    case RSlot:
        slot = rsval(r);
        if (slot < 0) {
            /* Negative slot = parameter from caller's frame */
            /* Stack layout after prologue (framesize F):
             *   S+1 to S+F: local frame (F bytes)
             *   S+(F+1): PCL  }
             *   S+(F+2): PCH  } JSL return address (3 bytes)
             *   S+(F+3): PBR  }
             *   S+(F+4): first param low byte
             *   S+(F+5): first param high byte
             * slot=-2 means first param, slot=-4 means second, etc.
             * Offset = framesize + 4 + (-slot) - 2 = framesize + PARAM_OFFSET + (-slot)
             */
            emit_stack_load(framesize + PARAM_OFFSET + (-slot), sp_adjust);
        } else {
            /* Positive slot = local variable in our frame */
            emit_stack_load(SOFF(slot), sp_adjust);
        }
        break;
    default:
        fprintf(outf, "\t; unknown ref type %d\n", rtype(r));
        break;
    }
    /* After loading, A changed — invalidate any stale cache entry.
     * The cache will be properly set by emitstore() after the
     * instruction finishes computing and stores its result.
     */
    last_load_emitted = 1;
    acache_invalidate();
}

/* Convenience wrapper for normal loads (no SP adjustment) */
static void
emitload(Ref r, Fn *fn)
{
    emitload_adj(r, fn, 0);
}

/*
 * Store accumulator
 */
static void
emitstore(Ref r, Fn *fn)
{
    int slot;
    int stored = 0;

    if (req(r, R))
        return;

    if (xy_of(r)) {
        /* G1 probe. With an 8-bit accumulator `tax` copies the hidden
         * byte too: refused. */
        int k = xy_k_of[r.val];
        if (amode_8bit)
            xy_fail[k] |= 1, xy_why[k] |= 2;
        xy_note_def(r);
        fprintf(outf, xy_of(r) == 1 ? "\ttax\n" : "\ttay\n");
        xy_shadow_store(r);
        if (xy_of(r) == 1)
            x_invalidate();
        acache_set(r);
        return;
    }

    /* Leaf opt: skip store to aliased temp (A already has the value).
     * Disabled for Kl — the alias mechanism tracks a single 16-bit slot
     * and can't represent the high half of a 4-byte value. */
    if (alias_opt && rtype(r) == RTmp && r.val >= Tmp0
        && fn->tmp[r.val].cls != Kl) {
        int idx = r.val - Tmp0;
        if (idx >= 0 && idx < MAX_ALIAS_TEMPS && temp_alias[idx] != 0) {
            if (getenv("QBE_DBG_DEAD")) fprintf(stderr, "ELIDE leaf-alias tmp%d\n", idx);
            acache_set(r);
            return;
        }
    }

    /* Dead store elimination: skip store when temp's slot is never read.
     * Disabled for Kl temps — the opt assumes the value stays in A for the
     * next consumer, but Kl handling necessarily clobbers A (to load/store
     * the high half) between definition and use. */
    if (rtype(r) == RTmp && r.val >= Tmp0 && fn->tmp[r.val].cls != Kl) {
        int idx = r.val - Tmp0;
        if (idx >= 0 && idx < MAX_ALIAS_TEMPS && temp_is_dead_store[idx]) {
            acache_set(r);
            return;
        }
    }

    /* Dead return store elimination: skip store when temp is only used as
     * retval. Disabled for Kl — same A-clobber rationale as the other opts. */
    if (skip_dead_retstore_temp >= 0 && rtype(r) == RTmp && r.val >= Tmp0
        && fn->tmp[r.val].cls != Kl) {
        int idx = r.val - Tmp0;
        if (idx == skip_dead_retstore_temp) {
            if (getenv("QBE_DBG_DEAD")) fprintf(stderr, "ELIDE retstore tmp%d\n", idx);
            acache_set(r);
            return;
        }
    }

    switch (rtype(r)) {
    case RTmp:
        if (r.val >= R0 && r.val <= R7) {
            fprintf(outf, "\tsta.b $%02X\n", regaddr(r.val));
            stored = 1;
        } else if (r.val >= Tmp0) {
            slot = fn->tmp[r.val].slot;
            if (slot >= 0) {
                emit_stack_store(SOFF(slot), 0);
                slot_wrote(r, 0);
                stored = 1;
            } else if (getenv("QBE_DBG_DEAD")) {
                fprintf(stderr, "SILENT-NOSLOT tmp%d\n", r.val - Tmp0);
            }
        }
        break;
    case RSlot:
        slot = rsval(r);
        if (slot < 0)
            emit_stack_store(framesize + PARAM_OFFSET + (-slot), 0);
        else
            emit_stack_store(SOFF(slot), 0);
        stored = 1;
        break;
    default:
        break;
    }
    /* After sta, A still holds the stored value — set cache */
    if (stored)
        acache_set(r);
}

/*
 * Emit ALU second operand
 */
static void
emitop2(char *op, Ref r, Fn *fn)
{
    Con *c;
    int slot;

    switch (rtype(r)) {
    case RTmp:
        if (r.val >= R0 && r.val <= R7) {
            fprintf(outf, "\t%s.b $%02X\n", op, regaddr(r.val));
        } else if (r.val >= Tmp0) {
            /* Check for leaf-opt alias to param slot */
            int idx = r.val - Tmp0;
            if (alias_opt && idx >= 0 && idx < MAX_ALIAS_TEMPS && temp_alias[idx] != 0) {
                int neg_slot = temp_alias[idx];
                emit_stack_op(op, framesize + PARAM_OFFSET + (-neg_slot), 0);
            } else {
                slot = fn->tmp[r.val].slot;
                slot_read(r, 0, fn);
                if (slot >= 0)
                    emit_stack_op(op, SOFF(slot), 0);
                else if (idx >= 0 && idx < MAX_ALLOC_TEMPS && temp_noslot[idx])
                    err("internal compiler error: %%%s has no stack slot and is "
                        "an operand read from the stack in %s "
                        "(compiler/qbe/w65816/emit.c, temp_noslot)",
                        fn->tmp[r.val].name, fn->name);
            }
        }
        break;
    case RCon:
        c = &fn->con[r.val];
        if (c->type == CBits) {
            fprintf(outf, "\t%s.w #%d\n", op, (int)(c->bits.i & 0xFFFF));
        } else if (c->type == CAddr) {
            fprintf(outf, "\t%s.w #%s", op, stripsym(str(c->sym.id)));
            if (c->bits.i)
                fprintf(outf, "+%d", (int)c->bits.i);
            fprintf(outf, "\n");
        }
        break;
    case RSlot:
        slot = rsval(r);
        if (slot < 0)
            emit_stack_op(op, framesize + PARAM_OFFSET + (-slot), 0);
        else
            emit_stack_op(op, SOFF(slot), 0);
        break;
    default:
        break;
    }
}

/*
 * Emit shift+add/sub body for inline multiply by base (2..15).
 * Assumes A is loaded with the value and tcc__r9 holds a copy.
 * Result left in A.
 */
static void
emit_mul_body(FILE *outf, int base)
{
    switch (base) {
    case 2:
        fprintf(outf, "\tasl a\n");
        break;
    case 3: /* x*3 = x*2 + x */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tclc\n");
        fprintf(outf, "\tadc.b tcc__r9\n");
        break;
    case 4:
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        break;
    case 5: /* x*5 = x*4 + x */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tclc\n");
        fprintf(outf, "\tadc.b tcc__r9\n");
        break;
    case 6: /* x*6 = x*3 * 2 */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tclc\n");
        fprintf(outf, "\tadc.b tcc__r9\n");
        fprintf(outf, "\tasl a\n");
        break;
    case 7: /* x*7 = x*8 - x */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tsec\n");
        fprintf(outf, "\tsbc.b tcc__r9\n");
        break;
    case 8:
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        break;
    case 9: /* x*9 = x*8 + x */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tclc\n");
        fprintf(outf, "\tadc.b tcc__r9\n");
        break;
    case 10: /* x*10 = x*5 * 2 */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tclc\n");
        fprintf(outf, "\tadc.b tcc__r9\n");
        fprintf(outf, "\tasl a\n");
        break;
    case 11: /* x*11 = x*3*4 - x */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tclc\n");
        fprintf(outf, "\tadc.b tcc__r9\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tsec\n");
        fprintf(outf, "\tsbc.b tcc__r9\n");
        break;
    case 12: /* x*12 = x*3 * 4 */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tclc\n");
        fprintf(outf, "\tadc.b tcc__r9\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        break;
    case 13: /* x*13 = x*3*4 + x */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tclc\n");
        fprintf(outf, "\tadc.b tcc__r9\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tclc\n");
        fprintf(outf, "\tadc.b tcc__r9\n");
        break;
    case 14: /* x*14 = (x*8 - x) * 2 */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tsec\n");
        fprintf(outf, "\tsbc.b tcc__r9\n");
        fprintf(outf, "\tasl a\n");
        break;
    case 15: /* x*15 = x*16 - x */
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tasl a\n");
        fprintf(outf, "\tsec\n");
        fprintf(outf, "\tsbc.b tcc__r9\n");
        break;
    }
}

/*
 * Emit instruction
 */
/*
 * A 32-bit right shift by 8 to 15, the whole byte as byte moves
 * (shr or sar; the remaining 0..7 bits are left to the caller's loop):
 *     lo' = (lo >> 8) | (hi << 8)      hi' = hi >> 8 (shr) / sext(hi >> 8) (sar)
 * Both halves of r0 are read before the half of `to` they could share is
 * written. Clobbers A and X.
 */
static void
emit_kl_shift_byte(Ref to, Ref r0, int arith, Fn *fn)
{
    emitload(r0, fn);
    fprintf(outf, "\txba\n");
    fprintf(outf, "\tand.w #$00FF\n");
    emitstore(to, fn);
    emit_load_high(r0, fn, 0);
    fprintf(outf, "\txba\n");
    fprintf(outf, "\ttax\n");
    fprintf(outf, "\tand.w #$00FF\n");
    if (arith) {
        fprintf(outf, "\tcmp.w #$0080\n");
        fprintf(outf, "\tbcc +\n");
        fprintf(outf, "\tora.w #$FF00\n");
        fprintf(outf, "+\n");
    }
    emit_store_high(to, fn);
    fprintf(outf, "\ttxa\n");
    fprintf(outf, "\tand.w #$FF00\n");
    emitop2("ora", to, fn);
    emitstore(to, fn);
}

static void
emitins(Ins *i, Fn *fn)
{
    Ref r0, r1;
    Con *c;
    int bw;

    r0 = i->arg[0];
    r1 = i->arg[1];

    if (getenv("QBE_DBG_DEAD"))
        fprintf(outf, "\t; IR op=%d to=t%d a0=t%d a1=t%d\n", i->op,
                rtype(i->to) == RTmp ? i->to.val : -1,
                rtype(r0) == RTmp ? r0.val : -1,
                rtype(r1) == RTmp ? r1.val : -1);

    /* Ensure 16-bit A mode before each instruction.
     * Byte operations (Ostoreb, Oloadsb, Oloadub) switch to 8-bit internally.
     * This allows consecutive byte ops to stay in 8-bit mode (emit_rep20 is
     * a no-op when already in 16-bit mode).
     */
    switch (i->op) {
    case Ostoreb:
    case Oloadsb:
    case Oloadub:
        /* These manage their own mode — don't force 16-bit */
        break;
    default:
        emit_rep20();
        break;
    }
    /* B2: the tcc__r9 cache survives only across loads and stores —
     * anything else may scribble tcc__r9 (Kl arithmetic, mul bodies,
     * indirect calls) or write the staged temp (phi copies). */
    switch (i->op) {
    case Oloadsb: case Oloadub: case Oloadsh: case Oloaduh:
    case Oloadsw: case Oloaduw: case Oload:
    case Ostoreb: case Ostoreh: case Ostorew: case Ostorel:
        break;
    case Omul:
        /* by 0, 1 or a power of two: shifts, both classes (the index of
         * an array access, `i * 2`) */
        if (rtype(r1) == RCon && fn->con[r1.val].type == CBits) {
            int64_t v = fn->con[r1.val].bits.i;
            if (v >= 0 && v < (1LL << 31) && (v & (v - 1)) == 0) {
                if (r9_valid && req(i->to, r9_ref))
                    r9_invalidate();
                break;
            }
        }
        /* fall through: a multiply body uses tcc__r9 as scratch */
    case Odiv: case Oudiv: case Orem: case Ourem:
        /* a runtime helper (__mul16, __div16, tcc_mul32...) may */
    case Ocall:
    case Oalloc4: case Oalloc8: case Oalloc16:
        r9_invalidate();
        break;
    default:
        /* Arithmetic, logic, shifts, copies, comparisons and extensions
         * load and store A and X, never tcc__r9: the staged pointer
         * survives them, unless the instruction defines that very temp.
         * A loop reading q[0], q[1], q[2] staged q again before each read,
         * across the `asl a / tax` of an index (a game's text-on-texture
         * column, 2026-10-16). */
        if (r9_valid && req(i->to, r9_ref))
            r9_invalidate();
        break;
    }

    switch (i->op) {
    case Oadd:
        /* === A7.5: Kl pair add with carry propagation ===
         *
         * Narrowing fast path: when the result temp is addr_only (used
         * exclusively as the address operand of bank-discarding loads or
         * stores), the high half is dead at every consumer — skip it. */
        if (i->cls == Kl && farptr_step(i, fn))
            break;                      /* lot E1: low word only */
        if (i->cls == Kl) {
            int skip_high = ref_to_is_addr_only(i->to);
            emitload(r0, fn);
            fprintf(outf, "\tclc\n");
            emitop2("adc", r1, fn);
            emitstore(i->to, fn);
            if (!skip_high) {
                emit_load_high(r0, fn, 0);
                emitop2_high("adc", r1, fn);  /* no clc — carry from low half */
                emit_store_high(i->to, fn);
            }
            acache_invalidate();
            break;
        }
        /* INC/DEC optimization: inc a (2 cyc) vs clc;adc #1 (5 cyc) */
        if (rtype(r1) == RCon && fn->con[r1.val].type == CBits
            && (fn->con[r1.val].bits.i & 0xFFFF) == 1) {
            emitload(r0, fn);
            fprintf(outf, "\tinc a\n");
        } else if (rtype(r0) == RCon && fn->con[r0.val].type == CBits
            && (fn->con[r0.val].bits.i & 0xFFFF) == 1) {
            emitload(r1, fn);  /* commutative: swap */
            fprintf(outf, "\tinc a\n");
        } else if (rtype(r1) == RCon && fn->con[r1.val].type == CBits
            && (fn->con[r1.val].bits.i & 0xFFFF) == 0xFFFF) {
            emitload(r0, fn);  /* add -1 = dec */
            fprintf(outf, "\tdec a\n");
        } else if (rtype(r0) == RCon && fn->con[r0.val].type == CBits
            && (fn->con[r0.val].bits.i & 0xFFFF) == 0xFFFF) {
            emitload(r1, fn);  /* commutative: swap, add -1 = dec */
            fprintf(outf, "\tdec a\n");
        /* Commutative swap: if r1 is in A-cache, use it as the loaded operand */
        } else if (acache_has(r1) && !acache_has(r0)) {
            emitload(r1, fn);  /* A-cache hit, no emission */
            fprintf(outf, "\tclc\n");
            emitop2("adc", r0, fn);
        } else {
            emitload(r0, fn);
            fprintf(outf, "\tclc\n");
            emitop2("adc", r1, fn);
        }
        emitstore(i->to, fn);
        break;

    case Osub:
        /* === A7.5: Kl pair sub with borrow propagation === */
        if (i->cls == Kl && farptr_step(i, fn))
            break;                      /* lot E1: low word only */
        if (i->cls == Kl) {
            int skip_high = ref_to_is_addr_only(i->to);
            emitload(r0, fn);
            fprintf(outf, "\tsec\n");
            emitop2("sbc", r1, fn);
            emitstore(i->to, fn);
            if (!skip_high) {
                emit_load_high(r0, fn, 0);
                emitop2_high("sbc", r1, fn);  /* no sec — borrow from low half */
                emit_store_high(i->to, fn);
            }
            acache_invalidate();
            break;
        }
        /* DEC optimization: dec a (2 cyc) vs sec;sbc #1 (5 cyc) */
        if (rtype(r1) == RCon && fn->con[r1.val].type == CBits
            && (fn->con[r1.val].bits.i & 0xFFFF) == 1) {
            emitload(r0, fn);
            fprintf(outf, "\tdec a\n");
        } else if (rtype(r1) == RCon && fn->con[r1.val].type == CBits
            && (fn->con[r1.val].bits.i & 0xFFFF) == 0xFFFF) {
            emitload(r0, fn);  /* sub -1 = inc */
            fprintf(outf, "\tinc a\n");
        } else {
            emitload(r0, fn);
            fprintf(outf, "\tsec\n");
            emitop2("sbc", r1, fn);
        }
        emitstore(i->to, fn);
        break;

    case Opack:
        /* mark_pack: A = r0's low byte : r1's low byte. r0 on 16 bits,
         * its low byte to B; r1 on 8 bits, A's low byte alone. The
         * A-cache is dropped between: what it held is in B now. */
        emitload(r0, fn);
        fprintf(outf, "\txba\n");
        acache_invalidate();
        emit_sep20();
        emitload(r1, fn);
        emit_rep20();
        acache_invalidate();
        emitstore(i->to, fn);
        break;

    case Obswap:
        /* mark_bswap: the two bytes of a 16-bit word exchanged */
        emitload(r0, fn);
        fprintf(outf, "\txba\n");
        acache_invalidate();
        emitstore(i->to, fn);
        break;

    case Oneg:
        /* === Kl (32-bit) negate: two's complement on 32 bits ===
         * low_result  = ~low(x) + 1  (carry out if low(x) was 0)
         * high_result = ~high(x) + carry_from_low
         * Uses ADC (not INC) so the carry from the low half propagates
         * cleanly into the high half. `lda` and `sta` instructions
         * preserve C, so the carry chain is intact between the two
         * halves' operations. */
        if (i->cls == Kl) {
            emitload(r0, fn);
            fprintf(outf, "\teor.w #$FFFF\n");
            fprintf(outf, "\tclc\n");
            fprintf(outf, "\tadc.w #1\n");
            emitstore(i->to, fn);
            if (!ref_to_is_addr_only(i->to)) {   /* see Oand */
                emit_load_high(r0, fn, 0);
                fprintf(outf, "\teor.w #$FFFF\n");
                fprintf(outf, "\tadc.w #0\n");
                emit_store_high(i->to, fn);
            }
            acache_invalidate();
            break;
        }
        /* Negate: result = -value = ~value + 1 (two's complement) */
        emitload(r0, fn);
        fprintf(outf, "\teor.w #$FFFF\n");
        fprintf(outf, "\tinc a\n");
        emitstore(i->to, fn);
        break;

    case Omul:
        /* === Kl: 32-bit multiply via __mul32 runtime helper ===
         * For two's-complement, low N bits of a*b are identical for signed
         * and unsigned interpretation, so the truncated 32-bit result is
         * the same regardless of class signedness.
         *
         * ABI matches __mul16 (right-to-left for the binary op):
         *   - push r1 first (high then low, per Kl arg convention)
         *   - push r0 second (high then low)
         *   - jsl __mul32
         *   - cleanup 8 bytes
         *   - A holds result low 16; mul32_hi holds result high 16
         *
         * Constant fast paths: x*0, x*1, x*pow2. cproc emits a Kl mul
         * for every array index post-A1-followup-flip (the index is
         * widened to Kl then multiplied by sizeof(elem) for the
         * pointer math), and the most common case is *2 / *4 / *8 for
         * u16 / u32 / u64 element types — these MUST fold to shifts
         * or we pay ~250 cycles per array access. */
        if (i->cls == Kl && rtype(r1) == RCon
            && fn->con[r1.val].type == CBits) {
            int64_t val = fn->con[r1.val].bits.i;
            if (val == 0) {
                fprintf(outf, "\tlda.w #0\n");
                emitstore(i->to, fn);
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            if (val == 1) {
                emitload(r0, fn);
                emitstore(i->to, fn);
                emit_load_high(r0, fn, 0);
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            /* Power-of-2: emit Oshl Kl by log2(val). Reuses the
             * cross-half asl/rol path from the Oshl Kl handler. */
            if (val > 0 && val < (1LL << 31) && (val & (val - 1)) == 0) {
                int cnt = 0;
                int64_t v = val;
                while (v > 1) { v >>= 1; cnt++; }
                int skip_high = ref_to_is_addr_only(i->to);
                if (skip_high) {
                    /* addr_only narrowing: dest's high half is dead at every
                     * consumer (bank-discarding load/store). Emit only the
                     * low-half computation; no high-half store, no cross-half
                     * carry chain. Covers `arr[i]` for any element size and
                     * any consumer kind, regardless of high_zero status. */
                    if (cnt >= 16) {
                        fprintf(outf, "\tlda.w #0\n");
                    } else {
                        emitload(r0, fn);
                        for (int j = 0; j < cnt; j++)
                            fprintf(outf, "\tasl a\n");
                    }
                    emitstore(i->to, fn);
                    acache_invalidate();
                    break;
                }
                if (cnt >= 32) {
                    fprintf(outf, "\tlda.w #0\n");
                    emitstore(i->to, fn);
                    emit_store_high(i->to, fn);
                } else if (cnt >= 16) {
                    /* high = low_orig << (cnt-16), low = 0 */
                    int extra = cnt - 16;
                    emitload(r0, fn);
                    if (extra >= 8) {
                        fprintf(outf, "\txba\n");
                        fprintf(outf, "\tand.w #$FF00\n");
                        for (int j = 0; j < extra - 8; j++)
                            fprintf(outf, "\tasl a\n");
                    } else {
                        for (int j = 0; j < extra; j++)
                            fprintf(outf, "\tasl a\n");
                    }
                    emit_store_high(i->to, fn);
                    fprintf(outf, "\tlda.w #0\n");
                    emitstore(i->to, fn);
                } else if (ref_is_high_zero(r0, fn) && cnt >= 1 && cnt <= 8) {
                    /* 0 < cnt ≤ 8, high-zero source: cproc-emitted `arr[i]`
                     * widens i (u8/u16) into Kl context; the multiply-by-
                     * sizeof(elem) lands here. Skip the cross-half pattern
                     * and emit narrowed codegen — same shape as the matching
                     * branch in case Oshl: asl × cnt on low, then xba+and+
                     * lsr × (8-cnt) for the high half (= low_orig >> (16-cnt)). */
                    /* ONE load of r0, kept in tcc__r0 for the high half
                     * (2026-10-08) — what the Oshl twin of this path has
                     * done since 2026-05-22 (fix32Sin(64) returned 0).
                     * Here there were still two loads, the second from
                     * r0's slot, while consumes_r0_via_emitload()
                     * promises a single read from A and the store of r0
                     * is skipped on that promise: the high half of
                     * `(u32)w * 2..256` came from whatever the slot held.
                     * Found the day such a temp stopped getting a slot
                     * at all (difftest_stmt seed 74144). */
                    emitload(r0, fn);
                    fprintf(outf, "\tsta.b tcc__r0\n");
                    for (int j = 0; j < cnt; j++)
                        fprintf(outf, "\tasl a\n");
                    emitstore(i->to, fn);
                    fprintf(outf, "\tlda.b tcc__r0\n");
                    fprintf(outf, "\txba\n");
                    fprintf(outf, "\tand.w #$00FF\n");
                    for (int j = 0; j < 8 - cnt; j++)
                        fprintf(outf, "\tlsr a\n");
                    emit_store_high(i->to, fn);
                } else {
                    /* 0 < cnt < 16 (general): cross-half asl(low) + rol(high) */
                    emitload(r0, fn);
                    emitstore(i->to, fn);
                    emit_load_high(r0, fn, 0);
                    emit_store_high(i->to, fn);
                    for (int j = 0; j < cnt; j++) {
                        emitload(i->to, fn);
                        fprintf(outf, "\tasl a\n");
                        emitstore(i->to, fn);
                        emit_load_high(i->to, fn, 0);
                        fprintf(outf, "\trol a\n");
                        emit_store_high(i->to, fn);
                    }
                }
                acache_invalidate();
                break;
            }
        }
        /* === Kl by a non-power-of-2 constant, product known to fit in 16
         * bits (or its high half dead) — 2026-09-26 ===
         * The low 16 bits of x*v depend only on the low 16 bits of x, so
         * the 16-bit shift-add sequence of the Kw path gives the low half.
         * The high half is 0 when mark_high_zero proved x*v < 2^16 (a byte
         * index times a row size: `board[row][col]`), and is not needed at
         * all for an addr_only destination. Before this, both went through
         * `jsl tcc_mul32` (~250 cycles; 60 call sites in the corpus). */
        if (i->cls == Kl && rtype(r1) == RCon
            && fn->con[r1.val].type == CBits) {
            int64_t val = fn->con[r1.val].bits.i;
            int skip_high = ref_to_is_addr_only(i->to);
            if (val > 2 && val < 32768 && (val & (val - 1)) != 0
                && is_inline_mul_const((int)val)
                && (skip_high || ref_is_high_zero(i->to, fn))) {
                int base = (int)val, k = 0;
                while ((base & 1) == 0) { base >>= 1; k++; }
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                emit_mul_body(outf, base);
                for (int j = 0; j < k; j++)
                    fprintf(outf, "\tasl a\n");
                emitstore(i->to, fn);
                if (!skip_high) {
                    fprintf(outf, "\tlda.w #0\n");
                    emit_store_high(i->to, fn);
                }
                acache_invalidate();
                break;
            }
        }
        /* === Kl by a small constant, 16-bit source, full 32-bit product
         * (2026-10-08) === `&nodes[k]` kept as a pointer: the element
         * size is not a power of two and the product may pass 16 bits,
         * so neither path above applies and each one cost a call to
         * tcc_mul32 (~250 cycles). x's high half is zero, so the product
         * is built by shift-and-add over the constant's bits, most
         * significant first: low in A, high in tcc__r9h, x in tcc__r9. */
        if (i->cls == Kl && rtype(r1) == RCon
            && fn->con[r1.val].type == CBits
            && fn->con[r1.val].bits.i > 2 && fn->con[r1.val].bits.i < 256
            && ref_is_high_zero(r0, fn)) {
            int val = (int)fn->con[r1.val].bits.i, bit = 7, lbl;
            while (!(val & (1 << bit)))
                bit--;
            emitload(r0, fn);
            fprintf(outf, "\tsta.b tcc__r9\n");
            fprintf(outf, "\tstz.b tcc__r9h\n");
            for (bit--; bit >= 0; bit--) {
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\trol.b tcc__r9h\n");
                if (val & (1 << bit)) {
                    lbl = ++scmp_seq;
                    fprintf(outf, "\tclc\n");
                    fprintf(outf, "\tadc.b tcc__r9\n");
                    fprintf(outf, "\tbcc @mulc.%d\n", lbl);
                    fprintf(outf, "\tinc.b tcc__r9h\n");
                    fprintf(outf, "@mulc.%d:\n", lbl);
                }
            }
            emitstore(i->to, fn);
            fprintf(outf, "\tlda.b tcc__r9h\n");
            emit_store_high(i->to, fn);
            acache_invalidate();
            r9_invalidate();
            break;
        }
        if (i->cls == Kl) {
            emit_load_high(r1, fn, 0);
            fprintf(outf, "\tpha\n");
            emitload_adj(r1, fn, 2);
            fprintf(outf, "\tpha\n");
            emit_load_high(r0, fn, 4);
            fprintf(outf, "\tpha\n");
            emitload_adj(r0, fn, 6);
            fprintf(outf, "\tpha\n");
            /* Use tcc_mul32 (not __mul32) — __mul32 was a `.DEFINE` alias
             * that dropped the bank byte at link time, resolving to $00:8000
             * which collides with tcc_mul16's address. Calling __mul32 jumped
             * to mul16 instead, returning the wrong result. tcc_mul32 is the
             * real label and exports the full 24-bit address (bank 7). */
            fprintf(outf, "\tjsl tcc_mul32\n");
            /* Cleanup 8 bytes via arithmetic (faster than 4×plx, preserves A via X). */
            fprintf(outf, "\ttax\n");
            fprintf(outf, "\ttsa\n");
            fprintf(outf, "\tclc\n");
            fprintf(outf, "\tadc.w #8\n");
            fprintf(outf, "\ttas\n");
            fprintf(outf, "\ttxa\n");
            emitstore(i->to, fn);
            fprintf(outf, "\tlda.l mul32_hi\n");
            emit_store_high(i->to, fn);
            acache_invalidate();
            break;
        }
        /* 65816 has no MUL instruction - need to use a loop or library call */
        /* For now, emit a simple shift-add loop for small constants */
        if (rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int val = c->bits.i;
            if (val == 0) {
                fprintf(outf, "\tlda.w #0\n");
            } else if (val == 1) {
                emitload(r0, fn);
            } else if (val == 2) {
                emitload(r0, fn);
                fprintf(outf, "\tasl a\n");
            } else if (val == 4) {
                emitload(r0, fn);
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
            } else if (val == 8) {
                emitload(r0, fn);
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
            } else if (val == 16) {
                emitload(r0, fn);
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
            } else if (val == 32) {
                emitload(r0, fn);
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
            } else if (val == 64 || val == 128 || val == 256 ||
                       val == 512 || val == 1024 || val == 2048 ||
                       val == 4096 || val == 8192 || val == 16384) {
                /* Generic power-of-2 multiply: emit N × asl a */
                emitload(r0, fn);
                int v = val, shifts = 0;
                while (v > 1) { v >>= 1; shifts++; }
                for (int s = 0; s < shifts; s++)
                    fprintf(outf, "\tasl a\n");
            } else if (val == 3) {
                /* x*3 = x*2 + x */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.b tcc__r9\n");
            } else if (val == 5) {
                /* x*5 = x*4 + x */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.b tcc__r9\n");
            } else if (val == 6) {
                /* x*6 = (x*2 + x) * 2 = x*3*2 */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
            } else if (val == 7) {
                /* x*7 = x*8 - x */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tsec\n");
                fprintf(outf, "\tsbc.b tcc__r9\n");
            } else if (val == 9) {
                /* x*9 = x*8 + x */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.b tcc__r9\n");
            } else if (val == 10) {
                /* x*10 = (x*4 + x) * 2 = x*5*2 */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
            } else if (val == 11) {
                /* x*11 = (x*2+x)*4 - x = 12x - x */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tsec\n");
                fprintf(outf, "\tsbc.b tcc__r9\n");
            } else if (val == 12) {
                /* x*12 = (x*2+x)*4 = x*3*4 */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
            } else if (val == 13) {
                /* x*13 = (x*2+x)*4 + x = 12x + x */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.b tcc__r9\n");
            } else if (val == 14) {
                /* x*14 = (x*8-x)*2 = x*7*2 */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tsec\n");
                fprintf(outf, "\tsbc.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
            } else if (val == 15) {
                /* x*15 = x*16 - x */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r9\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tasl a\n");
                fprintf(outf, "\tsec\n");
                fprintf(outf, "\tsbc.b tcc__r9\n");
            } else {
                /* Try composite: val = base * 2^k, base in [3..15] */
                int best_base = 0, best_k = 0;
                for (int k = 13; k >= 1; k--) {
                    if (val % (1 << k) == 0) {
                        int base = val / (1 << k);
                        if (base >= 3 && base <= 15) {
                            best_base = base;
                            best_k = k;
                            break;
                        }
                    }
                }
                if (best_base) {
                    emitload(r0, fn);
                    fprintf(outf, "\tsta.b tcc__r9\n");
                    emit_mul_body(outf, best_base);
                    for (int j = 0; j < best_k; j++)
                        fprintf(outf, "\tasl a\n");
                } else {
                    /* General case: call __mul16 */
                    emitload(r1, fn);
                    fprintf(outf, "\tpha\n");
                    emitload_adj(r0, fn, 2);
                    fprintf(outf, "\tpha\n");
                    fprintf(outf, "\tjsl __mul16\n");
                    emit_plx_cleanup(4);
                }
            }
        } else {
            /* Variable * variable - call __mul16 */
            emitload(r1, fn);
            fprintf(outf, "\tpha\n");
            emitload_adj(r0, fn, 2);  /* Adjust for pushed value */
            fprintf(outf, "\tpha\n");
            fprintf(outf, "\tjsl __mul16\n");
            /* PLX cleanup: 4 bytes (2 args), doesn't clobber A */
            emit_plx_cleanup(4);
        }
        emitstore(i->to, fn);
        break;

    case Oudiv:
        /* === Kl: 32-bit unsigned divide via __udivmod32 ===
         * Push both Kl args right-to-left, call the helper, cleanup
         * 8 bytes. Helper leaves A = quotient low, div32_qh = quotient
         * high (plus div32_rl/rh for the matching modulo, unused here). */
        if (i->cls == Kl && rtype(r1) == RCon
            && fn->con[r1.val].type == CBits
            && fn->con[r1.val].bits.i == 1) {
            /* x / 1 = x — cproc emits this for u8* ptrdiff (sizeof(u8)=1).
             * Bypass __udivmod32 (~1500 cycles) entirely. */
            emitload(r0, fn);
            emitstore(i->to, fn);
            emit_load_high(r0, fn, 0);
            emit_store_high(i->to, fn);
            acache_invalidate();
            break;
        }
        if (i->cls == Kl) {
            emit_load_high(r1, fn, 0);
            fprintf(outf, "\tpha\n");
            emitload_adj(r1, fn, 2);
            fprintf(outf, "\tpha\n");
            emit_load_high(r0, fn, 4);
            fprintf(outf, "\tpha\n");
            emitload_adj(r0, fn, 6);
            fprintf(outf, "\tpha\n");
            fprintf(outf, "\tjsl tcc_udivmod32\n");
            fprintf(outf, "\ttax\n");
            fprintf(outf, "\ttsa\n");
            fprintf(outf, "\tclc\n");
            fprintf(outf, "\tadc.w #8\n");
            fprintf(outf, "\ttas\n");
            fprintf(outf, "\ttxa\n");
            emitstore(i->to, fn);
            fprintf(outf, "\tlda.l div32_qh\n");
            emit_store_high(i->to, fn);
            acache_invalidate();
            break;
        }
        /* Unsigned division - use shifts for powers of 2, __div16 otherwise */
        if (rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int val = c->bits.i;
            if (val == 1) {
                emitload(r0, fn);
            } else if (val == 2) {
                emitload(r0, fn);
                fprintf(outf, "\tlsr a\n");
            } else if (val == 4) {
                emitload(r0, fn);
                fprintf(outf, "\tlsr a\n");
                fprintf(outf, "\tlsr a\n");
            } else if (val == 8) {
                emitload(r0, fn);
                fprintf(outf, "\tlsr a\n");
                fprintf(outf, "\tlsr a\n");
                fprintf(outf, "\tlsr a\n");
            } else if (val == 16) {
                emitload(r0, fn);
                fprintf(outf, "\tlsr a\n");
                fprintf(outf, "\tlsr a\n");
                fprintf(outf, "\tlsr a\n");
                fprintf(outf, "\tlsr a\n");
            } else if (val == 256) {
                emitload(r0, fn);
                fprintf(outf, "\txba\n");  /* swap bytes = /256 */
                fprintf(outf, "\tand.w #$00FF\n");
            } else if (val > 0 && (val & (val - 1)) == 0) {
                /* Generic power-of-2 divide: emit N × lsr a */
                emitload(r0, fn);
                int v = val, shifts = 0;
                while (v > 1) { v >>= 1; shifts++; }
                for (int s = 0; s < shifts; s++)
                    fprintf(outf, "\tlsr a\n");
            } else {
                /* General case: call __div16 (returns quotient in A) */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r0\n");
                emitload(r1, fn);
                fprintf(outf, "\tsta.b tcc__r1\n");
                fprintf(outf, "\tjsl __div16\n");
            }
        } else {
            /* Variable / variable - call __div16 (returns quotient in A) */
            emitload(r0, fn);
            fprintf(outf, "\tsta.b tcc__r0\n");
            emitload(r1, fn);
            fprintf(outf, "\tsta.b tcc__r1\n");
            fprintf(outf, "\tjsl __div16\n");
        }
        emitstore(i->to, fn);
        break;

    case Odiv:
        /* === Kl: 32-bit signed divide via __sdivmod32 === */
        if (i->cls == Kl && rtype(r1) == RCon
            && fn->con[r1.val].type == CBits
            && fn->con[r1.val].bits.i == 1) {
            /* x / 1 = x (signed) */
            emitload(r0, fn);
            emitstore(i->to, fn);
            emit_load_high(r0, fn, 0);
            emit_store_high(i->to, fn);
            acache_invalidate();
            break;
        }
        if (i->cls == Kl) {
            emit_load_high(r1, fn, 0);
            fprintf(outf, "\tpha\n");
            emitload_adj(r1, fn, 2);
            fprintf(outf, "\tpha\n");
            emit_load_high(r0, fn, 4);
            fprintf(outf, "\tpha\n");
            emitload_adj(r0, fn, 6);
            fprintf(outf, "\tpha\n");
            fprintf(outf, "\tjsl tcc_sdivmod32\n");
            fprintf(outf, "\ttax\n");
            fprintf(outf, "\ttsa\n");
            fprintf(outf, "\tclc\n");
            fprintf(outf, "\tadc.w #8\n");
            fprintf(outf, "\ttas\n");
            fprintf(outf, "\ttxa\n");
            emitstore(i->to, fn);
            fprintf(outf, "\tlda.l div32_qh\n");
            emit_store_high(i->to, fn);
            acache_invalidate();
            break;
        }
        /* Signed division - call __sdiv16 */
        if (rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int val = c->bits.i;
            if (val == 1) {
                emitload(r0, fn);
            } else {
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r0\n");
                emitload(r1, fn);
                fprintf(outf, "\tsta.b tcc__r1\n");
                fprintf(outf, "\tjsl __sdiv16\n");
            }
        } else {
            emitload(r0, fn);
            fprintf(outf, "\tsta.b tcc__r0\n");
            emitload(r1, fn);
            fprintf(outf, "\tsta.b tcc__r1\n");
            fprintf(outf, "\tjsl __sdiv16\n");
        }
        emitstore(i->to, fn);
        break;

    case Ourem:
        /* === Kl: 32-bit unsigned modulo via __udivmod32 ===
         * Same helper as Oudiv; just read the remainder slots after. */
        if (i->cls == Kl && rtype(r1) == RCon
            && fn->con[r1.val].type == CBits
            && fn->con[r1.val].bits.i == 1) {
            /* x % 1 = 0 — common after cproc's u8* ptrdiff lowering. */
            fprintf(outf, "\tlda.w #0\n");
            emitstore(i->to, fn);
            emit_store_high(i->to, fn);
            acache_invalidate();
            break;
        }
        if (i->cls == Kl) {
            emit_load_high(r1, fn, 0);
            fprintf(outf, "\tpha\n");
            emitload_adj(r1, fn, 2);
            fprintf(outf, "\tpha\n");
            emit_load_high(r0, fn, 4);
            fprintf(outf, "\tpha\n");
            emitload_adj(r0, fn, 6);
            fprintf(outf, "\tpha\n");
            fprintf(outf, "\tjsl tcc_udivmod32\n");
            /* Stack cleanup: A retval is unused, simple TSA/CLC/ADC/TAS */
            fprintf(outf, "\ttsa\n");
            fprintf(outf, "\tclc\n");
            fprintf(outf, "\tadc.w #8\n");
            fprintf(outf, "\ttas\n");
            fprintf(outf, "\tlda.l div32_rl\n");
            emitstore(i->to, fn);
            fprintf(outf, "\tlda.l div32_rh\n");
            emit_store_high(i->to, fn);
            acache_invalidate();
            break;
        }
        /* Unsigned modulo - use AND for powers of 2, __mod16 otherwise */
        if (rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int val = c->bits.i;
            if (val == 2) {
                emitload(r0, fn);
                fprintf(outf, "\tand.w #1\n");
            } else if (val == 4) {
                emitload(r0, fn);
                fprintf(outf, "\tand.w #3\n");
            } else if (val == 8) {
                emitload(r0, fn);
                fprintf(outf, "\tand.w #7\n");
            } else if (val == 16) {
                emitload(r0, fn);
                fprintf(outf, "\tand.w #15\n");
            } else if (val == 256) {
                emitload(r0, fn);
                fprintf(outf, "\tand.w #255\n");
            } else if (val > 0 && (val & (val - 1)) == 0) {
                /* Generic power-of-2 modulo: and.w #(val-1) */
                emitload(r0, fn);
                fprintf(outf, "\tand.w #%d\n", val - 1);
            } else {
                /* General case: call __mod16 (returns remainder in A) */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r0\n");
                emitload(r1, fn);
                fprintf(outf, "\tsta.b tcc__r1\n");
                fprintf(outf, "\tjsl __mod16\n");
            }
        } else {
            /* Variable % variable - call __mod16 (returns remainder in A) */
            emitload(r0, fn);
            fprintf(outf, "\tsta.b tcc__r0\n");
            emitload(r1, fn);
            fprintf(outf, "\tsta.b tcc__r1\n");
            fprintf(outf, "\tjsl __mod16\n");
        }
        emitstore(i->to, fn);
        break;

    case Orem:
        /* === Kl: 32-bit signed modulo via __sdivmod32 === */
        if (i->cls == Kl && rtype(r1) == RCon
            && fn->con[r1.val].type == CBits
            && fn->con[r1.val].bits.i == 1) {
            /* x % 1 = 0 (signed) */
            fprintf(outf, "\tlda.w #0\n");
            emitstore(i->to, fn);
            emit_store_high(i->to, fn);
            acache_invalidate();
            break;
        }
        if (i->cls == Kl) {
            emit_load_high(r1, fn, 0);
            fprintf(outf, "\tpha\n");
            emitload_adj(r1, fn, 2);
            fprintf(outf, "\tpha\n");
            emit_load_high(r0, fn, 4);
            fprintf(outf, "\tpha\n");
            emitload_adj(r0, fn, 6);
            fprintf(outf, "\tpha\n");
            fprintf(outf, "\tjsl tcc_sdivmod32\n");
            fprintf(outf, "\ttsa\n");
            fprintf(outf, "\tclc\n");
            fprintf(outf, "\tadc.w #8\n");
            fprintf(outf, "\ttas\n");
            fprintf(outf, "\tlda.l div32_rl\n");
            emitstore(i->to, fn);
            fprintf(outf, "\tlda.l div32_rh\n");
            emit_store_high(i->to, fn);
            acache_invalidate();
            break;
        }
        /* Signed modulo - call __smod16 */
        if (rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int val = c->bits.i;
            if (val == 1) {
                /* x % 1 = 0 */
                fprintf(outf, "\tlda.w #0\n");
            } else {
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r0\n");
                emitload(r1, fn);
                fprintf(outf, "\tsta.b tcc__r1\n");
                fprintf(outf, "\tjsl __smod16\n");
            }
        } else {
            emitload(r0, fn);
            fprintf(outf, "\tsta.b tcc__r0\n");
            emitload(r1, fn);
            fprintf(outf, "\tsta.b tcc__r1\n");
            fprintf(outf, "\tjsl __smod16\n");
        }
        emitstore(i->to, fn);
        break;

    case Oand:
        /* === Kl (32-bit) bitwise AND — independent halves, no carry ===
         * Each half is and'd against the matching half of the other operand.
         * A-cache swap optimisation skipped for the Kl path (rarely
         * profitable when both halves must be touched). A constant half of
         * $FFFF is the identity and is not emitted (`x & 0x00FFFFFF`, a
         * 24-bit address: its low word was `and.w #65535`). */
        if (i->cls == Kl) {
            int lo_id = rtype(r1) == RCon && fn->con[r1.val].type == CBits
                        && (fn->con[r1.val].bits.i & 0xFFFF) == 0xFFFF;
            int hi_id = rtype(r1) == RCon && fn->con[r1.val].type == CBits
                        && ((fn->con[r1.val].bits.i >> 16) & 0xFFFF) == 0xFFFF;
            /* the result in its operand's own slot (color_slots' exact
             * share): an identity half is already there */
            int same = rtype(r0) == RTmp && r0.val >= Tmp0 && rtype(i->to) == RTmp
                       && i->to.val >= Tmp0 && fn->tmp[r0.val].slot >= 0
                       && fn->tmp[r0.val].slot == fn->tmp[i->to.val].slot
                       && !(alias_opt && r0.val - Tmp0 < MAX_ALIAS_TEMPS && temp_alias[r0.val - Tmp0])
                       && !(alias_opt && i->to.val - Tmp0 < MAX_ALIAS_TEMPS && temp_alias[i->to.val - Tmp0]);
            if (!(lo_id && same)) {
                emitload(r0, fn);
                if (!lo_id)
                    emitop2("and", r1, fn);
                emitstore(i->to, fn);
            } else
                slot_wrote(i->to, 0);   /* the word is the result's now */
            /* addr_only dest: its high half is never read, and
             * mark_addr_only_kl let the operands skip theirs on that
             * promise (is_high_dead_propagating). Computing it anyway
             * read a high word nobody wrote — the Kl invariant stopped
             * the build on `a[x & 7]` with a long x (difftest, 2026-10-08). */
            if (!ref_to_is_addr_only(i->to) && !(hi_id && same)) {
                emit_load_high(r0, fn, 0);
                if (!hi_id)
                    emitop2_high("and", r1, fn);
                emit_store_high(i->to, fn);
            } else if (hi_id && same
                       && !(i->to.val - Tmp0 < MAX_ALLOC_TEMPS && temp_narrow[i->to.val - Tmp0])) {
                note_high_written(i->to);   /* the high word is the result's too */
                slot_wrote(i->to, 1);
            }
            acache_invalidate();
            break;
        }
        if (acache_has(r1) && !acache_has(r0)) {
            emitload(r1, fn);
            emitop2("and", r0, fn);
        } else {
            emitload(r0, fn);
            emitop2("and", r1, fn);
        }
        emitstore(i->to, fn);
        break;

    case Oor:
        if (i->cls == Kl) {
            emitload(r0, fn);
            emitop2("ora", r1, fn);
            emitstore(i->to, fn);
            /* addr_only dest: its high half is never read, and
             * mark_addr_only_kl let the operands skip theirs on that
             * promise (is_high_dead_propagating). Computing it anyway
             * read a high word nobody wrote — the Kl invariant stopped
             * the build on `a[x & 7]` with a long x (difftest, 2026-10-08). */
            if (!ref_to_is_addr_only(i->to)) {
                emit_load_high(r0, fn, 0);
                emitop2_high("ora", r1, fn);
                emit_store_high(i->to, fn);
            }
            acache_invalidate();
            break;
        }
        if (acache_has(r1) && !acache_has(r0)) {
            emitload(r1, fn);
            emitop2("ora", r0, fn);
        } else {
            emitload(r0, fn);
            emitop2("ora", r1, fn);
        }
        emitstore(i->to, fn);
        break;

    case Oxor:
        if (i->cls == Kl) {
            emitload(r0, fn);
            emitop2("eor", r1, fn);
            emitstore(i->to, fn);
            /* addr_only dest: its high half is never read, and
             * mark_addr_only_kl let the operands skip theirs on that
             * promise (is_high_dead_propagating). Computing it anyway
             * read a high word nobody wrote — the Kl invariant stopped
             * the build on `a[x & 7]` with a long x (difftest, 2026-10-08). */
            if (!ref_to_is_addr_only(i->to)) {
                emit_load_high(r0, fn, 0);
                emitop2_high("eor", r1, fn);
                emit_store_high(i->to, fn);
            }
            acache_invalidate();
            break;
        }
        if (acache_has(r1) && !acache_has(r0)) {
            emitload(r1, fn);
            emitop2("eor", r0, fn);
        } else {
            emitload(r0, fn);
            emitop2("eor", r1, fn);
        }
        emitstore(i->to, fn);
        break;

    case Oshl:
        /* === Kl: 32-bit pair left shift (A1-followup chantier) ===
         * Constant-count cases are handled inline. Variable-count Kl
         * shifts fall through to the Kw path (which truncates) — no
         * shipping code currently produces them; covered when cproc
         * starts emitting Kl for `long` (Session 7). */
        if (i->cls == Kl && ref_to_is_addr_only(i->to)) {
            /* S5 (2026-10-09): only the low half of the result is ever
             * read (an index, an address): shift the low word alone. The
             * paths below build the result in place, re-reading its own
             * high half at each step — a half a narrow temp does not
             * have. Bits never move down in a left shift, so r0's high
             * half does not matter either. */
            if (rtype(r1) == RCon) {
                int cnt = (int)fn->con[r1.val].bits.i;
                if (cnt >= 16) {
                    fprintf(outf, "\tlda.w #0\n");
                } else {
                    emitload(r0, fn);
                    for (int j = 0; j < cnt; j++)
                        fprintf(outf, "\tasl a\n");
                }
                emitstore(i->to, fn);
            } else {
                int lbl = ++var_shift_seq;
                emitload(r0, fn);
                emitstore(i->to, fn);
                emitload(r1, fn);
                fprintf(outf, "\ttax\n");
                fprintf(outf, "\tbeq @vsh_done.%d\n", lbl);
                fprintf(outf, "@vsh_loop.%d:\n", lbl);
                emitload(i->to, fn);
                fprintf(outf, "\tasl a\n");
                emitstore(i->to, fn);
                fprintf(outf, "\tdex\n");
                fprintf(outf, "\tbne @vsh_loop.%d\n", lbl);
                fprintf(outf, "@vsh_done.%d:\n", lbl);
            }
            acache_invalidate();
            break;
        }
        if (i->cls == Kl && rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int cnt = (int)c->bits.i;
            if (cnt == 0) {
                emitload(r0, fn);
                emitstore(i->to, fn);
                emit_load_high(r0, fn, 0);
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            if (cnt >= 32) {
                fprintf(outf, "\tlda.w #0\n");
                emitstore(i->to, fn);
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            if (cnt >= 16) {
                /* high = low_orig << (cnt-16); low = 0 */
                int extra = cnt - 16;
                emitload(r0, fn);
                if (extra >= 8) {
                    fprintf(outf, "\txba\n");
                    fprintf(outf, "\tand.w #$FF00\n");
                    for (int j = 0; j < extra - 8; j++)
                        fprintf(outf, "\tasl a\n");
                } else {
                    for (int j = 0; j < extra; j++)
                        fprintf(outf, "\tasl a\n");
                }
                emit_store_high(i->to, fn);
                fprintf(outf, "\tlda.w #0\n");
                emitstore(i->to, fn);
                acache_invalidate();
                break;
            }
            /* 0 < cnt < 16 — two paths depending on whether r0's high half
             * is statically zero (typical for `arr[idx]` where idx is u8/u16
             * widened via Oextuw).
             *
             * High-zero fast path (mark_high_zero): result_high = (low_orig
             * shifted out of low_orig's top, accumulated over cnt steps).
             * Computed as `low_orig >> (16-cnt)` — Kw lsr × (16-cnt) on a
             * copy. Cuts ~3 stack accesses per iteration of the shift.
             *
             * General path: cross-half asl(low) + rol(high) bit-by-bit. */
            if (ref_is_high_zero(r0, fn) && cnt >= 1 && cnt <= 8) {
                /* new_low = low_orig << cnt   (Kw asl × cnt, in A)
                 *
                 * CRITICAL (fixed 2026-05-22): spill low_orig to tcc__r0
                 * BEFORE the destructive ASL sequence. The high-half
                 * computation below needs the ORIGINAL low_orig, not the
                 * shifted A. Without the spill, the second emitload(r0)
                 * tries to reload from r0's slot — but r0 may be an
                 * unspilled value (e.g. result of `lda.l table,x`) whose
                 * slot was never written, reading garbage. Manifested as
                 * fix32Sin(64) returning 0 instead of FIX32(1).
                 * See .claude/notes/tech/cc65816_kl_shift_high_half.md. */
                emitload(r0, fn);
                fprintf(outf, "\tsta.b tcc__r0\n");
                for (int j = 0; j < cnt; j++)
                    fprintf(outf, "\tasl a\n");
                emitstore(i->to, fn);
                /* new_high = low_orig >> (16 - cnt). For cnt ∈ [1, 8]:
                 *   xba+and gives low_orig >> 8 (the high byte of low_orig
                 *   zero-extended), then lsr × (8-cnt) more lowers that to
                 *   low_orig >> (16-cnt). cnt=1 → 7 lsrs, cnt=8 → no lsrs.
                 * For cnt > 8 the formula would need bits from the low byte
                 * of low_orig too, so we fall through to the general path. */
                fprintf(outf, "\tlda.b tcc__r0\n");
                fprintf(outf, "\txba\n");
                fprintf(outf, "\tand.w #$00FF\n");
                for (int j = 0; j < 8 - cnt; j++)
                    fprintf(outf, "\tlsr a\n");
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            /* 0 < cnt < 16 (general): cross-half via per-bit asl(low) / rol(high) */
            emitload(r0, fn);
            emitstore(i->to, fn);
            emit_load_high(r0, fn, 0);
            emit_store_high(i->to, fn);
            for (int j = 0; j < cnt; j++) {
                emitload(i->to, fn);
                fprintf(outf, "\tasl a\n");
                emitstore(i->to, fn);
                emit_load_high(i->to, fn, 0);
                fprintf(outf, "\trol a\n");
                emit_store_high(i->to, fn);
            }
            acache_invalidate();
            break;
        }
        if (i->cls == Kl) {
            /* Variable-count 32-bit left shift: copy the pair to the
             * destination, then shift it in place `count` times with the
             * carry crossing the halves. The Kw fallback below shifted the
             * low half alone and stored an unwritten slot as the high half
             * (c_features ROM, 2026-09-13; the count is a Kw temp, so only
             * its low word is read — counts of 32 or more shift to zero /
             * the sign, as the loop naturally does). The load / store
             * helpers never touch C, which is what carries the bit across. */
            int lbl = ++var_shift_seq;
            emitload(r0, fn);
            emitstore(i->to, fn);
            emit_load_high(r0, fn, 0);
            emit_store_high(i->to, fn);
            emitload(r1, fn);
            fprintf(outf, "\ttax\n");
            fprintf(outf, "\tbeq @vsh_done.%d\n", lbl);
            fprintf(outf, "@vsh_loop.%d:\n", lbl);
            emitload(i->to, fn);
            fprintf(outf, "\tasl a\n");
            emitstore(i->to, fn);
            emit_load_high(i->to, fn, 0);
            fprintf(outf, "\trol a\n");
            emit_store_high(i->to, fn);
            fprintf(outf, "\tdex\n");
            fprintf(outf, "\tbne @vsh_loop.%d\n", lbl);
            fprintf(outf, "@vsh_done.%d:\n", lbl);
            acache_invalidate();
            break;
        }
        emitload(r0, fn);
        if (rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int cnt = (int)c->bits.i;
            if (cnt >= 16) {
                /* Shift ≥ 16: result is always 0 */
                fprintf(outf, "\tlda.w #0\n");
            } else if (cnt >= 8) {
                /* XBA optimization: swap bytes + mask + remaining shifts */
                fprintf(outf, "\txba\n");
                fprintf(outf, "\tand.w #$FF00\n");
                for (int j = 0; j < cnt - 8; j++)
                    fprintf(outf, "\tasl a\n");
            } else {
                for (int j = 0; j < cnt; j++)
                    fprintf(outf, "\tasl a\n");
            }
        } else {
            /* Variable-count shift: save A, load count into X, loop */
            fprintf(outf, "\tpha\n");
            emitload_adj(r1, fn, 2);
            fprintf(outf, "\ttax\n");
            fprintf(outf, "\tpla\n");
            fprintf(outf, "\tcpx #0\n");
            fprintf(outf, "\tbeq +\n");
            fprintf(outf, "-\tasl a\n");
            fprintf(outf, "\tdex\n");
            fprintf(outf, "\tbne -\n");
            fprintf(outf, "+\n");
        }
        emitstore(i->to, fn);
        break;

    case Osar:
        /* === Kl: 32-bit pair arithmetic right shift (A1-followup chantier) ===
         * Constant-count cases handled inline. Variable count not yet
         * implemented. Sign extension uses the standard `cmp #$8000 ; ror a`
         * pattern from the Kw path, applied to the high half first so the
         * sign bit propagates down via the C flag. */
        if (i->cls == Kl && rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int cnt = (int)c->bits.i;
            if (cnt == 0) {
                emitload(r0, fn);
                emitstore(i->to, fn);
                emit_load_high(r0, fn, 0);
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            if (cnt >= 32) {
                /* Saturate to sign of high_orig: $0000 or $FFFF in both halves. */
                emit_load_high(r0, fn, 0);
                fprintf(outf, "\tcmp.w #$8000\n");
                fprintf(outf, "\tlda.w #0\n");
                fprintf(outf, "\tbcc +\n");
                fprintf(outf, "\tdec a\n");
                fprintf(outf, "+\n");
                emitstore(i->to, fn);
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            if (cnt >= 16) {
                /* low = high_orig sar (cnt-16); high = sign_ext(high_orig). */
                int extra = cnt - 16;
                /* dest high = sign extension of high_orig (independent of extra). */
                emit_load_high(r0, fn, 0);
                fprintf(outf, "\tcmp.w #$8000\n");
                fprintf(outf, "\tlda.w #0\n");
                fprintf(outf, "\tbcc +\n");
                fprintf(outf, "\tdec a\n");
                fprintf(outf, "+\n");
                emit_store_high(i->to, fn);
                /* dest low = high_orig sar extra. */
                emit_load_high(r0, fn, 0);
                for (int j = 0; j < extra; j++) {
                    fprintf(outf, "\tcmp.w #$8000\n");
                    fprintf(outf, "\tror a\n");
                }
                emitstore(i->to, fn);
                acache_invalidate();
                break;
            }
            /* 0 < cnt < 16: cross-half via per-bit sar(high) / ror(low);
             * 8 to 15: the byte move first, the rest per bit. */
            int j0 = 0;
            if (cnt >= 8 && !getenv("QBE_NO_KL_BYTE_SHIFT")) {
                emit_kl_shift_byte(i->to, r0, 1, fn);
                j0 = 8;
            } else {
                emitload(r0, fn);
                emitstore(i->to, fn);
                emit_load_high(r0, fn, 0);
                emit_store_high(i->to, fn);
            }
            for (int j = j0; j < cnt; j++) {
                emit_load_high(i->to, fn, 0);
                fprintf(outf, "\tcmp.w #$8000\n");
                fprintf(outf, "\tror a\n");
                emit_store_high(i->to, fn);
                emitload(i->to, fn);
                fprintf(outf, "\tror a\n");
                emitstore(i->to, fn);
            }
            acache_invalidate();
            break;
        }
        /* Arithmetic shift right: preserves sign for negative values. */
        if (i->cls == Kl) {
            /* Variable-count 32-bit arithmetic right shift: copy the pair to the
             * destination, then shift it in place `count` times with the
             * carry crossing the halves. The Kw fallback below shifted the
             * low half alone and stored an unwritten slot as the high half
             * (c_features ROM, 2026-09-13; the count is a Kw temp, so only
             * its low word is read — counts of 32 or more shift to zero /
             * the sign, as the loop naturally does). The load / store
             * helpers never touch C, which is what carries the bit across. */
            int lbl = ++var_shift_seq;
            emitload(r0, fn);
            emitstore(i->to, fn);
            emit_load_high(r0, fn, 0);
            emit_store_high(i->to, fn);
            emitload(r1, fn);
            fprintf(outf, "\ttax\n");
            fprintf(outf, "\tbeq @vsh_done.%d\n", lbl);
            fprintf(outf, "@vsh_loop.%d:\n", lbl);
            emit_load_high(i->to, fn, 0);
            fprintf(outf, "\tcmp.w #$8000\n");   /* C = sign bit */
            fprintf(outf, "\tror a\n");
            emit_store_high(i->to, fn);
            emitload(i->to, fn);
            fprintf(outf, "\tror a\n");
            emitstore(i->to, fn);
            fprintf(outf, "\tdex\n");
            fprintf(outf, "\tbne @vsh_loop.%d\n", lbl);
            fprintf(outf, "@vsh_done.%d:\n", lbl);
            acache_invalidate();
            break;
        }
        emitload(r0, fn);
        if (rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int cnt = (int)c->bits.i;
            if (cnt >= 16) {
                /* Shift ≥ 16: result is 0 (positive) or -1 (negative) */
                fprintf(outf, "\tcmp.w #$8000\n");
                fprintf(outf, "\tlda.w #0\n");
                fprintf(outf, "\tbcc +\n");
                fprintf(outf, "\tdec a\n");  /* A = $FFFF = -1 */
                fprintf(outf, "+\n");
            } else if (cnt >= 8) {
                /* XBA + mask + sign extend byte + remaining sar shifts */
                fprintf(outf, "\txba\n");
                fprintf(outf, "\tand.w #$00FF\n");
                /* Sign extend: if byte bit 7 set, fill high byte */
                fprintf(outf, "\tcmp.w #$0080\n");
                fprintf(outf, "\tbcc +\n");
                fprintf(outf, "\tora.w #$FF00\n");
                fprintf(outf, "+\n");
                for (int j = 0; j < cnt - 8; j++) {
                    fprintf(outf, "\tcmp.w #$8000\n");
                    fprintf(outf, "\tror a\n");
                }
            } else {
                for (int j = 0; j < cnt; j++) {
                    fprintf(outf, "\tcmp.w #$8000\n");
                    fprintf(outf, "\tror a\n");
                }
            }
        } else {
            fprintf(outf, "\tpha\n");
            emitload_adj(r1, fn, 2);
            fprintf(outf, "\ttax\n");
            fprintf(outf, "\tpla\n");
            fprintf(outf, "\tcpx #0\n");
            fprintf(outf, "\tbeq +\n");
            fprintf(outf, "-\tcmp.w #$8000\n");
            fprintf(outf, "\tror a\n");
            fprintf(outf, "\tdex\n");
            fprintf(outf, "\tbne -\n");
            fprintf(outf, "+\n");
        }
        emitstore(i->to, fn);
        break;

    case Oshr:
        /* === Kl: 32-bit pair logical right shift (A1-followup chantier) ===
         * Constant-count cases handled inline. Variable count not yet
         * implemented. */
        if (i->cls == Kl && rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int cnt = (int)c->bits.i;
            if (cnt == 0) {
                emitload(r0, fn);
                emitstore(i->to, fn);
                emit_load_high(r0, fn, 0);
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            if (cnt >= 32) {
                fprintf(outf, "\tlda.w #0\n");
                emitstore(i->to, fn);
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            if (cnt >= 16) {
                /* low = high_orig >> (cnt-16); high = 0 */
                int extra = cnt - 16;
                emit_load_high(r0, fn, 0);
                if (extra >= 8) {
                    fprintf(outf, "\txba\n");
                    fprintf(outf, "\tand.w #$00FF\n");
                    for (int j = 0; j < extra - 8; j++)
                        fprintf(outf, "\tlsr a\n");
                } else {
                    for (int j = 0; j < extra; j++)
                        fprintf(outf, "\tlsr a\n");
                }
                emitstore(i->to, fn);
                fprintf(outf, "\tlda.w #0\n");
                emit_store_high(i->to, fn);
                acache_invalidate();
                break;
            }
            /* 0 < cnt < 16: cross-half via per-bit lsr(high) / ror(low);
             * 8 to 15: the byte move first, the rest per bit. */
            int j0 = 0;
            if (cnt >= 8 && !getenv("QBE_NO_KL_BYTE_SHIFT")) {
                emit_kl_shift_byte(i->to, r0, 0, fn);
                j0 = 8;
            } else {
                emitload(r0, fn);
                emitstore(i->to, fn);
                emit_load_high(r0, fn, 0);
                emit_store_high(i->to, fn);
            }
            for (int j = j0; j < cnt; j++) {
                emit_load_high(i->to, fn, 0);
                fprintf(outf, "\tlsr a\n");
                emit_store_high(i->to, fn);
                emitload(i->to, fn);
                fprintf(outf, "\tror a\n");
                emitstore(i->to, fn);
            }
            acache_invalidate();
            break;
        }
        if (i->cls == Kl) {
            /* Variable-count 32-bit logical right shift: copy the pair to the
             * destination, then shift it in place `count` times with the
             * carry crossing the halves. The Kw fallback below shifted the
             * low half alone and stored an unwritten slot as the high half
             * (c_features ROM, 2026-09-13; the count is a Kw temp, so only
             * its low word is read — counts of 32 or more shift to zero /
             * the sign, as the loop naturally does). The load / store
             * helpers never touch C, which is what carries the bit across. */
            int lbl = ++var_shift_seq;
            emitload(r0, fn);
            emitstore(i->to, fn);
            emit_load_high(r0, fn, 0);
            emit_store_high(i->to, fn);
            emitload(r1, fn);
            fprintf(outf, "\ttax\n");
            fprintf(outf, "\tbeq @vsh_done.%d\n", lbl);
            fprintf(outf, "@vsh_loop.%d:\n", lbl);
            emit_load_high(i->to, fn, 0);
            fprintf(outf, "\tlsr a\n");
            emit_store_high(i->to, fn);
            emitload(i->to, fn);
            fprintf(outf, "\tror a\n");
            emitstore(i->to, fn);
            fprintf(outf, "\tdex\n");
            fprintf(outf, "\tbne @vsh_loop.%d\n", lbl);
            fprintf(outf, "@vsh_done.%d:\n", lbl);
            acache_invalidate();
            break;
        }
        emitload(r0, fn);
        if (rtype(r1) == RCon) {
            c = &fn->con[r1.val];
            int cnt = (int)c->bits.i;
            if (cnt >= 16) {
                /* Shift ≥ 16: result is always 0 */
                fprintf(outf, "\tlda.w #0\n");
            } else if (cnt >= 8) {
                /* XBA + mask + remaining shifts */
                fprintf(outf, "\txba\n");
                fprintf(outf, "\tand.w #$00FF\n");
                for (int j = 0; j < cnt - 8; j++)
                    fprintf(outf, "\tlsr a\n");
            } else {
                for (int j = 0; j < cnt; j++)
                    fprintf(outf, "\tlsr a\n");
            }
        } else {
            fprintf(outf, "\tpha\n");
            emitload_adj(r1, fn, 2);
            fprintf(outf, "\ttax\n");
            fprintf(outf, "\tpla\n");
            fprintf(outf, "\tcpx #0\n");
            fprintf(outf, "\tbeq +\n");
            fprintf(outf, "-\tlsr a\n");
            fprintf(outf, "\tdex\n");
            fprintf(outf, "\tbne -\n");
            fprintf(outf, "+\n");
        }
        emitstore(i->to, fn);
        break;

    case Ocopy:
        /* Leaf opt: propagate alias through copy chains */
        if (alias_opt && rtype(r0) == RTmp && r0.val >= Tmp0) {
            int src_idx = r0.val - Tmp0;
            if (src_idx >= 0 && src_idx < MAX_ALIAS_TEMPS && temp_alias[src_idx] != 0) {
                int dst_idx = (rtype(i->to) == RTmp && i->to.val >= Tmp0) ? i->to.val - Tmp0 : -1;
                if (dst_idx >= 0 && dst_idx < MAX_ALIAS_TEMPS) {
                    temp_alias[dst_idx] = temp_alias[src_idx];
                    break;  /* skip copy entirely */
                }
            }
        }
        if (!req(i->to, r0)) {
            emitload(r0, fn);
            emitstore(i->to, fn);
            /* A Kl copy moves both words. gvn folds every copy seen so far
             * before emission, which is the only reason this lowered the
             * low word alone without a miscompile. */
            if (i->cls == Kl && !ref_to_is_addr_only(i->to)) {
                emit_load_high(r0, fn, 0);
                emit_store_high(i->to, fn);
            }
        }
        break;

    /* Comparison operations - produce 0 or 1.
     *
     * Kl variants (Oc*l) cascade high → low: compare high halves first,
     * fall through to low-half compare only when high halves are equal.
     * The high-half test uses the same signed/unsigned branch as the Kw
     * path; the low-half test is ALWAYS unsigned (bcc) because the low
     * half is the less-significant unsigned chunk of a two's-complement
     * value once the high half has decided the sign.
     *
     * Label scheme for the 10 ordered Kl compares: 4 forward labels.
     *   +     "high halves equal — go compare low"
     *   ++    "set result to 1 (true) and jump to end"
     *   +++   "set result to 0 (false) and jump to end"
     *   ++++  "end"
     */
    case Oceqw:
        if (eq_swap(i->op, r0, r1)) {
            emitload(r1, fn);
            emitop2("cmp", r0, fn);
        } else {
            emitload(r0, fn);
            emitop2("cmp", r1, fn);
        }
        fprintf(outf, "\tbeq +\n");
        fprintf(outf, "\tlda.w #0\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #1\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Oceql:
        emit_load_high(r0, fn, 0);
        emitop2_high("cmp", r1, fn);
        fprintf(outf, "\tbne +\n");
        emitload(r0, fn);
        emitop2("cmp", r1, fn);
        fprintf(outf, "\tbne +\n");
        fprintf(outf, "\tlda.w #1\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #0\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocnew:
        if (eq_swap(i->op, r0, r1)) {
            emitload(r1, fn);
            emitop2("cmp", r0, fn);
        } else {
            emitload(r0, fn);
            emitop2("cmp", r1, fn);
        }
        fprintf(outf, "\tbne +\n");
        fprintf(outf, "\tlda.w #0\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #1\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocnel:
        emit_load_high(r0, fn, 0);
        emitop2_high("cmp", r1, fn);
        fprintf(outf, "\tbne +\n");
        emitload(r0, fn);
        emitop2("cmp", r1, fn);
        fprintf(outf, "\tbne +\n");
        fprintf(outf, "\tlda.w #0\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #1\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocsltw:
        /* Signed less than (N = a < b, overflow folded in) */
        emit_scmp_w(r0, r1, fn);
        fprintf(outf, "\tbmi +\n");
        fprintf(outf, "\tlda.w #0\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #1\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocsltl:
        /* Signed less than (32-bit): cascade high → low. */
        emit_scmp_high(r0, r1, fn, "+");   /* Z-test first, then N with overflow folded */
        fprintf(outf, "\tbmi ++\n");
        fprintf(outf, "\tbra +++\n");
        fprintf(outf, "+\n");
        emitload(r0, fn);
        emitop2("cmp", r1, fn);
        fprintf(outf, "\tbcc ++\n");
        fprintf(outf, "\tbra +++\n");
        fprintf(outf, "++\tlda.w #1\n");
        fprintf(outf, "\tbra ++++\n");
        fprintf(outf, "+++\tlda.w #0\n");
        fprintf(outf, "++++\n");
        emitstore(i->to, fn);
        break;

    case Ocsgtw:
        /* Signed greater than: swap operands and use less than */
        emit_scmp_w(r1, r0, fn);
        fprintf(outf, "\tbmi +\n");
        fprintf(outf, "\tlda.w #0\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #1\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocsgtl:
        /* Signed greater than (32-bit): test r1 < r0. */
        emit_scmp_high(r1, r0, fn, "+");   /* Z-test first, then N with overflow folded */
        fprintf(outf, "\tbmi ++\n");
        fprintf(outf, "\tbra +++\n");
        fprintf(outf, "+\n");
        emitload(r1, fn);
        emitop2("cmp", r0, fn);
        fprintf(outf, "\tbcc ++\n");
        fprintf(outf, "\tbra +++\n");
        fprintf(outf, "++\tlda.w #1\n");
        fprintf(outf, "\tbra ++++\n");
        fprintf(outf, "+++\tlda.w #0\n");
        fprintf(outf, "++++\n");
        emitstore(i->to, fn);
        break;

    case Ocslew:
        /* Signed less or equal: !(a > b) */
        emit_scmp_w(r1, r0, fn);
        fprintf(outf, "\tbmi +\n");
        fprintf(outf, "\tlda.w #1\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #0\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocslel:
        /* Signed <= (32-bit): NOT (r1 < r0). */
        emit_scmp_high(r1, r0, fn, "+");   /* Z-test first, then N with overflow folded */
        fprintf(outf, "\tbmi +++\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\n");
        emitload(r1, fn);
        emitop2("cmp", r0, fn);
        fprintf(outf, "\tbcc +++\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "++\tlda.w #1\n");
        fprintf(outf, "\tbra ++++\n");
        fprintf(outf, "+++\tlda.w #0\n");
        fprintf(outf, "++++\n");
        emitstore(i->to, fn);
        break;

    case Ocsgew:
        /* Signed greater or equal: !(a < b) */
        emit_scmp_w(r0, r1, fn);
        fprintf(outf, "\tbmi +\n");
        fprintf(outf, "\tlda.w #1\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #0\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocsgel:
        /* Signed >= (32-bit): NOT (r0 < r1). */
        emit_scmp_high(r0, r1, fn, "+");   /* Z-test first, then N with overflow folded */
        fprintf(outf, "\tbmi +++\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\n");
        emitload(r0, fn);
        emitop2("cmp", r1, fn);
        fprintf(outf, "\tbcc +++\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "++\tlda.w #1\n");
        fprintf(outf, "\tbra ++++\n");
        fprintf(outf, "+++\tlda.w #0\n");
        fprintf(outf, "++++\n");
        emitstore(i->to, fn);
        break;

    case Ocultw:
        /* Unsigned less than */
        emitload(r0, fn);
        emitop2("cmp", r1, fn);
        fprintf(outf, "\tbcc +\n");
        fprintf(outf, "\tlda.w #0\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #1\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocultl:
        /* Unsigned < (32-bit): both halves use bcc. */
        emit_load_high(r0, fn, 0);
        emitop2_high("cmp", r1, fn);
        fprintf(outf, "\tbeq +\n");
        fprintf(outf, "\tbcc ++\n");
        fprintf(outf, "\tbra +++\n");
        fprintf(outf, "+\n");
        emitload(r0, fn);
        emitop2("cmp", r1, fn);
        fprintf(outf, "\tbcc ++\n");
        fprintf(outf, "\tbra +++\n");
        fprintf(outf, "++\tlda.w #1\n");
        fprintf(outf, "\tbra ++++\n");
        fprintf(outf, "+++\tlda.w #0\n");
        fprintf(outf, "++++\n");
        emitstore(i->to, fn);
        break;

    case Ocugtw:
        /* Unsigned greater than */
        emitload(r1, fn);
        emitop2("cmp", r0, fn);
        fprintf(outf, "\tbcc +\n");
        fprintf(outf, "\tlda.w #0\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #1\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocugtl:
        /* Unsigned > (32-bit): test r1 < r0. */
        emit_load_high(r1, fn, 0);
        emitop2_high("cmp", r0, fn);
        fprintf(outf, "\tbeq +\n");
        fprintf(outf, "\tbcc ++\n");
        fprintf(outf, "\tbra +++\n");
        fprintf(outf, "+\n");
        emitload(r1, fn);
        emitop2("cmp", r0, fn);
        fprintf(outf, "\tbcc ++\n");
        fprintf(outf, "\tbra +++\n");
        fprintf(outf, "++\tlda.w #1\n");
        fprintf(outf, "\tbra ++++\n");
        fprintf(outf, "+++\tlda.w #0\n");
        fprintf(outf, "++++\n");
        emitstore(i->to, fn);
        break;

    case Oculew:
        /* Unsigned less or equal */
        emitload(r1, fn);
        emitop2("cmp", r0, fn);
        fprintf(outf, "\tbcc +\n");
        fprintf(outf, "\tlda.w #1\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #0\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Oculel:
        /* Unsigned <= (32-bit): NOT (r1 < r0). */
        emit_load_high(r1, fn, 0);
        emitop2_high("cmp", r0, fn);
        fprintf(outf, "\tbeq +\n");
        fprintf(outf, "\tbcc +++\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\n");
        emitload(r1, fn);
        emitop2("cmp", r0, fn);
        fprintf(outf, "\tbcc +++\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "++\tlda.w #1\n");
        fprintf(outf, "\tbra ++++\n");
        fprintf(outf, "+++\tlda.w #0\n");
        fprintf(outf, "++++\n");
        emitstore(i->to, fn);
        break;

    case Ocugew:
        /* Unsigned greater or equal */
        emitload(r0, fn);
        emitop2("cmp", r1, fn);
        fprintf(outf, "\tbcc +\n");
        fprintf(outf, "\tlda.w #1\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\tlda.w #0\n");
        fprintf(outf, "++\n");
        emitstore(i->to, fn);
        break;

    case Ocugel:
        /* Unsigned >= (32-bit): NOT (r0 < r1). */
        emit_load_high(r0, fn, 0);
        emitop2_high("cmp", r1, fn);
        fprintf(outf, "\tbeq +\n");
        fprintf(outf, "\tbcc +++\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "+\n");
        emitload(r0, fn);
        emitop2("cmp", r1, fn);
        fprintf(outf, "\tbcc +++\n");
        fprintf(outf, "\tbra ++\n");
        fprintf(outf, "++\tlda.w #1\n");
        fprintf(outf, "\tbra ++++\n");
        fprintf(outf, "+++\tlda.w #0\n");
        fprintf(outf, "++++\n");
        emitstore(i->to, fn);
        break;

    case Ostorel:
        /* === A7.4: store 32-bit value (Kl) — both halves from r0 ===
         * Old code hardcoded the high word to 0, which silently dropped
         * the bank byte of any pointer or the high half of any u32.
         * Now: low half via emitload, high half via emit_load_high. */
        /* B2: far store through a runtime pointer → [tcc__r9] / ,y */
        if (far_store_via_ptr(i, fn)) {
            emit_far_ptr_store(i, fn);
            break;
        }
        emitload(r0, fn);  /* Load low 16 bits */
        {
            int aslot = getallocslot(r1, fn);
            if (aslot >= 0) {
                emit_stack_store((aslot + 1) * 2, 0);
                emit_load_high(r0, fn, 0);
                emit_stack_store((aslot + 1) * 2 + 2, 0);
            } else if (isvreg(r1)) {
                fprintf(outf, "\tsta ($%02X)\n", regaddr(r1.val));
                emit_load_high(r0, fn, 0);
                fprintf(outf, "\tldy.w #2\n");
                fprintf(outf, "\tsta ($%02X),y\n", regaddr(r1.val));
            } else if (rtype(r1) == RCon) {
                c = &fn->con[r1.val];
                if (c->type == CAddr) {
                    /* B2: far symbol → absolute long (linker bank) */
                    char w = is_far(i) ? 'l' : 'w';
                    fprintf(outf, "\tsta.%c %s", w, stripsym(str(c->sym.id)));
                    if (c->bits.i)
                        fprintf(outf, "+%d", (int)c->bits.i);
                    fprintf(outf, "\n");
                    emit_load_high(r0, fn, 0);
                    fprintf(outf, "\tsta.%c %s+%d\n", w,
                            stripsym(str(c->sym.id)), (int)c->bits.i + 2);
                } else {
                    fprintf(outf, "\tsta.l $%06lX\n",
                            (unsigned long)c->bits.i);
                    emit_load_high(r0, fn, 0);
                    fprintf(outf, "\tsta.l $%06lX\n",
                            (unsigned long)c->bits.i + 2);
                }
            } else {
                /* Address in temp — push low value, load high to A,
                 * push it too, then pop both in order via X-indirect. */
                fprintf(outf, "\tpha\n");                /* save low */
                emitload_adj(r1, fn, 2);                 /* dest addr */
                fprintf(outf, "\ttax\n");
                fprintf(outf, "\tpla\n");                /* restore low */
                fprintf(outf, "\tsta.l $0000,x\n");
                emit_load_high(r0, fn, 0);
                fprintf(outf, "\tsta.l $0002,x\n");
            }
        }
        acache_invalidate();
        break;

    case Ostorew:
    case Ostoreh:
        /* Leaf opt: skip storew into param-shadow alloc slot */
        if (alias_opt && rtype(r1) == RTmp && r1.val >= Tmp0) {
            int aidx = r1.val - Tmp0;
            if (aidx >= 0 && aidx < MAX_ALIAS_TEMPS && alloc_param[aidx] != 0)
                break;  /* param already in caller frame, skip copy */
        }
        /* B2: far store through a runtime pointer → [tcc__r9] */
        if (far_store_via_ptr(i, fn)) {
            emit_far_ptr_store(i, fn);
            break;
        }
        /* stz optimization: store zero to symbol without loading A
         * (no long-addressing stz exists — far symbols take lda #0). */
        if (rtype(r0) == RCon && fn->con[r0.val].type == CBits
            && (fn->con[r0.val].bits.i & 0xFFFF) == 0
            && rtype(r1) == RCon && fn->con[r1.val].type == CAddr
            && !is_far(i)) {
            c = &fn->con[r1.val];
            fprintf(outf, "\tstz.w %s", stripsym(str(c->sym.id)));
            if (c->bits.i)
                fprintf(outf, "+%d", (int)c->bits.i);
            fprintf(outf, "\n");
            acache_invalidate();
            break;
        }
        /* Indirect store with r1 in A-cache: address already in A,
         * transfer to X before loading value. Avoids pha/emitload_adj/tax/pla. */
        {
            int aslot_r1 = getallocslot(r1, fn);
            if (aslot_r1 < 0 && !isvreg(r1) && rtype(r1) != RCon
                && acache_has(r1)) {
                fprintf(outf, "\ttax\n");
                acache_invalidate();
                emitload(r0, fn);
                fprintf(outf, "\tsta.l $0000,x\n");
                acache_invalidate();
                break;
            }
        }
        emitload(r0, fn);
        {
            int aslot = getallocslot(r1, fn);
            if (aslot >= 0) {
                /* Store to stack-allocated local variable */
                emit_stack_store((aslot + 1) * 2, 0);
            } else if (isvreg(r1)) {
                fprintf(outf, "\tsta ($%02X)\n", regaddr(r1.val));
            } else if (rtype(r1) == RCon) {
                /* Direct address constant or symbol */
                c = &fn->con[r1.val];
                if (c->type == CAddr) {
                    /* Symbol address - emit symbol name (B2: `.l` when far) */
                    fprintf(outf, "\tsta.%c %s", is_far(i) ? 'l' : 'w',
                            stripsym(str(c->sym.id)));
                    if (c->bits.i)
                        fprintf(outf, "+%d", (int)c->bits.i);
                    fprintf(outf, "\n");
                } else {
                    /* Literal address */
                    fprintf(outf, "\tsta.l $%06lX\n", (unsigned long)c->bits.i);
                }
            } else {
                /* Address in temp - indirect store */
                /* IMPORTANT: After pha, stack offsets change by 2 */
                fprintf(outf, "\tpha\n");
                emitload_adj(r1, fn, 2);  /* Adjust for pushed value */
                fprintf(outf, "\ttax\n");
                fprintf(outf, "\tpla\n");
                fprintf(outf, "\tsta.l $0000,x\n");
            }
        }
        acache_invalidate();
        break;

    case Ostoreb:
        /* Byte store with mode tracking.
         * For constant zero to symbol: use stz (no lda needed).
         * For constant values: switch to 8-bit first, use 8-bit immediate (2 bytes).
         * For variable values: load in 16-bit, then switch to 8-bit for store.
         */
        /* B2: far store through a runtime pointer → [tcc__r9] */
        if (far_store_via_ptr(i, fn)) {
            emit_far_ptr_store(i, fn);
            break;
        }
        if (rtype(r0) == RCon && fn->con[r0.val].type == CBits
            && (fn->con[r0.val].bits.i & 0xFF) == 0
            && rtype(r1) == RCon && fn->con[r1.val].type == CAddr
            && !is_far(i)) {
            /* Byte store zero to symbol: use stz (no long form — far
             * symbols take the 8-bit immediate path below) */
            emit_sep20();
            c = &fn->con[r1.val];
            fprintf(outf, "\tstz.w %s", stripsym(str(c->sym.id)));
            if (c->bits.i)
                fprintf(outf, "+%d", (int)c->bits.i);
            fprintf(outf, "\n");
            acache_invalidate();
            break;
        }
        if (rtype(r0) == RCon && fn->con[r0.val].type == CBits) {
            /* Constant value: switch to 8-bit first, then 8-bit immediate */
            int val = fn->con[r0.val].bits.i & 0xFF;
            emit_sep20();
            fprintf(outf, "\tlda #%d\n", val);  /* 8-bit immediate (2 bytes) */
        } else {
            /* Variable value: loaded in the current width (8 bits after
             * another byte store: the store reads the low byte only, and
             * emitload sizes an immediate to the accumulator), then 8-bit */
            emitload(r0, fn);
            emit_sep20();
        }
        {
            int aslot = getallocslot(r1, fn);
            if (aslot >= 0) {
                /* Store to stack-allocated local variable */
                emit_stack_store((aslot + 1) * 2, 0);
            } else if (isvreg(r1)) {
                fprintf(outf, "\tsta ($%02X)\n", regaddr(r1.val));
            } else if (rtype(r1) == RCon) {
                /* Direct address constant or symbol */
                c = &fn->con[r1.val];
                if (c->type == CAddr) {
                    /* Symbol address - emit symbol name (B2: `.l` when far) */
                    fprintf(outf, "\tsta.%c %s", is_far(i) ? 'l' : 'w',
                            stripsym(str(c->sym.id)));
                    if (c->bits.i)
                        fprintf(outf, "+%d", (int)c->bits.i);
                    fprintf(outf, "\n");
                } else {
                    /* Literal address */
                    fprintf(outf, "\tsta.l $%06lX\n", (unsigned long)c->bits.i);
                }
            } else {
                /* Address in temp - indirect store */
                /* A already has the value, load addr to X, then store */
                /* IMPORTANT: After pha, stack offsets change by 2 */
                emit_rep20();               /* Need 16-bit for address */
                fprintf(outf, "\tpha\n");       /* Save value */
                emitload_adj(r1, fn, 2);        /* Adjust for pushed value */
                fprintf(outf, "\ttax\n");
                fprintf(outf, "\tpla\n");
                emit_sep20();               /* Back to 8-bit for store */
                fprintf(outf, "\tsta.l $0000,x\n");
            }
        }
        /* Don't emit_rep20() here — let next instruction decide.
         * If next is another Ostoreb, we stay in 8-bit mode (saving 6 cycles).
         * emitins() ensures 16-bit for all non-byte ops at entry.
         */
        acache_invalidate();
        break;

    case Oloadsw:
    case Oloaduw:
    case Oload:
        /* === A7.3: Kl pair load (32-bit / pointer load) ===
         * Lowers `Oload Kl` to two 16-bit loads (low at addr, high at
         * addr+2), each stored to the corresponding half of the dest Kl
         * temp's widened slot. */
        if (i->op == Oload && i->cls == Kl) {
            /* Narrowing: when the loaded Kl value is used only as an
             * address for bank-discarding load/store (mark_addr_only_kl),
             * skip reading and storing the high half. Saves ~9 cycles per
             * 32-bit-pointer-load-then-deref pattern (typical for `*a`
             * after `T *a` param materialisation). */
            int skip_high = ref_to_is_addr_only(i->to);
            int aslot = getallocslot(r0, fn);
            if (aslot >= 0) {
                emit_stack_load((aslot + 1) * 2, 0);
                emitstore(i->to, fn);
                if (!skip_high) {
                    emit_stack_load((aslot + 1) * 2 + 2, 0);
                    emit_store_high(i->to, fn);
                }
            } else if (rtype(r0) == RSlot) {
                int s = rsval(r0);
                int low_off = (s < 0)
                    ? framesize + PARAM_OFFSET + (-s)
                    : SOFF(s);
                emit_stack_load(low_off, 0);
                emitstore(i->to, fn);
                if (!skip_high) {
                    emit_stack_load(low_off + 2, 0);
                    emit_store_high(i->to, fn);
                }
            } else if (rtype(r0) == RCon && fn->con[r0.val].type == CAddr) {
                Con *c0 = &fn->con[r0.val];
                int off = (int)c0->bits.i;
                char w = is_far(i) ? 'l' : 'w';   /* B2: far symbol → long */
                fprintf(outf, "\tlda.%c %s", w, stripsym(str(c0->sym.id)));
                if (off)
                    fprintf(outf, "+%d", off);
                fprintf(outf, "\n");
                emitstore(i->to, fn);
                if (!skip_high) {
                    fprintf(outf, "\tlda.%c %s+%d\n", w,
                            stripsym(str(c0->sym.id)), off + 2);
                    emit_store_high(i->to, fn);
                }
            } else if (isvreg(r0)) {
                /* Near-pointer in DP virtual register — bank is implicit. */
                fprintf(outf, "\tlda ($%02X)\n", regaddr(r0.val));
                emitstore(i->to, fn);
                if (!skip_high) {
                    fprintf(outf, "\tldy.w #2\n");
                    fprintf(outf, "\tlda ($%02X),y\n", regaddr(r0.val));
                    emit_store_high(i->to, fn);
                }
            } else if (is_far(i)) {
                /* B2: far 32-bit load — decomposed operand or [tcc__r9] */
                emit_far_ptr_load_kl(i, fn, skip_high);
            } else {
                /* 24-bit pointer in temp — stage in tcc__r9 (3 bytes),
                 * indirect-load 4 bytes. */
                emit_cst_ptr_setup(r0, fn);
                fprintf(outf, "\tlda [tcc__r9]\n");
                emitstore(i->to, fn);
                if (!skip_high) {
                    fprintf(outf, "\tldy.w #2\n");
                    fprintf(outf, "\tlda [tcc__r9],y\n");
                    emit_store_high(i->to, fn);
                }
            }
            acache_invalidate();
            break;
        }
        /* Leaf opt: alias param slot loads instead of copying */
        if (alias_opt && rtype(r0) == RSlot && rsval(r0) < 0) {
            int idx = (rtype(i->to) == RTmp && i->to.val >= Tmp0) ? i->to.val - Tmp0 : -1;
            if (idx >= 0 && idx < MAX_ALIAS_TEMPS) {
                temp_alias[idx] = rsval(r0);
                break;  /* skip the load+store entirely */
            }
        }
        /* Leaf opt: loadw from param-shadow alloc → alias to param */
        if (alias_opt && rtype(r0) == RTmp && r0.val >= Tmp0) {
            int aidx = r0.val - Tmp0;
            if (aidx >= 0 && aidx < MAX_ALIAS_TEMPS && alloc_param[aidx] != 0) {
                int didx = (rtype(i->to) == RTmp && i->to.val >= Tmp0) ? i->to.val - Tmp0 : -1;
                if (didx >= 0 && didx < MAX_ALIAS_TEMPS) {
                    temp_alias[didx] = alloc_param[aidx];
                    break;  /* skip the load+store — will read from caller frame */
                }
            }
        }
        {
            int aslot = getallocslot(r0, fn);
            if (is_far(i) && aslot < 0 && rtype(r0) == RCon
                && fn->con[r0.val].type == CAddr) {
                /* cst/far + folded symbol: absolute LONG read (#121, B2) */
                Con *c1 = &fn->con[r0.val];
                fprintf(outf, "\tlda.l %s", stripsym(str(c1->sym.id)));
                if (c1->bits.i)
                    fprintf(outf, "+%d", (int)c1->bits.i);
                fprintf(outf, "\n");
            } else if (is_far(i) && aslot < 0 && rtype(r0) != RSlot
                       && !isvreg(r0)) {
                /* cst/far + runtime pointer: bank-honouring 16-bit read
                 * (#121, B2) — decomposed operand or [tcc__r9] */
                emit_far_ptr_load(i, fn, 0);
            } else if (aslot >= 0) {
                /* Load from stack-allocated local variable */
                emit_stack_load((aslot + 1) * 2, 0);
            } else if (rtype(r0) == RSlot) {
                /* Direct stack access (e.g., loading parameter) */
                emitload(r0, fn);
            } else if (isvreg(r0)) {
                /* Indirect through register */
                fprintf(outf, "\tlda ($%02X)\n", regaddr(r0.val));
            } else if (rtype(r0) == RCon && fn->con[r0.val].type == CAddr) {
                /* Direct load from global/extern symbol */
                Con *c = &fn->con[r0.val];
                fprintf(outf, "\tlda.w %s", stripsym(str(c->sym.id)));
                if (c->bits.i)
                    fprintf(outf, "+%d", (int)c->bits.i);
                fprintf(outf, "\n");
            } else {
                /* Address in temp - indirect load */
                emitload(r0, fn);
                fprintf(outf, "\ttax\n");
                fprintf(outf, "\tlda.l $0000,x\n");
            }
        }
        emitstore(i->to, fn);
        break;

    case Oloadsb:
    case Oloadub:
        /* Load byte from memory, zero/sign extend to 16-bit. A6a R1: a
         * word read when byte_load_as_word() says the byte above may be
         * read too; the mask below keeps the low byte either way. */
        bw = byte_load_as_word(i, fn);
        if (is_far(i) && rtype(r0) == RCon
            && fn->con[r0.val].type == CAddr) {
            /* cst/far + folded symbol address: absolute LONG — the linker
             * supplies the 24-bit address, correct in any bank (#121, B2) */
            Con *c0 = &fn->con[r0.val];
            if (bw) emit_rep20(); else emit_sep20();
            fprintf(outf, "\tlda.l %s", stripsym(str(c0->sym.id)));
            if (c0->bits.i)
                fprintf(outf, "+%d", (int)c0->bits.i);
            fprintf(outf, "\n");
            emit_rep20();
            acache_invalidate();
        } else if (is_far(i) && !isvreg(r0) && getallocslot(r0, fn) < 0) {
            /* cst/far + runtime pointer: bank-honouring byte read
             * (#121, B2) — decomposed operand or [tcc__r9] */
            emit_far_ptr_load(i, fn, !bw);
        } else if (isvreg(r0)) {
            /* Pointer in virtual register - use indirect */
            if (bw) emit_rep20(); else emit_sep20();
            fprintf(outf, "\tlda ($%02X)\n", regaddr(r0.val));
            emit_rep20();
            acache_invalidate();
        } else if (rtype(r0) == RCon && fn->con[r0.val].type == CAddr) {
            /* Direct load from global/extern symbol */
            Con *c = &fn->con[r0.val];
            if (bw) emit_rep20(); else emit_sep20();
            fprintf(outf, "\tlda.w %s", stripsym(str(c->sym.id)));
            if (c->bits.i)
                fprintf(outf, "+%d", (int)c->bits.i);
            fprintf(outf, "\n");
            emit_rep20();
            acache_invalidate();
        } else {
            /* Pointer in stack slot - load addr, then indirect through X.
             * The address load MUST be 16-bit: a preceding Ostoreb leaves
             * A in 8-bit mode (it deliberately doesn't restore — see its
             * emit), and emitins() exempts byte ops from the entry
             * emit_rep20(). Without this rep the 16-bit `lda addr,s` loads
             * only the pointer's LOW byte and `tax` keeps a stale high
             * byte, so the deref reads the wrong page (issue #99). The
             * Ostoreb store-indirect path does the same emit_rep20() before
             * its address load; this mirrors it. emit_rep20() is a no-op
             * when already 16-bit, so the common path costs nothing. */
            emit_rep20();
            emitload(r0, fn);  /* Load pointer value to A (16-bit) */
            fprintf(outf, "\ttax\n");  /* Transfer to X */
            if (!bw)
                emit_sep20();
            fprintf(outf, "\tlda.l $0000,x\n");  /* Load byte from memory */
            emit_rep20();
            acache_invalidate();
        }
        fprintf(outf, "\tand.w #$00FF\n");  /* Zero extend */
        if (i->op == Oloadsb) {
            /* Sign extend */
            fprintf(outf, "\tcmp.w #$0080\n");
            fprintf(outf, "\tbcc +\n");
            fprintf(outf, "\tora.w #$FF00\n");
            fprintf(outf, "+\n");
        }
        emitstore(i->to, fn);
        break;

    case Oextsb:
        /* Sign extend byte to word (or to long if i->cls == Kl) */
        emitload(r0, fn);
        fprintf(outf, "\tand.w #$00FF\n");
        fprintf(outf, "\tcmp.w #$0080\n");
        fprintf(outf, "\tbcc +\n");
        fprintf(outf, "\tora.w #$FF00\n");
        fprintf(outf, "+\n");
        emitstore(i->to, fn);
        /* === A6.11: extend high half for Kl dest === */
        if (i->cls == Kl) {
            /* The sign test must not rely on N surviving emitstore():
             * a far-frame store is `ldy #n ; sta [tcc__fp],y`, and ldy
             * rewrites N (found by the c_features ROM, 2026-09-13:
             * (s32)(s16)-7 came out as $0000FFF9). A still holds the
             * word, so derive the sign from a compare: C = A >= $8000. */
            fprintf(outf, "\tcmp.w #$8000\n");
            fprintf(outf, "\tbcc +\n");
            fprintf(outf, "\tlda.w #$FFFF\n");
            fprintf(outf, "\tbra ++\n");
            fprintf(outf, "+\tlda.w #0\n");
            fprintf(outf, "++\n");
            emit_store_high(i->to, fn);
        }
        break;

    case Oextub:
        /* Zero extend byte to word (or to long if i->cls == Kl) */
        emitload(r0, fn);
        fprintf(outf, "\tand.w #$00FF\n");
        emitstore(i->to, fn);
        if (i->cls == Kl && !ref_to_is_addr_only(i->to)) {
            fprintf(outf, "\tlda.w #0\n");
            emit_store_high(i->to, fn);
        }
        break;

    case Oextsh:
        /* Sign extend half (already 16-bit, no-op for Kw dest). For Kl
         * dest, propagate sign bit to high half. */
        if (i->cls != Kl && alias_opt && rtype(r0) == RTmp && r0.val >= Tmp0
            && rtype(i->to) == RTmp && i->to.val >= Tmp0) {
            int si = r0.val - Tmp0;
            int di = i->to.val - Tmp0;
            if (si >= 0 && si < MAX_ALIAS_TEMPS && temp_alias[si] != 0
                && di >= 0 && di < MAX_ALIAS_TEMPS) {
                temp_alias[di] = temp_alias[si];
                break;
            }
        }
        emitload(r0, fn);
        emitstore(i->to, fn);
        if (i->cls == Kl) {
            /* The sign test must not rely on N surviving emitstore():
             * a far-frame store is `ldy #n ; sta [tcc__fp],y`, and ldy
             * rewrites N (found by the c_features ROM, 2026-09-13:
             * (s32)(s16)-7 came out as $0000FFF9). A still holds the
             * word, so derive the sign from a compare: C = A >= $8000. */
            fprintf(outf, "\tcmp.w #$8000\n");
            fprintf(outf, "\tbcc +\n");
            fprintf(outf, "\tlda.w #$FFFF\n");
            fprintf(outf, "\tbra ++\n");
            fprintf(outf, "+\tlda.w #0\n");
            fprintf(outf, "++\n");
            emit_store_high(i->to, fn);
        }
        break;

    case Oextuh:
        /* Zero extend half (already 16-bit, no-op for Kw dest). For Kl
         * dest, high half = 0. */
        if (i->cls != Kl && alias_opt && rtype(r0) == RTmp && r0.val >= Tmp0
            && rtype(i->to) == RTmp && i->to.val >= Tmp0) {
            int si = r0.val - Tmp0;
            int di = i->to.val - Tmp0;
            if (si >= 0 && si < MAX_ALIAS_TEMPS && temp_alias[si] != 0
                && di >= 0 && di < MAX_ALIAS_TEMPS) {
                temp_alias[di] = temp_alias[si];
                break;
            }
        }
        emitload(r0, fn);
        emitstore(i->to, fn);
        if (i->cls == Kl && !ref_to_is_addr_only(i->to)) {
            fprintf(outf, "\tlda.w #0\n");
            emit_store_high(i->to, fn);
        }
        break;

    case Oextsw:
        /* Sign extend word to long. For Kw dest: copy. For Kl dest:
         * propagate sign bit to high half. */
        if (i->cls != Kl && alias_opt && rtype(r0) == RTmp && r0.val >= Tmp0
            && rtype(i->to) == RTmp && i->to.val >= Tmp0) {
            int si = r0.val - Tmp0;
            int di = i->to.val - Tmp0;
            if (si >= 0 && si < MAX_ALIAS_TEMPS && temp_alias[si] != 0
                && di >= 0 && di < MAX_ALIAS_TEMPS) {
                temp_alias[di] = temp_alias[si];
                break;
            }
        }
        emitload(r0, fn);
        emitstore(i->to, fn);
        if (i->cls == Kl) {
            /* The sign test must not rely on N surviving emitstore():
             * a far-frame store is `ldy #n ; sta [tcc__fp],y`, and ldy
             * rewrites N (found by the c_features ROM, 2026-09-13:
             * (s32)(s16)-7 came out as $0000FFF9). A still holds the
             * word, so derive the sign from a compare: C = A >= $8000. */
            fprintf(outf, "\tcmp.w #$8000\n");
            fprintf(outf, "\tbcc +\n");
            fprintf(outf, "\tlda.w #$FFFF\n");
            fprintf(outf, "\tbra ++\n");
            fprintf(outf, "+\tlda.w #0\n");
            fprintf(outf, "++\n");
            emit_store_high(i->to, fn);
        }
        break;

    case Oextuw:
        /* Zero extend word to long. For Kw dest: copy. For Kl dest:
         * high half = 0. */
        if (i->cls != Kl && alias_opt && rtype(r0) == RTmp && r0.val >= Tmp0
            && rtype(i->to) == RTmp && i->to.val >= Tmp0) {
            int si = r0.val - Tmp0;
            int di = i->to.val - Tmp0;
            if (si >= 0 && si < MAX_ALIAS_TEMPS && temp_alias[si] != 0
                && di >= 0 && di < MAX_ALIAS_TEMPS) {
                temp_alias[di] = temp_alias[si];
                break;
            }
        }
        emitload(r0, fn);
        emitstore(i->to, fn);
        if (i->cls == Kl && !ref_to_is_addr_only(i->to)) {
            fprintf(outf, "\tlda.w #0\n");
            emit_store_high(i->to, fn);
        }
        break;

    case Oarg:
    case Oargsb:
    case Oargub:
    case Oargsh:
    case Oarguh:
        /* Tail call: store arg to param slot instead of pushing */
        if (tail_call_ins && i >= tail_call_first_arg && i < tail_call_ins) {
            /* Target slot for this argument. With a frame in flight, the
             * caller-slot lives at `4 + framesize + idx*2` from current SP;
             * the Ocall handler's teardown will then add framesize back to
             * SP so the callee sees the arg at the canonical `4 + idx*2`.
             * For the C.1 frameless case framesize=0 so this collapses to
             * the original expression. */
            int tgt_off = 4 + framesize + (tail_call_nargs - 1 - tail_call_arg_idx) * 2;
            /* Check if the arg is already at the correct position. The
             * alias check only applies in the frameless (leaf_opt) path —
             * with a frame leaf_opt is off, temp_alias is empty, and we
             * fall through to the load+store path. */
            int same_pos = 0;
            if (framesize == 0 && rtype(r0) == RTmp && r0.val >= Tmp0) {
                int aidx = r0.val - Tmp0;
                if (aidx >= 0 && aidx < MAX_ALIAS_TEMPS && temp_alias[aidx] != 0) {
                    int poff = PARAM_OFFSET + (-temp_alias[aidx]);
                    if (poff == tgt_off)
                        same_pos = 1;
                }
            }
            if (!same_pos) {
                /* Load value and store to target param slot. emitload uses
                 * argbytes-adjusted offsets when reading from caller's
                 * params; argbytes is 0 in the tail-call branch (we don't
                 * push) so the read is correct under either framesize. */
                emitload(r0, fn);
                emit_stack_store(tgt_off, 0);
                acache_invalidate();
            }
            tail_call_arg_idx++;
            /* Don't increment argbytes — no push happened */
            break;
        }
        /* Normal: push argument to stack.
         * Use pea.w for constants (saves 1 byte + 2 cycles, doesn't touch A).
         * For variables, use lda+pha. pha doesn't modify A, so set A-cache after.
         *
         * Kl args (pointers, u32) push 4 bytes: HIGH 16 first, then LOW 16.
         * Order is chosen so the callee reads the low half at the lower
         * stack offset (closer to the return address) — matches how
         * abi.c lays out param offsets for 16-bit args. */
        if (i->cls == Kl) {
            /* === Kl arg: push high then low === */
            if (rtype(r0) == RCon) {
                Con *ac = &fn->con[r0.val];
                if (ac->type == CBits) {
                    fprintf(outf, "\tpea.w %d\n",
                            (int)((ac->bits.i >> 16) & 0xFFFF));
                    fprintf(outf, "\tpea.w %d\n",
                            (int)(ac->bits.i & 0xFFFF));
                } else if (ac->type == CAddr) {
                    /* Bank byte via WLA-DX `:sym` operator. */
                    fprintf(outf, "\tpea.w :%s\n",
                            stripsym(str(ac->sym.id)));
                    fprintf(outf, "\tpea.w %s",
                            stripsym(str(ac->sym.id)));
                    if (ac->bits.i)
                        fprintf(outf, "+%d", (int)ac->bits.i);
                    fprintf(outf, "\n");
                } else {
                    /* Numeric constant Kl — fallback */
                    emit_load_high(r0, fn, argbytes);
                    fprintf(outf, "\tpha\n");
                    emitload_adj(r0, fn, argbytes + 2);
                    fprintf(outf, "\tpha\n");
                    acache_invalidate();
                }
            } else {
                emit_load_high(r0, fn, argbytes);
                fprintf(outf, "\tpha\n");
                emitload_adj(r0, fn, argbytes + 2);
                fprintf(outf, "\tpha\n");
                acache_invalidate();
            }
            argbytes += 4;
        } else if (rtype(r0) == RCon) {
            Con *ac = &fn->con[r0.val];
            if (ac->type == CBits) {
                fprintf(outf, "\tpea.w %d\n", (int)(ac->bits.i & 0xFFFF));
            } else if (ac->type == CAddr) {
                fprintf(outf, "\tpea.w %s", stripsym(str(ac->sym.id)));
                if (ac->bits.i)
                    fprintf(outf, "+%d", (int)ac->bits.i);
                fprintf(outf, "\n");
            } else {
                emitload_adj(r0, fn, argbytes);
                fprintf(outf, "\tpha\n");
                acache_set(r0);  /* pha doesn't change A — restore cache */
            }
            argbytes += 2;
        } else {
            emitload_adj(r0, fn, argbytes);
            fprintf(outf, "\tpha\n");
            acache_set(r0);  /* pha doesn't change A — restore cache */
            argbytes += 2;
        }
        break;

    case Ocall:
        /* Tail call: jml instead of jsl, skip cleanup and rtl.
         *
         * For framed functions (chantier C.2.1) we emit the frame
         * teardown right before the jml: the four-instruction sequence
         * `tsa; clc; adc.w #framesize; tas` restores the caller's SP so
         * that when `jml callee` lands, the stack looks like a normal
         * direct call from the original caller — `0,s` is the caller's
         * 24-bit return PC and the callee's `rtl` will skip our wrapper
         * entirely. We don't need to preserve A across the teardown
         * because the callee owns the return value (we're transferring
         * control, not collecting a result). For nargs > 0 we'd also
         * need to move the pushed args from "above the frame" to the
         * caller's param slots; that's chantier C.2.2 and is gated out
         * earlier in detect_block_tail_call so we never reach here for
         * those cases.
         *
         * Threshold: framesize > 2. The prologue elides the four-byte
         * allocation when framesize <= 2 (line ~2852: `if (framesize > 2)`)
         * because fn->slot=0 still yields framesize=2 from the alignment
         * `(slot+1)*2`, and a phantom 2-byte slot needs no real stack
         * space — pea/pha for outgoing args carry the load. The normal
         * epilogue mirrors this elision; the tail-call path must too,
         * or `tsa/clc/adc #2/tas` walks SP past the caller's return PC
         * and the callee's rtl pops garbage. */
        if (tail_call_ins && i == tail_call_ins) {
            if (framesize > 2) {
                fprintf(outf, "\ttsa\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.w #%d\n", framesize);
                fprintf(outf, "\ttas\n");
            }
            c = &fn->con[r0.val];
            fprintf(outf, "\tjml %s\n", stripsym(str(c->sym.id)));
            acache_invalidate();
            argbytes = 0;
            break;
        }
        if (rtype(r0) == RCon) {
            c = &fn->con[r0.val];
            if (c->type == CAddr) {
                fprintf(outf, "\tjsl %s\n", stripsym(str(c->sym.id)));
            } else {
                /* Numeric constant as call target (unusual) */
                fprintf(outf, "\tjsl $%06lX\n", (unsigned long)c->bits.i);
            }
        } else {
            /* Indirect call: function pointer in temp/slot (Kl class post-A6).
             * Load the 24-bit address into DP scratch tcc__r9 (low 16) +
             * tcc__r9+2 (bank byte in low 8), then jml [tcc__r9].
             * Push return address for RTL to work correctly. */
            emitload_adj(r0, fn, argbytes);
            fprintf(outf, "\tsta.b tcc__r9\n");
            emit_load_high(r0, fn, argbytes);  /* bank byte in low 8 of A */
            fprintf(outf, "\tsta.b tcc__r9+2\n");
            fprintf(outf, "\tphk\n");
            fprintf(outf, "\tpea ++-1\n");
            fprintf(outf, "\tjml [tcc__r9]\n");
            fprintf(outf, "++\n");
        }
        {
            int cleanup = argbytes;
            int has_retval = !req(i->to, R);
            argbytes = 0;
            if (cleanup > 0) {
                int nplx = cleanup / 2;
                /* PLX threshold: 5 cycles/plx vs arithmetic (13 w/retval, 9 void).
                 * PLX for ≤ 4 bytes (non-void) or ≤ 2 bytes (void). */
                int plx_limit = has_retval ? 2 : 1;
                if (nplx <= plx_limit) {
                    /* PLX cleanup: doesn't clobber A, preserves return value */
                    emit_plx_cleanup(cleanup);
                } else {
                    /* Arithmetic cleanup: clobbers A, needs tax/txa for retval */
                    if (has_retval)
                        fprintf(outf, "\ttax\n");
                    fprintf(outf, "\ttsa\n");
                    fprintf(outf, "\tclc\n");
                    fprintf(outf, "\tadc.w #%d\n", cleanup);
                    fprintf(outf, "\ttas\n");
                    if (has_retval)
                        fprintf(outf, "\ttxa\n");
                }
            }
            if (has_retval) {
                emitstore(i->to, fn);
                /* Kl call result: A held only the LOW 16 bits; the HIGH
                 * 16 bits are in tcc__retval_hi (per the Jretl callee
                 * convention added 2026-05-21). Pull it into A and store
                 * to the high half of i->to. */
                if (i->cls == Kl) {
                    fprintf(outf, "\tlda.b tcc__retval_hi\n");
                    emit_store_high(i->to, fn);
                }
            } else {
                acache_invalidate();
            }
        }
        break;

    case Oalloc4:
    case Oalloc8:
    case Oalloc16:
        /* Every alloc gets a fixed frame slot; a size known only at run
         * time (a variable-length array) has none. cproc refuses VLAs, this
         * catches any other front end (audit 04-1). */
        if (rtype(i->arg[0]) != RCon)
            err("alloc of a size known only at run time (a variable-length "
                "array) is not supported on w65816");
        if (framesize == 0)
            break;  /* frameless — allocs are dead, skip */
        /* alloc returns a pointer to stack space.
         * Compute absolute stack address: SP + offset.
         * The old code stored just the offset (2, 4, 6...),
         * which aliases tcc registers ($0000-$001F) when used
         * as a pointer via sta.l $0000,x.
         */
        {
            int aslot = getallocslot(i->to, fn);
            if (aslot >= 0) {
                fprintf(outf, "\ttsa\n");
                fprintf(outf, "\tclc\n");
                fprintf(outf, "\tadc.w #%d\n", (aslot + 1) * 2);
                emitstore(i->to, fn);
                /* The address of a local is a FAR pointer like any other
                 * (A6): its bank half must be written, and the stack lives
                 * in bank $00. Until 2026-09-21 only the low half was
                 * stored, so `&local` handed to a bank-honouring reader — a
                 * `const T *` parameter (#121), a lib asm routine reading
                 * the bank byte — carried whatever the stack held there:
                 * zero on a fresh power-on, which is why it survived, and
                 * a wild bank once earlier calls had dirtied that slot
                 * (collideRect(&a, &b) returning 0 in the lib fixture). */
                if (i->cls == Kl && !ref_to_is_addr_only(i->to)) {
                    fprintf(outf, "\tlda.w #0\n");
                    emit_store_high(i->to, fn);
                }
            }
        }
        break;

    case Odbgloc:
        /* Cooper source-level debug: emit the C source line as a WLA-safe comment
         * (NOT the shared `.loc`, which WLA can't parse). The line is an RInt ref
         * (parse.c stores `arg[0] = INT(line)`). Cooper joins these comments with
         * the .sym PC->asm-line table to get PC->C-line. */
        if (rtype(i->arg[0]) == RInt)
            fprintf(outf, "\t; @cline %d\n", rsval(i->arg[0]));
        break;

    default:
        /* An op this emitter can't lower is a MISCOMPILATION, not a
         * comment: the historical fallthrough silently dropped struct
         * assignments (Oblit0/Oblit1, op 60/61 — caught 2026-07-19 via
         * audioGetSampleInfo returning garbage). Fail the build. */
        {
            const char *hint;
            switch (i->op) {
            case Ovastart: case Ovaarg:
                hint = "variadic functions (va_start / va_arg) are not "
                       "supported on w65816; pass an array and a count";
                break;
            case Oparc: case Oargc:
                hint = "struct parameters and struct returns by value are "
                       "not supported on w65816; pass a pointer";
                break;
            case Oblit0: case Oblit1:
            case Oloaduh: case Oloadsh: case Ostoreh:
                /* blit is expanded to halfword loads/stores before it
                 * reaches the emitter; the front end never emits them
                 * otherwise on a 16-bit-int target */
                hint = "struct assignment is not supported yet; copy "
                       "field-by-field";
                break;
            default:
                hint = "this operation has no w65816 lowering";
            }
            fprintf(stderr,
                    "cc65816/qbe: unhandled IR op %d (%s) in function "
                    "emission — refusing to emit silently-wrong code: %s\n",
                    i->op, optab[i->op].name, hint);
        }
        exit(1);
    }

    /* A-cache is now maintained entirely by emitstore() (sets on store)
     * and emitload_adj() (invalidates on miss). No second switch needed.
     */
}

/*
 * Emit phi moves for a jump from 'from' to 'to'.
 *
 * The phis of a block take their values together: every argument is the
 * value it had BEFORE any of them is written. Until 2026-10-08 the moves
 * were emitted one after the other in list order, so a phi whose argument
 * is another phi's result read the new value —
 *
 *     for (...) { prev = cur; cur += d; }      // prev ended equal to cur
 *
 * (the lost-copy problem; a rotation `t = a; a = b; b = t` is the swap
 * problem). The moves are now ordered: one whose destination no pending
 * move still reads goes first; when every destination is still read — a
 * cycle — one value of the cycle is parked in tcc__r10 / tcc__r10h and its
 * readers take it from there. (difftest_stmt, seed 51)
 *
 * For each phi: a constant is stored to the result's slot, a temp in
 * another slot is copied, a temp in the same slot (coalesced) needs nothing.
 */
#define PHI_MAX 64

/* Slots [lo, hi) a temp occupies: a Kl temp owns two words. */
static void
phi_span(Fn *fn, Ref r, int *lo, int *hi)
{
    *lo = *hi = -1;
    if (rtype(r) != RTmp || r.val < Tmp0 || fn->tmp[r.val].slot < 0)
        return;
    *lo = fn->tmp[r.val].slot;
    *hi = *lo + (fn->tmp[r.val].cls == Kl ? 2 : 1);
}

/* Does this argument live in a stack slot of this frame? A constant and a
 * leaf-opt parameter alias (caller's frame) are never overwritten here. */
static int
phi_arg_in_slot(Fn *fn, Ref arg)
{
    int idx;
    if (rtype(arg) != RTmp || arg.val < Tmp0)
        return 0;
    idx = arg.val - Tmp0;
    if (alias_opt && idx >= 0 && idx < MAX_ALIAS_TEMPS
        && temp_alias[idx] != 0 && fn->tmp[arg.val].cls != Kl)
        return 0;
    return fn->tmp[arg.val].slot >= 0;
}

/* One move. `parked`: the argument's value is in tcc__r10 / tcc__r10h. */
static void
emit_one_phimove(Phi *p, Ref arg, int parked, Fn *fn)
{
    int dstslot = fn->tmp[p->to.val].slot;
    int rd = xy_of(p->to), ra = parked ? 0 : xy_of(arg);

    /* G1 probe: a phi coloured X or Y, or an argument that is */
    if (rd) {
        if (ra == rd) {
            xy_shadow_store(p->to);     /* the register holds it already */
            return;
        }
        if (ra) {
            xy_assert_use(arg);
            xy_note_def(p->to);
            fprintf(outf, rd == 1 ? "\ttyx\n" : "\ttxy\n");
        } else if (rtype(arg) == RCon && fn->con[arg.val].type == CBits) {
            xy_note_def(p->to);
            fprintf(outf, "\tld%c.w #%d\n", rd == 1 ? 'x' : 'y',
                    (int)(fn->con[arg.val].bits.i & 0xFFFF));
        } else {
            if (parked)
                fprintf(outf, "\tlda.b tcc__r10\n");
            else
                emitload(arg, fn);
            xy_note_def(p->to);
            fprintf(outf, rd == 1 ? "\ttax\n" : "\ttay\n");
            acache_invalidate();
        }
        xy_shadow_store(p->to);
        if (rd == 1)
            x_invalidate();
        return;
    }
    if (ra) {
        /* into a slot: the register's value, a Kl phi's high word 0 (a Kw
         * argument; a 32-bit one has a high half the colour does not
         * hold, and SOFF refuses it below) */
        if (p->cls == Kl && fn->tmp[arg.val].cls == Kl) {
            xy_fail[xy_k_of[arg.val]] |= 1, xy_why[xy_k_of[arg.val]] |= 1;
            return;
        }
        xy_assert_use(arg);
        fprintf(outf, ra == 1 ? "\ttxa\n" : "\ttya\n");
        emit_stack_store(SOFF(dstslot), 0);
        slot_wrote(p->to, 0);
        if (p->cls == Kl) {
            fprintf(outf, "\tlda.w #0\n");
            emit_stack_store(SOFF(dstslot) + 2, 0);
            slot_wrote(p->to, 1);
            note_high_written(p->to);
        }
        acache_invalidate();
        return;
    }

    /* Kl (4-byte far pointer / 32-bit) phi args must move BOTH halves: the
     * low/offset word at (slot+1)*2 and the high/bank word at
     * (slot+1)*2 + 2. The historical code moved only the low word, so a
     * phi of address constants (`x ? "A" : "B"`) or of Kl temps left the
     * result's bank half as stack garbage. See
     * .claude/notes/tech/ternary_addr_const_bank_drop.md. */
    if (parked) {
        fprintf(outf, "\tlda.b tcc__r10\n");
        emit_stack_store(SOFF(dstslot), 0);
        slot_wrote(p->to, 0);
        if (p->cls == Kl) {
            fprintf(outf, "\tlda.b tcc__r10h\n");
            emit_stack_store(SOFF(dstslot) + 2, 0);
            slot_wrote(p->to, 1);
            note_high_written(p->to);
        }
        acache_invalidate();
    } else if (rtype(arg) == RCon) {
        /* Constant: load and store to phi slot (low half) */
        emitload(arg, fn);
        emit_stack_store(SOFF(dstslot), 0);
        slot_wrote(p->to, 0);
        if (p->cls == Kl) {
            /* High/bank half: `lda.w #:sym` (CAddr) or the top 16 bits
             * (CBits), then store to the high slot. */
            emit_load_high(arg, fn, 0);
            emit_stack_store(SOFF(dstslot) + 2, 0);
            slot_wrote(p->to, 1);
            note_high_written(p->to);
        }
    } else if (rtype(arg) == RTmp && arg.val >= Tmp0) {
        int idx = arg.val - Tmp0;
        /* A Kw temp feeding a Kl phi is zero-extended (the convention of
         * emit_load_high): it owns one slot word, so the phi's high word
         * is written 0 here — reading `srcslot + 1` took the next temp's. */
        int widen = p->cls == Kl && fn->tmp[arg.val].cls != Kl;
        /* The leaf-opt param alias slot is 16-bit and cannot carry a Kl
         * high half — mirror emitload_adj's `cls != Kl` guard so Kl temps
         * fall through to the two-half spilled copy. */
        if (alias_opt && idx >= 0 && idx < MAX_ALIAS_TEMPS
            && temp_alias[idx] != 0 && fn->tmp[arg.val].cls != Kl) {
            /* Aliased to param slot — load from caller frame */
            if (!acache_has(arg)) {
                int neg_slot = temp_alias[idx];
                emit_stack_load(framesize + PARAM_OFFSET + (-neg_slot), 0);
                acache_set(arg);
            }
            emit_stack_store(SOFF(dstslot), 0);
            slot_wrote(p->to, 0);
        } else if (widen) {
            int srcslot = fn->tmp[arg.val].slot;
            if (srcslot >= 0 && srcslot != dstslot) {
                if (!acache_has(arg)) {
                    slot_read(arg, 0, fn);
                    emit_stack_load(SOFF(srcslot), 0);
                    acache_set(arg);
                }
                emit_stack_store(SOFF(dstslot), 0);
                slot_wrote(p->to, 0);
            }
        } else {
            int srcslot = fn->tmp[arg.val].slot;
            if (srcslot >= 0 && srcslot != dstslot) {
                /* Different slots - need to copy */
                if (!acache_has(arg)) {
                    slot_read(arg, 0, fn);
                    emit_stack_load(SOFF(srcslot), 0);
                    acache_set(arg);
                }
                emit_stack_store(SOFF(dstslot), 0);
                slot_wrote(p->to, 0);
                if (p->cls == Kl) {
                    /* Copy the high/bank half too. This clobbers A (which
                     * held the low half), so drop the cache afterward. */
                    check_high_read(arg, fn);
                    slot_read(arg, 1, fn);
                    emit_stack_load(SOFF(srcslot) + 2, 0);
                    emit_stack_store(SOFF(dstslot) + 2, 0);
                    slot_wrote(p->to, 1);
                    note_high_written(p->to);
                    acache_invalidate();
                }
            }
            /* Coalesced slot: the phi's high word is the argument's,
             * written or not. A Kl temp owns both slots, so the high half
             * is shared too. */
            if (p->cls == Kl && srcslot == dstslot && high_written(arg))
                note_high_written(p->to);
        }
        if (widen) {
            fprintf(outf, "\tlda.w #0\n");
            emit_stack_store(SOFF(dstslot) + 2, 0);
            slot_wrote(p->to, 1);
            note_high_written(p->to);
            acache_invalidate();
        }
    }
}

static void
emitphimoves(Blk *from, Blk *to, Fn *fn)
{
    Phi *p, *mv[PHI_MAX];
    Ref arg[PHI_MAX];
    char done[PHI_MAX], parked[PHI_MAX];
    int n, k, j, nmv = 0, left, dlo, dhi, slo, shi;

    if (!to)
        return;

    for (p = to->phi; p; p = p->link) {
        if (rtype(p->to) != RTmp || p->to.val < Tmp0
            || fn->tmp[p->to.val].slot < 0)
            continue;
        for (n = 0; n < (int)p->narg; n++)
            if (p->blk[n] == from)
                break;
        if (n == (int)p->narg)
            continue;
        if (nmv == PHI_MAX)
            err("internal compiler error: more than %d phis on the edge %s -> %s "
                "in %s (compiler/qbe/w65816/emit.c, PHI_MAX)",
                PHI_MAX, from->name, to->name, fn->name);
        mv[nmv] = p;
        arg[nmv] = p->arg[n];
        done[nmv] = parked[nmv] = 0;
        nmv++;
    }

    /* G1 probe: a move that writes X or Y and another that reads the same
     * register on this edge would depend on their order: refused */
    for (k = 0; k < nmv; k++) {
        int rd = xy_of(mv[k]->to);
        if (!rd || xy_of(arg[k]) == rd)
            continue;
        for (j = 0; j < nmv; j++)
            if (j != k && xy_of(arg[j]) == rd) {
                xy_fail[xy_k_of[mv[k]->to.val]] |= 1, xy_why[xy_k_of[mv[k]->to.val]] |= 8;
                xy_fail[xy_k_of[arg[j].val]] |= 1, xy_why[xy_k_of[arg[j].val]] |= 8;
            }
    }

    if (nmv && getenv("QBE_DBG_PHI"))
        for (k = 0; k < nmv; k++)
            fprintf(stderr, "PHI %s: %s -> %s: %%%s (slot %d) <- %s%s (slot %d)\n",
                    fn->name, from->name, to->name,
                    fn->tmp[mv[k]->to.val].name, fn->tmp[mv[k]->to.val].slot,
                    rtype(arg[k]) == RTmp ? "%" : "const",
                    rtype(arg[k]) == RTmp ? fn->tmp[arg[k].val].name : "",
                    rtype(arg[k]) == RTmp ? fn->tmp[arg[k].val].slot : -1);

    for (left = nmv; left > 0; ) {
        /* A move is free when no other pending move reads its destination
         * from the frame. */
        for (k = 0; k < nmv; k++) {
            if (done[k])
                continue;
            phi_span(fn, mv[k]->to, &dlo, &dhi);
            for (j = 0; j < nmv; j++) {
                if (j == k || done[j] || parked[j] || !phi_arg_in_slot(fn, arg[j]))
                    continue;
                phi_span(fn, arg[j], &slo, &shi);
                if (slo < dhi && dlo < shi)
                    break;
            }
            if (j == nmv)
                break;
        }
        if (k < nmv) {
            emit_one_phimove(mv[k], arg[k], parked[k], fn);
            done[k] = 1;
            left--;
            continue;
        }
        /* Every destination is still read: a cycle. Walk reader to reader
         * from any pending move until one comes round again — that one is
         * on the cycle — and park its argument. */
        {
            char seen[PHI_MAX];
            int cur = -1, guard;
            memset(seen, 0, sizeof seen);
            for (k = 0; k < nmv; k++)
                if (!done[k]) { cur = k; break; }
            for (guard = 0; guard <= nmv && !seen[cur]; guard++) {
                seen[cur] = 1;
                phi_span(fn, mv[cur]->to, &dlo, &dhi);
                for (j = 0; j < nmv; j++) {
                    if (j == cur || done[j] || parked[j] || !phi_arg_in_slot(fn, arg[j]))
                        continue;
                    phi_span(fn, arg[j], &slo, &shi);
                    if (slo < dhi && dlo < shi)
                        break;
                }
                if (j == nmv)   /* cannot be: nothing is free */
                    err("internal compiler error: phi ordering lost its cycle on "
                        "the edge %s -> %s in %s (compiler/qbe/w65816/emit.c)",
                        from->name, to->name, fn->name);
                cur = j;
            }
            for (j = 0; j < nmv; j++)
                if (!done[j] && parked[j])
                    err("internal compiler error: two phi cycles to break at once "
                        "on the edge %s -> %s in %s (compiler/qbe/w65816/emit.c)",
                        from->name, to->name, fn->name);
            slot_read(arg[cur], 0, fn);
            emit_stack_load(SOFF(fn->tmp[arg[cur].val].slot), 0);
            fprintf(outf, "\tsta.b tcc__r10\n");
            if (fn->tmp[arg[cur].val].cls == Kl) {
                check_high_read(arg[cur], fn);
                slot_read(arg[cur], 1, fn);
                emit_stack_load(SOFF(fn->tmp[arg[cur].val].slot) + 2, 0);
                fprintf(outf, "\tsta.b tcc__r10h\n");
            } else {
                /* a Kw value read by a Kl phi is zero-extended */
                fprintf(outf, "\tstz.b tcc__r10h\n");
            }
            acache_invalidate();
            /* every pending reader of that temp takes the parked value */
            for (j = 0; j < nmv; j++)
                if (!done[j] && j != cur && req(arg[j], arg[cur]))
                    parked[j] = 1;
            parked[cur] = 1;
        }
    }
}

/* A conditional branch followed by the phi moves of both ways out:
 *
 *         bxx +
 *         <moves of one edge>
 *         jmp @there
 *     +
 *         <moves of the other edge>
 *
 * The code after `+` is reached from the branch, not through the first
 * moves, so what those left in A is not there. The A-cache used to carry
 * over: `do { if (g) break; } while (++j < 3);` stored the compare's
 * leftover to j on the way back up. branch_fork() keeps the cache as it is
 * at the branch, branch_join() puts it back at the label.
 * (difftest_stmt, seed 3, 2026-10-08) */
static int fork_valid;
static Ref fork_ref;
static void branch_fork(void) { fork_valid = acache_valid; fork_ref = acache_ref; }
static void branch_join(void) { acache_valid = fork_valid; acache_ref = fork_ref; }

/* A jump table for a tree of compares on one value (L2, 2026-11-12).
 *
 * cproc lowers a `switch` to a binary search: blocks that compare the value
 * with a constant (`ceqw v, k` then `cultw v, k`) and branch, down to the
 * case blocks. The tree stays in the IR, where every pass understands it (a
 * QBE block has two successors); the table is an emission of it. jt_find
 * recognises, before the blocks are emitted, a region of blocks that do
 * nothing but compare ONE 16-bit temporary against constants and branch:
 *
 *   - its root: any block whose last instruction is such a compare (or whose
 *     jnz tests v itself), the instructions before it emitted as usual;
 *   - its members: entered from the region only, no phi, and nothing but
 *     the one compare and its jnz, or an empty block that jumps;
 *   - its exits: every successor outside the region (the cases, the default).
 *
 * The region is then evaluated on all 65 536 values of v: f(v) is the exit
 * the compares lead to. The default D is the exit most values reach, the
 * cases the values that reach another one; [MIN, MIN + RANGE) is the
 * smallest window (cyclic, on 16 bits) that holds them all. Emitted:
 *
 *       lda v                  (when A does not hold it)
 *       sec / sbc.w #MIN       (when MIN is not 0)
 *       cmp.w #RANGE / bcc + / jmp @D / +
 *       asl a
 *       tax
 *       jmp (@jtt.N,x)         reads the table through the program bank
 *   ...
 *   @jtt.N:  .dw f(MIN), f(MIN+1), ...    (before the function's .ENDS)
 *
 * which equals f for every v by construction: a value outside the window
 * reaches D in the tree, and each slot holds f of its value. Nothing of the
 * region's members is emitted. An exit whose edges carry phi moves is
 * reached through a stub `@jts.N.k: <moves> / jmp @exit`; the moves of every
 * edge of the region into one exit must be the same (else the tree stays).
 *
 * The text passes. A `jmp (abs,x)` has as many successors as the table,
 * which no text pass knows. While they run, the function's text holds in
 * its place a group they all read right:
 *
 *       asl a / tax / bvs @t1 / ... / bvs @tk-1 / jmp @tk
 *
 * one branch per distinct target: the state at each target is the state at
 * the `tax`, as the real jump gives it, and nothing falls through the group.
 * No pass reads a `bvs` for its condition. relax_branches then finds the
 * group again, line for line, and writes `jmp (@jtt.N,x)` in place of the
 * branches before it bounds any distance; a group a pass has touched (the
 * `tax` the jump reads and no branch shows, a branch moved) is an internal
 * compiler error, never a jump through a stale X. The table itself is
 * printed after the passes, before `.ENDS`: no pass sees a data line.
 *
 * QBE_NO_JUMP_TABLE=1 turns it off; QBE_JT_TRACE=1 says, for every region
 * of two compares or more, whether it became a table and why not. */
typedef struct {
    Blk *root;
    Ref v;
    int min, range, ncases;
    int rootcmp;        /* the root ends on a compare (fused, not emitted) */
    int ntgt;
    Blk **tgt;          /* the exits, tgt[0] the default */
    Blk **rep;          /* a region block with an edge to tgt[j] */
    int *entry;         /* range entries: an index into tgt */
    char *fake;         /* the group the rewrite looks for (staged emission) */
    int seq;
} JTab;
static JTab *jt_tab;
static int jt_n, jt_cap, jt_seq, jt_staged, jt_trace;
static int *jt_role;    /* by block id: -1, -2 a member not emitted, k >= 0 root of table k */
static char *jt_tail;   /* the tables' text, printed before .ENDS */
static size_t jt_tail_len, jt_tail_cap;
static char jt_fnname[NString];

/* The thresholds, decided on the measures of the commit that brought the
 * table (cycles and bytes, tree against table, 2 to 100 cases, strides 1 to
 * 6): at least JT_MIN_CASES values that do not reach the default and as
 * many compares in the region, and a window of at most JT_DENSITY slots a
 * compare — the tree's size is its compares, the table's its slots (two
 * bytes each, holes included). A range test (`x >= 32 && x < 128`: two
 * compares, ninety-six values) is not a dispatch, and is refused by that
 * rule rather than turned into ninety-six slots of one target. */
#define JT_MIN_CASES 4
#define JT_DENSITY 3
#define JT_MAX_RANGE 1024

static void
jt_tail_add(const char *s)
{
    size_t n = strlen(s);

    if (jt_tail_len + n + 1 > jt_tail_cap) {
        size_t cap = (jt_tail_cap ? jt_tail_cap * 2 : 1024) + n;
        char *nb = emalloc(cap);
        if (jt_tail)
            memcpy(nb, jt_tail, jt_tail_len);
        free(jt_tail);
        jt_tail = nb;
        jt_tail_cap = cap;
    }
    memcpy(jt_tail + jt_tail_len, s, n + 1);
    jt_tail_len += n;
}

/* The 16-bit compare a block ends on, against a constant: 1, with the
 * operation as `v OP k` (v the temporary, k the constant on 16 bits). A
 * compare of two temporaries, of 32 bits, or whose result is read by
 * anything but the block's jnz: 0. */
static int
jt_cmp(Fn *fn, Blk *b, Ref *v, int *op, unsigned *k)
{
    Ins *i;
    Ref a0, a1, t;
    int o, cidx, swapped = 0;
    int64_t kv;

    if (b->jmp.type != Jjnz || b->nins == 0)
        return 0;
    i = &b->ins[b->nins - 1];
    o = i->op;
    if (o < Oceqw || o > Ocultw || !req(i->to, b->jmp.arg)
        || rtype(i->to) != RTmp || i->to.val < Tmp0)
        return 0;
    cidx = i->to.val - Tmp0;
    if (cidx >= MAX_ALIAS_TEMPS || temp_use_count[cidx] != 0)
        return 0;
    a0 = i->arg[0];
    a1 = i->arg[1];
    if (rtype(a0) == RCon && rtype(a1) == RTmp) {
        t = a0; a0 = a1; a1 = t;
        swapped = 1;
    }
    if (rtype(a0) != RTmp || a0.val < Tmp0 || rtype(a1) != RCon
        || fn->con[a1.val].type != CBits || fn->tmp[a0.val].cls != Kw)
        return 0;
    /* the low 16 bits, as the compare is emitted (emitop2: `cmp.w #K` of
     * K & $FFFF): the folder may leave `-3` as 4294967293 */
    kv = fn->con[a1.val].bits.i;
    if (swapped)
        switch (o) {    /* k OP v is v OP' k */
        case Ocsltw: o = Ocsgtw; break;
        case Ocsgtw: o = Ocsltw; break;
        case Ocslew: o = Ocsgew; break;
        case Ocsgew: o = Ocslew; break;
        case Ocultw: o = Ocugtw; break;
        case Ocugtw: o = Ocultw; break;
        case Oculew: o = Ocugew; break;
        case Ocugew: o = Oculew; break;
        default: break;
        }
    *v = a0;
    *op = o;
    *k = (unsigned)kv & 0xFFFF;
    return 1;
}

static int
jt_eval(int op, unsigned a, unsigned b)
{
    int sa = (short)a, sb = (short)b;

    switch (op) {
    case Oceqw: return a == b;
    case Ocnew: return a != b;
    case Ocsltw: return sa < sb;
    case Ocslew: return sa <= sb;
    case Ocsgtw: return sa > sb;
    case Ocsgew: return sa >= sb;
    case Ocultw: return a < b;
    case Oculew: return a <= b;
    case Ocugtw: return a > b;
    case Ocugew: return a >= b;
    }
    die("jt_eval: not a compare");
}

/* What a member block does with v: 'c' a compare (op, k), 'z' a jnz on v
 * itself (v != 0), 'j' an empty jump; 0 when it is not a member's shape. */
static int
jt_member_shape(Fn *fn, Blk *b, Ref v, int *op, unsigned *k)
{
    Ref w;

    if (b->phi)
        return 0;
    /* an empty jump into a block with phis is a case of its own: its edge
     * carries that case's moves (a `switch` that sets one variable) */
    if (b->nins == 0 && b->jmp.type == Jjmp)
        return b->s1->phi ? 0 : 'j';
    if (b->nins == 0 && b->jmp.type == Jjnz && req(b->jmp.arg, v)) {
        *op = Ocnew;
        *k = 0;
        return 'z';
    }
    if (b->nins == 1 && jt_cmp(fn, b, &w, op, k) && req(w, v))
        return 'c';
    return 0;
}

static void
jt_why(Fn *fn, Blk *root, const char *why, int ncmp)
{
    if (jt_trace)
        fprintf(stderr, "jt: %s: @%s: tree kept (%d compares): %s\n",
                fn->name, root->name, ncmp, why);
}

/* Recognise the regions of fn and decide which become tables. */
static void
jt_find(Fn *fn)
{
    char *in;
    int *exitof, *cnt;
    unsigned short *f;
    Blk **reg, *b, *s;
    uint n;

    jt_n = 0;
    jt_tail_len = 0;
    if (jt_tail)
        jt_tail[0] = 0;
    free(jt_role);
    jt_role = emalloc(fn->nblk * sizeof *jt_role);
    for (n = 0; n < fn->nblk; n++)
        jt_role[n] = -1;
    snprintf(jt_fnname, sizeof jt_fnname, "%s", fn->name);
    jt_trace = getenv("QBE_JT_TRACE") != 0;
    if (getenv("QBE_NO_JUMP_TABLE"))
        return;
    in = emalloc(fn->nblk);
    exitof = emalloc(fn->nblk * sizeof *exitof);
    reg = emalloc(fn->nblk * sizeof *reg);
    cnt = emalloc((fn->nblk + 1) * sizeof *cnt);
    f = emalloc(65536 * sizeof *f);

    for (n = 0; n < fn->nblk; n++) {
        Blk *root = fn->rpo[n], *tg[2];
        Ref v;
        int op, nreg, ncmp, grew, r, e, nexit, ok, d, j, p;
        unsigned k, x;
        const char *why = 0;

        if (jt_role[root->id] != -1)
            continue;
        if (!jt_cmp(fn, root, &v, &op, &k)) {
            if (root->jmp.type != Jjnz || rtype(root->jmp.arg) != RTmp
                || root->jmp.arg.val < Tmp0 || fn->tmp[root->jmp.arg.val].cls != Kw)
                continue;
            v = root->jmp.arg;      /* jnz on v itself */
        }
        /* grow the region from the root */
        memset(in, 0, fn->nblk);
        in[root->id] = 1;
        reg[0] = root;
        nreg = 1;
        ncmp = 1;
        do {
            grew = 0;
            for (r = 0; r < nreg; r++) {
                tg[0] = reg[r]->s1;
                tg[1] = reg[r]->jmp.type == Jjnz ? reg[r]->s2 : 0;
                for (e = 0; e < 2; e++) {
                    int sop;
                    unsigned sk;
                    char shape;

                    s = tg[e];
                    if (!s || in[s->id] || s == root || jt_role[s->id] != -1)
                        continue;
                    shape = jt_member_shape(fn, s, v, &sop, &sk);
                    if (!shape)
                        continue;
                    for (p = 0; p < (int)s->npred; p++)
                        if (!in[s->pred[p]->id])
                            break;
                    if (p < (int)s->npred)
                        continue;
                    in[s->id] = 1;
                    reg[nreg++] = s;
                    if (shape != 'j')
                        ncmp++;
                    grew = 1;
                }
            }
        } while (grew);
        if (ncmp < 2)
            continue;               /* one test: an `if`, not a dispatch */

        /* the exits; an edge back to the root is a loop the table cannot be */
        nexit = 0;
        for (r = 0; r < nreg; r++) {
            tg[0] = reg[r]->s1;
            tg[1] = reg[r]->jmp.type == Jjnz ? reg[r]->s2 : 0;
            for (e = 0; e < 2; e++) {
                s = tg[e];
                if (!s)
                    continue;
                if (s == root) {
                    why = "an edge of the region goes back to its root";
                    break;
                }
                if (in[s->id])
                    continue;
                for (j = 0; j < nexit; j++)
                    if (cnt[j] == (int)s->id)
                        break;
                if (j == nexit)
                    cnt[nexit++] = s->id;
            }
            if (why)
                break;
        }
        if (why) {
            jt_why(fn, root, why, ncmp);
            continue;
        }
        for (j = 0; j < (int)fn->nblk; j++)
            exitof[j] = -1;
        for (j = 0; j < nexit; j++)
            exitof[cnt[j]] = j;

        /* f(v) for every v */
        ok = 1;
        for (x = 0; x < 65536 && ok; x++) {
            int steps = 0, sop;
            unsigned sk;

            b = root;
            while (in[b->id]) {
                int c;
                if (++steps > nreg) {
                    ok = 0;     /* cannot be: the members form no cycle */
                    break;
                }
                if (b == root) {
                    if (jt_cmp(fn, root, &v, &sop, &sk))
                        c = jt_eval(sop, x, sk);
                    else
                        c = x != 0;
                    b = c ? b->s1 : b->s2;
                    continue;
                }
                switch (jt_member_shape(fn, b, v, &sop, &sk)) {
                case 'j':
                    b = b->s1;
                    break;
                case 'c': case 'z':
                    b = jt_eval(sop, x, sk) ? b->s1 : b->s2;
                    break;
                default:
                    die("jt_find: a member lost its shape");
                }
            }
            if (ok)
                f[x] = exitof[b->id];
        }
        if (!ok) {
            jt_why(fn, root, "the region does not end", ncmp);
            continue;
        }
        /* the default: the exit most values reach */
        for (j = 0; j < nexit; j++)
            cnt[j] = 0;
        for (x = 0; x < 65536; x++)
            cnt[f[x]]++;
        d = 0;
        for (j = 1; j < nexit; j++)
            if (cnt[j] > cnt[d])
                d = j;
        {
            /* the smallest cyclic window holding every case: the complement
             * of the longest run of default values */
            int ncases = 65536 - cnt[d], best = 0, bstart = 0, run = 0, rstart = 0, lead;
            unsigned min, range;
            JTab *t;

            if (ncases == 0) {
                jt_why(fn, root, "every value reaches one exit", ncmp);
                continue;
            }
            for (lead = 0; lead < 65536 && f[lead] == d; lead++)
                ;
            for (x = 0; x < 65536; x++) {
                if (f[x] == d) {
                    if (!run)
                        rstart = x;
                    run++;
                } else
                    run = 0;
                if (run > best) {
                    best = run;
                    bstart = rstart;
                }
            }
            if (run + lead > best && run) {    /* the run that wraps */
                best = run + lead;
                bstart = rstart;
            }
            min = (unsigned)(bstart + best) & 0xFFFF;
            range = 65536 - best;
            if (jt_trace)
                fprintf(stderr, "jt: %s: @%s: %d compares, %d cases, min %u, range %u, %d exits\n",
                        fn->name, root->name, ncmp, ncases, min, range, nexit);
            {
                int mincases = getenv("QBE_JT_MIN_CASES") ? atoi(getenv("QBE_JT_MIN_CASES")) : JT_MIN_CASES;
                int density = getenv("QBE_JT_DENSITY") ? atoi(getenv("QBE_JT_DENSITY")) : JT_DENSITY;
                if (ncases < mincases || ncmp < mincases) {
                    jt_why(fn, root, "too few cases", ncmp);
                    continue;
                }
                if (range > JT_MAX_RANGE || range > (unsigned)ncmp * density) {
                    jt_why(fn, root, "too sparse", ncmp);
                    continue;
                }
            }
            /* phi moves: one set per exit, whatever the edge of the region;
             * none may read a compare's result (it is never computed) */
            for (b = fn->start; b && !why; b = b->link) {
                Phi *ph;
                if (exitof[b->id] < 0)
                    continue;
                for (ph = b->phi; ph && !why; ph = ph->link) {
                    Ref a = R;
                    int seen = 0;
                    for (p = 0; p < (int)ph->narg; p++) {
                        if (!in[ph->blk[p]->id])
                            continue;
                        if (seen && !req(ph->arg[p], a))
                            why = "the edges into one case carry different phi moves";
                        a = ph->arg[p];
                        seen = 1;
                        if (rtype(a) == RTmp)
                            for (r = 0; r < nreg; r++)
                                if (reg[r]->nins
                                    && req(reg[r]->ins[reg[r]->nins - 1].to, a))
                                    why = "a phi reads a compare of the region";
                    }
                }
            }
            if (why) {
                jt_why(fn, root, why, ncmp);
                continue;
            }

            /* taken */
            if (jt_n == jt_cap) {
                JTab *nt = emalloc((jt_cap ? jt_cap * 2 : 8) * sizeof *nt);
                if (jt_tab)
                    memcpy(nt, jt_tab, jt_n * sizeof *nt);
                free(jt_tab);
                jt_tab = nt;
                jt_cap = jt_cap ? jt_cap * 2 : 8;
            }
            t = &jt_tab[jt_n];
            memset(t, 0, sizeof *t);
            t->root = root;
            t->v = v;
            t->min = min;
            t->range = range;
            t->ncases = ncases;
            t->rootcmp = jt_cmp(fn, root, &v, &op, &k);
            t->seq = ++jt_seq;
            t->ntgt = nexit;
            t->tgt = emalloc(nexit * sizeof *t->tgt);
            t->rep = emalloc(nexit * sizeof *t->rep);
            /* tgt[0] is the default */
            for (j = 0; j < nexit; j++)
                t->tgt[j] = 0;
            for (b = fn->start; b; b = b->link)
                if (exitof[b->id] >= 0) {
                    int slot = exitof[b->id];
                    slot = slot == d ? 0 : (slot < d ? slot + 1 : slot);
                    t->tgt[slot] = b;
                }
            for (j = 0; j < nexit; j++) {
                if (!t->tgt[j])
                    die("jt_find: an exit is not in the function");
                t->rep[j] = 0;
                for (r = 0; r < nreg && !t->rep[j]; r++)
                    if (reg[r]->s1 == t->tgt[j]
                        || (reg[r]->jmp.type == Jjnz && reg[r]->s2 == t->tgt[j]))
                        t->rep[j] = reg[r];
            }
            t->entry = emalloc(range * sizeof *t->entry);
            for (x = 0; x < range; x++) {
                int ex = f[(min + x) & 0xFFFF];
                t->entry[x] = ex == d ? 0 : (ex < d ? ex + 1 : ex);
            }
            jt_role[root->id] = jt_n;
            for (r = 1; r < nreg; r++)
                jt_role[reg[r]->id] = -2;
            jt_n++;
            if (jt_trace)
                fprintf(stderr, "jt: %s: @%s: table %d, %d cases, min %u, range %u\n",
                        fn->name, root->name, t->seq, ncases, min, range);
        }
    }
    free(in);
    free(exitof);
    free(reg);
    free(cnt);
    free(f);
}

/* The phi moves of the edge from -> to, as text (empty when none). */
static char *
jt_moves(Blk *from, Blk *to, Fn *fn)
{
    FILE *save = outf, *tmp = tmpfile();
    long size;
    char *s;

    if (!tmp)
        die("jump table: no temporary file");
    outf = tmp;
    acache_invalidate();
    slot_owner_reset();
    emitphimoves(from, to, fn);
    acache_invalidate();
    outf = save;
    fflush(tmp);
    size = ftell(tmp);
    rewind(tmp);
    s = emalloc(size + 1);
    if (fread(s, 1, size, tmp) != (size_t)size)
        die("jump table: cannot read the moves back");
    s[size] = 0;
    fclose(tmp);
    return s;
}

/* Emit table k in place of its root's branch. */
static void
emit_jt(int k, Fn *fn)
{
    JTab *t = &jt_tab[k];
    char **lbl, **mv, buf[NString + 32], *fake;
    int j, x, nf, *used;
    size_t fl;

    fused_cmp = 0;
    fused_nz32 = 0;
    emit_rep20();
    lbl = emalloc(t->ntgt * sizeof *lbl);
    mv = emalloc(t->ntgt * sizeof *mv);
    used = emalloc(t->ntgt * sizeof *used);
    /* the moves first, captured: they are emitted in the stubs below */
    for (j = 0; j < t->ntgt; j++) {
        mv[j] = jt_moves(t->rep[j], t->tgt[j], fn);
        lbl[j] = emalloc(NString + 32);
        if (mv[j][0])
            sprintf(lbl[j], "jts.%d.%d", t->seq, j);
        else
            sprintf(lbl[j], "%s", t->tgt[j]->name);
        used[j] = 0;
    }
    slot_owner_reset();
    emitload(t->v, fn);
    if (t->min) {
        fprintf(outf, "\tsec\n");
        fprintf(outf, "\tsbc.w #%d\n", t->min);
    }
    acache_invalidate();
    if (t->range < 65536) {
        fprintf(outf, "\tcmp.w #%d\n", t->range);
        fprintf(outf, "\tbcc +\n");
        fprintf(outf, "\tjmp @%s\n", lbl[0]);
        fprintf(outf, "+\n");
    }
    fprintf(outf, "\tasl a\n");
    fprintf(outf, "\ttax\n");
    x_invalidate();
    /* the group: one branch per distinct target, in table order */
    for (x = 0; x < t->range; x++)
        used[t->entry[x]] = 1;
    nf = 0;
    for (j = 0; j < t->ntgt; j++)
        nf += used[j];
    fl = strlen("\tasl a\n\ttax\n") + 1;
    for (j = 0; j < t->ntgt; j++)
        if (used[j])
            fl += strlen(lbl[j]) + 8;
    fake = emalloc(fl);
    strcpy(fake, "\tasl a\n\ttax\n");
    for (j = 0; j < t->ntgt; j++) {
        if (!used[j])
            continue;
        sprintf(buf, "\t%s @%s\n", --nf ? "bvs" : "jmp", lbl[j]);
        strcat(fake, buf);
    }
    t->fake = fake;
    if (jt_staged)
        fputs(fake + strlen("\tasl a\n\ttax\n"), outf);
    else
        fprintf(outf, "\tjmp (@jtt.%d,x)\n", t->seq);
    /* the stubs */
    for (j = 0; j < t->ntgt; j++) {
        if (!mv[j][0])
            continue;
        fprintf(outf, "@%s:\n", lbl[j]);
        fputs(mv[j], outf);
        emit_rep20();
        fprintf(outf, "\tjmp @%s\n", t->tgt[j]->name);
    }
    acache_invalidate();
    x_invalidate();
    r9_invalidate();
    slot_owner_reset();
    /* the table, printed before .ENDS */
    sprintf(buf, "@jtt.%d:\n", t->seq);
    jt_tail_add(buf);
    for (x = 0; x < t->range; x++) {
        jt_tail_add(x % 8 ? ", @" : (x ? "\n\t.dw @" : "\t.dw @"));
        jt_tail_add(lbl[t->entry[x]]);
    }
    jt_tail_add("\n");
    for (j = 0; j < t->ntgt; j++) {
        free(lbl[j]);
        free(mv[j]);
    }
    free(lbl);
    free(mv);
    free(used);
}

static int pp_next(char **ln, int nl, int i);

/* relax_branches: each table's group back to its jump, in emission order.
 * The group must be there line for line. */
static void
jt_rewrite(char **ln, int nl)
{
    int k, i, m, from = 0;

    for (k = 0; k < jt_n; k++) {
        JTab *t = &jt_tab[k];
        char *dup = emalloc(strlen(t->fake) + 1), *lines[4096], *p, *jl;
        int nlines = 0, at = -1, idx[4096];

        strcpy(dup, t->fake);
        for (p = strtok(dup, "\n"); p; p = strtok(0, "\n")) {
            if (nlines == 4096)
                die("jump table: group too long");
            lines[nlines++] = p;
        }
        for (i = from; i < nl && at < 0; i++) {
            int q = i;
            if (!ln[i] || strcmp(ln[i], lines[0]) != 0)
                continue;
            for (m = 0; m < nlines; m++) {
                if (q >= nl || strcmp(ln[q], lines[m]) != 0)
                    break;
                idx[m] = q;
                q = pp_next(ln, nl, q);
            }
            if (m == nlines)
                at = i;
        }
        if (at < 0)
            err("internal compiler error: the dispatch of jump table %d in %s "
                "was changed by a text pass (compiler/qbe/w65816/emit.c, jt_rewrite); "
                "QBE_NO_JUMP_TABLE=1 keeps the compare tree", t->seq, jt_fnname);
        jl = emalloc(32);
        sprintf(jl, "\tjmp (@jtt.%d,x)", t->seq);
        ln[idx[2]] = jl;
        for (m = 3; m < nlines; m++)
            ln[idx[m]] = 0;
        from = idx[nlines - 1] + 1;
        free(dup);
    }
}

/* Loop rotation (2026-10-11). A block that ends in `jmp @T`, where T is
 * nothing but a compare and the branch on it (the condition of a `for` or a
 * `while`), emits T's compare and branch itself instead of jumping to them:
 * one `jmp` less every turn of the loop, for a copy of the test. T's phi
 * moves belong to its edges and are emitted from the copy as from T.
 * rot_next is the block laid out after the one that carries the copy: the
 * branch falls through to THAT block, not to T's own neighbour.
 * QBE_NO_ROTATE=1 turns it off. */
static Blk *rot_next;
static int rot_on;

/* A load the copy may emit again before the compare (2026-12-11): the
 * bound of `i < n` with n a global is `%b =w loadsw $n` then the compare,
 * two instructions. Re-reading n at the bottom is the C semantics of
 * evaluating the condition each turn: one read per evaluation, as before.
 * Only a 16-bit load straight off a symbol (no index, no pointer), neither
 * volatile nor far (`volat` 0), whose result the compare alone reads and
 * that is not coloured X or Y (the colour's proof keys the text of an
 * instruction to its place in its own block). QBE_NO_ROTATE_LOAD=1 keeps
 * the one-compare rule alone. */
static int
rot_load_ok(Ins *i, Ins *cmp, Fn *fn)
{
    int idx;

    if (!isload(i->op) || i->cls != Kw || i->volat != 0)
        return 0;
    if (rtype(i->arg[0]) != RCon || fn->con[i->arg[0].val].type != CAddr)
        return 0;
    if (rtype(i->to) != RTmp || i->to.val < Tmp0 || xy_of(i->to))
        return 0;
    idx = i->to.val - Tmp0;
    if (idx >= MAX_ALIAS_TEMPS || temp_use_count[idx] != 1)
        return 0;
    return req(cmp->arg[0], i->to) || req(cmp->arg[1], i->to);
}

static int
rotatable(Blk *t, Fn *fn)
{
    Ins *i;
    int cidx, k;

    if (t->jmp.type != Jjnz || t->nins < 1)
        return 0;
    if (jt_role && jt_role[t->id] != -1)
        return 0;               /* a table's root: its branch is the dispatch */
    i = &t->ins[t->nins - 1];
    if (t->nins > 1) {
        if (t->nins > 3 || getenv("QBE_NO_ROTATE_LOAD"))
            return 0;
        for (k = 0; k < (int)t->nins - 1; k++)
            if (!rot_load_ok(&t->ins[k], i, fn))
                return 0;
    }
    if (!is_cmp_op(i->op)
        || (is_kl_cmp(i->op) && i->op != Oceql && i->op != Ocnel)
        || rtype(i->to) != RTmp || i->to.val < Tmp0
        || !req(i->to, t->jmp.arg))
        return 0;
    cidx = i->to.val - Tmp0;
    if (cidx < 0 || cidx >= MAX_ALIAS_TEMPS || temp_use_count[cidx] != 0)
        return 0;
    return !getenv("QBE_NO_ROTATE");
}

/*
 * Emit jump/return
 */
static void
emitjmp(Blk *b, Fn *fn)
{
    Blk *next = rot_on ? rot_next : b->link;

    switch (b->jmp.type) {
    case Jret0:
    case Jretw:
    case Jretl:
        if (!req(b->jmp.arg, R)) {
            /* Kl return convention (added 2026-05-21):
             *   - LOW 16 bits in A (existing emitload behavior)
             *   - HIGH 16 bits in `tcc__retval_hi` (global at $00:0xxx)
             * The caller reads tcc__retval_hi back into A and stores to
             * the high half of i->to in the Ocall post-call sequence.
             * Mirrors the mul32_hi / div32_qh pattern but for arbitrary
             * C functions that return s32/u32.
             *
             * For Kw / Kh / Kb returns, only A is used. */
            if (b->jmp.type == Jretl && rtype(b->jmp.arg) == RTmp
                && fn->tmp[b->jmp.arg.val].cls != Kl) {
                /* A Kw temp returned as a 32-bit value (the optimizer
                 * returns the condition itself for `x ? 1 : 0`): its high
                 * half is 0, and its low half may be in A only — the store
                 * to its slot is elided when the temp is just the return
                 * value. `lda #0; sta` lost it and the reload read a slot
                 * nobody wrote; stz leaves A alone.
                 * (difftest_stmt, seed 3797, 2026-10-08) */
                fprintf(outf, "\tstz.b tcc__retval_hi\n");
            } else if (b->jmp.type == Jretl) {
                emit_load_high(b->jmp.arg, fn, 0);
                fprintf(outf, "\tsta.b tcc__retval_hi\n");
            }
            emitload(b->jmp.arg, fn);
        }
        break;
    case Jjmp:
        emitphimoves(b, b->s1, fn);
        if (b->s1 != b->link) {
            Blk *t = b->s1;
            if (!rot_on && rotatable(t, fn)) {
                Ins *ti;

                emit_rep20();
                /* the copy is read as at T's entry: the phi moves just
                 * emitted are T's inputs, and one that found its value
                 * already in place wrote nothing the ownership check saw */
                slot_owner_reset();
                /* the loads before the compare (rot_load_ok), emitted as
                 * the block loop emits them */
                for (ti = t->ins; ti < &t->ins[t->nins - 1]; ti++) {
                    if (!x_keeps(ti))
                        x_invalidate();
                    emitins(ti, fn);
                }
                emit_rep20();
                ti = &t->ins[t->nins - 1];
                fused_cmp = 1;
                fused_cmp_op = ti->op;
                fused_cmp_r0 = ti->arg[0];
                fused_cmp_r1 = ti->arg[1];
                rot_next = b->link;
                rot_on = 1;
                emitjmp(t, fn);
                rot_on = 0;
            } else
                fprintf(outf, "\tjmp @%s\n", t->name);
        }
        break;
    case Jjnz:
        if (fused_cmp) {
            /* Fused comparison+branch: emit compare and conditional branch
             * directly, skipping boolean materialization (0/1 on stack).
             * Saves ~6-10 instructions per conditional. */
            int swap;
            const char *bt, *bf;
            cmp_branch_info(fused_cmp_op, &swap, &bt, &bf);
            if (fused_cmp_op == Oceql || fused_cmp_op == Ocnel) {
                /* 32-bit equality: Z = both halves equal. A low-half
                 * difference skips the high compare with Z clear.
                 * (`p != end` of every pointer loop; was a 0/1 in A,
                 * then `cmp #0`.) (2026-10-08) */
                int lbl = ++scmp_seq;
                emitload(fused_cmp_r0, fn);
                emitop2("cmp", fused_cmp_r1, fn);
                fprintf(outf, "\tbne @lcmp.%d\n", lbl);
                emit_load_high(fused_cmp_r0, fn, 0);
                emitop2_high("cmp", fused_cmp_r1, fn);
                fprintf(outf, "@lcmp.%d:\n", lbl);
            } else
            if (fused_cmp_op == Ocsltw || fused_cmp_op == Ocsgtw
                || fused_cmp_op == Ocslew || fused_cmp_op == Ocsgew) {
                /* signed: N must include the overflow bit */
                if (swap)
                    emit_scmp_w(fused_cmp_r1, fused_cmp_r0, fn);
                else
                    emit_scmp_w(fused_cmp_r0, fused_cmp_r1, fn);
            } else if (swap || eq_swap(fused_cmp_op, fused_cmp_r0, fused_cmp_r1)) {
                if (!xy_cmp_imm(fused_cmp_r1, fused_cmp_r0, fn)) {
                    emitload(fused_cmp_r1, fn);
                    emitop2("cmp", fused_cmp_r0, fn);
                }
            } else {
                if (!xy_cmp_imm(fused_cmp_r0, fused_cmp_r1, fn)) {
                    emitload(fused_cmp_r0, fn);
                    emitop2("cmp", fused_cmp_r1, fn);
                }
            }
            acache_invalidate();
            if (b->s1 == next) {
                /* True falls through: skip false path on TRUE */
                branch_fork();
                fprintf(outf, "\t%s +\n", bt);
                emitphimoves(b, b->s2, fn);
                fprintf(outf, "\tjmp @%s\n", b->s2->name);
                fprintf(outf, "+\n");
                branch_join();
                emitphimoves(b, b->s1, fn);
            } else if (b->s2 == next) {
                /* False falls through: skip true path on FALSE */
                branch_fork();
                fprintf(outf, "\t%s +\n", bf);
                emitphimoves(b, b->s1, fn);
                fprintf(outf, "\tjmp @%s\n", b->s1->name);
                fprintf(outf, "+\n");
                branch_join();
                emitphimoves(b, b->s2, fn);
            } else {
                /* Neither falls through */
                branch_fork();
                fprintf(outf, "\t%s +\n", bt);
                emitphimoves(b, b->s2, fn);
                fprintf(outf, "\tjmp @%s\n", b->s2->name);
                fprintf(outf, "+\n");
                branch_join();
                emitphimoves(b, b->s1, fn);
                fprintf(outf, "\tjmp @%s\n", b->s1->name);
            }
            fused_cmp = 0;
        } else {
            /* `jnz` tests a word (16 bits), whatever the class of its
             * argument: the front end compares a 32-bit condition with
             * zero first (`cnel x, 0`), and that compare is folded in
             * here — nonzero when EITHER half is, so OR the high half in
             * before testing Z (c_features ROM, 2026-09-13). Until
             * 2026-10-08 the test was 32-bit whenever the argument was a
             * Kl temp, which the optimizer could make of a 16-bit
             * condition (difftest). */
            Ref jarg = fused_nz32 ? fused_cmp_r0 : b->jmp.arg;
            int kl = fused_nz32;
            fused_nz32 = 0;
            if (fused_bit) {
                /* lot A (i): Z = (x & K) == 0, A keeps x for the edges */
                fused_bit = 0;
                emitload(fused_bit_r, fn);
                fprintf(outf, "\tbit.w #%u\n", fused_bit_k);
            } else {
                emitload(jarg, fn);
                if (kl) {
                    emitop2_high("ora", jarg, fn);
                    acache_invalidate();
                }
                /* Only emit cmp.w #0 when A-cache hit skipped the lda.
                 * When emitload actually emitted an lda, Z flag is already
                 * correctly set from the loaded value. */
                else if (!last_load_emitted)
                    fprintf(outf, "\tcmp.w #0\n");
            }
            if (b->s1 == b->link) {
                /* True branch falls through - invert: branch on zero to s2 */
                branch_fork();
                fprintf(outf, "\tbne +\n");
                emitphimoves(b, b->s2, fn);
                fprintf(outf, "\tjmp @%s\n", b->s2->name);
                fprintf(outf, "+\n");
                branch_join();
                emitphimoves(b, b->s1, fn);
            } else if (b->s2 == b->link) {
                /* False branch falls through - branch on nonzero to s1 */
                branch_fork();
                fprintf(outf, "\tbeq +\n");
                emitphimoves(b, b->s1, fn);
                fprintf(outf, "\tjmp @%s\n", b->s1->name);
                fprintf(outf, "+\n");
                branch_join();
                emitphimoves(b, b->s2, fn);
            } else {
                /* Neither falls through */
                branch_fork();
                fprintf(outf, "\tbne +\n");
                emitphimoves(b, b->s2, fn);
                fprintf(outf, "\tjmp @%s\n", b->s2->name);
                fprintf(outf, "+\n");
                branch_join();
                emitphimoves(b, b->s1, fn);
                fprintf(outf, "\tjmp @%s\n", b->s1->name);
            }
        }
        break;
    default:
        if (b->jmp.type >= Jjf && b->jmp.type <= Jjf1) {
            emitload(b->jmp.arg, fn);
            if (!last_load_emitted)
                fprintf(outf, "\tcmp.w #0\n");
            if (b->s1 == b->link) {
                branch_fork();
                fprintf(outf, "\tbne +\n");
                emitphimoves(b, b->s2, fn);
                fprintf(outf, "\tjmp @%s\n", b->s2->name);
                fprintf(outf, "+\n");
                branch_join();
                emitphimoves(b, b->s1, fn);
            } else if (b->s2 == b->link) {
                branch_fork();
                fprintf(outf, "\tbeq +\n");
                emitphimoves(b, b->s1, fn);
                fprintf(outf, "\tjmp @%s\n", b->s1->name);
                fprintf(outf, "+\n");
                branch_join();
                emitphimoves(b, b->s2, fn);
            } else {
                branch_fork();
                fprintf(outf, "\tbne +\n");
                emitphimoves(b, b->s2, fn);
                fprintf(outf, "\tjmp @%s\n", b->s2->name);
                fprintf(outf, "+\n");
                branch_join();
                emitphimoves(b, b->s1, fn);
                fprintf(outf, "\tjmp @%s\n", b->s1->name);
            }
        }
        break;
    }
}

/* Short branches (OpenSNES issue #166, pattern 5; 2026-10-09).
 *
 * emitjmp() writes a conditional as
 *
 *         bxx +
 *         jmp @target
 *     +
 *
 * because it does not know how far @target is, and a relative branch
 * reaches 127 bytes forward, 128 back. The function is therefore emitted
 * into a temporary file first; this pass reads it back and turns that
 * triple into the inverted branch `byy @target` when the target is near:
 * two bytes instead of five, and 3 cycles saved when the branch is taken
 * (1 when it is not).
 *
 * "Near" is decided on an upper bound, never on a guess: line_bytes()
 * gives the most each instruction between the branch and the label can
 * assemble to. A line this pass does not understand (a directive other
 * than .ACCU / .INDEX) stops the count. The limits are exact, no margin:
 * forward, the bound is the bytes from the end of the 2-byte short branch
 * to the label, which is the displacement itself (at most 127); backward,
 * the bound of the lines from the label to the branch plus its own two
 * bytes is the opposite of the displacement (at most 128). A bound can
 * only overestimate, so a branch judged near is near. If the bound were
 * ever wrong the assembler refuses the branch ("too large distance"): it
 * cannot miscompile.
 *
 * The decision is repeated over the whole function until a sweep shortens
 * nothing, then the text is printed (2026-12-11). Turning a triple into a
 * branch only shortens the code, so a decision taken holds afterwards; a
 * forward bound taken while a triple further on was still five bytes may
 * fit once that triple is two, and the next sweep sees it. Measured on
 * the examples and the library: 493 triples long before, 451 after (37
 * by the sweeps, 5 by the exact limits).
 *
 * The `+` of the triple must belong to it alone: an earlier `bxx +` not
 * yet closed by a `+` line would lose its target (asked again of the
 * current text at each sweep).
 * QBE_NO_SHORT_BRANCH=1 turns the pass off; QBE_SHORT_ONE_PASS=1 is the
 * old pass (one sweep, both limits 124) for a measurement;
 * QBE_SHORT_FAULT=1 is the provoked fault (forward limit 128: a branch at
 * 128 bytes is shortened and the assembler must refuse it);
 * QBE_DBG_SHORT=1 prints the sweeps of each function;
 * QBE_NO_BRA=1 keeps every `jmp @label` (the rule below, for an A/B).
 *
 * A jump within reach is a `bra` (2026-12-11). The back end writes every
 * local jump as `jmp @label` (3 bytes); the same sweeps turn one into
 * `bra @label` (2 bytes, 3 cycles like the jmp in native mode) when the
 * label is defined once in the function's text and within the same exact
 * reach: forward, the bound of the lines strictly between the jump and
 * the label is at most 127; backward, the bound from the label to the
 * jump plus the bra's own two bytes is at most 128. The line is replaced
 * in ln[], so later bounds count 2. Only `\tjmp @name` is taken: not
 * `jmp (...)`, not `jml`, not a jump to a symbol. The middle of a triple
 * may become a `bra` too (a triple whose `+` is shared), and the triple
 * rule also takes `bxx + / bra @T / +`: the forward bound of that `bra` is
 * the triple's, its backward bound two bytes stricter, so a `bra` never
 * takes the place of a triple that could have been shortened. Measured
 * on the examples and the library (192 `.c.asm`, QBE_NO_BRA=1 against the
 * rule): 1809 `jmp @` before, 606 after (1203 `bra`); 451 long triples
 * before, 443 after (the bytes a `bra` saves bring 8 triples into reach);
 * the C functions of all example ROMs 202593 bytes before, 201238 after
 * (-1355, the sum of their `_sizeof_`); at most 3 sweeps either way (25
 * functions take a third sweep, 14 before). A `bra` at 128 bytes forward
 * (QBE_SHORT_FAULT=1) is refused by the assembler ("Too large distance"). */
#define SHORT_REACH_FWD 127     /* bytes: the displacement, from the branch's end */
#define SHORT_REACH_BACK 128    /* bytes: minus the displacement */
#define SHORT_REACH_OLD 124     /* QBE_SHORT_ONE_PASS: the old margin */

static const char *
inverted_branch(const char *line)
{
    static const char *pair[][2] = {
        {"bcc", "bcs"}, {"bcs", "bcc"}, {"beq", "bne"}, {"bne", "beq"},
        {"bmi", "bpl"}, {"bpl", "bmi"}, {"bvc", "bvs"}, {"bvs", "bvc"},
    };
    size_t k;

    if (line[0] != '\t' || strlen(line) != 6 || strcmp(line + 4, " +") != 0)
        return 0;
    for (k = 0; k < sizeof pair / sizeof pair[0]; k++)
        if (strncmp(line + 1, pair[k][0], 3) == 0)
            return pair[k][1];
    return 0;
}

/* An upper bound of the bytes one instruction assembles to, from how this
 * back end writes it: the width suffix when there is one (.b 2, .w 3, .l 4),
 * else the operand's shape. Anything not recognised counts 4, the longest
 * instruction there is. */
static int
line_bytes(const char *p)
{
    const char *op = p + 3;

    if (strlen(p) < 3)
        return 4;
    if (op[0] == '.') {
        if (op[1] == 'b') return 2;
        if (op[1] == 'w') return 3;
        return 4;
    }
    if (op[0] == 0 || strcmp(op, " a") == 0)
        return 1;                           /* implied, accumulator */
    if (op[0] != ' ')
        return 4;
    if (strncmp(p, "jsl", 3) == 0 || strncmp(p, "jml", 3) == 0)
        return 4;
    if (strncmp(p, "jmp", 3) == 0 || strncmp(p, "jsr", 3) == 0
        || strncmp(p, "pea", 3) == 0 || strncmp(p, "per", 3) == 0
        || strncmp(p, "mvn", 3) == 0 || strncmp(p, "mvp", 3) == 0)
        return 3;
    if (strncmp(p, "rep", 3) == 0 || strncmp(p, "sep", 3) == 0)
        return 2;
    if (p[0] == 'b' && strncmp(p, "bit", 3) != 0 && strncmp(p, "brk", 3) != 0
        && strncmp(p, "brl", 3) != 0)
        return 2;                           /* a relative branch */
    if (op[1] == '[' || op[1] == '(')
        return 2;                           /* through a direct-page pointer */
    if (strlen(op) >= 2 && strcmp(op + strlen(op) - 2, ",s") == 0)
        return 2;                           /* stack relative */
    return 4;
}

/* An upper bound of the bytes strictly between lines a and b (a < b), or
 * -1 when a line cannot be bounded. */
static int
lines_between(char **ln, int a, int b)
{
    int k, n = 0;
    const char *p;

    for (k = a + 1; k < b; k++) {
        p = ln[k];
        if (!p)
            continue;                       /* a line an earlier triple gave up */
        /* An anonymous label may share its line with an instruction
         * (`+<tab>lda.w #1`): skip the label, count what follows. The first
         * version skipped the whole line, and a branch it had judged near
         * was 129 bytes away — refused by the assembler, as designed
         * (difftest, seed 8). */
        if (*p == '+' || *p == '-') {
            while (*p == '+' || *p == '-')
                p++;
        } else if (*p != '\t' && *p != ' ') {
            if (*p == 0 || *p == ';' || strchr(p, ':'))
                continue;                   /* empty, comment, a named label alone */
            return -1;                      /* something at column 0 we do not know */
        }
        while (*p == '\t' || *p == ' ')
            p++;
        if (*p == 0 || *p == ';')
            continue;
        if (*p == '.') {
            if (strncmp(p, ".ACCU", 5) == 0 || strncmp(p, ".INDEX", 6) == 0)
                continue;
            return -1;
        }
        n += line_bytes(p);
    }
    return n;
}

/* Peephole over the emitted text (OpenSNES issue #166, patterns 1, 2, 4;
 * 2026-10-10).
 *
 * The emitter stores every value it computes and loads every operand it
 * needs, one instruction at a time; what it cannot see is the line it wrote
 * just before. Four rules, all inside one straight line of code (no label,
 * no branch, no call, no change of the accumulator's width in between):
 *
 *   reload     sta S / lda S            the load goes: A holds it
 *   dead store sta S ... sta S          the first goes when nothing between
 *                                       the two mentions S
 *   dead load  lda P / lda ...          the first goes when P is a constant
 *                                       or a frame slot (no side effect)
 *   X reuse    lda S / tax ... lda S / tax / lda ...
 *                                       the second pair goes while X still
 *                                       holds S: nothing wrote X or S
 *
 * S is a frame slot: `tcc__lf+N` (a leaf's direct-page frame) or `N,s`.
 * A stack slot may be an addressable local, so for `N,s` anything that
 * reads memory through a pointer or an index counts as a mention, anything
 * that writes through one as a write, and anything that moves the stack
 * pointer ends the line (the same N is another slot afterwards).
 *
 * Everything not recognised ends the straight line. QBE_NO_PEEPHOLE=1 turns
 * the pass off. */
static int
pp_is(const char *l, const char *mn)
{
    return l && l[0] == '\t' && strncmp(l + 1, mn, 3) == 0
        && (l[4] == 0 || l[4] == ' ' || l[4] == '.');
}

/* The operand of an instruction line ("" when none), and whether the line
 * is an instruction at all. */
static const char *
pp_operand(const char *l)
{
    const char *p;

    if (!l || l[0] != '\t')
        return 0;
    p = strchr(l + 1, ' ');
    return p ? p + 1 : "";
}

/* A frame slot operand: tcc__lf+N, or N,s. */
static int
pp_slot(const char *op)
{
    size_t n;

    if (!op)
        return 0;
    if (strncmp(op, "tcc__lf+", 8) == 0)
        return op[8 + strspn(op + 8, "0123456789")] == 0;
    n = strspn(op, "0123456789");
    return n > 0 && strcmp(op + n, ",s") == 0;
}

static int pp_stack(const char *op) { return op[0] >= '0' && op[0] <= '9'; }

/* Does this line end a straight line of code? */
static int
pp_barrier(const char *l)
{
    static const char *flow[] = { "jmp", "jml", "jsl", "jsr", "rtl", "rts", "rti",
        "brl", "bra", "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs",
        "rep", "sep", "mvn", "mvp", "wai", "stp", "brk", "cop", "xce", 0 };
    int k;

    if (!l || l[0] != '\t')
        return 1;                           /* a label, or anything at column 0 */
    for (k = 0; flow[k]; k++)
        if (pp_is(l, flow[k]))
            return 1;
    return 0;
}

static int
pp_moves_sp(const char *l)
{
    static const char *sp[] = { "pha", "pla", "phx", "plx", "phy", "ply", "php",
        "plp", "phb", "plb", "phd", "pld", "phk", "pea", "pei", "per", "tas",
        "tcs", "txs", 0 };
    int k;

    for (k = 0; sp[k]; k++)
        if (pp_is(l, sp[k]))
            return 1;
    return 0;
}

/* Through a pointer or an index: may touch any addressable local. */
static int
pp_indirect(const char *op)
{
    return strchr(op, '[') || strchr(op, '(') || strstr(op, ",x") || strstr(op, ",y");
}

static int
pp_writes_x(const char *l)
{
    /* xba: with an 8-bit accumulator `tax` copies the hidden byte too */
    static const char *wx[] = { "ldx", "tax", "tsx", "tyx", "plx", "inx", "dex", "xba", 0 };
    int k;

    for (k = 0; wx[k]; k++)
        if (pp_is(l, wx[k]))
            return 1;
    return 0;
}

static int
pp_writes_mem(const char *l)
{
    static const char *wm[] = { "sta", "stz", "stx", "sty", "inc", "dec", "asl",
        "lsr", "rol", "ror", "tsb", "trb", 0 };
    int k;

    for (k = 0; wm[k]; k++)
        if (pp_is(l, wm[k]))
            return 1;
    return 0;
}

/* The next line still there after i, or nl. */
static int
pp_next(char **ln, int nl, int i)
{
    for (i++; i < nl && !ln[i]; i++)
        ;
    return i;
}

/* Did this instruction leave N and Z describing the accumulator? */
static int
pp_sets_nz_of_a(const char *l)
{
    static const char *nz[] = { "lda", "ora", "and", "eor", "adc", "sbc", "pla",
        "txa", "tya", 0 };
    int k;

    for (k = 0; nz[k]; k++)
        if (pp_is(l, nz[k]))
            return 1;
    return strcmp(l, "\tasl a") == 0 || strcmp(l, "\tlsr a") == 0
        || strcmp(l, "\tinc a") == 0 || strcmp(l, "\tdec a") == 0
        || strcmp(l, "\trol a") == 0 || strcmp(l, "\tror a") == 0;
}

/* Two rules that look further than a straight line (2026-10-10, from the
 * output of a real game's functions, OpenSNES issue #166):
 *
 *   cmp.w #0 / beq|bne   after an instruction that set N and Z from A, with
 *                        only stores in between (a store changes no flag):
 *                        the compare goes. Only before beq / bne: the
 *                        compare also sets the carry, which those two do not
 *                        read.
 *   sta tcc__lf+N        when nothing in the WHOLE function mentions that
 *                        slot except stores: all of them go. A leaf's
 *                        direct-page slot is private to the function and
 *                        cannot be reached through a pointer, which is not
 *                        true of a stack slot — so not for `N,s`. This is
 *                        the high half of a widened index, written and never
 *                        read. */
static int
peephole_wide(char **ln, int nl)
{
    int i, j, k, removed = 0;
    const char *op, *op2;

    for (i = 0; i < nl; i++) {
        if (!ln[i] || strcmp(ln[i], "\tcmp.w #0") != 0)
            continue;
        j = pp_next(ln, nl, i);
        if (j >= nl || !(pp_is(ln[j], "beq") || pp_is(ln[j], "bne")))
            continue;
        /* The compare also sets the carry, and a 32-bit unsigned compare
         * reads it two lines further (`cmp.w #0 / beq + / bcc ++`): the
         * first version of this rule looked at the next line only, and the
         * differential tests returned wrong checksums. Keep the compare
         * whenever a carry reader follows before the next block. */
        {
            int n, reads_carry = 0;

            for (n = 0, k = pp_next(ln, nl, j); k < nl && n < 16; k = pp_next(ln, nl, k), n++) {
                if (ln[k][0] == '@')
                    break;                  /* the next block: flags are not carried into it */
                if (pp_is(ln[k], "bcc") || pp_is(ln[k], "bcs") || pp_is(ln[k], "adc")
                    || pp_is(ln[k], "sbc") || pp_is(ln[k], "rol") || pp_is(ln[k], "ror")
                    || pp_is(ln[k], "php")) {
                    reads_carry = 1;
                    break;
                }
                if (pp_is(ln[k], "clc") || pp_is(ln[k], "sec") || pp_is(ln[k], "cmp"))
                    break;                  /* the carry is set again first */
            }
            if (reads_carry || (k < nl && n >= 16))
                continue;
        }
        for (k = i - 1; k >= 0 && (!ln[k] || pp_is(ln[k], "sta")); k--)
            ;
        if (k >= 0 && ln[k][0] == '\t' && pp_sets_nz_of_a(ln[k])) {
            ln[i] = 0;
            removed++;
        }
    }
    for (i = 0; i < nl; i++) {
        if (!ln[i] || !pp_is(ln[i], "sta"))
            continue;
        op = pp_operand(ln[i]);
        if (strncmp(op, "tcc__lf+", 8) != 0 || !pp_slot(op))
            continue;
        for (k = 0; k < nl; k++) {
            if (!ln[k])
                continue;
            op2 = pp_operand(ln[k]);
            if (op2 && strcmp(op2, op) == 0 && !pp_is(ln[k], "sta"))
                break;                      /* read, or changed in place */
            if (op2 && strstr(op2, "tcc__lf") && !pp_slot(op2))
                break;                      /* tcc__lf in a shape we do not know */
        }
        if (k < nl)
            continue;
        for (k = 0; k < nl; k++)
            if (ln[k] && pp_is(ln[k], "sta") && strcmp(pp_operand(ln[k]), op) == 0) {
                ln[k] = 0;
                removed++;
            }
    }
    return removed;
}

/* Dead stores to direct-page slots, across branches (2026-10-10).
 *
 * The rules above see a straight line of code, or a slot that nothing in
 * the whole function reads. Neither removes `sta.b tcc__lf+N` when the slot
 * is read somewhere else in the function but not after THIS store — and in
 * a large function every slot is shared by several temporaries, so that is
 * the common case: 172 of the 902 slot stores of a real game's logic, and
 * one per iteration of a 16,384-turn loop that an example's boot ran 5 %
 * slower for once it was inlined into main.
 *
 * Liveness of the DPF_WORDS words of tcc__lf over the function's text, one
 * bit a word: a line's successors are the next line, and the target of its
 * branch (`@name`, or the next line that starts with the same run of `+`).
 * Nothing is live at a return: the block is scratch, by the ABI. A call
 * neither reads nor keeps it for us (a value that must survive a call is on
 * the stack), and is taken as doing nothing — the careful side. A store
 * with an 8-bit accumulator writes half a word: neither a read nor a kill.
 *
 * Anything this does not recognise leaves the function alone: a slot in a
 * shape other than `tcc__lf+N` alone (indexed, indirect), an odd N, a jump
 * that is not to a local label, a `-` label. Returns the number of lines
 * removed. QBE_NO_PEEP_FLOW=1 turns it off. */
static int
pp_lf_bit(const char *op, int *plain)
{
    const char *p = strstr(op, "tcc__lf");
    char *end;
    long n;

    *plain = 0;
    if (!p)
        return 0;
    if (p[7] != '+')
        return -1;
    n = strtol(p + 8, &end, 10);
    if (n < 0 || n >= 2 * DPF_WORDS || (n & 1))
        return -1;
    *plain = p == op && *end == 0;
    return 1 << (n / 2);
}

static int
peephole_flow(char **ln, int nl)
{
    static const char *cond[] = { "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs", 0 };
    int *tgt, *use, *def, *out, *fall, i, k, m, a8, plain, changed, removed = 0;
    const char *l, *op;
    size_t plus;

    if (getenv("QBE_NO_PEEP_FLOW") || nl == 0)
        return 0;
    tgt = emalloc(5 * nl * sizeof *tgt);
    use = tgt + nl;
    def = use + nl;
    out = def + nl;
    fall = out + nl;
    a8 = 0;
    for (i = 0; i < nl; i++) {
        tgt[i] = -1;
        use[i] = def[i] = out[i] = 0;
        fall[i] = 1;
        if (!ln[i])
            continue;
        l = ln[i];
        /* a `-` label, like a `+` one, may carry an instruction on its
         * line: the variable shift loop is `-\tasl a / dex / bne -` */
        if (l[0] == '-') {
            size_t minus = strspn(l, "-");
            if (l[minus] == 0)
                continue;
            if (l[minus] != '\t')
                goto leave;
            l += minus;
        }
        /* a `+` label may carry an instruction on its line */
        plus = strspn(l, "+");
        if (plus) {
            if (l[plus] == 0)
                continue;
            if (l[plus] != '\t')
                goto leave;
            l += plus;
        }
        if (l[0] != '\t')
            continue;                   /* a label */
        if (strncmp(l, "\tsep #$20", 9) == 0 || strncmp(l, "\tsep #$30", 9) == 0)
            a8 = 1;
        else if (strncmp(l, "\trep #$20", 9) == 0 || strncmp(l, "\trep #$30", 9) == 0)
            a8 = 0;
        op = pp_operand(l);
        if (pp_is(l, "rtl") || pp_is(l, "rts") || pp_is(l, "rti")) {
            fall[i] = 0;
            continue;
        }
        m = 0;
        for (k = 0; cond[k]; k++)
            if (pp_is(l, cond[k]))
                m = 1;
        if (pp_is(l, "jmp") || pp_is(l, "bra") || pp_is(l, "brl")) {
            m = 1;
            fall[i] = 0;
        } else if (pp_is(l, "jml"))
            goto leave;
        if (m) {
            if (op[0] == '@') {
                size_t tl = strlen(op);
                for (k = 0; k < nl; k++)
                    if (ln[k] && strncmp(ln[k], op, tl) == 0 && strcmp(ln[k] + tl, ":") == 0)
                        break;
            } else if (op[0] == '+' && strspn(op, "+") == strlen(op)) {
                size_t tl = strlen(op);
                for (k = i + 1; k < nl; k++)
                    if (ln[k] && strspn(ln[k], "+") == tl)
                        break;
            } else if (op[0] == '-' && strspn(op, "-") == strlen(op)) {
                size_t tl = strlen(op);
                for (k = i - 1; k >= 0; k--)
                    if (ln[k] && strspn(ln[k], "-") == tl)
                        break;
                if (k < 0)
                    goto leave;
            } else
                goto leave;
            if (k >= nl)
                goto leave;
            tgt[i] = k;
            continue;
        }
        m = pp_lf_bit(op, &plain);
        if (m < 0)
            goto leave;
        if (!m)
            continue;
        if (!plain)
            goto leave;
        if ((pp_is(l, "sta") || pp_is(l, "stz")) && l[4] == '.' && l[5] == 'b') {
            if (!a8)
                def[i] = m;
        } else
            use[i] = m;
    }
    do {
        changed = 0;
        for (i = nl - 1; i >= 0; i--) {
            m = 0;
            if (fall[i] && i + 1 < nl)
                m |= (out[i + 1] & ~def[i + 1]) | use[i + 1];
            if (tgt[i] >= 0)
                m |= (out[tgt[i]] & ~def[tgt[i]]) | use[tgt[i]];
            if (m != out[i]) {
                out[i] = m;
                changed = 1;
            }
        }
    } while (changed);
    for (i = 0; i < nl; i++)
        if (ln[i] && def[i] && !(def[i] & out[i]) && ln[i][0] == '\t') {
            ln[i] = 0;
            removed++;
        }
leave:
    free(tgt);
    return removed;
}

static int pp_nz_dead_after(char **ln, int nl, int i);
static int pp_nz_dead_after_m(char **ln, int nl, int i, int follow);

/* Is the line before i (the previous one still there) a label? */
static int
pp_label_before(char **ln, int i)
{
    for (i--; i >= 0 && !ln[i]; i--)
        ;
    return i >= 0 && ln[i][0] != '\t';
}

static int
peephole(char **ln, int nl)
{
    int i, j, k, removed = 0, pass;
    const char *op, *op2;

    for (pass = 0; pass < 8; pass++) {
        int before = removed;
        char xs[64];

        if (!getenv("QBE_NO_PEEP_WIDE"))
            removed += peephole_wide(ln, nl);
        removed += peephole_flow(ln, nl);

        xs[0] = 0;
        for (i = 0; i < nl; i++) {
            if (!ln[i])
                continue;
            if (pp_barrier(ln[i])) {
                xs[0] = 0;
                continue;
            }
            if (pp_writes_x(ln[i]) && strcmp(ln[i], "\ttax") != 0)
                xs[0] = 0;
            op = pp_operand(ln[i]);
            j = pp_next(ln, nl, i);

            /* what X holds: forget it when its slot is written, or when a
             * stack slot's meaning changes */
            if (xs[0] && (pp_writes_mem(ln[i])
                          && (strcmp(op, xs) == 0 || (pp_stack(xs) && pp_indirect(op)))))
                xs[0] = 0;
            if (xs[0] && pp_stack(xs) && pp_moves_sp(ln[i]))
                xs[0] = 0;

            /* a copy onto itself: lda S / sta S (a store sets no flag) */
            if (pp_is(ln[i], "lda") && pp_slot(op) && j < nl && pp_is(ln[j], "sta")
                && strcmp(pp_operand(ln[j]), op) == 0
                && strncmp(ln[i] + 4, ln[j] + 4, 2) == 0) {
                ln[j] = 0;
                removed++;
                j = pp_next(ln, nl, i);
            }

            /* A6a R5: two masks in a row are one, `and.w #K1 / and.w #K2`
             * -> `and.w #(K1 & K2)`: A and N, Z come out the same (a byte
             * read and its zero extension each masked it) */
            if (strncmp(ln[i], "\tand.w #", 8) == 0 && j < nl
                && strncmp(ln[j], "\tand.w #", 8) == 0 && !getenv("QBE_NO_PEEP_AND2")) {
                const char *p1 = ln[i] + 8, *p2 = ln[j] + 8;
                char *e1, *e2;
                long k1 = *p1 == '$' ? strtol(p1 + 1, &e1, 16) : strtol(p1, &e1, 10);
                long k2 = *p2 == '$' ? strtol(p2 + 1, &e2, 16) : strtol(p2, &e2, 10);

                if (*e1 == 0 && *e2 == 0 && e1 != p1 && e2 != p2) {
                    long km = k1 & k2 & 0xFFFF;
                    char *nw = emalloc(24);

                    if (km == 0xFF)
                        strcpy(nw, "\tand.w #$00FF");
                    else
                        sprintf(nw, "\tand.w #%ld", km);
                    ln[i] = nw;
                    ln[j] = 0;
                    removed++;
                    j = pp_next(ln, nl, i);
                }
            }

            /* reload across an ldx, which leaves A alone: sta S / ldx P / lda S.
             * The flags of the load are looked after as for the reload below.
             * A6a R3: also across ldy and the index transfers (tyx, txy),
             * which leave A and S alone too, and when the line after the
             * stores is a block label (the end of a loop body before its
             * step) followed by a line that sets N and Z (pp_nz_dead_after):
             * `sta S / tyx / lda S / sta.w buf,x` survived both ways. */
            if (pp_is(ln[i], "sta") && pp_slot(op) && j < nl
                && (pp_is(ln[j], "ldx") || (!getenv("QBE_NO_PEEP_AFLOW")
                    && (pp_is(ln[j], "ldy") || strcmp(ln[j], "\ttyx") == 0
                        || strcmp(ln[j], "\ttxy") == 0)))) {
                int j2 = pp_next(ln, nl, j);

                if (j2 < nl && pp_is(ln[j2], "lda") && strcmp(pp_operand(ln[j2]), op) == 0
                    && strncmp(ln[i] + 4, ln[j2] + 4, 2) == 0) {
                    for (k = pp_next(ln, nl, j2); k < nl && pp_is(ln[k], "sta");
                         k = pp_next(ln, nl, k))
                        ;
                    if ((k < nl && ln[k][0] == '\t' && !pp_barrier(ln[k]) && !pp_is(ln[k], "php"))
                        || (!getenv("QBE_NO_PEEP_AFLOW") && pp_nz_dead_after(ln, nl, j2))) {
                        ln[j2] = 0;
                        removed++;
                    } else if (lota_count() && !getenv("QBE_NO_PEEP_AFLOW")
                               && pp_nz_dead_after_m(ln, nl, j2, 1))
                        fprintf(stderr, "lotA iii %s\n", eq_swap_fn ? eq_swap_fn->name : "?");
                }
            }

            /* reload: sta S / lda S */
            if (pp_is(ln[i], "sta") && pp_slot(op) && j < nl && pp_is(ln[j], "lda")
                && strcmp(pp_operand(ln[j]), op) == 0
                && strncmp(ln[i] + 4, ln[j] + 4, 2) == 0) {    /* the same width suffix */
                /* The load also set N and Z. Keep it when something reads them
                 * before they are set again — and a store sets nothing, so look
                 * past the stores: `sta S / lda S / sta T / bne` branches on the
                 * load. The first version looked at the next line only; once
                 * the rule above had dropped a `cmp.w #0` that stood before the
                 * branch, the load it had relied on went too, and the branch
                 * read the flags of a loop counter (OpenSNES difftest_stmt,
                 * seed 179180: one program in 100,000). */
                for (k = pp_next(ln, nl, j); k < nl && pp_is(ln[k], "sta"); k = pp_next(ln, nl, k))
                    ;
                /* a label in the way (the end of a loop body before its
                 * step): fine when the line after it sets N and Z itself
                 * (2026-10-16) */
                if (k < nl && ln[k][0] == '@') {
                    int k2 = k;
                    while (k2 < nl && ln[k2][0] == '@')
                        k2 = pp_next(ln, nl, k2);
                    if (k2 < nl && (pp_sets_nz_of_a(ln[k2]) || pp_is(ln[k2], "dec")
                                    || pp_is(ln[k2], "inc") || pp_is(ln[k2], "ldx")
                                    || pp_is(ln[k2], "ldy")))
                        k = k2;
                }
                if (k < nl && ln[k][0] == '\t' && !pp_barrier(ln[k]) && !pp_is(ln[k], "php")) {
                    ln[j] = 0;
                    removed++;
                    j = pp_next(ln, nl, i);
                }
            }

            /* X reuse: lda S / tax, with X already holding S, then a load */
            if (pp_is(ln[i], "lda") && pp_slot(op) && j < nl && strcmp(ln[j], "\ttax") == 0) {
                k = pp_next(ln, nl, j);
                if (xs[0] && strcmp(xs, op) == 0 && k < nl && pp_is(ln[k], "lda")) {
                    ln[i] = ln[j] = 0;
                    removed += 2;
                    continue;
                }
            }
            if (strcmp(ln[i], "\ttax") == 0) {
                /* X = A: remember the slot A was just loaded from or stored to */
                xs[0] = 0;
                for (k = i - 1; k >= 0 && !ln[k]; k--)
                    ;
                if (k >= 0 && (pp_is(ln[k], "lda") || pp_is(ln[k], "sta"))) {
                    op2 = pp_operand(ln[k]);
                    if (pp_slot(op2) && strlen(op2) < sizeof xs
                        && (ln[k][4] == '.' ? ln[k][5] == 'b' : 1))
                        strcpy(xs, op2);
                }
                continue;
            }

            /* dead load: lda P / lda ... */
            if (pp_is(ln[i], "lda") && j < nl && pp_is(ln[j], "lda")
                && (op[0] == '#' || pp_slot(op))) {
                ln[i] = 0;
                removed++;
                continue;
            }

            /* dead store: sta S, and S is stored again before it is read */
            if (pp_is(ln[i], "sta") && pp_slot(op)) {
                for (k = pp_next(ln, nl, i); k < nl; k = pp_next(ln, nl, k)) {
                    if (pp_barrier(ln[k]))
                        break;
                    if (pp_stack(op) && pp_moves_sp(ln[k]))
                        break;
                    op2 = pp_operand(ln[k]);
                    if (pp_is(ln[k], "sta") && strcmp(op2, op) == 0
                        && strncmp(ln[i] + 4, ln[k] + 4, 2) == 0) {
                        ln[i] = 0;
                        removed++;
                        break;
                    }
                    if (strcmp(op2, op) == 0 || (pp_stack(op) && pp_indirect(op2)))
                        break;              /* read, or may be */
                }
                if (!ln[i])
                    continue;
            }
        }
        if (removed == before)
            break;
    }
    return removed;
}

/* Is the accumulator dead after line i? Yes when the next instruction
 * loads it: directly, past labels, or at the target of a `jmp @name`. */
static int
pp_a_dead_after(char **ln, int nl, int i)
{
    int k, t;
    size_t tl;

    for (k = pp_next(ln, nl, i); k < nl && ln[k][0] == '@'; k = pp_next(ln, nl, k))
        ;
    if (k >= nl)
        return 0;
    /* lot E1: txa / tya write A whole too (16-bit here: the caller walks
     * only lines of a 16-bit accumulator), the step of a walked pointer
     * before the colour's `txa` of a counter */
    if (pp_is(ln[k], "lda") || (!fp_off() && (pp_is(ln[k], "txa") || pp_is(ln[k], "tya"))))
        return 1;
    if (strncmp(ln[k], "\tjmp @", 6) != 0)
        return 0;
    tl = strlen(ln[k] + 5);
    for (t = 0; t < nl; t++)
        if (ln[t] && strncmp(ln[t], ln[k] + 5, tl) == 0 && strcmp(ln[t] + tl, ":") == 0)
            break;
    if (t == nl)
        return 0;
    for (k = pp_next(ln, nl, t); k < nl && ln[k][0] == '@'; k = pp_next(ln, nl, k))
        ;
    return k < nl && pp_is(ln[k], "lda");
}

/* Can `stz` write this operand? Direct page or absolute, plain or ,x. */
static int
pp_stz_operand(const char *l)
{
    const char *op = pp_operand(l);

    if (strncmp(l, "\tsta.b ", 7) != 0 && strncmp(l, "\tsta.w ", 7) != 0)
        return 0;
    return !strchr(op, '[') && !strchr(op, '(') && !strstr(op, ",s") && !strstr(op, ",y");
}

static char *
pp_copy(const char *l)
{
    char *nw = emalloc(strlen(l) + 1);

    strcpy(nw, l);
    return nw;
}

/* Four rewrites into forms the emitter does not write for a frame slot
 * (ldx from memory, stz, inc and dec of memory). They run ONCE, after peephole() has
 * settled: its rules look for `lda` / `sta` / `tax` and would take these
 * forms for something unknown — the first version ran them inside the
 * loop, and a `stz` on a slot that was written and never read hid it from
 * the dead-store rules (a real game's logic went 2 % slower with fewer
 * instructions). 2026-10-10, issue #166.
 *
 *   lda.w #K / sta ... / lda.w #K     the second load goes
 *   lda.w #0 / sta M ... / (A dead)   stz M ...
 *   lda.b S / inc a / sta.b S / (A dead)   inc.b S      (dec likewise)
 *   lda.b S / tax / lda ...           ldx.b S / lda ...
 *
 * S is a direct-page slot (ldx, inc have no stack-relative form). All four
 * need a 16-bit accumulator: the emitter opens an 8-bit section with
 * `sep #$20` and closes it with `rep #$20` within one straight line of
 * code, never across a label or a branch, so the width is known line by
 * line. X is always 16 bits wide in compiled code. QBE_NO_PEEP_LATE=1
 * turns the pass off. */
static int
peephole_late(char **ln, int nl)
{
    int i, j, k, last, removed = 0, a8 = 0;
    const char *op;

    for (i = 0; i < nl; i++) {
        if (!ln[i])
            continue;
        if (strncmp(ln[i], "\tsep #$20", 9) == 0 || strncmp(ln[i], "\tsep #$30", 9) == 0)
            a8 = 1;
        else if (strncmp(ln[i], "\trep #$20", 9) == 0 || strncmp(ln[i], "\trep #$30", 9) == 0)
            a8 = 0;
        if (a8 || !pp_is(ln[i], "lda"))
            continue;
        op = pp_operand(ln[i]);
        j = pp_next(ln, nl, i);
        if (j >= nl)
            break;

        if (strncmp(ln[i], "\tlda.w #", 8) == 0) {
            for (k = j; k < nl && pp_is(ln[k], "sta"); k = pp_next(ln, nl, k))
                ;
            if (k < nl && k != j && strcmp(ln[k], ln[i]) == 0) {
                ln[k] = 0;
                removed++;
            }
        }
        if (strcmp(ln[i], "\tlda.w #0") == 0 && pp_stz_operand(ln[j])) {
            last = j;
            for (k = j; k < nl && pp_stz_operand(ln[k]); k = pp_next(ln, nl, k))
                last = k;
            if ((k >= nl || !pp_is(ln[k], "sta")) && pp_a_dead_after(ln, nl, last)) {
                for (k = j; k <= last; k++)
                    if (ln[k]) {
                        ln[k] = pp_copy(ln[k]);
                        ln[k][3] = 'z';
                    }
                ln[i] = 0;
                removed++;
            }
            continue;
        }
        if (strncmp(ln[i], "\tlda.b tcc__lf+", 15) != 0 || !pp_slot(op))
            continue;
        if (strcmp(ln[j], "\tinc a") == 0 || strcmp(ln[j], "\tdec a") == 0) {
            k = pp_next(ln, nl, j);
            if (k < nl && strncmp(ln[k], "\tsta.b ", 7) == 0
                && strcmp(pp_operand(ln[k]), op) == 0 && pp_a_dead_after(ln, nl, k)) {
                char *nw = pp_copy(ln[i]);
                memcpy(nw + 1, ln[j] + 1, 3);
                ln[i] = nw;
                ln[j] = ln[k] = 0;
                removed += 2;
            }
            continue;
        }
        if (strcmp(ln[j], "\ttax") == 0) {
            k = pp_next(ln, nl, j);
            if (k < nl && pp_is(ln[k], "lda")) {
                char *nw = pp_copy(ln[i]);
                memcpy(nw + 1, "ldx", 3);
                ln[i] = nw;
                ln[j] = 0;
                removed++;
            }
        }
    }
    return removed;
}

/* A load at a block's entry that every way in makes redundant (2026-10-11).
 *
 *   @for_body:                 A block label followed by `lda S`, S a frame
 *       lda.b tcc__lf+0        slot, when every way into the block — falling
 *                              in from above, and each `jmp @for_body` —
 * comes straight from a `lda S` or a `sta S` with nothing in between but
 * compares and conditional branches, which leave A and S alone: the body of
 * a loop whose condition has just compared its index, the commonest block of
 * all. The emitter's A-cache cannot know: it is dropped at every label.
 *
 * It runs LAST and once, on purpose: it removes an instruction another rule
 * may have counted on for N and Z (peephole_wide drops `cmp.w #0` after a
 * load), so the load stays unless the next thing that looks at the flags
 * comes after an instruction that sets them. Walking back from an entry, a
 * `+` is entered from the one branch that names it; two branches to the same
 * `+`, any other label, any other instruction, and the load stays.
 * QBE_NO_PEEP_ENTRY=1 turns it off. */
static int
pp_cond_branch(const char *l)
{
    static const char *br[] = { "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs", 0 };
    int k;

    for (k = 0; br[k]; k++)
        if (pp_is(l, br[k]))
            return 1;
    return 0;
}

/* Walking up from line i (not included): is A equal to slot `op` there? */
static int
pp_a_is_slot_before(char **ln, int i, const char *op)
{
    int k, n;
    size_t len;
    const char *o;

    for (i--; i >= 0; i--) {
        if (!ln[i])
            continue;
        if (strcmp(ln[i], "+") == 0) {
            /* entered from the branch(es) to this `+` only: the line above
             * it must not fall in, and exactly one branch may name it */
            for (k = i - 1; k >= 0 && !ln[k]; k--)
                ;
            if (k < 0 || !pp_is(ln[k], "jmp"))
                return 0;
            n = 0;
            for (k = i - 1; k >= 0; k--) {
                if (!ln[k])
                    continue;
                if (ln[k][0] != '\t')
                    break;                      /* any label ends the search */
                len = strlen(ln[k]);
                if (len >= 2 && strcmp(ln[k] + len - 2, " +") == 0) {
                    if (!pp_cond_branch(ln[k]) || n++)
                        return 0;
                    i = k;                      /* go on from that branch */
                }
            }
            if (n != 1)
                return 0;
            continue;                           /* i is the branch: i-- next */
        }
        if (pp_is(ln[i], "cmp") || pp_is(ln[i], "ldx") || pp_cond_branch(ln[i]))
            continue;
        o = pp_operand(ln[i]);
        return (pp_is(ln[i], "lda") || pp_is(ln[i], "sta")) && o && strcmp(o, op) == 0;
    }
    return 0;
}

/* The counter of a rotated loop kept in X (stage 2, T3, 2026-10-12). A text
 * rule of the peephole stage, run once after peephole_late.
 *
 * The shape the emitter writes for `for (j = c0; j < N; j += c)` whose body
 * indexes with j — after ivar, j is the byte offset:
 *
 *     lda.b S          \
 *     cmp.w #N          | the header test on the way in
 *     bcs @join        /
 * @body:
 *     ldx.b S          (or `lda.b S / tax`)   X := j
 *     ... body: sym,x accesses, nothing that writes X or S ...
 * [@cont:]
 *     lda.b S          \
 *     clc               |
 *     adc.w #c          | the step (or `inc a` for c = 1)
 *     sta.b S           |
 *     cmp.w #N          | the test at the bottom
 *     bcc @body        /
 *
 * becomes
 *
 *     ldx.b S
 *     cpx.w #N
 *     bcs @join
 * @body:
 *     ... body, a `lda.b S` read as `txa` ...
 * [@cont:]
 *     inx (c times, c <= 2; else txa / clc / adc.w #c / tax)
 *     cpx.w #N
 *     bcc @body
 *
 * when, in the region from @body to the bcc: no line writes X (pp_writes_x)
 * but the top `ldx`/`tax`; no line writes S or its high byte; every read of
 * S is a `lda.b S`; no call (jsl/jsr), no mvn/mvp; every label of the
 * region is branched to from the region only; S is a direct-page slot
 * (tcc__lf+N) mentioned nowhere else in the function but the stores that
 * precede the header test (the counter dies with the loop, which is what
 * ivar leaves); and the body's first touch of A, before any branch, is a
 * write (lda, txa, tya, pla): A is not j at @body any more.
 *
 * A second rule hoists the one `lda.w #imm` of a body that writes A nowhere
 * else, into the slot the deleted `ldx.b S` leaves (the label moves down
 * one line): `lda.w #0` before @body, `sta.l far,x / inx / inx / cpx / bcc`
 * inside — the hand-written form, 15 CPU cycles a word for farClear (31
 * before T2, 18 after this rule alone).
 *
 * QBE_NO_PEEP_LOOPX=1 turns it off. */

static int
pp_reads_a(const char *l)
{
    static const char *ra[] = { "sta", "adc", "sbc", "and", "ora", "eor", "cmp",
        "bit", "tax", "tay", "pha", "xba", "tcd", "tcs", "tsb", "trb", 0 };
    int k;

    for (k = 0; ra[k]; k++)
        if (pp_is(l, ra[k]))
            return 1;
    return strcmp(l, "\tasl a") == 0 || strcmp(l, "\tlsr a") == 0
        || strcmp(l, "\tinc a") == 0 || strcmp(l, "\tdec a") == 0
        || strcmp(l, "\trol a") == 0 || strcmp(l, "\tror a") == 0;
}

static int
pp_writes_a(const char *l)
{
    static const char *wa[] = { "lda", "txa", "tya", "pla", "adc", "sbc", "and",
        "ora", "eor", "xba", "tdc", "tsc", 0 };
    int k;

    for (k = 0; wa[k]; k++)
        if (pp_is(l, wa[k]))
            return 1;
    return strcmp(l, "\tasl a") == 0 || strcmp(l, "\tlsr a") == 0
        || strcmp(l, "\tinc a") == 0 || strcmp(l, "\tdec a") == 0
        || strcmp(l, "\trol a") == 0 || strcmp(l, "\tror a") == 0;
}

/* Does the operand mention the slot S (tcc__lf+N) or its high byte? */
static int
pp_mentions_slot(const char *op, const char *s, const char *s1)
{
    return op && (strcmp(op, s) == 0 || strcmp(op, s1) == 0);
}

/* Is the direct-page slot S (or its high byte S1) live on entry to line
 * `at`? Backward liveness of that one slot over the function's text, with
 * the same reading of labels and branches as peephole_flow: a 16-bit store
 * to S defines it, any other mention of S or S1 uses it. -1 when the text
 * has a form the reading does not cover (then the caller gives up). */
static int
pp_slot_live_at(char **ln, int nl, const char *s, const char *s1, int at)
{
    static const char *cond[] = { "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs", 0 };
    int *tgt, *fall, *use, *def, *in, i, k, m, a8, changed, res;
    const char *l, *op;
    size_t plus;

    tgt = emalloc(5 * nl * sizeof *tgt);
    fall = tgt + nl;
    use = fall + nl;
    def = use + nl;
    in = def + nl;
    a8 = 0;
    res = -1;
    for (i = 0; i < nl; i++) {
        tgt[i] = -1;
        use[i] = def[i] = in[i] = 0;
        fall[i] = 1;
        if (!ln[i])
            continue;
        l = ln[i];
        /* a `-` label, like a `+` one, may carry an instruction on its
         * line: the variable shift loop is `-\tasl a / dex / bne -` */
        if (l[0] == '-') {
            size_t minus = strspn(l, "-");
            if (l[minus] == 0)
                continue;
            if (l[minus] != '\t')
                goto leave;
            l += minus;
        }
        plus = strspn(l, "+");
        if (plus) {
            if (l[plus] == 0)
                continue;
            if (l[plus] != '\t')
                goto leave;
            l += plus;
        }
        if (l[0] != '\t')
            continue;
        if (strncmp(l, "\tsep #$20", 9) == 0 || strncmp(l, "\tsep #$30", 9) == 0)
            a8 = 1;
        else if (strncmp(l, "\trep #$20", 9) == 0 || strncmp(l, "\trep #$30", 9) == 0)
            a8 = 0;
        op = pp_operand(l);
        if (pp_is(l, "rtl") || pp_is(l, "rts") || pp_is(l, "rti")) {
            fall[i] = 0;
            continue;
        }
        m = 0;
        for (k = 0; cond[k]; k++)
            if (pp_is(l, cond[k]))
                m = 1;
        if (pp_is(l, "jmp") || pp_is(l, "bra") || pp_is(l, "brl")) {
            m = 1;
            fall[i] = 0;
        } else if (pp_is(l, "jml"))
            goto leave;
        else if (pp_is(l, "jsl") || pp_is(l, "jsr")) {
            /* A runtime helper (__mul16, tcc_mul32, the divisions...) is
             * not a call to the slot allocation and keeps the direct page:
             * the slot lives across it (difftest_stmt seed 380493: a
             * counter read back after twelve tcc_mul32). Any other call:
             * a direct-page temp never crosses one (color_slots,
             * 2026-10-10), so it kills the slot. */
            if (strncmp(op, "__", 2) == 0 || strncmp(op, "tcc_", 4) == 0)
                continue;
            def[i] = 3;
            continue;
        }
        if (m) {
            if (op[0] == '@') {
                size_t tl = strlen(op);
                for (k = 0; k < nl; k++)
                    if (ln[k] && strncmp(ln[k], op, tl) == 0 && strcmp(ln[k] + tl, ":") == 0)
                        break;
            } else if (op[0] == '+' && strspn(op, "+") == strlen(op)) {
                size_t tl = strlen(op);
                for (k = i + 1; k < nl; k++)
                    if (ln[k] && strspn(ln[k], "+") == tl)
                        break;
            } else if (op[0] == '-' && strspn(op, "-") == strlen(op)) {
                size_t tl = strlen(op);
                for (k = i - 1; k >= 0; k--)
                    if (ln[k] && strspn(ln[k], "-") == tl)
                        break;
                if (k < 0)
                    goto leave;
            } else
                goto leave;
            if (k >= nl)
                goto leave;
            tgt[i] = k;
            continue;
        }
        if (!op)
            continue;
        /* two bits: 1 the low byte, 2 the high byte of the slot. A store
         * defines what it writes, a read uses what it reads; `.b` is the
         * addressing mode, the width is the accumulator's. A leaf's page
         * is private: nothing reaches it through a pointer. */
        if (strcmp(op, s) == 0) {
            if (pp_is(l, "sta") || pp_is(l, "stz"))
                def[i] = a8 ? 1 : 3;
            else
                use[i] = a8 ? 1 : 3;
        } else if (strcmp(op, s1) == 0) {
            if (pp_is(l, "sta") || pp_is(l, "stz"))
                def[i] = a8 ? 2 : 2;    /* a 16-bit store at S+1 writes the high byte too */
            else
                use[i] = 2;
        }
    }
    do {
        changed = 0;
        for (i = nl - 1; i >= 0; i--) {
            int out = 0;
            if (fall[i] && i + 1 < nl)
                out |= in[i + 1];
            if (tgt[i] >= 0)
                out |= in[tgt[i]];
            m = use[i] | (out & ~def[i]);
            if (m != in[i]) {
                in[i] = m;
                changed = 1;
            }
        }
    } while (changed);
    res = at < nl ? in[at] : 0;
leave:
    free(tgt);
    return res;
}

static int pp_a_and_flags_dead_at(char **ln, int nl, int n);

/* Are N and Z dead after line i — set again before anything reads them?
 * The straight line after i: a store or a flag-neutral line passes, a line
 * that sets N and Z without reading them ends the walk (dead), anything
 * else — a branch, an anonymous label, php, a line not known — answers no.
 * A block label `@name:` is walked through (A6a R3): the question is about
 * the way that falls into it, and others joining there bring their own
 * flags. (Only N and Z: for a load or a transfer that is all the line
 * changes.) Lot A (iii) widens the walk: nz_walk below. */

/* The `@L:` line a `jmp @L` names, or -1. */
static int
pp_jmp_target(char **ln, int nl, const char *name)
{
    size_t tl = strlen(name);
    int k;

    for (k = 0; k < nl; k++)
        if (ln[k] && ln[k][0] == '@' && strncmp(ln[k], name, tl) == 0 && strcmp(ln[k] + tl, ":") == 0)
            return k;
    return -1;
}

/* The line a branch's target names: `@L` (its `@L:` line) or `+`, `++`...
 * (the next line made of those pluses alone, after line i); -1 if none. */
static int
nz_branch_target(char **ln, int nl, int i, const char *o)
{
    size_t tl;
    int k;

    if (!o)
        return -1;
    if (o[0] == '@')
        return pp_jmp_target(ln, nl, o);
    tl = strspn(o, "+");
    if (tl == 0 || o[tl] != 0)
        return -1;
    for (k = i + 1; k < nl; k++)
        if (ln[k] && strspn(ln[k], "+") == tl && ln[k][tl] == 0)
            return k;
    return -1;
}

/* The walk of pp_nz_dead_after from line j0 on. needz: Z must be shown
 * dead too (else N alone). With `follow` (lot A (iii)): an unconditional
 * `jmp` is walked on at its target, an anonymous label line like a block
 * label, a `sep` / `rep` without the N ($80) and Z ($02) bits passes, a
 * `bit #imm` sets Z (N stays the load's: the walk goes on for N alone),
 * and once Z is no longer asked, a conditional branch that does not read N
 * (beq bne bcc bcs bvc bvs) asks N dead at its target too (*depth* 2 at
 * most), then goes on along the fall. A jmp leaves this line for L alone,
 * and the others that join at L bring their own flags, as at a block
 * label. A `bvs` of a jump table's dispatch is never reached: the `tax`
 * before it sets N and Z and ends the walk. */
static int
nz_walk(char **ln, int nl, int j0, int needz, int follow, int depth)
{
    static const char *pass[] = { "sta", "stz", "stx", "sty", "clc", "sec",
        "pha", "phx", "phy", "nop", 0 };
    static const char *condbr[] = { "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs", 0 };
    static const char *setnz[] = { "lda", "ldx", "ldy", "and", "ora", "eor",
        "adc", "sbc", "cmp", "cpx", "cpy", "inx", "iny", "dex", "dey",
        "tax", "tay", "txa", "tya", "tyx", "txy", "pla", "plx", "ply", 0 };
    int j, n, q;

    for (j = j0, n = 0; j < nl && n < 8; j = pp_next(ln, nl, j), n++) {
        const char *lj = ln[j];
        if (!lj)
            continue;
        if (lj[0] == '@' && lj[strlen(lj) - 1] == ':')
            continue;                   /* a block label: the fall-through goes on */
        if (follow && lj[0] == '+' && lj[strspn(lj, "+")] == 0)
            continue;                   /* (iii) an anonymous label, the same */
        if (lj[0] != '\t')
            return 0;                   /* an anonymous label, or a line not known */
        for (q = 0; setnz[q]; q++)
            if (pp_is(lj, setnz[q]))
                return 1;
        if (strcmp(lj, "\tinc a") == 0 || strcmp(lj, "\tdec a") == 0
            || strcmp(lj, "\tasl a") == 0 || strcmp(lj, "\tlsr a") == 0
            || strcmp(lj, "\trol a") == 0 || strcmp(lj, "\tror a") == 0)
            return 1;
        if (follow) {
            const char *o = pp_operand(lj);
            if (pp_is(lj, "jmp") && o && o[0] == '@') {
                int k = pp_jmp_target(ln, nl, o);
                if (k < 0)
                    return 0;
                j = k;                  /* the walk goes on after L */
                continue;
            }
            if ((pp_is(lj, "sep") || pp_is(lj, "rep")) && o && strncmp(o, "#$", 2) == 0
                && (strtol(o + 2, 0, 16) & 0x82) == 0)
                continue;
            if (pp_is(lj, "bit") && o && o[0] == '#') {
                needz = 0;              /* Z is bit's now; N is still the load's */
                continue;
            }
            for (q = 0; condbr[q]; q++)
                if (pp_is(lj, condbr[q]))
                    break;
            if (condbr[q] && lota_fault("iii"))
                continue;               /* the provoked fault: a branch read as flag-blind */
            if (condbr[q] && !needz && !pp_is(lj, "bmi") && !pp_is(lj, "bpl")) {
                int k = nz_branch_target(ln, nl, j, o);
                if (k < 0 || depth >= 2 || !nz_walk(ln, nl, k, 0, follow, depth + 1))
                    return 0;
                continue;               /* the target is settled: the fall goes on */
            }
        }
        for (q = 0; pass[q]; q++)
            if (pp_is(lj, pass[q]))
                break;
        if (!pass[q])
            return 0;
    }
    return 0;
}

static int
pp_nz_dead_after_m(char **ln, int nl, int i, int follow)
{
    return nz_walk(ln, nl, pp_next(ln, nl, i), 1, follow, 0);
}

static int
pp_nz_dead_after(char **ln, int nl, int i)
{
    return pp_nz_dead_after_m(ln, nl, i, lota_on_iii());
}

/* Is the accumulator 16 bits wide at line t? The nearest `rep` / `sep` of
 * the accumulator before it says, or a block label (the emitter enters
 * every block with a 16-bit accumulator), or the function's entry. */
static int
pp_a16_at(char **ln, int t)
{
    int q;

    for (q = t - 1; q >= 0; q--) {
        if (!ln[q])
            continue;
        if (ln[q][0] == '@')
            return 1;
        if ((strncmp(ln[q], "\tsep #$", 7) == 0 || strncmp(ln[q], "\trep #$", 7) == 0)
            && (strtol(ln[q] + 7, 0, 16) & 0x20))
            return ln[q][1] == 'r';
    }
    return 1;
}

/* A6a R2: `lda P / clc / adc.b S` (or `lda P / and|ora|eor.b S`), S the
 * counter: the operation is commutative, so the loop rule writes it
 * `t[xy]a / clc / adc P` — A, N, Z, C and V come out the same. Returns
 * the line of `lda P` (> b), or -1. P must not name S. */
static int
pp_alu_of_slot(char **ln, int b, int t, const char *s)
{
    const char *l = ln[t], *p;
    int q;

    if (getenv("QBE_NO_PEEP_LOOPY"))
        return -1;                      /* part of the same rule, off with it */
    if (!(pp_is(l, "adc") || pp_is(l, "and") || pp_is(l, "ora") || pp_is(l, "eor"))
        || strncmp(l + 4, ".b ", 3) != 0 || strcmp(pp_operand(l), s) != 0)
        return -1;
    for (q = t - 1; q > b && !ln[q]; q--)
        ;
    if (q <= b)
        return -1;
    if (pp_is(l, "adc")) {
        if (strcmp(ln[q], "\tclc") != 0)
            return -1;
        for (q--; q > b && !ln[q]; q--)
            ;
        if (q <= b)
            return -1;
    }
    if (!pp_is(ln[q], "lda"))
        return -1;
    p = pp_operand(ln[q]);
    if (!p || !*p)
        return -1;
    if (strstr(p, "tcc__lf")) {
        /* another plain slot: not S, not its high byte */
        char s1[64];
        snprintf(s1, sizeof s1, "tcc__lf+%d", atoi(s + 8) + 1);
        if (!pp_slot(p) || strcmp(p, s) == 0 || strcmp(p, s1) == 0)
            return -1;
    }
    return q;
}

static int
peephole_loop_x(char **ln, int nl)
{
    int i, j, k, e, b, t, c, found = 0, bodytop, reads, stepend, cmpline, ldaline;
    int conv_b[64], conv_e[64], conv_r[64], nconv, pass;
    const char *why;
#define WHY(r) do { if (why) fprintf(stderr, "loopx: %s: %s\n", s, r); } while (0)
    const char *op, *s, *lbl;
    char s1[64], bound[48], step[48];
    size_t tl;

    if (getenv("QBE_NO_PEEP_LOOPX"))
        return 0;
    why = getenv("QBE_PEEP_LOOPX_WHY");
    if (getenv("QBE_PEEP_LOOPX_TRACE"))
        for (i = 0; i < nl; i++)
            if (ln[i])
                fprintf(stderr, "%4d|%s\n", i, ln[i]);
    nconv = 0;
    /* from the end: an inner loop's header comes after its outer's, so the
     * inner is read first and the outer then sees its inx / cpx */
    for (i = nl - 4; i >= 0; i--) {
        /* the header test: lda.b S / cmp.w #N / (bcs @join | bcc + / jmp @join / +) / @body: */
        if (!ln[i] || !pp_is(ln[i], "lda") || ln[i][4] != '.' || ln[i][5] != 'b')
            continue;
        s = pp_operand(ln[i]);
        if (strncmp(s, "tcc__lf+", 8) != 0 || !pp_slot(s) || strlen(s) > 40)
            continue;
        j = pp_next(ln, nl, i);
        if (j >= nl || strncmp(ln[j], "\tcmp.w #", 8) != 0)
            continue;
        strcpy(bound, pp_operand(ln[j]));
        if (why) fprintf(stderr, "loopx: %s: candidate (bound %s)\n", s, bound);
        k = pp_next(ln, nl, j);
        if (k >= nl)
            continue;
        if (pp_is(ln[k], "bcs") && pp_operand(ln[k])[0] == '@')
            b = pp_next(ln, nl, k);
        else if (strcmp(ln[k], "\tbcc +") == 0) {
            int k2 = pp_next(ln, nl, k), k3;
            if (k2 >= nl || !pp_is(ln[k2], "jmp") || pp_operand(ln[k2])[0] != '@') {
                WHY("entry triple without jmp");
                continue;
            }
            k3 = pp_next(ln, nl, k2);
            if (k3 >= nl || strcmp(ln[k3], "+") != 0) {
                WHY("entry triple without +");
                continue;
            }
            b = pp_next(ln, nl, k3);
        } else {
            if (why) fprintf(stderr, "loopx: %s: entry branch is not bcs: %s\n", s, ln[k]);
            continue;
        }
        if (b >= nl || ln[b][0] != '@') {
            WHY("no body label after the test");
            continue;
        }
        lbl = ln[b];
        tl = strlen(lbl);
        if (tl < 2 || lbl[tl - 1] != ':' || tl > 60)
            continue;
        snprintf(s1, sizeof s1, "tcc__lf+%d", atoi(s + 8) + 1);

        /* the backward branch: bcc @body, or bcs + / jmp @body / + */
        e = -1;
        for (t = b + 1; t < nl; t++) {
            if (!ln[t] || !(pp_is(ln[t], "bcc") || pp_is(ln[t], "jmp")))
                continue;
            op = pp_operand(ln[t]);
            if (strlen(op) == tl - 1 && strncmp(op, lbl, tl - 1) == 0) {
                e = t;
                break;
            }
        }
        if (e < 0) {
            WHY("no backward branch");
            continue;
        }
        {
            int p1 = e;
            if (pp_is(ln[e], "jmp")) {
                int e2 = pp_next(ln, nl, e);
                for (p1 = e - 1; p1 > b && !ln[p1]; p1--) ;
                if (p1 <= b || strcmp(ln[p1], "\tbcs +") != 0
                    || e2 >= nl || strcmp(ln[e2], "+") != 0)
                    continue;
                e = e2;
            }
            /* the test at the bottom: [lda.b S] / cmp.w #N */
            for (cmpline = p1 - 1; cmpline > b && !ln[cmpline]; cmpline--) ;
            if (cmpline <= b || strncmp(ln[cmpline], "\tcmp.w #", 8) != 0
                || strcmp(pp_operand(ln[cmpline]), bound) != 0)
                continue;
            for (ldaline = cmpline - 1; ldaline > b && !ln[ldaline]; ldaline--) ;
            if (ldaline <= b)
                continue;
        }
        bodytop = pp_next(ln, nl, b);
        /* the step: lda.b S / clc / adc.w #c / sta.b S, or lda.b S / inc a /
         * sta.b S — right before the compare (the reload folded) or anywhere
         * in the region once, the compare then reloading S */
        reads = stepend = -1;
        c = 0;
        {
            int q, last = ldaline;
            if (pp_is(ln[ldaline], "lda") && strncmp(ln[ldaline], "\tlda.b ", 7) == 0
                && strcmp(pp_operand(ln[ldaline]), s) == 0) {
                for (last = ldaline - 1; last > b && !ln[last]; last--) ;
            } else
                ldaline = -1;           /* merged: the sta feeds the cmp */
            /* find the step ending at or before `last` */
            for (q = last; q > b && reads < 0; q--) {
                int p4, p5, p6;
                if (!ln[q] || !(strncmp(ln[q], "\tsta.b ", 7) == 0
                                && strcmp(pp_operand(ln[q]), s) == 0))
                    continue;
                for (p4 = q - 1; p4 > b && !ln[p4]; p4--) ;
                if (p4 <= b)
                    break;
                if (strcmp(ln[p4], "\tinc a") == 0) {
                    for (p5 = p4 - 1; p5 > b && !ln[p5]; p5--) ;
                    if (p5 > b && strncmp(ln[p5], "\tlda.b ", 7) == 0
                        && strcmp(pp_operand(ln[p5]), s) == 0) {
                        c = 1;
                        reads = p5;
                        stepend = q;
                    }
                } else if (strncmp(ln[p4], "\tadc.w #", 8) == 0) {
                    for (p5 = p4 - 1; p5 > b && !ln[p5]; p5--) ;
                    for (p6 = p5 - 1; p6 > b && !ln[p6]; p6--) ;
                    if (p5 > b && strcmp(ln[p5], "\tclc") == 0 && p6 > b
                        && strncmp(ln[p6], "\tlda.b ", 7) == 0
                        && strcmp(pp_operand(ln[p6]), s) == 0) {
                        c = atoi(ln[p4] + 8);
                        reads = p6;
                        stepend = q;
                    }
                }
                break;                  /* the last store to S decides */
            }
            if (reads < 0 || c <= 0 || c > 0x7FFF) {
                WHY("no step");
                continue;
            }
            if (ldaline < 0 && stepend != last) {
                WHY("merged form, step elsewhere");
                continue;
            }
        }
        if (bodytop > reads) {
            WHY("empty region");
            continue;
        }

        if (nconv >= 64)
            continue;

        /* the counter dies with the loop: S is not live at any exit — the
         * fall-through after the bottom branch, and every branch or jump
         * from the region to a line outside it */
        {
            int bad = 0, live;
            live = pp_slot_live_at(ln, nl, s, s1, pp_next(ln, nl, e));
            if (live != 0)
                bad = 1;
            for (t = bodytop; t < e && !bad; t = pp_next(ln, nl, t)) {
                const char *l = ln[t];
                size_t ol;
                if (l[0] != '\t' || !(pp_barrier(l)))
                    continue;
                op = pp_operand(l);
                if (!op || op[0] != '@')
                    continue;
                ol = strlen(op);
                for (k = 0; k < nl; k++)
                    if (ln[k] && strncmp(ln[k], op, ol) == 0 && strcmp(ln[k] + ol, ":") == 0)
                        break;
                if (k >= nl || (k >= b && k <= e))
                    continue;
                if (pp_slot_live_at(ln, nl, s, s1, k) != 0)
                    bad = 1;
            }
            if (bad) {
                WHY("counter live at an exit");
                continue;
            }
        }

        /* the region's lines: the index register, S, calls, labels, the
         * first touch of A. X first; when the region writes X (a table
         * lookup through `tax`, a second index), Y (A6a R2): the same
         * rewrite with ldy / cpy / tya / iny, provided nothing in the region
         * writes Y but the counter's own reads — `ldy.b S` and the `tay` of
         * `lda.b S / tay`, which go: Y is S already. `ldx.b S` becomes
         * `tyx` there. */
        for (pass = 0; pass < 2; pass++) {
            int bad = 0, top_ldx = 0, top_lda_tax = 0, a_seen = 0, nsta = 0, after_step = 0;
            int yreg = pass == 1;
            if (yreg && getenv("QBE_NO_PEEP_LOOPY"))
                break;
            /* G1 probe: a register the X/Y colour holds values in is not
             * free at the loop's edges */
            if (xy_region_busy(ln, i, e, yreg ? 2 : 1)) {
                WHY(yreg ? "a coloured value lives in Y here" : "a coloured value lives in X here");
                continue;
            }
            for (t = 0; t < nconv; t++)
                if (conv_r[t] == yreg && !(e < conv_b[t] || conv_e[t] < b))
                    bad = 1;
            if (bad) {
                WHY(yreg ? "overlaps a loop converted to Y" : "overlaps a loop converted to X");
                continue;
            }
            t = bodytop;
            if (!yreg && strncmp(ln[t], "\tldx.b ", 7) == 0 && strcmp(pp_operand(ln[t]), s) == 0)
                top_ldx = 1;
            else if (!yreg && strncmp(ln[t], "\tlda.b ", 7) == 0 && strcmp(pp_operand(ln[t]), s) == 0) {
                int t2 = pp_next(ln, nl, t);
                if (t2 < reads && strcmp(ln[t2], "\ttax") == 0)
                    top_lda_tax = 1;
            }
            for (t = bodytop; t < cmpline && !bad; t = pp_next(ln, nl, t)) {
                const char *l = ln[t];
                if (t == ldaline)
                    continue;           /* the reload the compare reads */
                if (l[0] == '@') {
                    size_t ll = strlen(l) - 1;
                    int r;
                    for (r = 0; r < nl && !bad; r++) {
                        if (!ln[r] || r == t || ln[r][0] != '\t')
                            continue;
                        op = pp_operand(ln[r]);
                        if (op && strlen(op) == ll && strncmp(op, l, ll) == 0
                            && (r < b || r > e)) {
                            if (why) fprintf(stderr, "loopx: %s: label %s entered from outside: %s\n", s, l, ln[r]);
                            bad = 1;
                        }
                    }
                    continue;
                }
                if (l[0] == '+' && l[1] == 0)
                    continue;
                if (l[0] != '\t') {
                    if (why) fprintf(stderr, "loopx: %s: odd line: %s\n", s, l);
                    bad = 1;
                    continue;
                }
                if (top_ldx && t == bodytop)
                    continue;
                if (top_lda_tax && (t == bodytop || t == pp_next(ln, nl, bodytop)))
                    continue;
                if (t >= reads && t <= stepend) {
                    /* the step itself: lda S / [clc / adc #c | inc a] / sta S */
                    if (strncmp(l, "\tsta.b ", 7) == 0)
                        nsta++;
                    if (t == stepend)
                        after_step = 1; /* A is the new counter from here */
                    if (!a_seen) {
                        if (t == reads)
                            a_seen = 1; /* lda S writes A */
                    }
                    continue;
                }
                op = pp_operand(l);
                if (strcmp(l, yreg ? "\ttay" : "\ttax") == 0) {
                    /* the counter's register written: only right after
                     * `lda.b S` (it holds S already; the pair goes) */
                    int p = t - 1;
                    while (p > b && !ln[p])
                        p--;
                    if (!(strncmp(ln[p], "\tlda.b ", 7) == 0 && strcmp(pp_operand(ln[p]), s) == 0)
                        || !pp_a16_at(ln, p)) {
                        /* with an 8-bit accumulator the transfer copies the
                         * hidden byte too: not S */
                        if (why) fprintf(stderr, "loopx: %s: region writes the counter's register: %s\n", s, l);
                        bad = 1;
                    }
                    continue;           /* a transfer leaves A alone */
                }
                if ((strncmp(l, "\tldy.b ", 7) == 0 || strncmp(l, "\tldx.b ", 7) == 0)
                    && strcmp(op, s) == 0) {
                    /* ld<counter's register> S goes (its flags must be dead:
                     * refuse otherwise); ld<the other> S becomes a transfer */
                    if (l[3] == (yreg ? 'y' : 'x')
                        && !pp_nz_dead_after(ln, nl, t)) {
                        if (why) fprintf(stderr, "loopx: %s: flags of the reload read: %s\n", s, l);
                        bad = 1;
                    }
                    continue;
                }
                if ((!yreg && (pp_writes_x(l) || pp_is(l, "phx")))
                    || (yreg && (pp_is(l, "ldy") || pp_is(l, "tay") || pp_is(l, "txy")
                                 || pp_is(l, "ply") || pp_is(l, "iny") || pp_is(l, "dey")
                                 || pp_is(l, "phy") || pp_is(l, "plp") || pp_is(l, "rti")
                                 || ((pp_is(l, "rep") || pp_is(l, "sep"))
                                     && (strtol(op + 2, 0, 16) & 0x10))))
                    || pp_is(l, "jsl") || pp_is(l, "jsr")
                    || pp_is(l, "mvn") || pp_is(l, "mvp") || pp_is(l, "jml")
                    || pp_is(l, "rtl") || pp_is(l, "rts")) {
                    if (why) fprintf(stderr, "loopx: %s: region writes %c or calls: %s\n", s, yreg ? 'Y' : 'X', l);
                    bad = 1;
                    continue;
                }
                /* After the step A holds the new counter, which `inx` does not
                 * give it: a line reading A before A is written again read
                 * the counter — `sta 2,s`, the stack home of a counter whose
                 * address is taken, stored A's old value (difftest_stmt seed
                 * 105, 2026-10-15). */
                if (after_step) {
                    if (pp_reads_a(l) || pp_barrier(l)) {
                        if (why) fprintf(stderr, "loopx: %s: A read as the new counter: %s\n", s, l);
                        bad = 1;
                        continue;
                    }
                    if (pp_writes_a(l))
                        after_step = 0;
                }
                if (pp_mentions_slot(op, s, s1) && pp_alu_of_slot(ln, b, t, s) > 0)
                    continue;           /* lda P / [clc] / op S -> t[xy]a / [clc] / op P */
                if (pp_mentions_slot(op, s, s1)) {
                    if (!(strncmp(l, "\tlda.b ", 7) == 0 && strcmp(op, s) == 0)) {
                        if (why) fprintf(stderr, "loopx: %s: S touched: %s\n", s, l);
                        bad = 1;
                    } else if (!a_seen)
                        a_seen = 1;     /* becomes txa: writes A */
                    continue;
                }
                if (!a_seen) {
                    if (pp_barrier(l)) {
                        if (!pp_is(l, "rep") && !pp_is(l, "sep")) {
                            if (why) fprintf(stderr, "loopx: %s: branch before A written: %s\n", s, l);
                            bad = 1;    /* a branch before A is written */
                        }
                    } else if (pp_writes_a(l) && !pp_reads_a(l))
                        a_seen = 1;
                    else if (pp_reads_a(l)) {
                        if (why) fprintf(stderr, "loopx: %s: A read as the counter: %s\n", s, l);
                        bad = 1;        /* A read as the counter: no longer true */
                    }
                }
            }
            if (bad || nsta != 1) {
                WHY(bad ? "region" : "stores to S");
                continue;
            }

            /* the rewrite */
            ln[i] = emalloc(strlen(s) + 8);
            sprintf((char *)ln[i], yreg ? "\tldy.b %s" : "\tldx.b %s", s);
            ln[j] = emalloc(strlen(bound) + 8);
            sprintf((char *)ln[j], yreg ? "\tcpy.w %s" : "\tcpx.w %s", bound);
            if (top_ldx)
                ln[bodytop] = 0;
            if (top_lda_tax) {
                ln[pp_next(ln, nl, bodytop)] = 0;
                ln[bodytop] = 0;
            }
            for (t = pp_next(ln, nl, b); t < cmpline; t = pp_next(ln, nl, t)) {
                int n2;
                if (!ln[t] || t == ldaline || (t >= reads && t <= stepend)
                    || ln[t][0] != '\t' || strcmp(pp_operand(ln[t]), s) != 0)
                    continue;
                if (strncmp(ln[t], "\tlda.b ", 7) == 0) {
                    const char *treg = yreg ? "\ttay" : "\ttax";    /* the counter's */
                    const char *toth = yreg ? "\ttax" : "\ttay";    /* the other's */
                    n2 = pp_next(ln, nl, t);
                    if (n2 < cmpline && strcmp(ln[n2], treg) == 0) {
                        /* lda S / t[ay|ax]: the register is S. The pair goes
                         * when A and the flags are dead after it; else the
                         * transfer to A alone (N/Z of the same value) */
                        if (pp_a_and_flags_dead_at(ln, nl, pp_next(ln, nl, n2)))
                            ln[t] = 0;
                        else
                            ln[t] = yreg ? "\ttya" : "\ttxa";
                        ln[n2] = 0;
                    } else if (n2 < cmpline && strcmp(ln[n2], toth) == 0
                               && pp_a16_at(ln, t) && pp_a_dead_after(ln, nl, n2)) {
                        ln[t] = yreg ? "\ttyx" : "\ttxy";   /* N/Z of the value, as tax / tay */
                        ln[n2] = 0;
                    } else
                        ln[t] = yreg ? "\ttya" : "\ttxa";
                } else if ((n2 = pp_alu_of_slot(ln, b, t, s)) > 0) {
                    char *nw = emalloc(strlen(ln[n2]) + 1);
                    memcpy(nw, ln[t], 4);           /* "\tadc" */
                    strcpy(nw + 4, ln[n2] + 4);     /* lda's width and operand */
                    ln[t] = nw;
                    ln[n2] = yreg ? "\ttya" : "\ttxa";
                } else if (strncmp(ln[t], yreg ? "\tldx.b " : "\tldy.b ", 7) == 0)
                    ln[t] = yreg ? "\ttyx" : "\ttxy";
                else if (strncmp(ln[t], yreg ? "\tldy.b " : "\tldx.b ", 7) == 0)
                    ln[t] = 0;
            }
            {
                int slots[8], ns = 0;
                for (t = reads; t <= stepend; t++)
                    if (ln[t])
                        slots[ns++] = t;
                for (t = 0; t < ns; t++)
                    ln[slots[t]] = 0;
                k = 0;
                if (c <= 2) {
                    for (t = 0; t < c; t++)
                        ln[slots[k++]] = yreg ? "\tiny" : "\tinx";
                } else {
                    ln[slots[k++]] = yreg ? "\ttya" : "\ttxa";
                    ln[slots[k++]] = "\tclc";
                    snprintf(step, sizeof step, "\tadc.w #%d", c);
                    ln[slots[k]] = emalloc(strlen(step) + 1);
                    strcpy((char *)ln[slots[k]], step);
                    k++;
                    ln[slots[k++]] = yreg ? "\ttay" : "\ttax";   /* the adc form has four lines */
                }
            }
            if (ldaline >= 0)
                ln[ldaline] = 0;
            ln[cmpline] = emalloc(strlen(bound) + 8);
            sprintf((char *)ln[cmpline], yreg ? "\tcpy.w %s" : "\tcpx.w %s", bound);
            conv_b[nconv] = i;          /* from the entry test to the bottom branch */
            conv_e[nconv] = e;
            conv_r[nconv] = yreg;
            nconv++;
            if (xy_nlr < XY_MAX) {      /* G1 probe: what the rule took, for the colour */
                xy_lr_off[xy_nlr] = atoi(s + 8);
                xy_lr_reg[xy_nlr++] = yreg ? 2 : 1;
            }
            found++;

            /* The body's one `lda #imm`, when it is the body's first line
             * and nothing else in the region writes A or changes its width,
             * is loop-invariant: it moves before the body label, into the
             * line the top `ldx S` left (the label moves down). farClear:
             * lda #0 out of the loop, 18 CPU cycles a word to 15. */
            if (top_ldx) {
                int first = pp_next(ln, nl, b), nwa = 0, ok = 1, t2;
                if (first < cmpline && pp_is(ln[first], "lda")
                    && pp_operand(ln[first])[0] == '#') {
                    for (t2 = first; t2 < cmpline; t2 = pp_next(ln, nl, t2)) {
                        if (ln[t2][0] != '\t')
                            continue;
                        if (pp_is(ln[t2], "rep") || pp_is(ln[t2], "sep"))
                            ok = 0;
                        if (pp_writes_a(ln[t2]))
                            nwa++;
                    }
                    if (ok && nwa == 1) {
                        /* bodytop is the freed line, b the label */
                        ln[bodytop] = ln[b];
                        ln[b] = ln[first];
                        ln[first] = 0;
                    }
                }
            }
            break;
        }
    }
    return found;
}

/* What X is known to hold, across the blocks of a function (2026-10-13).
 *
 * The emitter's X cache and the rules above know X inside a straight line of
 * code; at a label they forget. A function that indexes parallel arrays by
 * one value — a channel, a player — then reloads it at the top of every
 * block: `lda 2,s / tax`, seven cycles, where X has held that slot since the
 * function's first lines (a sequencer's step did it in nearly every block).
 *
 * A forward analysis over the function's text. The state at a line is two
 * slots, or none: the frame slot A equals and the frame slot X equals (a
 * slot is `N,s` or `tcc__lf+N`, 16 bits). At a label the state is what
 * every way in agrees on. Then:
 *
 *   tax      with X already equal to the slot A was loaded from: goes; and
 *            the `lda S` before it too when the next line loads A again
 *   ldx S    with X already equal to S: goes (unless a branch reads its flags)
 *
 * What changes X is a closed set of the instruction set (ldx, tax, tsx, tyx,
 * plx, inx, dex, mvn, mvp, a call, plp, rep / sep of the index width); what
 * changes A is everything outside a list of instructions known not to. A
 * slot's value changes when it or a byte of it is written, when the stack
 * pointer moves (a stack slot's name then means another byte), when a call
 * is made, and — for a stack slot — when something is written through a
 * pointer (`[..]`, `(..)`, `$0000,x`): a local whose address was taken lives
 * on the stack. A store indexed from a named symbol (`sym,x`) writes a
 * global and leaves the frame alone.
 *
 * QBE_NO_PEEP_XFLOW=1 turns it off. */

#define XF_TOP  (-2)
#define XF_NONE (-1)

/* The slot an operand names: kind 's' (stack) or 'd' (direct page) and its
 * offset; 0 when the operand is not a frame slot. */
static int
xf_slot(const char *op, int *off)
{
    if (!op || !pp_slot(op))
        return 0;
    if (strncmp(op, "tcc__lf+", 8) == 0) {
        *off = atoi(op + 8);
        return 'd';
    }
    *off = atoi(op);
    return 's';
}

/* lot A (ii): a `sep` / `rep` of the widths alone writes no bit of A */
static int
xf_width_only(const char *op)
{
    return op && (strcmp(op, "#$20") == 0 || strcmp(op, "#$10") == 0 || strcmp(op, "#$30") == 0);
}

static int
xf_meet(int a, int b)
{
    if (a == XF_TOP)
        return b;
    if (b == XF_TOP)
        return a;
    return a == b ? a : XF_NONE;
}

/* the A half's rule: `lda S` goes when A equals S on every way in (the state
 * `ina`), the accumulator is 16 bits and N and Z of the load are dead */
static int
xf_lda_goes(char **ln, int nl, int i, const int *ina, const int *a8v, const int *kind,
            const int *offv, int stages_r9, int follow)
{
    int sk, so;

    return ln[i] && ln[i][0] == '\t' && pp_is(ln[i], "lda") && ina[i] >= 0 && !a8v[i]
        && (sk = xf_slot(pp_operand(ln[i]), &so)) != 0
        && kind[ina[i]] == sk && offv[ina[i]] == so
        && !getenv("QBE_NO_PEEP_AFLOW") && pp_nz_dead_after_m(ln, nl, i, follow)
        && !(stages_r9 && i > 0 && pp_label_before(ln, i));
}

static int
peephole_xflow(char **ln, int nl)
{
    static const char *keeps_a[] = { "sta", "stz", "stx", "sty", "cmp", "cpx", "cpy",
        "bit", "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs", "bra", "brl",
        "jmp", "tax", "tay", "pha", "php", "phx", "phy", "phb", "phd", "phk", "plx",
        "ply", "plb", "pld", "pea", "pei", "per", "clc", "sec", "cld", "sed", "cli",
        "sei", "clv", "nop", "inx", "iny", "dex", "dey", "ldx", "ldy", "tas", "tcs",
        "txs", "txy", "tyx", "tsb", "trb", "wai", 0 };
    static const char *writes_x[] = { "ldx", "tax", "tsx", "tyx", "plx", "inx", "dex",
        "mvn", "mvp", "jsl", "jsr", "plp", "rti", "brk", "cop", 0 };
    static const char *cond[] = { "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs", 0 };
    int *tgt, *fall, *ina, *inx, *a8v, *kind, *offv, *ina2 = 0, *inx2 = 0;
    int i, k, changed, removed = 0, a8, nslot = 0, cap = 0, npass, pass;
    const char *l, *op;
    size_t plus;

    if (getenv("QBE_NO_PEEP_XFLOW") || nl == 0)
        return 0;
    tgt = emalloc(5 * nl * sizeof *tgt);
    fall = tgt + nl;
    ina = fall + nl;
    inx = ina + nl;
    a8v = inx + nl;
    kind = 0;
    offv = 0;

    /* successors and the accumulator's width, as peephole_flow reads them */
    a8 = 0;
    for (i = 0; i < nl; i++) {
        tgt[i] = -1;
        fall[i] = 1;
        ina[i] = inx[i] = XF_TOP;
        a8v[i] = a8;
        if (!ln[i])
            continue;
        l = ln[i];
        if (l[0] == '-')
            goto leave;
        plus = strspn(l, "+");
        if (plus) {
            if (l[plus] == 0)
                continue;
            /* an instruction on a `+` line (`+<tab>lda.w #1`, a 0 / 1
             * made by a compare): lot A (iv) reads it as the label and
             * the instruction it is; the line itself is never removed
             * (the removals below take tab lines only) */
            if (l[plus] != '\t' || !lota_on_iv()) {
                if (l[plus] == '\t' && lota_count())
                    fprintf(stderr, "lotA iv %s\n", eq_swap_fn ? eq_swap_fn->name : "?");
                goto leave;
            }
            l += plus;
        }
        if (l[0] != '\t')
            continue;
        if (strncmp(l, "\tsep #$20", 9) == 0 || strncmp(l, "\tsep #$30", 9) == 0)
            a8 = 1;
        else if (strncmp(l, "\trep #$20", 9) == 0 || strncmp(l, "\trep #$30", 9) == 0)
            a8 = 0;
        op = pp_operand(l);
        if (pp_is(l, "rtl") || pp_is(l, "rts") || pp_is(l, "rti")) {
            fall[i] = 0;
            continue;
        }
        k = 0;
        for (changed = 0; cond[changed]; changed++)
            if (pp_is(l, cond[changed]))
                k = 1;
        if (pp_is(l, "jmp") || pp_is(l, "bra") || pp_is(l, "brl")) {
            k = 1;
            fall[i] = 0;
        } else if (pp_is(l, "jml"))
            goto leave;
        if (k) {
            if (op[0] == '@') {
                size_t tl = strlen(op);
                for (k = 0; k < nl; k++)
                    if (ln[k] && strncmp(ln[k], op, tl) == 0 && strcmp(ln[k] + tl, ":") == 0)
                        break;
            } else if (op[0] == '+' && strspn(op, "+") == strlen(op)) {
                size_t tl = strlen(op);
                for (k = i + 1; k < nl; k++)
                    if (ln[k] && strspn(ln[k], "+") == tl
                        && (ln[k][tl] == 0
                            || (ln[k][tl] == '\t' && lota_on_iv() && !lota_fault("iv"))))
                        break;
            } else
                goto leave;
            if (k >= nl)
                goto leave;
            tgt[i] = k;
        }
    }

    /* the slots, numbered: kind[] and offv[] by id */
    cap = 16;
    kind = emalloc(cap * sizeof *kind);
    offv = emalloc(cap * sizeof *offv);

    /* lot A (ii): the analysis is run with the widths kept (keepw) when
     * the rule is on; under QBE_LOTA_COUNT it runs twice, without (what
     * the removals below use) and with (ina2 / inx2, what they count) */
    npass = lota_count() ? 2 : 1;
    if (npass == 2) {
        ina2 = emalloc(2 * nl * sizeof *ina2);
        inx2 = ina2 + nl;
        for (i = 0; i < nl; i++)
            ina2[i] = inx2[i] = XF_TOP;
    }
    for (pass = 0; pass < npass; pass++) {
        int *ia = pass ? ina2 : ina, *ix = pass ? inx2 : inx;
        int keepw = pass ? 1 : lota_on_ii();
        ia[0] = ix[0] = XF_NONE;          /* nothing is known at the entry */
        do {
            changed = 0;
            for (i = 0; i < nl; i++) {
                int a = ia[i], x = ix[i], sk, so, id, w;

                if (a == XF_TOP && x == XF_TOP)
                    continue;               /* not reached yet */
                l = ln[i];
                if (l && l[0] == '+')
                    l += strspn(l, "+");    /* (iv): only reached when the rule is on */
                if (l && l[0] == '\t') {
                    op = pp_operand(l);
                    sk = xf_slot(op, &so);
                    id = XF_NONE;
                    if (sk) {
                        for (id = 0; id < nslot; id++)
                            if (kind[id] == sk && offv[id] == so)
                                break;
                        if (id == nslot) {
                            if (nslot == cap) {
                                int *nk = emalloc(2 * cap * sizeof *nk), *no = emalloc(2 * cap * sizeof *no);
                                memcpy(nk, kind, cap * sizeof *nk);
                                memcpy(no, offv, cap * sizeof *no);
                                free(kind);
                                free(offv);
                                kind = nk;
                                offv = no;
                                cap *= 2;
                            }
                            kind[nslot] = sk;
                            offv[nslot] = so;
                            nslot++;
                        }
                    }

                    /* 1. what the line does to the slots' values */
                    if (pp_is(l, "jsl") || pp_is(l, "jsr") || pp_is(l, "mvn") || pp_is(l, "mvp")
                        || pp_is(l, "tcd") || pp_is(l, "pld")) {
                        /* a call; a block move (it writes memory, the frame
                         * included); the direct page moved (A6a R3: the A half
                         * of this analysis now removes loads) */
                        a = x = XF_NONE;
                    } else {
                        w = pp_writes_mem(l) || pp_is(l, "stx") || pp_is(l, "sty");
                        if (w && strcmp(op, "a") == 0)
                            w = 0;          /* asl a, inc a...: the accumulator */
                        if (w && sk) {
                            /* a byte of a slot written: that slot and its neighbours */
                            if (a >= 0 && kind[a] == sk && abs(offv[a] - so) <= 1)
                                a = XF_NONE;
                            if (x >= 0 && kind[x] == sk && abs(offv[x] - so) <= 1)
                                x = XF_NONE;
                        } else if (w && (strchr(op, '[') || strchr(op, '(') || op[0] == '$')) {
                            /* through a pointer: any stack slot may be the target */
                            if (a >= 0 && kind[a] == 's')
                                a = XF_NONE;
                            if (x >= 0 && kind[x] == 's')
                                x = XF_NONE;
                        }
                        if (pp_moves_sp(l) || pp_is(l, "tas") || pp_is(l, "tcs") || pp_is(l, "txs")) {
                            if (a >= 0 && kind[a] == 's')
                                a = XF_NONE;
                            if (x >= 0 && kind[x] == 's')
                                x = XF_NONE;
                        }
                    }

                    /* 2. what it does to X */
                    if (strcmp(l, "\ttax") == 0)
                        x = a;
                    else if (pp_is(l, "ldx") && sk)
                        x = id;
                    else if (pp_is(l, "rep") || pp_is(l, "sep")) {
                        if (strstr(op, "$10") || strstr(op, "$30"))
                            x = XF_NONE;
                    } else
                        for (k = 0; writes_x[k]; k++)
                            if (pp_is(l, writes_x[k]))
                                x = XF_NONE;

                    /* 3. what it does to A */
                    if (pp_is(l, "rep") || pp_is(l, "sep")) {
                        if (!(keepw && xf_width_only(op)))
                            a = XF_NONE;
                    } else if (pp_is(l, "lda"))
                        a = (sk && !a8v[i]) ? id
                        : (keepw && a8v[i] && lota_fault("ii")) ? a : XF_NONE;
                    else if (pp_is(l, "sta") && sk && !a8v[i])
                        a = id;             /* A was just stored there */
                    else if (strcmp(op, "a") == 0)
                        a = XF_NONE;
                    else {
                        for (k = 0; keeps_a[k]; k++)
                            if (pp_is(l, keeps_a[k]))
                                break;
                        if (!keeps_a[k] && !(pp_is(l, "inc") || pp_is(l, "dec") || pp_is(l, "asl")
                                             || pp_is(l, "lsr") || pp_is(l, "rol") || pp_is(l, "ror")))
                            a = XF_NONE;
                    }
                }
                /* the ways out */
                if (fall[i] && i + 1 < nl) {
                    int na = xf_meet(ia[i + 1], a), nx = xf_meet(ix[i + 1], x);
                    if (na != ia[i + 1] || nx != ix[i + 1]) {
                        ia[i + 1] = na;
                        ix[i + 1] = nx;
                        changed = 1;
                    }
                }
                if (tgt[i] >= 0) {
                    int na = xf_meet(ia[tgt[i]], a), nx = xf_meet(ix[tgt[i]], x);
                    if (na != ia[tgt[i]] || nx != ix[tgt[i]]) {
                        ia[tgt[i]] = na;
                        ix[tgt[i]] = nx;
                        changed = 1;
                    }
                }
            }
        } while (changed);
    }

    /* A function that stages a far pointer in tcc__r9: peephole_r9_loop,
     * later, takes the staging out of a loop only when the loop's first
     * line writes A without reading it, so the load that opens a block
     * stays there (A6a R3: removing it cost the r9 rule a loop, 16
     * cycles a turn for 4) */
    int stages_r9 = 0;
    for (k = 0; k < nl; k++)
        if (ln[k] && strcmp(ln[k], "\tsta.b tcc__r9") == 0)
            stages_r9 = 1;

    /* the redundant loads */
    for (i = 0; i < nl; i++) {
        int j, p, sk, so;

        /* A6a R3: `lda S` with A already equal to S on every way in goes,
         * unless N and Z of that load are read before something sets them
         * again (pp_nz_dead_after): they are all the load changes. The
         * fill's loop body `lda S / sta.l buf,x / inx / inx / cpx / bcc`,
         * entered with A = S from the store before the test and from its
         * own back edge, loses its load. 16-bit A only. */
        if (xf_lda_goes(ln, nl, i, ina, a8v, kind, offv, stages_r9, lota_on_iii())) {
            ln[i] = 0;
            removed++;
            continue;
        }
        if (ina2 && xf_lda_goes(ln, nl, i, ina2, a8v, kind, offv, stages_r9, 1)) {
            /* QBE_LOTA_COUNT: taken by (ii) alone, (iii) alone, or both */
            const char *nm = eq_swap_fn ? eq_swap_fn->name : "?";
            if (xf_lda_goes(ln, nl, i, ina2, a8v, kind, offv, stages_r9, 0))
                fprintf(stderr, "lotA ii %s\n", nm);
            else if (xf_lda_goes(ln, nl, i, ina, a8v, kind, offv, stages_r9, 1))
                fprintf(stderr, "lotA iii %s\n", nm);
            else
                fprintf(stderr, "lotA ii+iii %s\n", nm);
        }
        if (!ln[i] || ln[i][0] != '\t' || inx[i] < 0)
            continue;
        if (strcmp(ln[i], "\ttax") == 0 && ina[i] == inx[i]) {
            ln[i] = 0;
            removed++;
            /* the load that fed it, when the next line loads A again */
            for (p = i - 1; p >= 0 && !ln[p]; p--)
                ;
            j = pp_next(ln, nl, i);
            if (p >= 0 && pp_is(ln[p], "lda") && xf_slot(pp_operand(ln[p]), &so)
                && j < nl && pp_is(ln[j], "lda")) {
                ln[p] = 0;
                removed++;
            }
            continue;
        }
        if (pp_is(ln[i], "ldx") && (sk = xf_slot(pp_operand(ln[i]), &so)) != 0
            && kind[inx[i]] == sk && offv[inx[i]] == so) {
            j = pp_next(ln, nl, i);
            if (j < nl && ln[j][0] == '\t' && !pp_barrier(ln[j]) && !pp_is(ln[j], "php")) {
                ln[i] = 0;
                removed++;
            }
        }
    }
leave:
    free(tgt);
    free(kind);
    free(offv);
    free(ina2);
    return removed;
}

/* Helpers of peephole_fuse_indexed when the index registers are loaded
 * between the indexed load and the operation (2026-10-15). */

static const char *fx_writes_x[] = { "ldx", "tax", "tsx", "tyx", "plx", "inx", "dex",
    "mvn", "mvp", "jsl", "jsr", "jml", "jmp", "plp", "rti", "brk", "cop", "rep", "sep", 0 };

static int
fx_in(const char *l, const char **set)
{
    int k;

    for (k = 0; set[k]; k++)
        if (pp_is(l, set[k]))
            return 1;
    return 0;
}

/* The line of the ldx that gave X its value at line i — from an immediate
 * or a frame slot, in the same straight line of code — or -1. */
static int
fuse_x_source(char **ln, int i)
{
    const char *s;
    int k, seen = 0;

    for (k = i - 1; k >= 0 && seen < 64; k--) {
        if (!ln[k])
            continue;
        seen++;
        if (ln[k][0] != '\t')
            return -1;                  /* a label: another way in */
        if (pp_is(ln[k], "ldx")) {
            s = pp_operand(ln[k]);
            return (s[0] == '#' || (strncmp(s, "tcc__lf+", 8) == 0 && pp_slot(s))) ? k : -1;
        }
        if (fx_in(ln[k], fx_writes_x) || ln[k][1] == 'b')
            return -1;                  /* X moved, or a branch */
    }
    return -1;
}

/* Nothing between that ldx (line x) and line o writes its slot. */
static int
fuse_x_unwritten(char **ln, int x, int o)
{
    static const char *writes[] = { "sta", "stz", "stx", "sty", "inc", "dec",
        "tsb", "trb", "asl", "lsr", "rol", "ror", 0 };
    const char *q, *s = pp_operand(ln[x]);
    int k, d;

    if (s[0] == '#')
        return 1;
    for (k = x + 1; k < o; k++) {
        if (!ln[k] || !fx_in(ln[k], writes))
            continue;
        q = pp_operand(ln[k]);
        if (!q || strncmp(q, "tcc__lf+", 8) != 0)
            continue;
        d = atoi(q + 8) - atoi(s + 8);
        if (d >= -1 && d <= 1)
            return 0;
    }
    return 1;
}

/* After line o, X is written before anything reads it, in the same
 * straight line of code. */
static int
fuse_x_dead_after(char **ln, int nl, int o)
{
    static const char *reads_x[] = { "txa", "txy", "txs", "stx", "cpx", "phx",
        "inx", "dex", 0 };
    const char *q;
    int k, seen = 0;

    for (k = o + 1; k < nl && seen < 64; k++) {
        if (!ln[k])
            continue;
        seen++;
        if (ln[k][0] != '\t')
            return 0;
        q = pp_operand(ln[k]);
        if (fx_in(ln[k], reads_x) || (q && strstr(q, ",x")))
            return 0;
        if (pp_is(ln[k], "ldx") || pp_is(ln[k], "tax") || pp_is(ln[k], "plx"))
            return 1;
        if (fx_in(ln[k], fx_writes_x) || ln[k][1] == 'b' || pp_is(ln[k], "rtl")
            || pp_is(ln[k], "rts"))
            return 0;
    }
    return 0;
}

/* Does the instruction at line n neither read A nor the flags before
 * writing both? Follows one `jmp @label` to the label's first line. */
static int
pp_a_and_flags_dead_at(char **ln, int nl, int n)
{
    const char *op;
    size_t tl;
    int k;

    if (n >= nl)
        return 0;
    if (pp_is(ln[n], "jmp")) {
        op = pp_operand(ln[n]);
        if (!op || op[0] != '@')
            return 0;
        tl = strlen(op);
        for (k = 0; k < nl; k++)
            if (ln[k] && strncmp(ln[k], op, tl) == 0 && strcmp(ln[k] + tl, ":") == 0)
                break;
        if (k >= nl)
            return 0;
        for (n = pp_next(ln, nl, k); n < nl && ln[n][0] == '@'; n = pp_next(ln, nl, n))
            ;
        if (n >= nl)
            return 0;
    }
    return ln[n][0] == '\t' && pp_writes_a(ln[n]) && !pp_reads_a(ln[n])
        && pp_sets_nz_of_a(ln[n]);
}

/* A value stored to a slot T only to be copied to the slot S further down
 * is stored to S at once (2026-10-16):
 *
 *     sta T            \           sta S
 *     ...               |    ->    ...
 *     lda T             |
 *     sta S            /
 *
 * when the lines between are a straight line that mentions neither T nor
 * S (nor moves the stack pointer, nor writes through a pointer, for a
 * stack S), T is dead after the copy, and the line after the copy writes
 * A and the flags before reading them. A loop's `q += stride` computed
 * into two temporaries then copied into q (a game's text-on-texture
 * column): eleven lines to seven. QBE_NO_PEEP_FWDSTORE=1 turns it off. */
static int
pp_near_slot(const char *op, const char *t)
{
    if (!op || !t)
        return 0;
    if (strncmp(op, "tcc__lf+", 8) == 0 && strncmp(t, "tcc__lf+", 8) == 0)
        return abs(atoi(op + 8) - atoi(t + 8)) <= 1;
    if (pp_stack(op) && pp_stack(t) && strstr(op, ",s") && strstr(t, ",s"))
        return abs(atoi(op) - atoi(t)) <= 1;
    return 0;
}

static int
peephole_forward_store(char **ln, int nl)
{
    int i, j, k, k1, removed = 0;
    const char *t, *sop, *op;
    char t1[64], *nl2;

    if (getenv("QBE_NO_PEEP_FWDSTORE"))
        return 0;
    for (i = 0; i < nl; i++) {
        if (!ln[i] || strncmp(ln[i], "\tsta.b tcc__lf+", 15) != 0)
            continue;
        t = pp_operand(ln[i]);
        if (!pp_slot(t))
            continue;
        k = -1;
        for (j = pp_next(ln, nl, i); j < nl; j = pp_next(ln, nl, j)) {
            if (pp_barrier(ln[j]))
                break;
            op = pp_operand(ln[j]);
            if (pp_near_slot(op, t)) {
                if (strcmp(op, t) == 0 && strncmp(ln[j], "\tlda.b ", 7) == 0)
                    k = j;
                break;
            }
        }
        if (k < 0)
            continue;
        k1 = pp_next(ln, nl, k);
        if (k1 >= nl || !pp_is(ln[k1], "sta") || strncmp(ln[k1] + 4, ln[i] + 4, 2) != 0)
            continue;                   /* the same width suffix as the first store */
        sop = pp_operand(ln[k1]);
        if (!pp_slot(sop) || pp_near_slot(sop, t))
            continue;
        /* nothing between the two stores mentions S, moves the stack (for a
         * stack S), or writes through a pointer (for a stack S) */
        for (j = pp_next(ln, nl, i); j < k; j = pp_next(ln, nl, j)) {
            op = pp_operand(ln[j]);
            if (pp_near_slot(op, sop))
                break;
            if (pp_stack(sop) && (pp_moves_sp(ln[j])
                                  || (op && pp_indirect(op) && pp_writes_mem(ln[j]))))
                break;
        }
        if (j < k)
            continue;
        snprintf(t1, sizeof t1, "tcc__lf+%d", atoi(t + 8) + 1);
        if (pp_slot_live_at(ln, nl, t, t1, pp_next(ln, nl, k1)) != 0)
            continue;
        if (!pp_a_and_flags_dead_at(ln, nl, pp_next(ln, nl, k1)))
            continue;
        nl2 = emalloc(strlen(ln[k1]) + 1);
        strcpy(nl2, ln[k1]);
        ln[i] = nl2;
        ln[k] = 0;
        ln[k1] = 0;
        removed += 2;
    }
    return removed;
}

/* A store to a direct-page slot nothing reads again (2026-10-31): the value
 * is used from A on every path, `lda big,x / sta T / cmp old,x / beq J / sta
 * old,x` or `sta T / ldx I / sta out,x`. The straight-line dead-store rule
 * cannot see it: the slot is simply never read. pp_slot_live_at reads the
 * whole function. A store sets no flag, so removing it asks nothing of the
 * lines around it. A function that names a direct-page slot in any form
 * but the plain operand (indexed, indirect) is left alone, and so is a
 * store to a slot that a word access at the byte below overlaps.
 * QBE_NO_PEEP_SLOTDEAD=1 turns it off. */
static int
peephole_slotdead(char **ln, int nl)
{
    int i, j, a8 = 0, removed = 0;
    const char *op;
    char s1[32], s0[32];

    if (getenv("QBE_NO_PEEP_SLOTDEAD"))
        return 0;
    for (i = 0; i < nl; i++)
        if (ln[i] && strstr(ln[i], "tcc__lf")) {
            const char *l = ln[i];

            l += strspn(l, "+-");
            op = pp_operand(l);
            if (!op || (strncmp(op, "tcc__lf+", 8) != 0) || !pp_slot(op))
                return 0;
        }
    for (i = 0; i < nl; i++) {
        if (!ln[i])
            continue;
        if (strncmp(ln[i], "\tsep #$20", 9) == 0 || strncmp(ln[i], "\tsep #$30", 9) == 0)
            a8 = 1;
        else if (strncmp(ln[i], "\trep #$20", 9) == 0 || strncmp(ln[i], "\trep #$30", 9) == 0)
            a8 = 0;
        if (a8 || strncmp(ln[i], "\tsta.b tcc__lf+", 15) != 0)
            continue;
        op = pp_operand(ln[i]);
        if (atoi(op + 8) > 0) {
            snprintf(s0, sizeof s0, "tcc__lf+%d", atoi(op + 8) - 1);
            for (j = 0; j < nl; j++)
                if (ln[j] && strstr(ln[j], s0) && strcmp(strstr(ln[j], s0), s0) == 0)
                    break;
            if (j < nl)
                continue;
        }
        snprintf(s1, sizeof s1, "tcc__lf+%d", atoi(op + 8) + 1);
        if (pp_slot_live_at(ln, nl, op, s1, pp_next(ln, nl, i)) == 0) {
            ln[i] = 0;
            removed++;
        }
    }
    return removed;
}

/* A counted loop whose test is at its top (2026-10-16):
 *
 *     @C:  lda.b S / beq @J            @C:  lda.b S / beq @J
 *     @B:  ...body...                  @B:  ...body...
 *          dec.b S          ->              ...the rest of the step...
 *          ...the rest of the step...       dec.b S
 *          jmp @C                           bne @B
 *     @J:                              @J:
 *
 * The decrement moves to the end of the step, where its Z flag is the
 * test `lda S / beq` would make, and the jump back to the test becomes
 * the branch back to the body: two instructions a turn. When nothing
 * between the decrement and the jump mentions S or ends the straight line,
 * the jump is followed by @J, and both @B and @J begin with a line that
 * writes A and the flags without reading them (A held S there).
 * QBE_NO_PEEP_DECLOOP=1 turns it off. */
static int
peephole_dec_loop(char **ln, int nl)
{
    int i, c, b, jl, d, k, w, found = 0;
    const char *op, *s;
    size_t tl;
    char *dec, *bne, t1[64];

    if (getenv("QBE_NO_PEEP_DECLOOP"))
        return 0;
    for (i = 0; i < nl; i++) {
        if (!ln[i] || !pp_is(ln[i], "jmp"))
            continue;
        op = pp_operand(ln[i]);
        if (!op || op[0] != '@')
            continue;
        tl = strlen(op);
        for (c = 0; c < nl; c++)
            if (ln[c] && strncmp(ln[c], op, tl) == 0 && strcmp(ln[c] + tl, ":") == 0)
                break;
        if (c >= nl || c > i)
            continue;                   /* a backward jump to a label */
        k = pp_next(ln, nl, c);
        if (k >= nl || strncmp(ln[k], "\tlda.b ", 7) != 0)
            continue;
        s = pp_operand(ln[k]);
        if (!pp_slot(s) || strncmp(s, "tcc__lf+", 8) != 0)
            continue;
        /* the exit: `beq @J`, or before branch relaxation `bne + / jmp @J
         * / +`; @B is the label right after it */
        b = pp_next(ln, nl, k);
        if (b >= nl)
            continue;
        if (pp_is(ln[b], "beq")) {
            op = pp_operand(ln[b]);
            k = pp_next(ln, nl, b);
        } else if (strcmp(ln[b], "\tbne +") == 0) {
            int jj = pp_next(ln, nl, b), pl;
            if (jj >= nl || !pp_is(ln[jj], "jmp"))
                continue;
            pl = pp_next(ln, nl, jj);
            if (pl >= nl || strcmp(ln[pl], "+") != 0)
                continue;
            op = pp_operand(ln[jj]);
            k = pp_next(ln, nl, pl);
        } else
            continue;
        jl = pp_next(ln, nl, i);        /* @J: right after the jmp */
        if (jl >= nl || !op || op[0] != '@' || strncmp(ln[jl], op, strlen(op)) != 0
            || strcmp(ln[jl] + strlen(op), ":") != 0)
            continue;
        if (k >= nl || ln[k][0] != '@')
            continue;                   /* @B */
        /* the decrement, in the straight line that ends at the jmp */
        for (d = i - 1; d > b; d--) {
            if (!ln[d])
                continue;
            if (ln[d][0] != '\t' || pp_barrier(ln[d]))
                break;
            op = pp_operand(ln[d]);
            if (op && pp_near_slot(op, s)) {
                if (!(strncmp(ln[d], "\tdec.b ", 7) == 0 && strcmp(op, s) == 0))
                    d = 0;
                break;
            }
        }
        if (d <= b || !ln[d] || strncmp(ln[d], "\tdec.b ", 7) != 0)
            continue;
        /* A and the flags at @B and @J: written first */
        {
            int nb = k, nj = jl;
            while (nb < nl && ln[nb][0] == '@')
                nb = pp_next(ln, nl, nb);
            while (nj < nl && ln[nj][0] == '@')
                nj = pp_next(ln, nl, nj);
            if (nb >= nl || nj >= nl
                || !(pp_writes_a(ln[nb]) && !pp_reads_a(ln[nb]) && pp_sets_nz_of_a(ln[nb]))
                || !(pp_writes_a(ln[nj]) && !pp_reads_a(ln[nj]) && pp_sets_nz_of_a(ln[nj])))
                continue;
        }
        (void)t1;
        dec = ln[d];
        /* the long form, which the branch pass below shortens to `bne @B`
         * when @B is in reach: three lines in one, split by the caller */
        bne = emalloc(strlen(ln[k]) + 24);
        snprintf(bne, strlen(ln[k]) + 24, "\tbeq +\n\tjmp %.*s\n+", (int)(strlen(ln[k]) - 1), ln[k]);
        /* move the lines between the decrement and the jmp up by one */
        for (w = d, k = pp_next(ln, nl, d); k < i; k = pp_next(ln, nl, k))
            ln[w++] = ln[k];
        while (w < i - 1)
            ln[w++] = 0;
        ln[i - 1] = dec;
        ln[i] = bne;
        found++;
    }
    return found;
}

/* A source the load of peephole_fuse_indexed may hand to the operation
 * instead of an X-indexed symbol (2026-11-13): an immediate, a frame slot
 * (`tcc__lf+N`, `N,s`) or a named symbol read without index. Nothing between
 * the load and the operation writes memory or moves the stack (only ldx /
 * ldy, one lda, clc / sec), so SRC holds the same value at the operation.
 * A numeric address (`$2137`, `$004210`) is refused: an I/O register may
 * have a read side effect, and the read would move after another load. */
static int
fuse_plain_src(const char *op)
{
    const char *p;

    if (op[0] == '#')
        return op[1] != 0;
    if (pp_slot(op))
        return 1;
    if (!((op[0] >= 'a' && op[0] <= 'z') || (op[0] >= 'A' && op[0] <= 'Z') || op[0] == '_'))
        return 0;
    for (p = op; *p; p++)
        if (!((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || (*p >= '0' && *p <= '9')
              || *p == '_' || *p == '.' || *p == '+'))
            return 0;
    return 1;
}

/* An indexed load that only feeds the next operation becomes its operand
 * (2026-10-13):
 *
 *     lda.w SYM,x          \           lda Y
 *     sta.b T               |    ->    [clc | sec]
 *     lda Y                 |          op.w SYM,x
 *     [clc | sec]           |
 *     op.b T               /
 *
 * for cmp, adc, sbc, and, ora, eor — the operand's place is the same, so
 * the order of a compare or of a subtraction is kept. T is a direct-page
 * slot dead after the operation (pp_slot_live_at), `lda Y` does not write X
 * (no lda does) and reads neither T nor through X's array being changed in
 * between (nothing is written between). 17 cycles to 9. */
static int
peephole_fuse_indexed(char **ln, int nl)
{
    static const char *ops[] = { "cmp", "adc", "sbc", "and", "ora", "eor", 0 };
    int i, j, k, m, n, o, xs, plain, yidx, nosrc, removed = 0;
    const char *op1, *t, *y;
    char t1[64], *nl2;

    if (getenv("QBE_NO_PEEP_FUSE"))
        return 0;
    nosrc = getenv("QBE_NO_PEEP_FUSE_SRC") != 0;
    for (i = 0; i < nl; i++) {
        if (!ln[i] || !pp_is(ln[i], "lda"))
            continue;
        op1 = pp_operand(ln[i]);
        if (!op1)
            continue;
        k = (int)strlen(op1);
        plain = !nosrc && fuse_plain_src(op1);
        /* G1 probe: `lda.w sym,y` (a value the X/Y colour keeps in Y) is
         * a source too, abs,y being an operand of every operation here */
        yidx = !plain && ln[i][4] == '.' && ln[i][5] == 'w' && k >= 3
               && strcmp(op1 + k - 2, ",y") == 0 && !strchr(op1, '[')
               && !strchr(op1, '(') && op1[0] != '$';
        if (!plain && !yidx && (ln[i][4] != '.' || k < 3 || strcmp(op1 + k - 2, ",x") != 0
                       || strchr(op1, '[') || strchr(op1, '(')
                       || op1[0] == '$' || (ln[i][5] != 'w' && ln[i][5] != 'l')))
            continue;                   /* a named symbol, indexed by X */
        j = pp_next(ln, nl, i);
        if (j >= nl || strncmp(ln[j], "\tsta.b tcc__lf+", 15) != 0)
            continue;
        t = pp_operand(ln[j]);
        if (!pp_slot(t) || strlen(t) > 40)
            continue;
        if (plain && strncmp(op1, "tcc__lf+", 8) == 0 && abs(atoi(op1 + 8) - atoi(t + 8)) <= 1)
            continue;                   /* the store to T would change SRC */
        /* the index registers may be loaded between (2026-10-15): an ldy
         * keeps X, an ldx moves it and is undone before the operation */
        xs = 0;
        for (m = pp_next(ln, nl, j); m < nl; m = pp_next(ln, nl, m)) {
            if (!(pp_is(ln[m], "ldy") || pp_is(ln[m], "ldx")))
                break;
            if (pp_operand(ln[m])[0] != '#' && !pp_slot(pp_operand(ln[m])))
                break;
            if (pp_is(ln[m], "ldx"))
                xs = 1;
            if (pp_is(ln[m], "ldy") && yidx)
                break;                  /* Y moved: no source any more */
        }
        if (m >= nl || !pp_is(ln[m], "lda"))
            continue;
        y = pp_operand(ln[m]);
        if (strncmp(y, "tcc__lf+", 8) == 0 && abs(atoi(y + 8) - atoi(t + 8)) <= 1)
            continue;                   /* Y is T or shares a byte with it */
        n = pp_next(ln, nl, m);
        if (n < nl && (strcmp(ln[n], "\tclc") == 0 || strcmp(ln[n], "\tsec") == 0))
            o = pp_next(ln, nl, n);
        else
            o = n;
        if (o >= nl || ln[o][0] != '\t' || ln[o][4] != '.' || ln[o][5] != 'b'
            || strcmp(pp_operand(ln[o]), t) != 0)
            continue;
        for (k = 0; ops[k]; k++)
            if (pp_is(ln[o], ops[k]))
                break;
        if (!ops[k])
            continue;
        snprintf(t1, sizeof t1, "tcc__lf+%d", atoi(t + 8) + 1);
        if (pp_slot_live_at(ln, nl, t, t1, pp_next(ln, nl, o)) != 0)
            continue;
        if (plain) {
            /* the load's own text, its mnemonic replaced: the suffix and
             * the operand are SRC's, the width of A the same (no rep / sep
             * between); the ldx / ldy between stay where they are */
            nl2 = emalloc(strlen(ln[i]) + 1);
            strcpy(nl2, ln[i]);
            memcpy(nl2 + 1, ops[k], 3);
            ln[o] = nl2;
            ln[i] = 0;
            ln[j] = 0;
            removed += 2;
            continue;
        }
        nl2 = emalloc(strlen(op1) + 8);
        sprintf(nl2, "\t%s.%c %s", ops[k], ln[i][5], op1);
        if (xs && !yidx) {
            /* X held S at the load; it must again at the operation, and
             * what the moved ldx left in X must be dead after it */
            int x = fuse_x_source(ln, i), w;
            char *ldx;

            if (x < 0 || !fuse_x_unwritten(ln, x, o) || !fuse_x_dead_after(ln, nl, o)) {
                free(nl2);
                continue;
            }
            ldx = emalloc(strlen(ln[x]) + 1);
            strcpy(ldx, ln[x]);
            /* i .. o hold no label (only loads and clc / sec): rewrite
             * them in place, the two freed lines making room for the ldx */
            for (w = i, k = pp_next(ln, nl, j); k < o; k = pp_next(ln, nl, k))
                ln[w++] = ln[k];
            ln[w++] = ldx;
            ln[w++] = nl2;
            while (w <= o)
                ln[w++] = 0;
            removed += 1;
            continue;
        }
        ln[o] = nl2;
        ln[i] = 0;
        ln[j] = 0;
        removed += 2;
    }
    /* A value stored only to be the operand of a commutative operation
     * after the next load (2026-10-16):
     *
     *     sta.b T          \
     *     [ldy ...]         |    ->    [ldy ...]
     *     lda Y             |          op Y
     *     op.b T           /
     *
     * for ora, and, eor: A at the operation is the stored value either
     * way, and `op` is commutative. An ldy between leaves A and X alone.
     * T is a direct-page slot dead after the operation; Y does not read T.
     * `d = (d & m) | q[1]` kept d in a slot to reload q[1] (a game's
     * text-on-texture column). */
    for (i = 0; i < nl; i++) {
        static const char *cops[] = { "ora", "and", "eor", 0 };
        const char *ty;
        char *nl3;
        int c;

        if (!ln[i] || strncmp(ln[i], "\tsta.b tcc__lf+", 15) != 0)
            continue;
        t = pp_operand(ln[i]);
        if (!pp_slot(t))
            continue;
        for (m = pp_next(ln, nl, i); m < nl && pp_is(ln[m], "ldy"); m = pp_next(ln, nl, m))
            if (pp_operand(ln[m])[0] != '#' && !pp_slot(pp_operand(ln[m])))
                break;
        if (m >= nl || !pp_is(ln[m], "lda"))
            continue;
        ty = pp_operand(ln[m]);
        if (!ty || (strstr(ty, "tcc__lf+") && (strcmp(ty, t) == 0
                                             || abs(atoi(strstr(ty, "tcc__lf+") + 8) - atoi(t + 8)) <= 1)))
            continue;                   /* Y is T or shares a byte with it */
        o = pp_next(ln, nl, m);
        if (o >= nl || ln[o][0] != '\t' || ln[o][4] != '.' || ln[o][5] != 'b'
            || strcmp(pp_operand(ln[o]), t) != 0)
            continue;
        for (c = 0; cops[c]; c++)
            if (pp_is(ln[o], cops[c]))
                break;
        if (!cops[c])
            continue;
        snprintf(t1, sizeof t1, "tcc__lf+%d", atoi(t + 8) + 1);
        if (pp_slot_live_at(ln, nl, t, t1, pp_next(ln, nl, o)) != 0)
            continue;
        nl3 = emalloc(strlen(ln[m]) + 1);
        strcpy(nl3, ln[m]);
        memcpy(nl3 + 1, cops[c], 3);    /* "\tlda..." -> "\tora..." */
        ln[o] = nl3;
        ln[i] = 0;
        ln[m] = 0;
        removed += 2;
    }

    /* an ldx the next line overwrites: the fusion above leaves one where
     * the index of the first load was set up for it */
    for (i = 0; i < nl; i++) {
        if (!ln[i] || !pp_is(ln[i], "ldx"))
            continue;
        j = pp_next(ln, nl, i);
        if (j < nl && pp_is(ln[j], "ldx")) {
            ln[i] = 0;
            removed++;
        }
    }
    return removed;
}

/* A far pointer kept in tcc__r9 for a whole loop (2026-10-16, the first
 * game's text walk):
 *
 *     @H:  ...                          lda.b Q / sta.b tcc__r9
 *          lda.b Q / sta.b tcc__r9      lda.b Q+2 / sta.b tcc__r9+2
 *          lda.b Q+2 / sta.b tcc__r9+2  @H:  ...
 *          lda [tcc__r9],y           ->      lda [tcc__r9],y
 *          ...                               ...
 *          adc.w #6 / sta.b Q                adc.w #6 / sta.b tcc__r9
 *          jmp @H                            jmp @H
 *
 * The pointer each turn stages into tcc__r9 lives there for the whole loop,
 * from its header H to the last line naming H: four instructions a turn
 * fewer, its step written to tcc__r9 directly. Exact when, in the region:
 * every write of tcc__r9 is a staging of that same Q, every other mention
 * of tcc__r9 is a `[tcc__r9]` / `[tcc__r9],y` access, and Q is not written
 * between a staging and a read through tcc__r9 that follows it in its block
 * (then tcc__r9 == Q at every such read, before and after); Q's bytes are
 * named only as Q and Q+2; no call, no `jml`, no direct-page change; every
 * label of the region is entered from the region only (H also by falling
 * in), and Q is dead wherever the region is left. The staging moved before
 * H clobbers A and N/Z, so H's first instruction writes A without reading
 * it; so does the one after each staging taken out. When Q is read after
 * the loop, at the line after its end, tcc__r9 is copied back to Q there —
 * only where the loop alone leads (after that line's label when every way
 * in is the loop's, before it when the loop falls in and others branch
 * there); another exit with Q live, and the rule refuses. The codegen invalidates
 * its tcc__r9 cache at every block (B2), so a read through tcc__r9 is always
 * preceded by a staging in its own block: a label resets the reading.
 * QBE_NO_PEEP_R9LOOP=1 turns it off. */
static int
pp_dp_mention(const char *op, const char *slot)
{
    /* the operand names `slot` (tcc__lf+N), not tcc__lf+N0... */
    size_t sl = strlen(slot);
    const char *q;

    for (q = strstr(op, slot); q; q = strstr(q + 1, slot))
        if (!(q[sl] >= '0' && q[sl] <= '9'))
            return 1;
    return 0;
}

static int
pp_label_line(const char *l)
{
    size_t n;

    if (!l)
        return 0;
    if (l[0] == '@')
        return 1;
    n = strspn(l, "+");
    if (n && l[n] == 0)
        return 1;
    n = strspn(l, "-");
    return n && l[n] == 0;
}

static int
pp_writes_a_only(const char *l)
{
    return l && (pp_is(l, "lda") || pp_is(l, "txa") || pp_is(l, "tya") || pp_is(l, "pla"));
}

/* the line a branch at i goes to, -1 if not a branch, -2 if unknown */
static int
pp_branch_target(char **ln, int nl, int i)
{
    static const char *br[] = { "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs",
        "bra", "brl", "jmp", 0 };
    const char *op;
    size_t tl;
    int k, m = 0;

    for (k = 0; br[k]; k++)
        if (pp_is(ln[i], br[k]))
            m = 1;
    if (!m)
        return -1;
    op = pp_operand(ln[i]);
    tl = strlen(op);
    if (op[0] == '@') {
        for (k = 0; k < nl; k++)
            if (strncmp(ln[k], op, tl) == 0 && strcmp(ln[k] + tl, ":") == 0)
                return k;
        return -2;
    }
    if (tl && strspn(op, "+") == tl) {
        for (k = i + 1; k < nl; k++)
            if (strspn(ln[k], "+") == tl && ln[k][tl] == 0)
                return k;
        return -2;
    }
    if (tl && strspn(op, "-") == tl) {
        for (k = i - 1; k >= 0; k--)
            if (strspn(ln[k], "-") == tl && ln[k][tl] == 0)
                return k;
        return -2;
    }
    return -2;
}

static int
pp_is_staging(char **ln, int nl, int i, const char *q, const char *q2)
{
    return i + 3 < nl && strncmp(ln[i], "\tlda.b ", 7) == 0 && strcmp(ln[i] + 7, q) == 0
        && strcmp(ln[i + 1], "\tsta.b tcc__r9") == 0
        && strncmp(ln[i + 2], "\tlda.b ", 7) == 0 && strcmp(ln[i + 2] + 7, q2) == 0
        && strcmp(ln[i + 3], "\tsta.b tcc__r9+2") == 0;
}

/* one loop at most; returns 1 when rewritten (the caller calls again) */
static int
peephole_r9_loop_one(char ***lnp, int *nlp, int *capp, int from)
{
    char **ln = *lnp, **out, q[32], q2[32], qm[32], q1[32], q3[32];
    int nl = *nlp, s, h, e, i, k, t, n, dirty, ok, lv, tox, copyat;
    const char *op;

    for (s = from; s + 3 < nl; s++) {
        if (strncmp(ln[s], "\tlda.b tcc__lf+", 15) != 0 || strcmp(ln[s + 1], "\tsta.b tcc__r9") != 0)
            continue;
        n = atoi(ln[s] + 15);
        snprintf(q, sizeof q, "tcc__lf+%d", n);
        snprintf(q2, sizeof q2, "tcc__lf+%d", n + 2);
        if (!pp_is_staging(ln, nl, s, q, q2))
            continue;
        snprintf(qm, sizeof qm, "tcc__lf+%d", n - 1);
        snprintf(q1, sizeof q1, "tcc__lf+%d", n + 1);
        snprintf(q3, sizeof q3, "tcc__lf+%d", n + 3);
        /* the innermost loop around s: the nearest `@H:` before s named by a
         * branch after s; the region ends at the last line naming H */
        for (h = s - 1; h >= 0; h--) {
            size_t hl;
            if (ln[h][0] != '@')
                continue;
            hl = strlen(ln[h]) - 1;
            e = -1;
            for (k = s + 4; k < nl; k++) {
                op = pp_operand(ln[k]);
                if (op && strncmp(op, ln[h], hl) == 0 && op[hl] == 0 && pp_branch_target(ln, nl, k) == h)
                    e = k;
            }
            if (e < 0)
                continue;
            /* H is entered by falling in (a label just before it, such as the
             * `+` of `bne + / jmp @J / +`, is entered by a branch) */
            k = h - 1;
            if (k < 0 || pp_is(ln[k], "jmp") || pp_is(ln[k], "bra") || pp_is(ln[k], "brl")
                || pp_is(ln[k], "rtl") || pp_is(ln[k], "rts") || pp_is(ln[k], "rti"))
                break;
            ok = 1;
            tox = 0;
            /* nothing outside enters the region but by H's fall-in */
            for (k = 0; k < nl && ok; k++) {
                if (k >= h && k <= e)
                    continue;
                t = pp_branch_target(ln, nl, k);
                if (t == -2 || (t >= h && t <= e))
                    ok = 0;
            }
            /* the region's own lines */
            dirty = 1;
            for (k = h + 1; k <= e && ok; k++) {
                const char *l = ln[k];
                if (pp_label_line(l)) {
                    dirty = 1;
                    continue;
                }
                if (pp_is_staging(ln, nl, k, q, q2)) {
                    int nx = k + 4;
                    if (nx > e || !pp_writes_a_only(ln[nx]))
                        ok = 0;
                    dirty = 0;
                    k += 3;
                    continue;
                }
                if (l[0] != '\t') {
                    ok = 0;
                    continue;
                }
                if (pp_is(l, "jsl") || pp_is(l, "jsr") || pp_is(l, "jml") || pp_is(l, "rtl")
                    || pp_is(l, "rts") || pp_is(l, "rti") || pp_is(l, "mvn") || pp_is(l, "mvp")
                    || pp_is(l, "tcd") || pp_is(l, "pld") || pp_is(l, "brk") || pp_is(l, "cop")) {
                    ok = 0;
                    continue;
                }
                t = pp_branch_target(ln, nl, k);
                if (t == -2) {
                    ok = 0;
                    continue;
                }
                if (t >= 0 && (t < h || t > e)) {
                    if (t == e + 1)
                        tox = 1;            /* to the line after the region */
                    else {
                        lv = pp_slot_live_at(ln, nl, q, q1, t);
                        if (lv == 0)
                            lv = pp_slot_live_at(ln, nl, q2, q3, t);
                        if (lv != 0)
                            ok = 0;
                    }
                }
                op = pp_operand(l);
                if (!op || !*op)
                    continue;
                if (strstr(op, "tcc__r9")) {
                    if (strcmp(op, "[tcc__r9]") != 0 && strcmp(op, "[tcc__r9],y") != 0)
                        ok = 0;
                    else if (dirty)
                        ok = 0;             /* tcc__r9 read with Q moved since its staging */
                    continue;
                }
                if (pp_dp_mention(op, qm) || pp_dp_mention(op, q1) || pp_dp_mention(op, q3))
                    ok = 0;
                else if (pp_dp_mention(op, q) || pp_dp_mention(op, q2)) {
                    if (strcmp(op, q) != 0 && strcmp(op, q2) != 0)
                        ok = 0;
                    else if (pp_writes_mem(l))
                        dirty = 1;
                }
            }
            /* the line after the region, X: entered by a conditional end,
             * or by a branch of the region. When Q is read from X on,
             * tcc__r9 is copied back to Q where only the region leads */
            copyat = -1;
            if (ok && (tox || (!pp_is(ln[e], "jmp") && !pp_is(ln[e], "bra") && !pp_is(ln[e], "brl")))) {
                int x = e + 1, outside = 0, fall = !pp_is(ln[e], "jmp") && !pp_is(ln[e], "bra")
                                                  && !pp_is(ln[e], "brl");
                if (x >= nl) {
                    ok = 0;
                    break;
                }
                lv = pp_slot_live_at(ln, nl, q, q1, x);
                if (lv == 0)
                    lv = pp_slot_live_at(ln, nl, q2, q3, x);
                if (lv < 0)
                    ok = 0;
                else if (lv > 0) {
                    for (k = 0; k < nl; k++)
                        if ((k < h || k > e) && pp_branch_target(ln, nl, k) == x)
                            outside = 1;
                    if (!outside)
                        copyat = pp_label_line(ln[x]) ? x + 1 : x;
                    else if (fall && !tox)
                        copyat = x;         /* between the end and X: the fall only */
                    else
                        ok = 0;
                    if (ok) {
                        for (k = copyat; k < nl && pp_label_line(ln[k]); k++)
                            ;
                        if (k >= nl || !pp_writes_a_only(ln[k]))
                            ok = 0;         /* the copy clobbers A and N/Z */
                    }
                }
            }
            /* H's first instruction writes A and N/Z without reading A */
            if (ok) {
                for (k = h + 1; k <= e && pp_label_line(ln[k]); k++)
                    ;
                if (pp_is_staging(ln, nl, k, q, q2))
                    k += 4;
                if (k > e || !pp_writes_a_only(ln[k]))
                    ok = 0;
            }
            if (!ok)
                break;                      /* an outer loop would hold this one */
            /* rewrite */
            out = emalloc((nl + 8 + 1) * sizeof *out);
            for (i = t = 0; i < nl; i++) {
                if (i == copyat) {
                    char *c4 = emalloc(4 * 24 + 2 * strlen(q2));
                    char *p4 = c4;
                    out[t++] = p4; p4 += sprintf(p4, "\tlda.b tcc__r9") + 1;
                    out[t++] = p4; p4 += sprintf(p4, "\tsta.b %s", q) + 1;
                    out[t++] = p4; p4 += sprintf(p4, "\tlda.b tcc__r9+2") + 1;
                    out[t++] = p4; sprintf(p4, "\tsta.b %s", q2);
                }
                if (i == h) {
                    out[t++] = ln[s];
                    out[t++] = ln[s + 1];
                    out[t++] = ln[s + 2];
                    out[t++] = ln[s + 3];
                }
                if (i > h && i <= e && pp_is_staging(ln, nl, i, q, q2)) {
                    if (i == s) {
                        i += 3;             /* its lines moved before H */
                        continue;
                    }
                    i += 3;
                    continue;
                }
                if (i > h && i <= e && ln[i][0] == '\t') {
                    op = pp_operand(ln[i]);
                    if (op && (strcmp(op, q) == 0 || strcmp(op, q2) == 0)) {
                        size_t pre = (size_t)(op - ln[i]);
                        char *nw = emalloc(pre + 16);
                        memcpy(nw, ln[i], pre);
                        strcpy(nw + pre, strcmp(op, q) == 0 ? "tcc__r9" : "tcc__r9+2");
                        out[t++] = nw;
                        continue;
                    }
                }
                out[t++] = ln[i];
            }
            free(ln);
            *lnp = out;
            *nlp = t;
            *capp = nl + 9;
            return 1;
        }
    }
    return 0;
}

static int
peephole_r9_loop(char ***lnp, int *nlp, int *capp)
{
    int k, found = 0;
    char **ln = *lnp;

    if (getenv("QBE_NO_PEEP_R9LOOP"))
        return 0;
    /* no holes: the rule reads neighbours */
    for (int i = k = 0; i < *nlp; i++)
        if (ln[i])
            ln[k++] = ln[i];
    *nlp = k;
    while (found < 64 && peephole_r9_loop_one(lnp, nlp, capp, 0))
        found++;
    return found;
}

static int
peephole_entry(char **ln, int nl)
{
    static const char *through[] = { "sta", "stz", "stx", "sty", "clc", "sec",
        "pha", "phx", "phy", "pea", 0 };
    static const char *setsnz[] = { "lda", "ldx", "ldy", "and", "ora", "eor",
        "adc", "sbc", "cmp", "cpx", "cpy", "asl", "lsr", "rol", "ror", "inc",
        "dec", "inx", "iny", "dex", "dey", "tax", "tay", "txa", "tya", "pla",
        "plx", "ply", "bit", 0 };
    int i, j, k, m, removed = 0, ok, ways;
    const char *op, *q;
    size_t tl;

    if (getenv("QBE_NO_PEEP_ENTRY"))
        return 0;
    for (i = 0; i + 1 < nl; i++) {
        if (!ln[i] || ln[i][0] != '@')
            continue;
        tl = strlen(ln[i]);
        if (tl < 2 || ln[i][tl - 1] != ':')
            continue;
        tl--;                                   /* "@name" */
        j = pp_next(ln, nl, i);
        if (j >= nl || !pp_is(ln[j], "lda"))
            continue;
        op = pp_operand(ln[j]);
        if (!pp_slot(op))
            continue;
        /* the flags of the load: nobody may read them */
        ok = 0;
        for (k = pp_next(ln, nl, j); k < nl; k = pp_next(ln, nl, k)) {
            for (m = 0; through[m]; m++)
                if (pp_is(ln[k], through[m]))
                    break;
            if (through[m])
                continue;
            for (m = 0; setsnz[m]; m++)
                if (pp_is(ln[k], setsnz[m]))
                    ok = 1;
            break;
        }
        if (!ok)
            continue;
        /* every way in */
        ways = 0;
        for (k = i - 1; k >= 0 && !ln[k]; k--)
            ;
        if (k < 0)
            continue;
        if (!(pp_is(ln[k], "jmp") || pp_is(ln[k], "rtl") || pp_is(ln[k], "rts")
              || pp_is(ln[k], "rti") || pp_is(ln[k], "jml") || pp_is(ln[k], "bra")
              || pp_is(ln[k], "brl"))) {
            if (!pp_a_is_slot_before(ln, i, op))
                continue;
            ways++;
        }
        for (k = 0; k < nl && ok; k++) {
            if (!ln[k] || k == i)
                continue;
            for (q = strstr(ln[k], "@"); q; q = strstr(q + 1, "@")) {
                if (strncmp(q, ln[i], tl) != 0)
                    continue;
                if (q[tl] && q[tl] != ' ' && q[tl] != ',' && q[tl] != ':')
                    continue;                   /* a longer name */
                if (!pp_is(ln[k], "jmp") || q != ln[k] + 5 || q[tl] != 0
                    || !pp_a_is_slot_before(ln, k, op))
                    ok = 0;
                else
                    ways++;
                break;
            }
        }
        if (!ok || !ways)
            continue;
        ln[j] = 0;
        removed++;
    }
    return removed;
}

/* Lot E1 (2026-11-14): a far pointer read where it lives.
 *
 *     lda.b tcc__lf+N              (gone)
 *     sta.b tcc__r9
 *     lda.b tcc__lf+N+2
 *     sta.b tcc__r9+2
 *     lda [tcc__r9]          ->    lda [tcc__lf+N]
 *     ...                          ...
 *     sta [tcc__r9],y              sta [tcc__lf+N],y
 *
 * The slot of a pointer in the direct page is a `[dp]` operand itself: the
 * three bytes the staging copied are read where they are. tcc__r9 caches ONE
 * pointer, so a loop that alternates two staged both at every access (the
 * other compiler's `unpack` reads both pointers in place). Exact when, on
 * the straight line after the staging (no label, branch, call, return, mvn,
 * change of the direct page): every mention of tcc__r9 is a `[tcc__r9]` /
 * `[tcc__r9],y` access (they are rewritten), no write touches the bytes
 * N-1..N+3, and the line that ends it has tcc__r9 dead on entry (pp_r9_live,
 * below: a call counts as a read, the careful side); the staging leaves A
 * and N/Z, so the first line after it (past `ldy #k`) must write A without
 * reading it. When the line before the staging stored A to a slot S and the
 * line after it is `lda.b S`, that load goes too while N/Z are dead.
 *
 * It runs LAST of the text rules, on purpose: every rule before it takes a
 * direct-page slot for unreachable through a pointer (pp_slot_live_at says
 * so), and `[tcc__lf+N]` is a read of three of its bytes no other rule
 * would see. QBE_NO_FARPTR_DP=1 turns it off with the 16-bit step. */
static int *
pp_r9_live(char **ln, int nl)
{
    static const char *cond[] = { "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs", 0 };
    int *tgt, *fall, *use, *def, *in, i, k, m, a8, changed;
    const char *l, *op;
    size_t plus;

    tgt = emalloc(5 * (nl + 1) * sizeof *tgt);
    fall = tgt + nl + 1;
    use = fall + nl + 1;
    def = use + nl + 1;
    in = def + nl + 1;
    a8 = 0;
    for (i = 0; i <= nl; i++) {
        tgt[i] = -1;
        use[i] = def[i] = in[i] = 0;
        fall[i] = 1;
    }
    for (i = 0; i < nl; i++) {
        if (!(l = ln[i]))
            continue;
        if (l[0] == '-' || l[0] == '+') {
            size_t n = strspn(l, l[0] == '-' ? "-" : "+");
            if (l[n] == 0)
                continue;
            if (l[n] != '\t')
                goto bail;
            l += n;
        }
        if (l[0] != '\t')
            continue;
        if (strncmp(l, "\tsep #$20", 9) == 0 || strncmp(l, "\tsep #$30", 9) == 0)
            a8 = 1;
        else if (strncmp(l, "\trep #$20", 9) == 0 || strncmp(l, "\trep #$30", 9) == 0)
            a8 = 0;
        op = pp_operand(l);
        if (pp_is(l, "rtl") || pp_is(l, "rts") || pp_is(l, "rti")) {
            fall[i] = 0;
            continue;
        }
        if (pp_is(l, "jsl") || pp_is(l, "jsr") || pp_is(l, "jml")) {
            use[i] = 3;                 /* the careful side */
            continue;
        }
        m = 0;
        for (k = 0; cond[k]; k++)
            if (pp_is(l, cond[k]))
                m = 1;
        if (pp_is(l, "jmp") || pp_is(l, "bra") || pp_is(l, "brl")) {
            m = 1;
            fall[i] = 0;
        }
        if (m) {
            size_t tl = strlen(op);
            if (op[0] == '@') {
                for (k = 0; k < nl; k++)
                    if (ln[k] && strncmp(ln[k], op, tl) == 0 && strcmp(ln[k] + tl, ":") == 0)
                        break;
            } else if (tl && strspn(op, "+") == tl) {
                for (k = i + 1; k < nl; k++)
                    if (ln[k] && strspn(ln[k], "+") == tl && (ln[k][tl] == 0 || ln[k][tl] == '\t'))
                        break;
            } else if (tl && strspn(op, "-") == tl) {
                for (k = i - 1; k >= 0; k--)
                    if (ln[k] && strspn(ln[k], "-") == tl && (ln[k][tl] == 0 || ln[k][tl] == '\t'))
                        break;
                if (k < 0)
                    goto bail;
            } else
                goto bail;
            if (k >= nl)
                goto bail;
            tgt[i] = k;
            continue;
        }
        if (!op || !strstr(op, "tcc__r9"))
            continue;
        plus = pp_is(l, "sta") || pp_is(l, "stz");
        if (strcmp(op, "tcc__r9") == 0) {
            if (plus)
                def[i] = a8 ? 0 : 1;
            else
                use[i] = 1;
        } else if (strcmp(op, "tcc__r9+2") == 0 || strcmp(op, "tcc__r9h") == 0) {
            if (plus)
                def[i] = a8 ? 0 : 2;
            else
                use[i] = 2;
        } else
            use[i] = 3;
    }
    do {
        changed = 0;
        for (i = nl - 1; i >= 0; i--) {
            int out = 0;
            if (fall[i])
                out |= in[i + 1];
            if (tgt[i] >= 0)
                out |= in[tgt[i]];
            m = use[i] | (out & ~def[i]);
            if (m != in[i]) {
                in[i] = m;
                changed = 1;
            }
        }
    } while (changed);
    {
        int *res = emalloc((nl + 1) * sizeof *res);
        memcpy(res, in, (nl + 1) * sizeof *res);
        free(tgt);
        return res;
    }
bail:
    free(tgt);
    return 0;
}

/* N and Z dead after line i, the lines a byte store passes included */
static int
pp_dp_nz_dead(char **ln, int nl, int i)
{
    static const char *pass[] = { "sta", "stz", "stx", "sty", "clc", "sec", "nop", 0 };
    static const char *setnz[] = { "lda", "ldx", "ldy", "and", "ora", "eor",
        "adc", "sbc", "cmp", "cpx", "cpy", "inx", "iny", "dex", "dey",
        "tax", "tay", "txa", "tya", "tyx", "txy", "pla", "plx", "ply",
        "inc", "dec", "asl", "lsr", "rol", "ror", 0 };     /* set N, Z, read neither */
    int j, n, q;

    for (j = i + 1, n = 0; j < nl && n < 12; j++) {
        const char *lj = ln[j];
        if (!lj)
            continue;
        n++;
        if (lj[0] == '@' && lj[strlen(lj) - 1] == ':')
            continue;
        if (lj[0] != '\t')
            return 0;
        if (strcmp(lj, "\tsep #$20") == 0 || strcmp(lj, "\trep #$20") == 0)
            continue;
        for (q = 0; setnz[q]; q++)
            if (pp_is(lj, setnz[q]))
                return 1;
        for (q = 0; pass[q]; q++)
            if (pp_is(lj, pass[q]))
                break;
        if (!pass[q])
            return 0;
    }
    return 0;
}

static int
peephole_dp_ptr(char **ln, int nl)
{
    static const char *stop[] = { "jmp", "jml", "jsl", "jsr", "rtl", "rts", "rti",
        "brl", "bra", "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs",
        "mvn", "mvp", "wai", "stp", "brk", "cop", "xce", "tcd", "pld", "plp", 0 };
    int *live, s, k, j, n, m, e, a, done = 0, uses[64], nu, ok;
    const char *op;
    char q[32], q2[32];

    if (fp_off() || getenv("QBE_NO_PEEPHOLE"))
        return 0;
    live = 0;
    for (s = 0; s + 3 < nl; s++) {
        if (!ln[s] || !ln[s + 1] || !ln[s + 2] || !ln[s + 3]
            || strncmp(ln[s], "\tlda.b tcc__lf+", 15) != 0)
            continue;
        n = atoi(ln[s] + 15);
        snprintf(q, sizeof q, "tcc__lf+%d", n);
        snprintf(q2, sizeof q2, "tcc__lf+%d", n + 2);
        if (!pp_is_staging(ln, nl, s, q, q2) || !pp_a16_at(ln, s))
            continue;
        if (!live && !(live = pp_r9_live(ln, nl)))
            return 0;
        /* the straight line after it */
        nu = 0;
        ok = 1;
        for (k = s + 4; k < nl; k++) {
            const char *l = ln[k];
            if (!l)
                continue;
            if (l[0] != '\t')
                break;                  /* a label of any kind */
            for (m = 0; stop[m]; m++)
                if (pp_is(l, stop[m]))
                    break;
            if (stop[m])
                break;
            op = pp_operand(l);
            if (op && strstr(op, "tcc__r9")) {
                if (strcmp(op, "[tcc__r9]") != 0 && strcmp(op, "[tcc__r9],y") != 0)
                    break;              /* a new staging, a scratch use: ends it */
                if (nu == (int)(sizeof uses / sizeof *uses)) {
                    ok = 0;
                    break;
                }
                uses[nu++] = k;
                continue;
            }
            if (op && strstr(op, "tcc__lf")) {
                if (strncmp(op, "tcc__lf+", 8) != 0 || !pp_slot(op))
                    break;              /* a shape not read here */
                a = atoi(op + 8);
                if (a >= n - 1 && a <= n + 3 && pp_writes_mem(l) && fp_fault() != 4)
                    break;              /* the pointer moves */
            }
        }
        e = k;
        if (!ok || e >= nl || (live[e] && fp_fault() != 3))
            continue;
        /* A and N/Z of the staging: overwritten first */
        for (a = s + 4; a < e && (!ln[a] || (pp_is(ln[a], "ldy") && pp_operand(ln[a])[0] == '#')); a++)
            ;
        if (a >= e || !pp_writes_a_only(ln[a]))
            continue;
        for (j = 0; j < nu; j++) {
            const char *l = ln[uses[j]];
            size_t pre;
            char *nw, *w;
            static int seq;
            op = pp_operand(l);
            pre = (size_t)(op - l);
            nw = w = emalloc(pre + strlen(q) + 400);
            if (fp_assert()) {
                /* the slot still equals the staged pointer: three bytes */
                seq++;
                w += sprintf(w, "\tphp\n\trep #$20\n\tpha\n\tlda.b tcc__r9\n\tcmp.b %s\n"
                             "\tbne @fpa.%d\n\tlda.b tcc__r9+2\n\teor.b %s\n\tand.w #$00FF\n"
                             "\tbeq @fpb.%d\n@fpa.%d:\n\tstp\n@fpb.%d:\n\tpla\n\tplp\n",
                             q, seq, q2, seq, seq, seq);
            }
            memcpy(w, l, pre);
            sprintf(w + pre, "[%s]%s", q, strcmp(op, "[tcc__r9],y") == 0 ? ",y" : "");
            ln[uses[j]] = nw;
        }
        if (fp_assert()) {
            done++;                     /* the staging and the load stay */
            s += 3;
            continue;
        }
        /* `sta.b S / (staging) / lda.b S`: A holds S already */
        for (j = s - 1; j >= 0 && !ln[j]; j--)
            ;
        if (j >= 0 && a == s + 4 && strncmp(ln[j], "\tsta.b tcc__lf+", 15) == 0
            && pp_slot(pp_operand(ln[j])) && strncmp(ln[a], "\tlda.b ", 7) == 0
            && strcmp(pp_operand(ln[a]), pp_operand(ln[j])) == 0
            && pp_dp_nz_dead(ln, nl, a))
            ln[a] = 0;
        ln[s] = ln[s + 1] = ln[s + 2] = ln[s + 3] = 0;
        done++;
        s += 3;
    }
    free(live);
    return done;
}

/* A store gone can leave a load gone, and that a store before it. */
static int
slotdead_sweep(char **ln, int nl)
{
    int i, k, pass;

    for (pass = 0; pass < 4 && peephole_slotdead(ln, nl); pass++) {
        peephole(ln, nl);
        for (i = k = 0; i < nl; i++)
            if (ln[i])
                ln[k++] = ln[i];
        nl = k;
    }
    return nl;
}

/* An immediate is encoded at the width the CPU runs it (2026-12-08).
 * `lda #` is two bytes with an 8-bit accumulator and three with a 16-bit
 * one; WLA-DX sizes an immediate from its suffix, else from `.ACCU` /
 * `.INDEX` and the `sep` / `rep` it reads in line order. If encoding and
 * flag differ the CPU runs an operand byte as an opcode: `lda.w #sym`
 * after a byte store's `sep #$20` did, silently, from 2026-02-08 to this
 * guard. Read on the final text of every function, after every text pass:
 *   - the CPU's widths follow `sep` / `rep` and `php` / `plp`, the
 *     assembler's the same without `plp` (it does not follow it);
 *   - an `lda adc sbc cmp and ora eor bit` immediate (X: `ldx ldy cpx cpy`)
 *     is encoded at its suffix's width (`.b`, `.w`), else the assembler's,
 *     and must equal the CPU's;
 *   - a block label is reached with A and X at 16 bits, and so is every
 *     branch or jump to one: the emitter writes `rep #$20` before both,
 *     which is what makes the line order the CPU's order at a label (a `+`
 *     or `-` label stays inside its straight line and is read through).
 * A difference is an internal compiler error, not a ROM that runs an
 * operand. devtools/check_accu_width.py reads the same over the corpus's
 * `.c.asm`, with the widths joined at every label. QBE_WIDTH_FAULT=1 makes
 * emitload write the old `lda.w #` with an 8-bit accumulator (the provoked
 * fault: the build must stop here). */
static void
width_guard(char **ln, int nl)
{
    static const char *aops[] = { "lda", "adc", "sbc", "cmp", "and", "ora", "eor", "bit", 0 };
    static const char *xops[] = { "ldx", "ldy", "cpx", "cpy", 0 };
    static const char *br[] = { "bcc", "bcs", "beq", "bne", "bmi", "bpl", "bvc", "bvs",
        "bra", "brl", "jmp", "jml", 0 };
    int cpu[2] = { 16, 16 }, wla[2] = { 16, 16 }, stk[16][2], sp = 0, i, q, k;
    const char *fname = eq_swap_fn ? eq_swap_fn->name : "?";

    for (i = 0; i < nl; i++) {
        const char *l = ln[i], *op;
        char sfx = 0;
        unsigned bits;

        if (!l)
            continue;
        if (strncmp(l, ".ACCU ", 6) == 0) {
            cpu[0] = wla[0] = atoi(l + 6);
            continue;
        }
        if (strncmp(l, ".INDEX ", 7) == 0) {
            cpu[1] = wla[1] = atoi(l + 7);
            continue;
        }
        if (l[0] == '@' && l[strlen(l) - 1] == ':') {
            if (cpu[0] != 16 || cpu[1] != 16)
                err("internal compiler error: block label %s is reached with an "
                    "%d-bit accumulator and %d-bit index in %s (compiler/qbe/w65816/"
                    "emit.c, width_guard)", l, cpu[0], cpu[1], fname);
            continue;
        }
        l += strspn(l, l[0] == '-' ? "-" : "+");
        if (l[0] != '\t' || strlen(l) < 4)
            continue;
        op = l + 4;
        if (op[0] == '.' && op[1]) {
            sfx = op[1];
            op += 2;
        }
        op += strspn(op, " \t");
        if (strncmp(l, "\tsep", 4) == 0 || strncmp(l, "\trep", 4) == 0) {
            bits = op[0] == '#' && op[1] == '$' ? (unsigned)strtoul(op + 2, 0, 16) : 0x30;
            for (k = 0; k < 2; k++)
                if (bits & (k ? 0x10 : 0x20))
                    cpu[k] = wla[k] = l[1] == 's' ? 8 : 16;
            continue;
        }
        if (strncmp(l, "\tphp", 4) == 0) {
            if (sp < 16) {
                stk[sp][0] = cpu[0];
                stk[sp][1] = cpu[1];
            }
            sp++;
            continue;
        }
        if (strncmp(l, "\tplp", 4) == 0) {
            if (sp > 0 && --sp < 16) {
                cpu[0] = stk[sp][0];
                cpu[1] = stk[sp][1];
            } else
                cpu[0] = cpu[1] = 0;        /* unknown: any immediate refuses */
            continue;
        }
        for (q = 0; br[q]; q++)
            if (strncmp(l + 1, br[q], 3) == 0 && op[0] == '@'
                && (cpu[0] != 16 || cpu[1] != 16))
                err("internal compiler error: `%s` leaves for a block label with an "
                    "%d-bit accumulator in %s (compiler/qbe/w65816/emit.c, width_guard)",
                    l + 1, cpu[0], fname);
        if (op[0] != '#')
            continue;
        for (k = 0; k < 2; k++)
            for (q = 0; (k ? xops : aops)[q]; q++)
                if (strncmp(l + 1, (k ? xops : aops)[q], 3) == 0) {
                    int enc = sfx == 'b' ? 8 : sfx == 'w' ? 16 : sfx ? 0 : wla[k];
                    if (enc != cpu[k])
                        err("internal compiler error: `%s` is encoded %d-bit where the "
                            "%s is %d bits wide, in %s: the CPU would run an operand "
                            "byte as an instruction (compiler/qbe/w65816/emit.c, "
                            "width_guard)", l + 1, enc, k ? "index" : "accumulator",
                            cpu[k], fname);
                }
    }
}

/* A jump within reach is a `bra` (2026-12-11): line i is `\tjmp @T`; when
 * @T is defined once in the function's text and a relative branch from
 * line i reaches it (the same exact bounds as the triple, see above), the
 * line becomes `\tbra @T` IN ln[], so every later bound counts its two
 * bytes. Returns 1 when it did. */
static int
jump_to_bra(char **ln, int nl, int i, int reach_fwd, int reach_back)
{
    const char *target = ln[i] + 5;         /* "@name" */
    size_t tl = strlen(target);
    int k, t = -1, dist;
    char *bra;

    if (tl < 2 || target[strspn(target, "@._abcdefghijklmnopqrstuvwxyz"
                                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")] != 0)
        return 0;                           /* not a plain local label */
    for (k = 0; k < nl; k++)
        if (ln[k] && strncmp(ln[k], target, tl) == 0 && strcmp(ln[k] + tl, ":") == 0) {
            if (t >= 0)
                return 0;                   /* defined twice: which one is unsure */
            t = k;
        }
    if (t < 0)
        return 0;                           /* not in this function's text */
    if (t > i) {
        dist = lines_between(ln, i, t);
        if (dist < 0 || dist > reach_fwd)
            return 0;
    } else {
        dist = lines_between(ln, t, i);
        if (dist < 0 || dist + 2 > reach_back)
            return 0;
    }
    bra = emalloc(tl + 7);
    sprintf(bra, "\tbra %s", target);
    ln[i] = bra;
    return 1;
}

/* A jump to the next instruction is dropped (2026-12-11). A `jmp @T`,
 * `bra @T`, `bxx @T` or `bxx +` whose target is reached through lines that
 * emit no byte (named labels alone, `+`/`-` alone, comments, empty lines,
 * `.ACCU`/`.INDEX`) lands where the processor goes anyway: a jump changes
 * no register and no flag, so the line goes. A named target must be
 * defined once in the function's text; `bxx +` takes the first `+` line,
 * which is its own target. Measured on the examples and the library (192
 * `.c.asm`): 53 of 1801 local jumps went to the next instruction (the
 * empty branch of an `if`, a `switch` default placed after its test).
 * QBE_NO_JUMP_NEXT=1 keeps them. Returns 1 when it dropped the line. */
static int
zero_byte_line(const char *p)
{
    if (!p || *p == 0 || *p == ';')
        return 1;
    if (*p == '+' || *p == '-') {
        while (*p == '+' || *p == '-')
            p++;
        return *p == 0;
    }
    if (*p == '\t' || *p == ' ') {
        while (*p == '\t' || *p == ' ')
            p++;
        return *p == 0 || *p == ';' || strncmp(p, ".ACCU", 5) == 0
               || strncmp(p, ".INDEX", 6) == 0;
    }
    if (*p == '@' || *p == '_' || (*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z')) {
        const char *c = strchr(p, ':');
        return c && c[1] == 0 && strcspn(p, " \t;") > (size_t)(c - p);
    }
    return 0;
}

static int
jump_to_next(char **ln, int nl, int i)
{
    const char *p = ln[i], *target;
    size_t tl;
    int k, t = -1;

    if (p[0] != '\t')
        return 0;
    if (strncmp(p, "\tjmp @", 6) == 0 || strncmp(p, "\tbra @", 6) == 0)
        target = p + 5;
    else if (p[4] == ' ' && (strncmp(p + 1, "bcc", 3) == 0 || strncmp(p + 1, "bcs", 3) == 0
                             || strncmp(p + 1, "beq", 3) == 0 || strncmp(p + 1, "bne", 3) == 0
                             || strncmp(p + 1, "bmi", 3) == 0 || strncmp(p + 1, "bpl", 3) == 0
                             || strncmp(p + 1, "bvc", 3) == 0 || strncmp(p + 1, "bvs", 3) == 0))
        target = p + 5;
    else
        return 0;
    if (strcmp(target, "+") == 0) {
        for (k = i + 1; k < nl; k++) {
            if (ln[k] && ln[k][0] == '+' && ln[k][1] != '+') {
                ln[i] = 0;
                return 1;
            }
            if (!zero_byte_line(ln[k]))
                return 0;
        }
        return 0;
    }
    tl = strlen(target);
    if (tl < 2 || target[0] != '@'
        || target[strspn(target, "@._abcdefghijklmnopqrstuvwxyz"
                         "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")] != 0)
        return 0;
    for (k = 0; k < nl; k++)
        if (ln[k] && strncmp(ln[k], target, tl) == 0 && strcmp(ln[k] + tl, ":") == 0) {
            if (t >= 0)
                return 0;
            t = k;
        }
    if (t <= i)
        return 0;
    for (k = i + 1; k < t; k++)
        if (!zero_byte_line(ln[k]))
            return 0;
    ln[i] = 0;
    return 1;
}

/* A compare repeated across one branch is dropped (2026-12-11). Line i is
 * `\tcmp`, `\tcpx` or `\tcpy`; when the lines after it are, in order, lines
 * that emit no byte, at most ONE conditional branch (bcc bcs beq bne bmi
 * bpl bvc bvs: not bra, not jmp), lines that emit no byte, then a line
 * textually identical to line i, that second compare goes. No branch at all
 * is the case of a branch jump_to_next drops in the same sweep (`cmp #165 /
 * beq @next / @next: cmp #165`, sa1IsReady): a sweep reaching the first
 * compare before the branch takes it anyway, so the rule says so. A branch
 * changes no
 * register, no flag and no memory, so the second compare reads the same
 * register and the same operand and sets N, Z and C as the first left them.
 * The way in through the fall-through is the only one: every line between
 * the two that is not the branch must be a comment, an empty line or a
 * named `@` label that no other line of the function's text names (nor the
 * jump tables' text), and a `+`/`-` label, a `.ACCU`/`.INDEX` (the
 * assembler's width), any other label refuse. The operand must be an
 * immediate or a stack slot (`N,s`): memory the program reads again may
 * have changed (a `volatile` global, an I/O register, written by an
 * interrupt between the two reads), and the text does not say which. Measured on the
 * examples and the library (192 `.c.asm`, cproc already testing a switch
 * leaf for equality alone): 34 compares dropped, the second compare of a
 * switch's inner node (`cmp #k / beq @case / @switch_ne: cmp #k / bcc`)
 * and four `cmp #165` of sa1IsReady; the C functions of the example ROMs
 * 39 bytes shorter, 9 of 67 ROMs change. It runs in the sweeps of
 * relax_branches, after every text rule (none after it may count on the
 * second compare) and with the branch decisions: dropping a line only
 * shortens the text, so a reach decided before stays true and the next
 * sweep counts it out. QBE_NO_CMP_REPEAT=1 keeps them. Returns 1 when it
 * dropped a line. */
static int
label_char(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
           || c == '_' || c == '.';
}

static int
label_named_elsewhere(char **ln, int nl, int def, const char *name, size_t nlen)
{
    int k;
    const char *s, *e;

    /* `name` is the label's line: only its first nlen bytes are the name
     * (the first version searched for the whole line, `:` included, and
     * found no `bra @mid.9`: check cmp_repeat_ref) */
    for (k = 0; k < nl; k++) {
        if (k == def || !ln[k])
            continue;
        for (s = ln[k], e = s + strlen(s); s + nlen <= e; s++)
            if (memcmp(s, name, nlen) == 0 && !label_char(s[nlen]))
                return 1;
    }
    if (jt_tail && jt_tail_len)
        for (s = jt_tail, e = jt_tail + jt_tail_len; s + nlen <= e; s++)
            if (memcmp(s, name, nlen) == 0 && (s + nlen == e || !label_char(s[nlen])))
                return 1;
    return 0;
}

static int
cmp_repeat_operand_ok(const char *p)
{
    const char *op;

    /* `\tcmp`, `\tcpx`, `\tcpy`, an optional width suffix, one space */
    op = p + 4;
    if (op[0] == '.' && (op[1] == 'b' || op[1] == 'w' || op[1] == 'l'))
        op += 2;
    if (*op != ' ')
        return 0;
    op++;
    if (*op == '#')
        return op[1] != 0;
    if (*op >= '0' && *op <= '9') {         /* N,s */
        while (*op >= '0' && *op <= '9')
            op++;
        return strcmp(op, ",s") == 0;
    }
    /* A named symbol is refused too (session review, 2026-12-11): the C
     * may read a `volatile` global twice (`if (x == g) ... else if (x <
     * g)`), and an interrupt may change it between the reads; the text
     * does not say which symbol is volatile. Check cmp_repeat_sym. */
    return 0;
}

static int
cmp_repeat(char **ln, int nl, int i)
{
    const char *p = ln[i], *q;
    int k, branches = 0;

    if (strncmp(p, "\tcmp", 4) != 0 && strncmp(p, "\tcpx", 4) != 0
        && strncmp(p, "\tcpy", 4) != 0)
        return 0;
    if (!cmp_repeat_operand_ok(p))
        return 0;
    for (k = i + 1; k < nl; k++) {
        q = ln[k];
        if (!q || *q == 0 || *q == ';')
            continue;
        if (*q == '\t' || *q == ' ') {
            const char *s = q;
            while (*s == '\t' || *s == ' ')
                s++;
            if (*s == 0 || *s == ';')
                continue;
            if (q[0] == '\t' && strcmp(q, p) == 0)
                break;                      /* the second compare */
            if (q[0] == '\t' && strlen(q) > 5 && q[4] == ' ' && branches == 0
                && (strncmp(q + 1, "bcc", 3) == 0 || strncmp(q + 1, "bcs", 3) == 0
                    || strncmp(q + 1, "beq", 3) == 0 || strncmp(q + 1, "bne", 3) == 0
                    || strncmp(q + 1, "bmi", 3) == 0 || strncmp(q + 1, "bpl", 3) == 0
                    || strncmp(q + 1, "bvc", 3) == 0 || strncmp(q + 1, "bvs", 3) == 0)) {
                branches++;
                continue;
            }
            return 0;                       /* an instruction, `.ACCU`, `.INDEX` */
        }
        if (*q == '@') {
            const char *c = strchr(q, ':');
            size_t nlen;
            if (!c || c[1] != 0)
                return 0;
            nlen = (size_t)(c - q);
            if (strcspn(q, " \t;") < nlen || nlen < 2)
                return 0;
            if (label_named_elsewhere(ln, nl, k, q, nlen))
                return 0;                   /* another way in */
            continue;
        }
        return 0;                           /* `+`/`-`, any other label */
    }
    if (k >= nl)
        return 0;
    ln[k] = 0;
    return 1;
}

/* A jump to a bare return is the return (2026-12-11). Line i is `\tjmp @L`
 * or `\tbra @L` (an unconditional jump: not the middle of a `bxx + / jmp
 * @L / +` triple, which is conditional), @L is defined once in the
 * function's text, and the block it opens is `rtl` alone, or `txa` / `tya`
 * then `rtl`, with only comments and empty lines among them (labels before
 * the first instruction, any other label refuses). A jump changes no
 * register, no flag, no memory and not the stack pointer, so running the
 * block's lines in its place is the same program: line i becomes them
 * (`rtl` 1 byte and 6 cycles, against jmp 3 + rtl; `txa / rtl` 2 bytes).
 * A function with a frame restores it before its `rtl`: such a block is
 * not `rtl` alone, and a block that is was reached with the stack as the
 * jump left it either way. Not taken when @L is reached from line i
 * through lines that emit no byte (jump_to_next drops that jump). The
 * function's text is one function (one section, `.ENDS` included), so the
 * copy never crosses into another. A jump to a block that is itself such a
 * jump, made a copy, is taken at the next round (at most 8). It runs after
 * jt_rewrite and width_guard, before the sweeps: the guard has read every
 * jump to a block label with A and X at 16 bits, as at the label itself, so
 * the copy runs at the widths the block ran at (`txa`, `tya` and `rtl`
 * carry no immediate and change no width); a copy never makes the text
 * longer, and no reach is decided yet.
 * A block left with no way in by the copies stays, labels and lines: not
 * removed, because no such block was met on the examples, the library or
 * 40 000 difftest-stmt programs (a join is laid out after one of its
 * predecessors), so nothing would prove the removal (hypothesis: it can
 * occur; it costs bytes, never correctness).
 * `lda #k / rtl` is not taken: 4 bytes in place of a 2- or 3-byte jump,
 * a gain only if the block then goes, and measured on the examples and the
 * library (192 `.c.asm`), each such block reached by a single jump is also
 * reached by the fall-through. QBE_NO_TAIL_RTL=1 keeps the jumps. Returns
 * the number of jumps it replaced. */
static int
tail_rtl_body(char **ln, int nl, int t, int *body, int *nbody)
{
    int k, n = 0;

    for (k = t + 1; k < nl; k++) {
        const char *q = ln[k];
        if (!q || *q == 0 || *q == ';')
            continue;
        if (q[0] == '\t') {
            const char *s = q + strspn(q, "\t ");
            if (*s == 0 || *s == ';')
                continue;
            if (strcmp(q, "\trtl") == 0
                || (n == 0 && (strcmp(q, "\ttxa\n\trtl") == 0
                               || strcmp(q, "\ttya\n\trtl") == 0))) {
                body[n++] = k;              /* (a copy written by this pass) */
                break;
            }
            if (n == 0 && (strcmp(q, "\ttxa") == 0 || strcmp(q, "\ttya") == 0)) {
                body[n++] = k;
                continue;
            }
            return 0;
        }
        if (n == 0 && q[0] == '@' && zero_byte_line(q))
            continue;                       /* another label of the group */
        return 0;
    }
    if (k >= nl)
        return 0;
    *nbody = n;
    return 1;
}

static int
tail_rtl_label(char **ln, int nl, const char *target, size_t tl)
{
    int k, t = -1;

    if (tl < 2 || target[0] != '@'
        || target[strspn(target, "@._abcdefghijklmnopqrstuvwxyz"
                         "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")] != 0)
        return -1;
    for (k = 0; k < nl; k++)
        if (ln[k] && strncmp(ln[k], target, tl) == 0 && strcmp(ln[k] + tl, ":") == 0) {
            if (t >= 0)
                return -1;                  /* defined twice */
            t = k;
        }
    return t;
}

static int
tail_rtl(char **ln, int nl)
{
    int i, k, t, done = 0, body[2], nbody, round, changed;

    /* a jump to a jump to a return becomes the return at the next round */
    for (round = 0, changed = 1; changed && round < 8; round++) {
        changed = 0;
        for (i = 0; i < nl; i++) {
            const char *target, *prev;
            char *copy;
            size_t tl;

            if (!ln[i] || (strncmp(ln[i], "\tjmp @", 6) != 0
                           && strncmp(ln[i], "\tbra @", 6) != 0))
                continue;
            for (k = i - 1; k >= 0 && !ln[k]; k--)
                ;
            prev = k >= 0 ? ln[k] : "";
            if (i + 1 < nl && ln[i + 1] && ln[i + 1][0] == '+' && inverted_branch(prev))
                continue;                   /* a triple's middle: conditional */
            target = ln[i] + 5;
            tl = strlen(target);
            t = tail_rtl_label(ln, nl, target, tl);
            if (t < 0 || !tail_rtl_body(ln, nl, t, body, &nbody))
                continue;
            if (t > i) {
                for (k = i + 1; k < t && zero_byte_line(ln[k]); k++)
                    ;
                if (k == t)
                    continue;               /* jump_to_next's: it goes whole */
            }
            copy = emalloc(strlen(ln[body[0]]) + (nbody > 1 ? strlen(ln[body[1]]) + 1 : 0) + 1);
            strcpy(copy, ln[body[0]]);
            if (nbody > 1) {
                strcat(copy, "\n");
                strcat(copy, ln[body[1]]);
            }
            if (getenv("QBE_DBG_TAIL_RTL"))
                fprintf(stderr, "tail-rtl %s: %s\n", target, copy[1] == 'r' ? "rtl" : "t?a / rtl");
            ln[i] = copy;
            changed = 1;
            done++;
        }
    }
    return done;
}

/* A conditional jump to a bare return is the return too (2026-12-12). The
 * triple `bxx + / jmp @L / +` (or `bra @L` in the middle) that the sweeps
 * left long, @L defined once in the function's text and opening `rtl` alone
 * (tail_rtl_body, labels and comments before it), becomes `bxx + / rtl /
 * +`: the middle runs only when bxx is not taken, and a jump changes no
 * register, flag, memory nor stack pointer, so running the `rtl` in its
 * place is the same program; `bxx +` still skips one line, now 1 byte (5
 * bytes for the triple against 3; 4 against 3 with a `bra`). Run only once
 * the sweeps have reached their fixed point: a triple they shorten is 2
 * bytes, better than 3, so the shortened ones are never touched; the copy
 * only shortens the text, so every reach decided stays true, and the sweeps
 * run again for what it brings within reach. `txa` / `tya` then `rtl` is
 * not taken (the brief of the lot: bare `rtl`; 4 bytes against 5, against 4
 * with a `bra`). QBE_NO_TAIL_RTL=1 turns it off with tail_rtl. Returns the
 * number of triples rewritten. */
static int
tail_rtl_cond(char **ln, int nl)
{
    int i, t, body[2], nbody, done = 0;

    for (i = 0; i + 2 < nl; i++) {
        const char *target;
        char *copy;

        if (!ln[i] || !ln[i + 1] || !ln[i + 2] || !inverted_branch(ln[i])
            || (strncmp(ln[i + 1], "\tjmp @", 6) != 0
                && strncmp(ln[i + 1], "\tbra @", 6) != 0)
            || strcmp(ln[i + 2], "+") != 0)
            continue;
        target = ln[i + 1] + 5;
        t = tail_rtl_label(ln, nl, target, strlen(target));
        if (t < 0 || !tail_rtl_body(ln, nl, t, body, &nbody)
            || nbody != 1 || strcmp(ln[body[0]], "\trtl") != 0)
            continue;
        if (getenv("QBE_DBG_TAIL_RTL"))
            fprintf(stderr, "tail-rtl %s: conditional rtl\n", target);
        copy = emalloc(5);
        strcpy(copy, "\trtl");
        ln[i + 1] = copy;
        done++;
    }
    return done;
}

/* Two stack releases in a row are one (2026-12-12). After a call the
 * emitter releases the arguments with `tsa / clc / adc.w #N / tas` (void
 * call) or `tax / tsa / clc / adc.w #N / tas / txa` (a result in A), or with
 * `plx` per word for 2 or 4 bytes; the epilogue releases the frame the same
 * way. The last call of a function is then released, and the frame right
 * after it, by two sequences with nothing between them. Merged (only
 * comments and empty lines between, any other line refuses: a label, a
 * directive, an instruction):
 *
 *   V a + V b      -> V a+b      V = tsa / clc / adc.w #N / tas
 *   R a + R b      -> R a+b      R = tax / V / txa
 *   R a + V b      -> tax / V a+b
 *   plx + R b      -> R b+2
 *   plx + V b      -> V b+2      when X is dead after
 *   V a + plx      -> V a+2      when X is dead after
 *   R a + plx      -> R a+2      when X is dead after
 *
 * Why each is the same program. The stack lives in bank $00 below $2000
 * (crt0) and each add releases bytes that were pushed, so S + a + b never
 * passes $FFFF nor $7FFF: neither add carries nor overflows, C = 0 and
 * V = 0 after the one add as after the two, and N, Z come from the same A
 * (the final S). R + R: after the first `txa`, A = X, and `tax` copies it
 * back, so X and A leave unchanged. R + V: the second `tsa` overwrites the
 * first `txa`'s A and the `adc` its flags; the `tax` stays, X is the same.
 * plx + R: the `tax` overwrites what `plx` put in X, and the stack moves by
 * the same 2 bytes (a `plx` reads memory that nothing reads afterwards: the
 * byte is released either way). The other three leave X different (the
 * word pulled, or X unchanged), so they are taken only when X is dead after
 * them: the next instruction (comments skipped) is `rtl` (X is
 * caller-saved, ABI.md) or writes X without reading it (`ldx`, `tax`,
 * `tsx`, `tyx`, `plx`); anything else, labels and branches included,
 * refuses. A merge can make a new pair: the same place is tried again.
 * Only lines are removed and one `adc.w` rewritten, and nothing between
 * the two sequences moves: every `N,s` outside them reads the same slot.
 * Two or more `plx` alone stay (2 bytes for 4, fewer than the 6 of V).
 * QBE_NO_POP_MERGE=1 turns it off (byte-identical output),
 * QBE_DBG_POP_MERGE=1 names each merge. Returns the number of merges. */
static int
pm_next(char **ln, int nl, int i)
{
    for (i++; i < nl; i++) {
        const char *s;
        if (!ln[i])
            continue;
        s = ln[i] + strspn(ln[i], "\t ");
        if (*s == 0 || *s == ';')
            continue;
        break;
    }
    return i;
}

/* At line i: a release. Returns its kind ('V', 'R', 'P' for plx, 0 for
 * none), its bytes in *n, the line of its `adc` in *adc (V, R), the line
 * after it in *end (pm_next of its last line), and its lines in at[]. */
static int
pm_parse(char **ln, int nl, int i, int *n, int *adc, int *end, int at[6])
{
    int k = i, c = 0, r = 0, v;
    char *e;

    if (i >= nl || !ln[i])
        return 0;
    if (strcmp(ln[i], "\tplx") == 0) {
        *n = 2;
        at[0] = i;
        *end = pm_next(ln, nl, i);
        return 'P';
    }
    if (strcmp(ln[k], "\ttax") == 0) {
        r = 1;
        at[c++] = k;
        k = pm_next(ln, nl, k);
    }
    if (k >= nl || strcmp(ln[k], "\ttsa") != 0)
        return 0;
    at[c++] = k;
    k = pm_next(ln, nl, k);
    if (k >= nl || strcmp(ln[k], "\tclc") != 0)
        return 0;
    at[c++] = k;
    k = pm_next(ln, nl, k);
    if (k >= nl || strncmp(ln[k], "\tadc.w #", 8) != 0)
        return 0;
    v = (int)strtol(ln[k] + 8, &e, 10);
    if (e == ln[k] + 8 || *e != 0 || v <= 0 || v > 0x7FFF)
        return 0;
    *adc = k;
    at[c++] = k;
    k = pm_next(ln, nl, k);
    if (k >= nl || strcmp(ln[k], "\ttas") != 0)
        return 0;
    at[c++] = k;
    k = pm_next(ln, nl, k);
    if (r) {
        if (k >= nl || strcmp(ln[k], "\ttxa") != 0)
            return 0;
        at[c++] = k;
        k = pm_next(ln, nl, k);
    }
    *n = v;
    *end = k;
    return r ? 'R' : 'V';
}

/* X is dead at line k (see above). */
static int
pm_x_dead(char **ln, int nl, int k)
{
    if (k >= nl)
        return 0;
    return strcmp(ln[k], "\trtl") == 0 || pp_is(ln[k], "ldx") || pp_is(ln[k], "tax")
        || pp_is(ln[k], "tsx") || pp_is(ln[k], "tyx") || pp_is(ln[k], "plx");
}

static int
peephole_pop_merge(char **ln, int nl)
{
    int i, done = 0, round;

    /* to the fixed point: a merge can make a new pair, before or at i */
    for (round = 0; round < 64; round++) {
        int merged = 0;
        for (i = 0; i < nl; i++) {
            int k, k1, k2, n1, n2, adc1, adc2, end1, end2, at1[6], at2[6], keep, x, sum;
            char *nw;

            adc1 = adc2 = -1;
            k1 = pm_parse(ln, nl, i, &n1, &adc1, &end1, at1);
            if (!k1)
                continue;
            k2 = pm_parse(ln, nl, end1, &n2, &adc2, &end2, at2);
            if (!k2)
                continue;
            sum = n1 + n2;
            if (sum > 0x7FFF)
                continue;
            /* keep: which sequence's lines stay (its adc rewritten);
             * x: whether X must be dead after the pair */
            if (k1 == 'V' && k2 == 'V')
                keep = 1, x = 0;
            else if (k1 == 'R' && k2 == 'R')
                keep = 1, x = 0;
            else if (k1 == 'R' && k2 == 'V')
                keep = 2, x = 0;        /* the first tax + the second V */
            else if (k1 == 'P' && k2 == 'R')
                keep = 2, x = 0;
            else if (k1 == 'P' && k2 == 'V')
                keep = 2, x = 1;
            else if (k1 == 'V' && k2 == 'P')
                keep = 1, x = 1;
            else if (k1 == 'R' && k2 == 'P')
                keep = 1, x = 1;
            else
                continue;               /* P + P, V + R */
            if (x && !pm_x_dead(ln, nl, end2))
                continue;
            if (getenv("QBE_DBG_POP_MERGE"))
                fprintf(stderr, "pop-merge %c%d + %c%d -> %d\n", k1, n1, k2, n2, sum);
            nw = emalloc(16);
            sprintf(nw, "\tadc.w #%d", sum);
            if (keep == 1) {
                ln[adc1] = nw;
                for (k = 0; k < (k2 == 'P' ? 1 : k2 == 'R' ? 6 : 4); k++)
                    ln[at2[k]] = 0;
            } else {
                ln[adc2] = nw;
                /* the first R keeps its tax (X = the result, as before) */
                for (k = (k1 == 'R'); k < (k1 == 'P' ? 1 : k1 == 'R' ? 6 : 4); k++)
                    ln[at1[k]] = 0;
            }
            merged++;
        }
        if (!merged)
            break;
        done += merged;
    }
    return done;
}

/* The release of a call waits for the next release (2026-12-12). After
 * `jsl` the emitter releases the call's arguments at once (a release of
 * peephole_pop_merge: V, R, or one or more `plx`); when the same straight
 * line of text reaches another V or R release (the next call's, or the
 * epilogue's), the first one can go and its bytes are added to that one.
 * Between the two (the window) the stack pointer is then n1 bytes lower,
 * nothing else changes: the released bytes were the old arguments, which
 * nothing reads again, and no data moves. So:
 *
 *   - every `N,s` / `(N,s),y` of the window that reaches above the bytes
 *     the window pushed itself (N > depth, depth counted with pha / pea /
 *     phk / pla / plx and the accumulator's width) reads N + n1; one that
 *     reaches only the window's own pushes stays; one that straddles the
 *     two, or would pass 255 (the stack-relative operand is a byte),
 *     refuses;
 *   - what the dropped release left behind must be dead: A (V sets it to
 *     the new S), X (R puts the result there, plx the pulled word), the
 *     flags (V and R: N Z C V; plx: N Z). Each is dead when, walking the
 *     window and then the second release in order, it is written before
 *     anything reads it; a `jsl` writes A, X and every flag (caller-saved,
 *     ABI.md). X still live after a second V must be dead after it
 *     (pm_x_dead).
 *
 * Every line of the window must be an instruction of a closed list (loads,
 * stores, pushes and pulls named above, transfers but those of S, ALU and
 * shifts, compares, clc / sec, `bit`, `xba`, `jsl`, `rep` / `sep #$20`);
 * a label, a branch, a jump, `rtl`, a directive, a transfer from or to S
 * (an address of a local is computed from it), any other stack form, or
 * an instruction not in the list refuses. The width of A is 16 bits after
 * a V or R release (`adc.w`); after `plx` it is unknown until a `rep` or
 * `sep #$20`, and any width-dependent line before refuses. At most 128
 * bytes wait. A release that took the bytes of another is tried again
 * against the next one (chains). QBE_NO_POP_DEFER=1 turns it off
 * (byte-identical output), QBE_DBG_POP_DEFER=1 names each deferral,
 * QBE_POP_DEFER_FAULT=1 is the provoked fault (the `N,s` of the window are
 * not adjusted). Returns the number of releases removed. */
enum { PD_N = 1, PD_Z = 2, PD_C = 4, PD_V = 8, PD_NZ = 3, PD_ALL = 15 };

typedef struct {
    int ra, wa, rx, wx, rf, wf;
    int push;           /* bytes pushed (+) or pulled (-); 99: A-sized */
    int wide;           /* 1: width matters (pha, pla, N,s) */
} PdIns;

static int
pd_class(const char *l, PdIns *c)
{
    const char *op;
    char mn[4];
    int acc;

    memset(c, 0, sizeof *c);
    if (!l || l[0] != '\t' || !l[1] || !l[2] || !l[3]
        || (l[4] && l[4] != ' ' && l[4] != '.'))
        return 0;
    memcpy(mn, l + 1, 3);
    mn[3] = 0;
    op = pp_operand(l);
    acc = *op == 0 || strcmp(op, "a") == 0;
    if (strstr(op, ",x") || strstr(op, ",X"))
        c->rx = 1;
#define PD(m) (strcmp(mn, m) == 0)
    if (PD("lda"))
        c->wa = 1, c->wf = PD_NZ;
    else if (PD("ldx"))
        c->wx = 1, c->wf = PD_NZ;
    else if (PD("ldy"))
        c->wf = PD_NZ;
    else if (PD("sta"))
        c->ra = 1;
    else if (PD("stx"))
        c->rx = 1;
    else if (PD("sty") || PD("stz"))
        ;
    else if (PD("pha"))
        c->ra = 1, c->push = 99, c->wide = 1;
    else if (PD("pea"))
        c->push = 2;
    else if (PD("phk"))
        c->push = 1;
    else if (PD("pla"))
        c->wa = 1, c->wf = PD_NZ, c->push = -99, c->wide = 1;
    else if (PD("plx"))
        c->wx = 1, c->wf = PD_NZ, c->push = -2;
    else if (PD("tax"))
        c->ra = 1, c->wx = 1, c->wf = PD_NZ;
    else if (PD("tay"))
        c->ra = 1, c->wf = PD_NZ;
    else if (PD("txa"))
        c->rx = 1, c->wa = 1, c->wf = PD_NZ;
    else if (PD("tya"))
        c->wa = 1, c->wf = PD_NZ;
    else if (PD("txy"))
        c->rx = 1, c->wf = PD_NZ;
    else if (PD("tyx"))
        c->wx = 1, c->wf = PD_NZ;
    else if (PD("inx") || PD("dex"))
        c->rx = 1, c->wx = 1, c->wf = PD_NZ;
    else if (PD("iny") || PD("dey"))
        c->wf = PD_NZ;
    else if (PD("clc") || PD("sec"))
        c->wf = PD_C;
    else if (PD("adc") || PD("sbc"))
        c->ra = 1, c->wa = 1, c->rf = PD_C, c->wf = PD_ALL;
    else if (PD("and") || PD("ora") || PD("eor"))
        c->ra = 1, c->wa = 1, c->wf = PD_NZ;
    else if (PD("cmp"))
        c->ra = 1, c->wf = PD_NZ | PD_C;
    else if (PD("cpx"))
        c->rx = 1, c->wf = PD_NZ | PD_C;
    else if (PD("cpy"))
        c->wf = PD_NZ | PD_C;
    else if (PD("bit"))
        c->ra = 1, c->wf = op[0] == '#' ? PD_Z : PD_NZ | PD_V;
    else if (PD("asl") || PD("lsr")) {
        if (acc)
            c->ra = 1, c->wa = 1;
        c->wf = PD_NZ | PD_C;
    } else if (PD("rol") || PD("ror")) {
        if (acc)
            c->ra = 1, c->wa = 1;
        c->rf = PD_C, c->wf = PD_NZ | PD_C;
    } else if (PD("inc") || PD("dec")) {
        if (acc)
            c->ra = 1, c->wa = 1;
        c->wf = PD_NZ;
    } else if (PD("xba"))
        c->ra = 1, c->wa = 1, c->wf = PD_NZ;
    else if (PD("jsl")) {
        if (strchr(op, '[') || strchr(op, '('))
            return 0;
        c->wa = 1, c->wx = 1, c->wf = PD_ALL;
    } else if (PD("rep") || PD("sep")) {
        if (strcmp(op, "#$20") != 0)
            return 0;
    } else
        return 0;
#undef PD
    return 1;
}

/* A stack operand: `N,s` (*ind 0) or `(N,s),y` (*ind 1) -> N; -1 for no
 * `,s` in the operand, -2 for a form not understood. */
static int
pd_slot(const char *op, int *ind)
{
    const char *p = op;
    char *e;
    long n;

    if (!strstr(op, ",s") && !strstr(op, ",S"))
        return -1;
    *ind = 0;
    if (*p == '(') {
        *ind = 1;
        p++;
    }
    if (*p < '0' || *p > '9')
        return -2;
    n = strtol(p, &e, 10);
    if (*ind ? strcmp(e, ",s),y") != 0 : strcmp(e, ",s") != 0)
        return -2;
    return n >= 0 && n <= 255 ? (int)n : -2;
}

/* The release right after line `jsl` at i: kind V, R or P (a run of
 * plx), its bytes, its lines (at most 6 for V / R, 8 plx). */
static int
pd_release(char **ln, int nl, int i, int *n, int *adc, int *end, int at[8], int *nat)
{
    int k = pm_next(ln, nl, i), kind;

    if (k >= nl)
        return 0;
    if (strcmp(ln[k], "\tplx") == 0) {
        int c = 0;
        while (k < nl && strcmp(ln[k], "\tplx") == 0 && c < 8) {
            at[c++] = k;
            k = pm_next(ln, nl, k);
        }
        *n = 2 * c;
        *nat = c;
        *end = k;
        return 'P';
    }
    kind = pm_parse(ln, nl, k, n, adc, end, at);
    if (kind != 'V' && kind != 'R')
        return 0;
    *nat = kind == 'R' ? 6 : 4;
    return kind;
}

static int
peephole_pop_defer(char **ln, int nl)
{
    int i, done = 0, fault = getenv("QBE_POP_DEFER_FAULT") != 0;
    int *fix = emalloc(nl * sizeof *fix), *fixn = emalloc(nl * sizeof *fixn);

    for (i = 0; i < nl; i++) {
        int k1, n1, adc1 = -1, end1, at1[8], nat1, k, k2, n2, adc2 = -1, end2, at2[8];
        int needA, needX, needF, depth = 0, a8, nfix = 0, ok = 1, sum;
        PdIns c;

        if (!ln[i] || strncmp(ln[i], "\tjsl ", 5) != 0)
            continue;
        k1 = pd_release(ln, nl, i, &n1, &adc1, &end1, at1, &nat1);
        if (!k1)
            continue;
        needA = k1 == 'V';
        needX = k1 != 'V';
        needF = k1 == 'P' ? PD_NZ : PD_ALL;
        a8 = k1 == 'P' ? -1 : 0;
        for (k = end1; ; k = pm_next(ln, nl, k)) {
            int ind, s, w;
            if (k >= nl) {
                ok = 0;
                break;
            }
            k2 = pm_parse(ln, nl, k, &n2, &adc2, &end2, at2);
            if (k2 == 'V' || k2 == 'R')
                break;
            if (!pd_class(ln[k], &c)) {
                ok = 0;
                break;
            }
            if (pp_is(ln[k], "rep"))
                a8 = 0;
            else if (pp_is(ln[k], "sep"))
                a8 = 1;
            s = pd_slot(pp_operand(ln[k]), &ind);
            if (s == -2 || ((s >= 0 || c.wide) && a8 < 0)) {
                ok = 0;
                break;
            }
            if (s >= 0) {
                w = ind ? 2 : a8 ? 1 : 2;
                if (s + w - 1 <= depth)
                    ;                   /* the window's own pushes */
                else if (s <= depth || s + n1 > 255) {
                    ok = 0;
                    break;
                } else {
                    fix[nfix] = k;
                    fixn[nfix++] = s + n1;
                }
            }
            /* reads before writes */
            if ((c.ra && needA) || (c.rx && needX) || (c.rf & needF)) {
                ok = 0;
                break;
            }
            if (c.wa)
                needA = 0;
            if (c.wx)
                needX = 0;
            needF &= ~c.wf;
            if (c.push == 99 || c.push == -99)
                depth += (c.push > 0 ? 1 : -1) * (a8 ? 1 : 2);
            else
                depth += c.push;
            if (depth < 0) {
                ok = 0;                 /* would pull the bytes that wait */
                break;
            }
        }
        if (!ok)
            continue;
        if (k2 == 'R') {
            if (needA)
                continue;               /* its tax reads A */
        } else if (needX && !pm_x_dead(ln, nl, end2))
            continue;
        sum = n1 + n2;
        if (n1 > 128 || sum > 0x7FFF)
            continue;
        if (getenv("QBE_DBG_POP_DEFER"))
            fprintf(stderr, "pop-defer %c%d to %c%d -> %d (%d stack operands)\n",
                    k1, n1, k2, n2, sum, nfix);
        for (k = 0; k < nfix && !fault; k++) {
            const char *l = ln[fix[k]], *op = pp_operand(l);
            char *nw = emalloc(strlen(l) + 8);
            int ind = op[0] == '(';
            sprintf(nw, "%.*s%s%d%s", (int)(op - l), l, ind ? "(" : "", fixn[k],
                    ind ? ",s),y" : ",s");
            ln[fix[k]] = nw;
        }
        {
            char *nw = emalloc(16);
            sprintf(nw, "\tadc.w #%d", sum);
            ln[adc2] = nw;
        }
        for (k = 0; k < nat1; k++)
            ln[at1[k]] = 0;
        done++;
    }
    free(fix);
    free(fixn);
    return done;
}

static void
relax_branches(FILE *in, FILE *out)
{
    long size;
    char *buf, *p, **ln;
    int nl = 0, cap = 0, i, k, t, dist, shared;
    int one_pass, reach_fwd, reach_back, sweeps, changed, ok, use_bra, use_next, use_cmprep;
    const char *inv, *target;
    size_t tl;

    fflush(in);
    size = ftell(in);
    rewind(in);
    buf = emalloc(size + 1);
    if (fread(buf, 1, size, in) != (size_t)size)
        die("short branches: cannot read the function back");
    buf[size] = 0;
    xy_text_base = buf;     /* G1 probe: offsets into the staged text */
    xy_text_size = size;
    ln = 0;
    for (p = buf; *p; ) {
        if (nl == cap) {
            char **bigger = emalloc((cap ? cap * 2 : 256) * sizeof *ln);
            if (ln)
                memcpy(bigger, ln, nl * sizeof *ln);
            free(ln);
            ln = bigger;
            cap = cap ? cap * 2 : 256;
        }
        ln[nl++] = p;
        p = strchr(p, '\n');
        if (!p)
            break;
        *p++ = 0;
    }
    if (!getenv("QBE_NO_PEEPHOLE")
        && (peephole(ln, nl) + (getenv("QBE_NO_PEEP_LATE") ? 0 : peephole_late(ln, nl)))) {
        /* close the gaps: the branch pass below looks at adjacent lines */
        for (i = k = 0; i < nl; i++)
            if (ln[i])
                ln[k++] = ln[i];
        nl = k;
    }
    if (!getenv("QBE_NO_PEEPHOLE") && peephole_loop_x(ln, nl)) {
        for (i = k = 0; i < nl; i++)
            if (ln[i])
                ln[k++] = ln[i];
        nl = k;
    }
    if (xy_rule_probe) {
        /* G1 probe: only what the loop rule takes was asked (xy_lr_*) */
        free(ln);
        free(buf);
        xy_text_base = 0;
        return;
    }
    if (!getenv("QBE_NO_PEEPHOLE") && (peephole_fuse_indexed(ln, nl) + peephole_forward_store(ln, nl)
                                       + peephole_xflow(ln, nl))) {
        for (i = k = 0; i < nl; i++)
            if (ln[i])
                ln[k++] = ln[i];
        nl = k;
        /* what the two rules left behind is the first pass's to take: a
         * store read back at once, a load nobody reads */
        if (peephole(ln, nl)) {
            for (i = k = 0; i < nl; i++)
                if (ln[i])
                    ln[k++] = ln[i];
            nl = k;
        }
    }
    if (!getenv("QBE_NO_PEEPHOLE"))
        nl = slotdead_sweep(ln, nl);
    if (!getenv("QBE_NO_PEEPHOLE") && peephole_dec_loop(ln, nl)) {
        /* the rule writes `beq + / jmp @B / +` as one line: split it */
        int extra = 0;
        char **wide;
        for (i = 0; i < nl; i++)
            if (ln[i])
                for (p = ln[i]; (p = strchr(p, '\n')); p++)
                    extra++;
        wide = emalloc((nl + extra + 1) * sizeof *wide);
        for (i = k = 0; i < nl; i++) {
            if (!ln[i])
                continue;
            for (p = ln[i]; ; ) {
                char *e = strchr(p, '\n');
                wide[k++] = p;
                if (!e)
                    break;
                *e = 0;
                p = e + 1;
            }
        }
        free(ln);
        ln = wide;
        nl = k;
        cap = nl + extra + 1;
    }
    if (!getenv("QBE_NO_PEEPHOLE"))
        peephole_r9_loop(&ln, &nl, &cap);
    if (!getenv("QBE_NO_PEEPHOLE") && peephole_entry(ln, nl)) {
        for (i = k = 0; i < nl; i++)
            if (ln[i])
                ln[k++] = ln[i];
        nl = k;
        /* the load it took was often the last read of a slot */
        if (peephole_slotdead(ln, nl)) {
            for (i = k = 0; i < nl; i++)
                if (ln[i])
                    ln[k++] = ln[i];
            nl = k;
        }
    }
    /* lot E1: LAST of the text rules (no rule after it reads `[tcc__lf+N]`) */
    if (!getenv("QBE_NO_PEEPHOLE")) {
        for (i = k = 0; i < nl; i++)
            if (ln[i])
                ln[k++] = ln[i];
        nl = k;
        if (peephole_dp_ptr(ln, nl)) {
            /* QBE_FARPTR_ASSERT=1 writes its check and the access as one
             * entry: split it, the branch bounds below read lines */
            int extra = 0;
            char **wide;
            for (i = 0; i < nl; i++)
                if (ln[i])
                    for (p = ln[i]; (p = strchr(p, '\n')); p++)
                        extra++;
            wide = emalloc((nl + extra + 1) * sizeof *wide);
            for (i = k = 0; i < nl; i++) {
                if (!ln[i])
                    continue;
                for (p = ln[i]; ; ) {
                    char *e = strchr(p, '\n');
                    wide[k++] = p;
                    if (!e)
                        break;
                    *e = 0;
                    p = e + 1;
                }
            }
            free(ln);
            ln = wide;
            nl = k;
            cap = nl + 1;
        }
    }
    /* two stack releases in a row are one: after every rule that removes
     * lines (a store gone can make two releases adjacent); it reads no
     * `tcc__lf` and moves nothing between the releases */
    if (!getenv("QBE_NO_PEEPHOLE") && !getenv("QBE_NO_POP_DEFER")
        && peephole_pop_defer(ln, nl)) {
        for (i = k = 0; i < nl; i++)
            if (ln[i])
                ln[k++] = ln[i];
        nl = k;
    }
    if (!getenv("QBE_NO_PEEPHOLE") && !getenv("QBE_NO_POP_MERGE")
        && peephole_pop_merge(ln, nl)) {
        for (i = k = 0; i < nl; i++)
            if (ln[i])
                ln[k++] = ln[i];
        nl = k;
    }
    /* L2: each table's group becomes its jump before any distance is
     * bounded (the table itself is printed before .ENDS, below) */
    jt_rewrite(ln, nl);
    if (out)
        width_guard(ln, nl);
    /* a jump to a bare return is the return: after the guard has read every
     * jump at 16 bits, before any reach is decided (a copy never lengthens) */
    if (getenv("QBE_NO_TAIL_RTL") == 0 && tail_rtl(ln, nl)) {
        /* a `txa` / `tya` copy is two lines in one entry: split it */
        int extra = 0;
        char **wide;
        for (i = 0; i < nl; i++)
            if (ln[i])
                for (p = ln[i]; (p = strchr(p, '\n')); p++)
                    extra++;
        wide = emalloc((nl + extra + 1) * sizeof *wide);
        for (i = k = 0; i < nl; i++) {
            if (!ln[i])
                continue;
            for (p = ln[i]; ; ) {
                char *e = strchr(p, '\n');
                wide[k++] = p;
                if (!e)
                    break;
                *e = 0;
                p = e + 1;
            }
        }
        free(ln);
        ln = wide;
        nl = k;
        cap = nl + 1;
    }
    one_pass = getenv("QBE_SHORT_ONE_PASS") != 0;
    reach_fwd = one_pass ? SHORT_REACH_OLD
                : getenv("QBE_SHORT_FAULT") ? SHORT_REACH_FWD + 1 : SHORT_REACH_FWD;
    reach_back = one_pass ? SHORT_REACH_OLD : SHORT_REACH_BACK;
    use_bra = getenv("QBE_NO_BRA") == 0;
    use_next = getenv("QBE_NO_JUMP_NEXT") == 0;
    /* in the sweeps: a dropped compare only shortens the text, so every
     * reach decided before stays true, and the next sweep's bounds count
     * it out; a jump dropped by jump_to_next can bring two compares
     * together across one branch, which the next sweep then takes */
    use_cmprep = getenv("QBE_NO_CMP_REPEAT") == 0;
    sweeps = 0;
sweep_again:
    do {
        changed = 0;
        sweeps++;
        for (i = 0; i < nl; i++) {
            if (!ln[i])
                continue;
            if (use_next && jump_to_next(ln, nl, i)) {
                changed = 1;
                continue;
            }
            if (use_cmprep && cmp_repeat(ln, nl, i))
                changed = 1;
            if (use_bra && strncmp(ln[i], "\tjmp @", 6) == 0
                && jump_to_bra(ln, nl, i, reach_fwd, reach_back)) {
                changed = 1;
                continue;
            }
            inv = (i + 2 < nl && ln[i + 1] && ln[i + 2]) ? inverted_branch(ln[i]) : 0;
            /* the middle may already be a `bra` (a jump within reach, below):
             * the triple is the same, and its inverted branch reaches as far */
            if (!inv || (strncmp(ln[i + 1], "\tjmp @", 6) != 0
                         && strncmp(ln[i + 1], "\tbra @", 6) != 0)
                || strcmp(ln[i + 2], "+") != 0)
                continue;
            target = ln[i + 1] + 5;         /* "@name" */
            tl = strlen(target);
            /* is this `+` wanted by an earlier branch as well? */
            shared = 0;
            for (k = i - 1; k >= 0; k--) {
                if (!ln[k])
                    continue;
                if (ln[k][0] == '+' && ln[k][1] != '+')
                    break;                  /* a `+` is defined here: earlier
                                             * branches to `+` stop at it */
                if (inverted_branch(ln[k])
                    || (ln[k][0] == '\t' && strlen(ln[k]) >= 2
                        && strcmp(ln[k] + strlen(ln[k]) - 2, " +") == 0)) {
                    shared = 1;
                    break;
                }
            }
            t = -1;
            if (!shared)
                for (k = 0; k < nl; k++)
                    if (ln[k] && strncmp(ln[k], target, tl) == 0
                        && strcmp(ln[k] + tl, ":") == 0) {
                        t = k;
                        break;
                    }
            ok = 0;
            if (t > i) {
                dist = lines_between(ln, i + 2, t);
                ok = dist >= 0 && dist <= reach_fwd;
            } else if (t >= 0) {
                dist = lines_between(ln, t, i);
                ok = dist >= 0 && dist + 2 <= reach_back;
            }
            if (ok) {
                /* The short branch takes the triple's place IN ln[]: a later
                 * backward bound must count its two bytes. The first version
                 * printed it and dropped the three lines, so each branch
                 * already shortened was missing from the count — a backward
                 * branch judged at 123 bytes was at 129, and the assembler
                 * refused it (difftest_stmt, seed 168847). */
                char *shortened = emalloc(strlen(target) + 8);

                sprintf(shortened, "\t%s %s", inv, target);
                ln[i] = shortened;
                ln[i + 1] = ln[i + 2] = 0;
                changed = 1;
            }
        }
    } while (changed && !one_pass);
    /* the triples left long whose middle jumps to a bare `rtl` take it in
     * place (a shortened triple, 2 bytes, is better and is never touched);
     * the text only got shorter: sweep again for what came within reach */
    if (getenv("QBE_NO_TAIL_RTL") == 0 && tail_rtl_cond(ln, nl) && !one_pass)
        goto sweep_again;
    if (getenv("QBE_DBG_SHORT"))
        fprintf(stderr, "short-branch sweeps %d\n", sweeps);
    for (i = 0; i < nl; i++) {
        if (!ln[i])
            continue;
        if (jt_tail_len && strcmp(ln[i], ".ENDS") == 0)
            fputs(jt_tail, out);
        fprintf(out, "%s\n", ln[i]);
    }
    xy_text_base = 0;
    free(ln);
    free(buf);
}

/* L4 side table (S0 2026-11-13 as a count, S1 2026-11-14 always written):
 * comments only, so nothing here changes a byte of the object. Each
 * function is followed, after its `.ENDS` and after every text pass has
 * run, by what a static frame takes from it: whether the compiler alone
 * could decide it (and why not), its stack temp bytes, its parameter
 * bytes, the bytes of its static frame (`sf=`, 0 until S3 gives one), and
 * every call of its IR (direct callee, or `*` for a call through a
 * pointer) with the bytes of its arguments. `opensnes-rom place` builds
 * the program's call graph from these lines; `opensnes-rom check` derives
 * the same graph from the instruction lines and refuses the link when the
 * two differ, so a call the table omits cannot hide a re-entry.
 * Written for every function, frames on or off: the library's C ships its
 * table with its objects (contest point 2).
 * QBE_SFRAME_FAULT=noedge leaves out the first direct call of every
 * function: the check must refuse the link (its provoked fault). */
static void
sframe_dump(Fn *fn, FILE *f)
{
    Blk *b;
    Ins *i;
    const char *why = 0;
    const char *fault = getenv("QBE_SFRAME_FAULT");
    int noedge = fault && strcmp(fault, "noedge") == 0;
    int alloc_w = w65816_alloc_slots;
    int stack_b = framesize > 2 ? (fn->slot - alloc_w) * 2 : 0;
    int dpw = 0, t;

    for (t = Tmp0; t < fn->ntmp; t++)
        if (fn->tmp[t].slot >= DPSLOT && fn->tmp[t].slot - DPSLOT + 1 > dpw)
            dpw = fn->tmp[t].slot - DPSLOT + 1;
    if (fn->lnk.export)
        why = "exported";
    else if (addrtaken(fn->name))
        why = "addrtaken";
    else if (fn->leaf)
        why = "leaf";
    else if (fn->dynalloc)
        why = "dynalloc";
    else if (alloc_w > 0)
        why = "alloc";
    else if (large_frame_mode)
        why = "largeframe";
    fprintf(f, "; sframe fn %s export=%d addrtaken=%d leaf=%d alloc=%d dynalloc=%d"
               " framesize=%d stack=%d params=%d lf=%d large=%d sf=0 cand=%s\n",
            fn->name, fn->lnk.export != 0, addrtaken(fn->name) != 0, fn->leaf != 0,
            alloc_w * 2, fn->dynalloc != 0, framesize, stack_b, caller_param_bytes,
            dpw * 2, large_frame_mode, why ? why : "yes");
    for (b = fn->start; b; b = b->link)
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            Ins *a;
            int argb = 0;

            if (i->op != Ocall)
                continue;
            for (a = i; a > b->ins && isarg((a - 1)->op); a--)
                argb += (a - 1)->cls == Kl ? 4 : 2;
            if (rtype(i->arg[0]) == RCon && fn->con[i->arg[0].val].type == CAddr) {
                if (noedge) {
                    noedge = 0;
                    continue;
                }
                fprintf(f, "; sframe call %s %s %d\n", fn->name,
                        str(fn->con[i->arg[0].val].sym.id), argb);
            } else
                fprintf(f, "; sframe call %s * %d\n", fn->name, argb);
        }
}

static void
emitfn_body(Fn *fn, FILE *staged)
{
    Blk *b;
    Ins *i;

    /* Debug: show slot assignments */
    fprintf(outf, "\n; Function: %s (framesize=%d, slots=%d, alloc_slots=%d, fn_leaf=%d, leaf_opt=%d)\n",
            fn->name, framesize, fn->slot, w65816_alloc_slots, fn->leaf, leaf_opt);
    for (int t = Tmp0; t < fn->ntmp; t++) {
        int aslot = (t - Tmp0 >= 0 && t - Tmp0 < MAX_ALLOC_TEMPS) ? allocslot[t - Tmp0] : -1;
        const char *nm = fn->tmp[t].name;
        fprintf(outf, "; temp %d: slot=%d, alloc=%d\n", t, fn->tmp[t].slot, aslot);
        /* Cooper -g: a named alloc temp is a C local kept in memory. Surface its
         * name (cproc-encoded "typecode_cname.id") and stack-frame byte offset
         * (allocslot+1)*2 from the frame base, for the debugger's Locals view. */
        if (aslot >= 0 && nm[0] >= 'a' && nm[0] <= 'z') {
            fprintf(outf, "; @dbglocal %s %d\n", nm, (aslot + 1) * 2);
        }
    }
    if (fn->lnk.sec && (strcmp(fn->lnk.sec, ".ram_code") == 0
                        || strcmp(fn->lnk.sec, "\".ram_code\"") == 0)) {
        /* OpenSNES: a C `__ramcode` function joins the RAM code window
         * (templates/ram_code_start.asm): stored at the top of ROM bank 1,
         * BASE $7D makes its labels $7E:xxxx, crt0 copies it at boot.
         * Without a window (RAM_CODE_SIZE = 0) wlalink would only warn
         * and place the section as a plain one with $7D-shifted labels —
         * so the assembler stops the build instead. */
        fprintf(outf, ".IFNDEF RAM_CODE\n"
                      ".FAIL \"%s is __ramcode but the project has no RAM code window: set RAM_CODE_SIZE in the Makefile\"\n"
                      ".ENDIF\n", fn->name);
        fprintf(outf, ".SECTION \"ram_code.%s\" BASE $7D APPENDTO \".ram_code\"\n", fn->name);
    } else {
        fprintf(outf, ".SECTION \".text.%s\" SUPERFREE\n", fn->name);
    }
    /* Tell WLA-DX that registers are 16-bit (65816 native mode ABI).
     * Without these, WLA-DX defaults to 8-bit and misassembles
     * index-register immediates like cpx #0 (2 bytes vs 3 bytes). */
    fprintf(outf, ".ACCU 16\n");
    fprintf(outf, ".INDEX 16\n");
    fprintf(outf, "%s:\n", fn->name);

    /* Pre-scan: detect pure tail call for lazy rep #$20 optimization.
     * A "pure tail call" is a frameless function where ALL return blocks are
     * tail calls with all args at correct positions. The only emitted code
     * is jml, which doesn't depend on the M flag. The callee's own rep #$20
     * prologue will set 16-bit mode. Saves 3 cycles per pure tail call. */
    int skip_prologue_rep = 0;
    if (framesize == 0) {
        int found_pure_tco = 0;
        int found_non_tco_ret = 0;
        for (b = fn->start; b; b = b->link) {
            if (isret(b->jmp.type)) {
                detect_block_tail_call(b, fn);
                if (tail_call_ins && tail_call_all_args_same_pos)
                    found_pure_tco = 1;
                else
                    found_non_tco_ret = 1;
            }
        }
        if (found_pure_tco && !found_non_tco_ret)
            skip_prologue_rep = 1;
        /* Reset — will be re-detected per-block in the loop */
        tail_call_ins = NULL;
        tail_call_first_arg = NULL;
        tail_call_nargs = 0;
        tail_call_arg_idx = 0;
        tail_call_all_args_same_pos = 0;
    }

    /* S5 (2026-10-09): a function that is not exported and whose address
     * is never used can only be entered by a call compiled in this unit,
     * and compiled code is in 16-bit A at every call (emitins() restores
     * it before any instruction that is not a byte access). Its
     * `rep #$20` is 3 cycles and 2 bytes for nothing. An exported
     * function, or one handed to someone as a pointer, keeps it: the
     * calling convention seen from assembly does not change. */
    if (!fn->lnk.export && !addrtaken(fn->name) && !getenv("QBE_KEEP_REP"))
        skip_prologue_rep = 1;

    /* Prologue — no php/plp (PARAM_OFFSET=2 assumes no P byte on stack).
     * rep #$20 ensures 16-bit A: assembly callers (NMI handler, mode7)
     * may call C functions after sep #$20 (8-bit A mode).
     * Phase 2 (emit_rep20) ensures 16-bit before every return. */
    if (!skip_prologue_rep)
        fprintf(outf, "\trep #$20\n");
    if (framesize > 2) {
        fprintf(outf, "\ttsa\n");
        fprintf(outf, "\tsec\n");
        fprintf(outf, "\tsbc.w #%d\n", framesize);
        fprintf(outf, "\ttas\n");
    }

    /* Chantier A6.8: large-frame functions store SP into tcc__fp so
     * stack accesses past the 255-byte direct-mode limit work via
     * `lda [tcc__fp],y`. tcc__fp's bank byte at +2 is naturally zero
     * from the boot WRAM zero-init (templates/crt0.asm:510-524) — the
     * stack lives in bank $00, so [tcc__fp],y addresses bank-0
     * regardless of DBR. */
    if (large_frame_mode) {
        fprintf(outf, "\ttsa\n");
        fprintf(outf, "\tsta.b tcc__fp\n");
    }

    /* L2: the regions that become jump tables; their members are not
     * emitted, so a block whose layout successor is one of them now falls
     * to the next block that is */
    jt_staged = staged != 0;
    jt_find(fn);
    for (b = fn->start; b; b = b->link)
        while (b->link && jt_role[b->link->id] == -2)
            b->link = b->link->link;

    acache_invalidate();
    amode_8bit = 0;  /* Start in 16-bit mode (calling convention) */
    for (b = fn->start; b; b = b->link) {
        /* Ensure 16-bit mode at block entry — incoming edges may differ */
        emit_rep20();
        fprintf(outf, "@%s:\n", b->name);
        r9_invalidate();        /* B2: control-flow merge */
        x_invalidate();
        acache_invalidate();
        slot_owner_reset();

        fused_cmp = 0;
        fused_nz32 = 0;
        fused_bit = 0;
        detect_block_tail_call(b, fn);
        for (i = b->ins; i < &b->ins[b->nins]; i++) {
            xy_chunk_open(b, (int)(i - b->ins));
            if (!x_keeps(i))
                x_invalidate();     /* S4: anything else may write X */
            /* G1 probe: a one-word copy whose source and result share a
             * register is nothing */
            if (xy_of(i->to) && xy_of(i->to) == xy_of(i->arg[0])
                && (i->op == Ocopy || word_copy(i, fn))) {
                xy_shadow_store(i->to);     /* the assertion build's shadow */
                continue;
            }
            /* ...and a step of 1 or 2 in place is `inx` / `dex` */
            if (xy_step(i, fn))
                continue;
            /* `cnel x, 0` used only by this block's jnz, x a Kl temp:
             * the branch tests both halves of x itself (emitjmp). */
            if (i == &b->ins[b->nins] - 1
                && b->jmp.type == Jjnz && i->op == Ocnel
                && rtype(i->to) == RTmp && i->to.val >= Tmp0
                && req(i->to, b->jmp.arg)
                && rtype(i->arg[0]) == RTmp && i->arg[0].val >= Tmp0
                && fn->tmp[i->arg[0].val].cls == Kl
                && rtype(i->arg[1]) == RCon
                && fn->con[i->arg[1].val].type == CBits
                && (fn->con[i->arg[1].val].bits.i & 0xFFFFFFFF) == 0) {
                int cidx = i->to.val - Tmp0;
                if (cidx >= 0 && cidx < MAX_ALIAS_TEMPS
                    && temp_use_count[cidx] == 0) {
                    fused_nz32 = 1;
                    fused_cmp_r0 = i->arg[0];
                    continue;
                }
            }
            /* Lot A (i): `and x, K` used only by this block's jnz. Only a
             * 16-bit and (a 32-bit one tests two halves), a constant K
             * (`bit` of memory writes N and V too), a block that is not
             * a jump table's root, and a result nothing else reads: the
             * use count leaves the jnz out, so 0 is "the jnz alone". */
            if (i == &b->ins[b->nins] - 1
                && b->jmp.type == Jjnz && i->op == Oand && i->cls == Kw
                && rtype(i->to) == RTmp && i->to.val >= Tmp0
                && req(i->to, b->jmp.arg)
                && !(jt_role && jt_role[b->id] != -1)) {
                int ka = -1, cidx = i->to.val - Tmp0;
                if (rtype(i->arg[1]) == RCon && fn->con[i->arg[1].val].type == CBits)
                    ka = 1;
                else if (rtype(i->arg[0]) == RCon && fn->con[i->arg[0].val].type == CBits)
                    ka = 0;
                /* not for a value coloured X or Y: `txa / and` is part of
                 * its colour's proof, and a refused colour costs more than
                 * the reload this saves (sortbench's rank counter) */
                /* and only for a value read again: keeping x in A pays
                 * nothing otherwise, and costs the merge of two masks a
                 * byte read's `and.w #$00FF / and.w #K` gets (and_and) */
                if (ka >= 0 && rtype(i->arg[1 - ka]) == RTmp && i->arg[1 - ka].val >= Tmp0
                    && !xy_of(i->arg[1 - ka])
                    && i->arg[1 - ka].val - Tmp0 < MAX_ALIAS_TEMPS
                    && temp_use_count[i->arg[1 - ka].val - Tmp0] >= 2
                    && (fn->con[i->arg[ka].val].bits.i & 0xFFFF) != 0
                    && cidx < MAX_ALIAS_TEMPS
                    && (temp_use_count[cidx] == 0 || lota_fault("i"))) {
                    if (lota_count())
                        fprintf(stderr, "lotA i %s\n", fn->name);
                    if (lota_on_i()) {
                        fused_bit = 1;
                        fused_bit_r = i->arg[1 - ka];
                        fused_bit_k = (unsigned)(fn->con[i->arg[ka].val].bits.i & 0xFFFF);
                        continue;
                    }
                }
            }
            /* Comparison+branch fusion: if the last instruction is a
             * comparison whose result is used only by this block's jnz,
             * skip boolean materialization and let emitjmp emit
             * a direct compare+conditional branch instead. */
            if (i == &b->ins[b->nins] - 1
                && b->jmp.type == Jjnz
                && is_cmp_op(i->op)
                /* of the 32-bit compares, equality only: Z over both
                 * halves is two compares and a skip (emitjmp) */
                && (!is_kl_cmp(i->op) || i->op == Oceql || i->op == Ocnel)
                && rtype(i->to) == RTmp && i->to.val >= Tmp0
                && req(i->to, b->jmp.arg)) {
                int cidx = i->to.val - Tmp0;
                if (cidx >= 0 && cidx < MAX_ALIAS_TEMPS
                    && temp_use_count[cidx] == 0) {
                    fused_cmp = 1;
                    fused_cmp_op = i->op;
                    fused_cmp_r0 = i->arg[0];
                    fused_cmp_r1 = i->arg[1];
                    continue;  /* skip emitins for this comparison */
                }
            }

            /* Byte-pair store fusion: storeb v + shr v,8 + storeb h
             * into one 16-bit load + sep/sta/xba/sta (PPU double-write
             * idiom). Consumes the two following instructions. */
            if (try_fuse_bytepair_store(i, b, fn)) {
                i += 2;
                continue;
            }
            if (try_fuse_kl_load_add(i, b, fn)) {
                i += 1;
                continue;
            }

            /* B2 (+#121 indexed-long fusion, generalised): a Kl add whose
             * every use is a far access is folded into those accesses'
             * operands (mark_far_decomp) — nothing to emit here. */
            if (i->op == Oadd && i->cls == Kl) {
                int aidx = far_addr_idx(i->to);
                if (aidx >= 0 && far_decomp_all[aidx])
                    continue;
            }

            /* Dead return store elimination: detect last instruction
             * producing a temp that's only used as the return value */
            skip_dead_retstore_temp = -1;
            if (leaf_opt && i == &b->ins[b->nins] - 1 && isret(b->jmp.type)
                && rtype(i->to) == RTmp && i->to.val >= Tmp0
                && req(i->to, b->jmp.arg)) {
                int idx = i->to.val - Tmp0;
                if (idx >= 0 && idx < MAX_ALIAS_TEMPS
                    && temp_use_count[idx] == 1 && temp_is_retval[idx])
                    skip_dead_retstore_temp = idx;
            }
            emitins(i, fn);
            skip_dead_retstore_temp = -1;
        }
        xy_chunk_open(b, -1);           /* the block's way out */

        if (isret(b->jmp.type)) {
            if (tail_call_ins) {
                /* Tail call: jml already emitted — skip epilogue and rtl.
                 * The callee's rtl returns directly to our caller. */
            } else {
                /* Normal return: emit epilogue (emitjmp + frame cleanup + rtl) */
                emit_rep20();
                emitjmp(b, fn);
                if (framesize > 2) {
                    int nplx = framesize / 2;
                    int has_retval = (b->jmp.type != Jret0);
                    /* PLX threshold: 5 cycles/plx vs arithmetic (13 w/retval, 9 void) */
                    int plx_limit = has_retval ? 2 : 1;
                    if (nplx <= plx_limit) {
                        /* PLX epilogue: doesn't clobber A, preserves return value */
                        emit_plx_cleanup(framesize);
                    } else {
                        if (has_retval)
                            fprintf(outf, "\ttax\n");
                        fprintf(outf, "\ttsa\n");
                        fprintf(outf, "\tclc\n");
                        fprintf(outf, "\tadc.w #%d\n", framesize);
                        fprintf(outf, "\ttas\n");
                        if (has_retval)
                            fprintf(outf, "\ttxa\n");
                    }
                }
                fprintf(outf, "\trtl\n");
            }
        } else if (jt_role[b->id] >= 0) {
            if (jt_tab[jt_role[b->id]].rootcmp && !fused_cmp)
                err("internal compiler error: the compare of jump table root @%s "
                    "in %s was emitted (compiler/qbe/w65816/emit.c, emit_jt)",
                    b->name, fn->name);
            emit_jt(jt_role[b->id], fn);
        } else {
            /* Ensure 16-bit before jump (phi moves use 16-bit lda/sta) */
            emit_rep20();
            emitjmp(b, fn);
        }
    }

    if (!staged && jt_tail_len)
        fputs(jt_tail, outf);
    fprintf(outf, ".ENDS\n");
}

/* === G1 probe: the X/Y colour proved by its own emission === */

typedef struct { Blk *b; int idx; long pos; } XyChunk;
static XyChunk *xy_ch;
static int xy_nch, xy_capch;

/* A new piece of text starts: instruction idx of block b, or (-1) the
 * block's way out (branches, phi moves, epilogue). */
static void
xy_chunk_open(Blk *b, int idx)
{
    if (!xy_rec)
        return;
    if (xy_nch == xy_capch) {
        xy_capch = xy_capch ? 2 * xy_capch : 256;
        xy_ch = realloc(xy_ch, xy_capch * sizeof *xy_ch);
        if (!xy_ch)
            die("out of memory");
    }
    fflush(outf);
    xy_ch[xy_nch].b = b;
    xy_ch[xy_nch].idx = idx;
    xy_ch[xy_nch].pos = ftell(outf);
    xy_nch++;
}

/* Does this line write X (reg 1) or Y (reg 2)? */
static int
xy_writes(const char *l, int reg)
{
    static const char *both[] = { "mvn", "mvp", "jsl", "jsr", "jml", "plp", "rti", 0 };
    static const char *wx[] = { "ldx", "tax", "tsx", "tyx", "plx", "inx", "dex", 0 };
    static const char *wy[] = { "ldy", "tay", "txy", "ply", "iny", "dey", 0 };
    const char **w = reg == 1 ? wx : wy;
    int q;

    if (!l || l[0] != '\t')
        return 0;
    for (q = 0; both[q]; q++)
        if (pp_is(l, both[q]))
            return 1;
    for (q = 0; w[q]; q++)
        if (pp_is(l, w[q]))
            return 1;
    if ((strncmp(l, "\trep #$", 7) == 0 || strncmp(l, "\tsep #$", 7) == 0)
        && (strtol(l + 7, 0, 16) & 0x10))
        return 1;
    return 0;
}

/* Does this line read an index register as `,x` / `,y` (for Y, not
 * through a direct-page pointer: `[tcc__r9],y` is the emitter's own)? */
static int
xy_indexes(const char *l, int reg)
{
    const char *op = pp_operand(l);
    size_t n;

    if (!op || !*op)
        return 0;
    n = strlen(op);
    if (n < 2 || op[n - 2] != ',' || op[n - 1] != (reg == 1 ? 'x' : 'y'))
        return 0;
    return reg == 1 || (!strchr(op, '[') && !strchr(op, '('));
}

/* `sym,y` on a form the 65816 does not have: long,y, stz, inc... */
static int
xy_bad_y(const char *l)
{
    static const char *ok[] = { "lda", "sta", "adc", "sbc", "and", "ora", "eor",
        "cmp", "ldx", 0 };
    int q;

    if (!xy_indexes(l, 2))
        return 0;
    if (l[4] == '.' && l[5] == 'l')
        return 1;
    for (q = 0; ok[q]; q++)
        if (pp_is(l, ok[q]))
            return 0;
    return 1;
}

/* After line i (a `tax` / `tay`... the colour wrote where a store set no
 * flag), does anything read N or Z before they are set again? A jump ends
 * the walk: the emitter enters every block without a flag in hand. */
static int
xy_nz_dead(char **ln, int nl, int i)
{
    static const char *pass[] = { "sta", "stz", "stx", "sty", "clc", "sec",
        "pha", "phx", "phy", "nop", 0 };
    static const char *setnz[] = { "lda", "ldx", "ldy", "and", "ora", "eor",
        "adc", "sbc", "cmp", "cpx", "cpy", "inx", "iny", "dex", "dey",
        "tax", "tay", "txa", "tya", "tyx", "txy", "pla", "plx", "ply", 0 };
    int j, n, q;

    for (j = i + 1, n = 0; j < nl && n < 16; j++, n++) {
        const char *lj = ln[j];
        if (!*lj || lj[0] == ';')
            continue;
        if (xy_asserting() && strcmp(lj, "\tphp") == 0) {
            /* an assertion keeps the flags it found: walk past it */
            while (j + 1 < nl && strcmp(ln[j + 1], "\tplp") != 0)
                j++;
            j++;
            continue;
        }
        if (lj[0] == '@' && lj[strlen(lj) - 1] == ':')
            continue;
        if (lj[0] != '\t')
            return 0;
        for (q = 0; setnz[q]; q++)
            if (pp_is(lj, setnz[q]))
                return 1;
        if (strcmp(lj, "\tinc a") == 0 || strcmp(lj, "\tdec a") == 0
            || strcmp(lj, "\tasl a") == 0 || strcmp(lj, "\tlsr a") == 0
            || strcmp(lj, "\trol a") == 0 || strcmp(lj, "\tror a") == 0)
            return 1;
        if (pp_is(lj, "jmp") || pp_is(lj, "jml"))
            return 1;
        if ((pp_is(lj, "rep") || pp_is(lj, "sep")) && strncmp(lj + 4, " #$", 3) == 0) {
            if (strtol(lj + 7, 0, 16) & 0x82)
                return 0;
            continue;
        }
        for (q = 0; pass[q]; q++)
            if (pp_is(lj, pass[q]))
                break;
        if (!pass[q])
            return 0;
    }
    return 0;
}

static int
xy_is_own(long pos)
{
    int lo = 0, hi = xy_nown - 1;

    while (lo <= hi) {
        int m = (lo + hi) / 2;
        if (xy_own[m] == pos)
            return 1;
        if (xy_own[m] < pos)
            lo = m + 1;
        else
            hi = m - 1;
    }
    return 0;
}

/* A use of r, and of what a folded address reads at the access (the
 * index and base of `%a =l add $sym, %idx`: the IR sees them die at the
 * add, the emitter reads them where %a is used). */
static void
xy_use(BSet *s, Ref r)
{
    int idx, k;

    if (rtype(r) != RTmp || r.val < Tmp0)
        return;
    bsset(s, r.val);
    idx = far_addr_idx(r);
    if (idx < 0)
        return;
    /* the kinds that set them (a near dereference is its own address:
     * its base and index entries are a former function's) */
    k = far_decomp_kind[idx];
    if ((k == FAR_BASE_CON || k == FAR_BASE_IDX)
        && rtype(far_decomp_base[idx]) == RTmp && far_decomp_base[idx].val >= Tmp0)
        bsset(s, far_decomp_base[idx].val);
    if ((k == FAR_SYM_IDX || k == FAR_BASE_IDX)
        && rtype(far_decomp_idx[idx]) == RTmp && far_decomp_idx[idx].val >= Tmp0)
        bsset(s, far_decomp_idx[idx].val);
}

/* Check one piece of text: lines [l0, l1) of the attempt, `live` what is
 * live after it, `use` / `def` the temps its instructions read and write. */
static void
xy_check_chunk(char **ln, long *lpos, int l0, int l1, BSet *live, BSet *use, BSet *def,
               long p0, long p1)
{
    int w[3] = { 0, 0, 0 }, own[3] = { 0, 0, 0 }, order[3] = { 0, 0, 0 }, bady = 0;
    int present[3] = { 0, 0, 0 };
    int j, r, k;

    for (j = l0; j < l1; j++) {
        const char *l = ln[j];
        if (l[0] != '\t')
            continue;
        if (xy_is_own(lpos[j])) {
            own[xy_writes(l, 1) ? 1 : 2] = 1;
            continue;
        }
        if (xy_asserting() && strcmp(l, "\tplp") == 0)
            continue;               /* the assertion's own php / plp pair */
        for (r = 1; r <= 2; r++) {
            if (xy_writes(l, r)) {
                w[r] = 1;
                if (own[r])
                    order[r] = 1;
            } else if (own[r] && xy_indexes(l, r))
                order[r] = 1;   /* an index read after the colour changed it */
        }
        if (xy_bad_y(l))
            bady = 1;
    }
    for (k = 0; k < xy_n; k++) {
        int t = xy_tmp[k], rg = xy_reg[k];
        int inl, inu, ind;
        if (!rg)
            continue;
        inl = bshas(live, t);
        inu = bshas(use, t);
        ind = bshas(def, t);
        if (inl || inu || ind)
            present[rg] = 1;
        if (w[rg] && ((inl && !ind) || inu))
            xy_fail[k] |= 2, xy_why[k] |= 32;
        /* the colour's own write of this register while another value of
         * it lives on: the interference the colouring trusted is wrong */
        if (own[rg] && inl && !ind)
            xy_fail[k] |= 1, xy_why[k] |= 16;
        if (order[rg] && ind)
            xy_fail[k] |= 2, xy_why[k] |= 64;
        if (bady && rg == 2 && inu)
            xy_fail[k] |= 2, xy_why[k] |= 128;
    }
    for (r = 1; r <= 2; r++)
        if (present[r])
            xy_occ_add(r, p0, p1);
}

/* The first line that starts at or after byte pos (lines in order). */
static int
xy_first_line(long *lpos, int nl, long pos)
{
    int lo = 0, hi = nl;

    while (lo < hi) {
        int m = (lo + hi) / 2;
        if (lpos[m] < pos)
            lo = m + 1;
        else
            hi = m;
    }
    return lo;
}

/* Read the attempt back and refuse what its text does not prove. */
static void
xy_check(Fn *fn, FILE *att)
{
    long size, *lpos;
    char *buf, *p, **ln;
    int nl = 0, cap = 1024, c, l0, l1, k, d;
    BSet live[1], use[1], def[1];

    fflush(att);
    size = ftell(att);
    rewind(att);
    buf = emalloc(size + 1);
    if (fread(buf, 1, size, att) != (size_t)size)
        die("G1 probe: cannot read the attempt back");
    buf[size] = 0;
    fseek(att, 0, SEEK_END);
    ln = emalloc(cap * sizeof *ln);
    lpos = emalloc(cap * sizeof *lpos);
    for (p = buf; *p; ) {
        char *e;
        if (nl == cap) {
            char **l2 = emalloc(2 * cap * sizeof *ln);
            long *p2 = emalloc(2 * cap * sizeof *lpos);
            memcpy(l2, ln, nl * sizeof *ln);
            memcpy(p2, lpos, nl * sizeof *lpos);
            free(ln);
            free(lpos);
            ln = l2;
            lpos = p2;
            cap *= 2;
        }
        ln[nl] = p;
        lpos[nl++] = p - buf;
        e = strchr(p, '\n');
        if (!e)
            break;
        *e = 0;
        p = e + 1;
    }
    bsinit(live, fn->ntmp);
    bsinit(use, fn->ntmp);
    bsinit(def, fn->ntmp);
    xy_nocc[1] = xy_nocc[2] = 0;

    /* the chunks of each block, last first, walking liveness backward */
    for (c = xy_nch - 1; c >= 0; ) {
        Blk *b = xy_ch[c].b;
        int first = c, end = b->nins, cc;
        Ins *i;

        while (first > 0 && xy_ch[first - 1].b == b)
            first--;
        bscopy(live, b->out);
        if (rtype(b->jmp.arg) == RTmp)
            xy_use(live, b->jmp.arg);
        for (cc = c; cc >= first; cc--) {
            long p0 = xy_ch[cc].pos, p1 = cc + 1 < xy_nch ? xy_ch[cc + 1].pos : size;
            int a = xy_ch[cc].idx;

            l0 = xy_first_line(lpos, nl, p0);
            l1 = xy_first_line(lpos, nl, p1);
            bszero(use);
            bszero(def);
            if (a < 0) {
                /* the way out: the branch's operand, a compare fused into
                 * it, the phi moves of each edge */
                Blk *s[2];
                Phi *ph;
                int e2, n;
                s[0] = b->s1;
                s[1] = b->s2;
                if (rtype(b->jmp.arg) == RTmp)
                    xy_use(use, b->jmp.arg);
                if (b->nins) {
                    xy_use(use, b->ins[b->nins - 1].arg[0]);
                    xy_use(use, b->ins[b->nins - 1].arg[1]);
                }
                for (e2 = 0; e2 < 2; e2++)
                    if (s[e2])
                        for (ph = s[e2]->phi; ph; ph = ph->link)
                            for (n = 0; n < (int)ph->narg; n++)
                                if (ph->blk[n] == b) {
                                    xy_use(use, ph->arg[n]);
                                    if (rtype(ph->to) == RTmp)
                                        bsset(def, ph->to.val);
                                }
                xy_check_chunk(ln, lpos, l0, l1, live, use, def, p0, p1);
                continue;
            }
            for (i = &b->ins[a]; i < &b->ins[end]; i++) {
                xy_use(use, i->arg[0]);
                xy_use(use, i->arg[1]);
                if (rtype(i->to) == RTmp)
                    bsset(def, i->to.val);
            }
            xy_check_chunk(ln, lpos, l0, l1, live, use, def, p0, p1);
            for (i = &b->ins[end]; i != &b->ins[a]; ) {
                i--;
                if (rtype(i->to) == RTmp)
                    bsclr(live, i->to.val);
                xy_use(live, i->arg[0]);
                xy_use(live, i->arg[1]);
            }
            end = a;
        }
        c = first - 1;
    }

    /* a `tax` / `tay` stands where a store set no flag */
    for (d = 0; d < xy_ndef; d++) {
        int j = xy_first_line(lpos, nl, xy_defpos[d]);
        k = xy_defk[d];
        if (j == nl || lpos[j] != xy_defpos[d] || !xy_nz_dead(ln, nl, j))
            xy_fail[k] |= 1, xy_why[k] |= 4;
    }
    free(ln);
    free(lpos);
    free(buf);
}

/* Give the webs their registers again, from scratch each time so that a
 * web refused one register can take the other from a cheaper one: first
 * the webs on a counter of the loop rule (xy_lrreg), in the rule's register
 * only; then every web still without one, costliest first. A web takes the first register
 * it was not refused, that no candidate it interferes with holds, and that
 * is not the register of a loop-rule counter it interferes with and the
 * colour left in memory (the rule keeps that counter there). */
static void
xy_assign(void)
{
    int k, m, r, ok, pass;

    memset(xy_reg, 0, sizeof xy_reg);
    for (pass = 0; pass < 2; pass++)
        for (k = 0; k < xy_n; k++) {
            int first;
            if (k > 0 && xy_web[k - 1] == xy_web[k])
                continue;               /* the web's first member decides */
            if (pass == 0 ? !xy_lrreg[k] : xy_reg[k] != 0)
                continue;
            if (pass == 1) {
                /* a lighter web that lives beside a counter of the loop
                 * rule the colour refused in both registers (an operand
                 * of an ALU operation) takes none: in X or Y it would stop
                 * the rule from rewriting that counter's loop (`tya / ora
                 * S` has no form with S in X), and the hotter loop wins */
                int o, yield = 0;
                for (m = k; !yield && m < xy_n && xy_web[m] == xy_web[k]; m++)
                    for (o = 0; o < xy_n; o++)
                        if (xy_lrreg[o] && !xy_reg[o] && xy_tried[o] == 3
                            && xy_web[o] != xy_web[k] && xy_adj[m][o]
                            && xy_wcost[o] > xy_wcost[k])
                            yield = 1;
                if (yield)
                    continue;
            }
            first = xy_lrreg[k] ? xy_lrreg[k] : xy_pref[k];
            for (r = 1; r <= 2; r++) {
                int rr = first == 2 ? 3 - r : r;
                if (xy_tried[k] & rr)
                    continue;
                if (pass == 0 && rr != xy_lrreg[k])
                    continue;       /* the rule's register only, before the others */
                ok = 1;
                for (m = k; ok && m < xy_n && xy_web[m] == xy_web[k]; m++) {
                    int o;
                    for (o = 0; o < xy_n; o++)
                        if (xy_adj[m][o] && (xy_reg[o] == rr
                                             || (pass == 1 && !xy_reg[o] && xy_lrreg[o] == rr)))
                            ok = 0;
                }
                if (ok)
                    break;
            }
            if (r > 2)
                continue;
            r = first == 2 ? 3 - r : r;
            for (m = k; m < xy_n && xy_web[m] == xy_web[k]; m++)
                xy_reg[m] = r;
        }
}

static void
xy_reset_state(int sv_scmp, int sv_vsh, int sv_jt, FILE *to)
{
    scmp_seq = sv_scmp;
    var_shift_seq = sv_vsh;
    jt_seq = sv_jt;
    outf = to;
    memset(temp_high_written, 0, sizeof(temp_high_written));
    slot_owner_reset();
    r9_invalidate();
    argbytes = 0;
}

/* Emit fn with the colour until its text proves every coloured value. */
static void
xy_emit(Fn *fn, FILE *staged)
{
    int it, k, m, any, nreg, sv_scmp = scmp_seq, sv_vsh = var_shift_seq, sv_jt = jt_seq;
    FILE *att;
    char cp[4096];
    size_t n;

    xy_trace = getenv("QBE_XY_TRACE") != 0;
    for (k = 0; k < xy_n; k++) {
        xy_reg[k] = 0;
        xy_tried[k] = xy_ban0[k];
        xy_lrreg[k] = 0;
    }
    for (k = 0; k < xy_n; k++) {
        xy_wcost[k] = 0;
        for (m = 0; m < xy_n; m++)
            if (xy_web[m] == xy_web[k])
                xy_wcost[k] += fn->tmp[xy_tmp[m]].cost;
    }
    /* the loop rule's counters (xy_nlr, from the plain emission) */
    for (k = 0; k < xy_n; k++)
        for (m = 0; m < xy_nlr; m++) {
            int sl = xy_orig[k];
            int off = dp_frame ? sl * 2 : sl >= DPSLOT ? (sl - DPSLOT) * 2 : -1;
            if (off == xy_lr_off[m]) {
                int o;
                for (o = 0; o < xy_n; o++)
                    if (xy_web[o] == xy_web[k])
                        xy_lrreg[o] = xy_lr_reg[m];
            }
        }
    if (xy_trace)
        for (k = 0; k < xy_n; k++)
            fprintf(stderr, "xy: %s: candidate %%%s web %d cost %u slot %d loop rule %d\n",
                    fn->name, fn->tmp[xy_tmp[k]].name, xy_web[k], fn->tmp[xy_tmp[k]].cost,
                    xy_orig[k], xy_lrreg[k]);
    xy_assign();
    for (it = 0; ; it++) {
        for (nreg = k = 0; k < xy_n; k++)
            nreg += xy_reg[k] != 0;
        if (!nreg || it > 2 * xy_n + 2) {
            /* nothing left (or no fixed point): the plain emission */
            for (k = 0; k < xy_n; k++) {
                xy_reg[k] = 0;
                fn->tmp[xy_tmp[k]].slot = xy_orig[k];
            }
            xy_fn_regs = 0;
            xy_nocc[1] = xy_nocc[2] = 0;
            xy_reset_state(sv_scmp, sv_vsh, sv_jt, staged);
            emitfn_body(fn, staged);
            break;
        }
        att = tmpfile();
        if (xy_trace)
            fprintf(stderr, "xy: %s: attempt %d\n", fn->name, it);
        if (!att)
            die("G1 probe: no temporary file");
        for (k = 0; k < xy_n; k++) {
            xy_fail[k] = 0, xy_why[k] = 0;
            fn->tmp[xy_tmp[k]].slot = xy_reg[k] ? XYSLOT + k : xy_orig[k];
        }
        xy_nown = xy_ndef = xy_nch = 0;
        xy_reset_state(sv_scmp, sv_vsh, sv_jt, att);
        xy_rec = 1;
        xy_att = att;
        emitfn_body(fn, att);
        xy_rec = 0;
        xy_att = 0;
        xy_check(fn, att);
        any = 0;
        for (k = 0; k < xy_n; k++) {
            if (!xy_reg[k] || !xy_fail[k])
                continue;
            any = 1;
            if (xy_trace)
                fprintf(stderr, "xy: %s: %%%s %s refused (%s, why %d, cost %u)\n", fn->name,
                        fn->tmp[xy_tmp[k]].name, xy_reg[k] == 1 ? "X" : "Y",
                        xy_fail[k] & 1 ? "any register" : "this register", xy_why[k],
                        fn->tmp[xy_tmp[k]].cost);
            /* the web is refused that register; a reason that holds for
             * any register refuses it both */
            for (m = 0; m < xy_n; m++)
                if (xy_web[m] == xy_web[k])
                    xy_tried[m] |= xy_fail[k] & 1 ? 3 : xy_reg[k];
        }
        if (!any) {
            /* the merge of an `if` in X beside an index the colour left in
             * memory: the text rules would have kept that index in X
             * (peephole_xflow); the merge gives X back (a `tax` / `txa`
             * pair against an `ldx` at each access) */
            for (k = 0; k < xy_n; k++) {
                int o;
                if (xy_reg[k] != 1 || (xy_ubits[k] & (16 | 32 | 64)) != 16)
                    continue;
                for (o = 0; o < xy_n; o++)
                    if (!xy_reg[o] && (xy_ubits[o] & 32) && xy_adj[k][o])
                        break;
                if (o == xy_n)
                    continue;
                any = 1;
                for (m = 0; m < xy_n; m++)
                    if (xy_web[m] == xy_web[k])
                        xy_tried[m] |= 1;
            }
        }
        if (!any) {
            /* proven: the attempt is the function */
            xy_fn_regs = 0;
            for (k = 0; k < xy_n; k++) {
                xy_fn_regs |= xy_reg[k];
                if (xy_trace && xy_reg[k])
                    fprintf(stderr, "xy: %s: %%%s in %s (cost %u)\n", fn->name,
                            fn->tmp[xy_tmp[k]].name, xy_reg[k] == 1 ? "X" : "Y",
                            fn->tmp[xy_tmp[k]].cost);
            }
            rewind(att);
            while ((n = fread(cp, 1, sizeof cp, att)) > 0)
                fwrite(cp, 1, n, staged);
            fclose(att);
            outf = staged;
            break;
        }
        fclose(att);
        xy_assign();
    }
    for (k = 0; k < xy_n; k++)
        fn->tmp[xy_tmp[k]].slot = xy_orig[k];
}
void
w65816_emitfn(Fn *fn, FILE *f)
{
    int slot;

    FILE *real = f, *staged = getenv("QBE_NO_SHORT_BRANCH") ? 0 : tmpfile();

    outf = staged ? staged : f;

    /* 2-pass parse mode: every fn's abi0 has already run during pass 1,
     * so the w65816_alloc_size[] / w65816_alloc_slots globals hold the
     * LAST function's data. Restore this fn's snapshot before we read. */
    w65816_restore_alloc_state(fn);
    w65816_check_temps(fn);   /* later passes add temps */

    /* No label this function defines may end in `.b`, `.w` or `.l`: the
     * assembler would read a size suffix (wla_label_guard, ../emit.c). */
    wla_label_guard(fn->name, "function", 0);
    for (Blk *gb = fn->start; gb; gb = gb->link)
        wla_label_guard(gb->name, "block", fn->name);

    /* S5 (2026-10-08): abi0 photographed the size of every alloc before
     * the optimizer ran. A local or a parameter that `promote` then turned
     * into temps has no alloc instruction left, and still got its words
     * of frame: 2 to 4 bytes per promoted variable in every call. Keep
     * only the allocs that are still defined. */
    if (!getenv("QBE_KEEP_DEAD_ALLOCS")) {
        static unsigned char live_alloc[MAX_ALLOC_TEMPS];
        Blk *ab;
        Ins *ai;
        memset(live_alloc, 0, sizeof(live_alloc));
        for (ab = fn->start; ab; ab = ab->link)
            for (ai = ab->ins; ai < &ab->ins[ab->nins]; ai++)
                if ((ai->op == Oalloc4 || ai->op == Oalloc8
                     || ai->op == Oalloc16)
                    && rtype(ai->to) == RTmp && ai->to.val >= Tmp0
                    && ai->to.val - Tmp0 < MAX_ALLOC_TEMPS)
                    live_alloc[ai->to.val - Tmp0] = 1;
        for (int j = 0; j < MAX_ALLOC_TEMPS; j++)
            if (w65816_alloc_size[j] > 0 && !live_alloc[j]) {
                w65816_alloc_slots -= w65816_alloc_size[j];
                w65816_alloc_size[j] = 0;
            }
    }

    /* No FPU and no soft-float library. Only conversions and compares
     * stopped the build until 2026-10-08: `a * 2.5f` was emitted as a
     * 16-bit integer multiply of the low word, `a + b` as an integer add.
     * Whatever floating-point value is still here after constant folding
     * is refused; `(int)(1.5 * 256)` was folded and is not. */
    {
        Blk *fb;
        Ins *fi;
        Phi *fp;
        int isflt = 0;
        for (fb = fn->start; fb && !isflt; fb = fb->link) {
            for (fp = fb->phi; fp; fp = fp->link)
                isflt |= KBASE(fp->cls) == 1;
            for (fi = fb->ins; fi < &fb->ins[fb->nins]; fi++)
                isflt |= KBASE(fi->cls) == 1
                      || fi->op == Ostores || fi->op == Ostored;
        }
        if (isflt)
            err("function %s uses floating-point arithmetic, which this target "
                "does not have (no FPU, no soft-float library): use the "
                "fixed-point types, fixed in <snes/math.h> or fixed32 in "
                "<snes/fixed32.h>. A floating constant is "
                "fine where the compiler can fold it, e.g. (int)(1.5 * 256)",
                fn->name);
    }

    /*
     * Compute allocslot[] offsets from w65816_alloc_size[] (set by abi0)
     * Alloc temps get stack slots first (lowest offsets from SP)
     */
    slot = 0;
    for (int j = 0; j < MAX_ALLOC_TEMPS; j++) {
        if (w65816_alloc_size[j] > 0) {
            allocslot[j] = slot;
            slot += w65816_alloc_size[j];
        } else {
            allocslot[j] = -1;
        }
    }

    /* Reserve slots for allocs in fn->slot so assignslots starts after them */
    fn->slot = slot;

    /* S5 (2026-10-08): which temps never touch their slot is decided
     * BEFORE the slots are assigned, so that they get none: a temp that is
     * a parameter read in place, or one whose store is skipped because
     * its only use takes it from A. They used to be coloured like the
     * others and the frame carried their words. None of these analyses
     * reads a slot number or the frame size. */
    leaf_opt = (fn->leaf || all_calls_are_tail(fn)) && !fn->dynalloc;
    alias_opt = leaf_opt || (!fn->dynalloc && !getenv("QBE_NO_NONLEAF_ALIAS"));
    mark_bswap(fn);             /* before every analysis: an IR rewrite */
    mark_pack(fn);              /* likewise (after bswap: no shape is both) */
    eq_swap_fn = fn;            /* eq_word_load reads its definitions */
    count_temp_uses(fn);
    mark_near_indexed(fn);      /* S4: is_far() reads it, so first */
    build_alias_table(fn);
    mark_dead_stores(fn);
    mark_high_zero(fn);
    mark_far_decomp(fn);        /* B2: before addr_only (feeds it) */
    mark_addr_only_kl(fn);
    farptr_web(fn);             /* lot E1: pointers stepped on 16 bits */
    /* S5 (2026-10-09): a 32-bit temp of which only the low half is ever
     * read — an address, an index — is one word wide on the stack. Its
     * high half is neither computed (the skip_high paths) nor stored
     * (emit_store_high returns at once), and a read of it is the
     * high-half invariant's internal error. Not for a phi result: the
     * edge moves write both halves of their destination directly. */
    memset(temp_narrow, 0, sizeof(temp_narrow));
    if (!getenv("QBE_NO_NARROW_KL")) {
        Blk *nb; Ins *ni;
        for (nb = fn->start; nb; nb = nb->link)
            for (ni = nb->ins; ni < &nb->ins[nb->nins]; ni++)
                if (rtype(ni->to) == RTmp && ni->to.val >= Tmp0
                    && ni->to.val - Tmp0 < MAX_ALLOC_TEMPS
                    && fn->tmp[ni->to.val].cls == Kl
                    && ref_to_is_addr_only(ni->to)
                    && narrow_ok(ni->op))
                    temp_narrow[ni->to.val - Tmp0] = 1;
    }
    memset(temp_noslot, 0, sizeof(temp_noslot));
    if (!getenv("QBE_SLOT_FOR_ALL"))
        for (int t = Tmp0; t < fn->ntmp && t - Tmp0 < MAX_ALIAS_TEMPS; t++)
            if (fn->tmp[t].cls != Kl
                && ((alias_opt && temp_alias[t - Tmp0] != 0)
                    || temp_is_dead_store[t - Tmp0]))
                temp_noslot[t - Tmp0] = 1;

    /* Assign slots to any unassigned temps (when skiprega is set) */
    leaf_split = 0;
    xy_n = 0;                   /* G1 probe: color_slots names the candidates */
    free(xy_k_of);
    xy_k_of = 0;
    xy_ntmp = 0;
    memset(xy_reg, 0, sizeof xy_reg);
    {
        int base0 = fn->slot, t;
        int *slot0 = malloc((size_t)fn->ntmp * sizeof *slot0);

        if (!slot0)
            die("out of memory");
        for (t = 0; t < fn->ntmp; t++)
            slot0[t] = fn->tmp[t].slot;
        fn->slot = assignslots(fn);
        /* A leaf one word too big for the direct page: colour it again,
         * the costliest temps in tcc__lf and the rest on the stack (see
         * leaf_split), from the state the first colouring started from. */
        if (fn->leaf && !fn->dynalloc && w65816_alloc_slots == 0
            && fn->slot > dpf_words()
            && !getenv("QBE_NO_DP_FRAME") && !getenv("QBE_NO_LEAF_SPLIT")
            && !getenv("QBE_NO_SLOT_COLOR")) {
            for (t = 0; t < fn->ntmp; t++)
                fn->tmp[t].slot = slot0[t];
            fn->slot = base0;
            leaf_split = 1;
            fn->slot = assignslots(fn);
        }
        free(slot0);
    }

    /* Total frame size: alloc slots + temp slots + 1 for alignment */
    framesize = (fn->slot + 1) * 2;
    dp_frame = 0;
    if (fn->leaf && !leaf_split && !fn->dynalloc && w65816_alloc_slots == 0
        && fn->slot >= 1 && fn->slot <= dpf_words()
        && !getenv("QBE_NO_DP_FRAME")) {
        dp_frame = 1;       /* SOFF() now names tcc__lf */
        framesize = 0;      /* nothing on the stack: parameters at 4,s */
    }
    /* No slot at all: no frame, and the frame size is 0, not the 2 bytes
     * of alignment. The prologue already allocates nothing below 4 bytes
     * (`framesize > 2`), but a parameter is read at framesize +
     * PARAM_OFFSET + n: with 2 left here, a function that has parameters,
     * makes calls and keeps nothing on the stack read every parameter 2
     * bytes too high. It could not exist while each parameter was copied
     * into a slot; textInit() became one the day they stopped being
     * (S5, 2026-10-08: 25 examples lost their text). */
    if (fn->slot == 0)
        framesize = 0;
    argbytes = 0;  /* Reset argument tracking for this function */

    /* Leaf function optimization: enabled for true leaf functions (no calls)
     * AND for "tail-only" non-leaf functions where every Ocall is in tail
     * position (last insn of a return block, returning the call's result).
     *
     * Why this is safe for tail-only non-leaf:
     *   - Before reaching any Ocall in this function, no JSL has fired
     *     yet, so caller's parameter area is still intact and any temp
     *     aliased to a negative caller slot reads valid data.
     *   - Each Ocall in tail position will be emitted as `jml` (no return
     *     PC pushed, no own frame teardown needed) per the existing TCO
     *     path in detect_block_tail_call + the Ocall handler. Because
     *     no return ever lands here, post-call temp state is irrelevant.
     *
     * Why it would NOT be safe for a non-tail call: a JSL pushes a 3-byte
     * return address onto the stack mid-function, and any SSA temp that
     * needs to live across that point would be clobbered if it had no
     * frame slot. The original "Non-leaf functions MUST have a frame"
     * comment is correct for that case — we're only relaxing it for the
     * sub-case where there IS no across-call live range because the
     * function never executes past the call. */
    /* leaf_opt, alias_opt and the analyses that say which temps never
     * touch their slot are computed above, before the slots are assigned
     * (S5, 2026-10-08). */
    skip_dead_retstore_temp = -1;
    memset(temp_high_written, 0, sizeof(temp_high_written));
    slot_fn = fn;
    slot_owner_reset();
    r9_invalidate();
    caller_param_bytes = count_fn_param_bytes(fn);

    /* Frame elimination: if all temps are aliased or dead-retval, go frameless */
    if (leaf_opt && can_be_frameless(fn))
        framesize = 0;

    /* Large-frame mode (chantier A6.8): if the function's frame plus
     * worst-case param-access offset can exceed 255 bytes, switch to
     * indirect addressing via tcc__fp. Threshold leaves headroom for
     * argbytes growth during call setup. The threshold sits below 256
     * so even with a few PHA pushes during arg setup the direct mode
     * stays valid, and we only flip to indirect for genuinely large
     * frames where the assembler would otherwise reject the emission. */
    large_frame_mode = (framesize >= LARGE_FRAME_THRESHOLD);

    /* NOTE: temp_alias is NOT reset here. build_alias_table() already computed
     * correct aliases. The emission pass uses these aliases via emitload_adj()
     * and emitstore() to redirect param accesses to the caller's frame.
     * Resetting here caused a mismatch: can_be_frameless() saw aliases,
     * set framesize=0, but the emission lost the aliases and wrote to
     * non-existent local slots, corrupting the caller's stack. */

    if (staged && xy_n > 0) {
        /* G1 probe: the plain emission first, through the text passes, to
         * learn which counters the loop rule keeps in X or Y (xy_lr_*);
         * then the colour, which leaves the rule those registers where it
         * cannot do better. When the colour holds nothing, the plain text
         * is the function, as it would be without the colour. */
        int sv_scmp = scmp_seq, sv_vsh = var_shift_seq, sv_jt = jt_seq, k;
        FILE *st0 = tmpfile();

        if (!st0)
            die("G1 probe: no temporary file");
        for (k = 0; k < xy_n; k++)
            xy_reg[k] = 0;
        xy_fn_regs = 0;
        xy_nocc[1] = xy_nocc[2] = 0;
        xy_nlr = 0;
        xy_reset_state(sv_scmp, sv_vsh, sv_jt, st0);
        emitfn_body(fn, st0);
        xy_rule_probe = 1;          /* the text passes up to the loop rule */
        relax_branches(st0, 0);
        xy_rule_probe = 0;
        fclose(st0);
        xy_reset_state(sv_scmp, sv_vsh, sv_jt, staged);
        xy_emit(fn, staged);        /* the colour, or the plain text again */
    } else {
        xy_n = 0;
        xy_fn_regs = 0;
        emitfn_body(fn, staged);
    }
    if (staged) {
        clock_t c4 = clock();
        relax_branches(staged, real);
        if (getenv("QBE_XY_TIME"))
            fprintf(stderr, "xytime %s final-relax %ld\n", fn->name, (long)(clock() - c4));
        fclose(staged);
        outf = real;
    }
    sframe_dump(fn, real);
    /* G1 probe: nothing of this function's colour survives it */
    memset(xy_reg, 0, sizeof xy_reg);
    xy_n = 0;
    xy_fn_regs = 0;
    xy_nocc[1] = xy_nocc[2] = 0;
}

void
w65816_emitfin(FILE *f)
{
    /* L4 side table: every name this unit takes the address of (data, or
     * code other than a direct call's target): the indirect edges; then
     * the line that says the unit carries a table (a text without it is
     * read with the coarse edge by opensnes-rom place) */
    for (int k = 0; k < addrtaken_count(); k++)
        fprintf(f, "; sframe addr %s\n", addrtaken_name(k));
    fprintf(f, "; sframe table 1\n");
    fprintf(f, "\n; End of generated code\n");
}
