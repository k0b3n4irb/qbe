#include "all.h"
#include "config.h"
#include <ctype.h>
#include <getopt.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* MSYS2 / MinGW does not ship <execinfo.h>; backtrace() is glibc + Apple
 * libsystem only. Compile out the diagnostic handler on platforms that
 * lack it — Windows crashes are diagnosed via msys2_cproc_diagnostic.yml
 * + the retry loop in opensnes_build.yml instead. */
#if __has_include(<execinfo.h>)
#include <execinfo.h>
#include <unistd.h>
#define HAS_BACKTRACE 1
#endif

Target T;

/* Cooper -g: keep C locals memory-resident for source-level debugging by
 * suppressing the promote() pass (allocas would otherwise become SSA temps with
 * no stable address). Debug builds only; trades optimisation for inspectability. */
static int keeplocals;

#ifdef HAS_BACKTRACE
/* Diagnostic signal handler: when QBE crashes on a host where reproducing
 * the failure locally is hard (macOS arm64 strict alignment), we want a
 * stack trace in CI logs instead of a bare "Bus error 10". Pair the
 * addresses with `atos` (macOS) / `addr2line` (Linux) against the build
 * artefact to resolve to source. */
static void
crash_handler(int sig)
{
	void *frames[32];
	int n;
	const char *name =
		sig == SIGBUS  ? "SIGBUS"  :
		sig == SIGSEGV ? "SIGSEGV" :
		sig == SIGABRT ? "SIGABRT" :
		"signal";
	fprintf(stderr, "\n=== qbe: caught %s (signal %d) ===\n", name, sig);
	n = backtrace(frames, 32);
	backtrace_symbols_fd(frames, n, STDERR_FILENO);
	fputs("=== end backtrace ===\n", stderr);
	signal(sig, SIG_DFL);
	raise(sig);
}
#endif

/* OpenSNES function inlining: 2-pass parse architecture.
 *
 * To honour C99 inline semantics (inline definition is not a standalone
 * external definition) while still letting the inline pass see every
 * body during its source TU, we split the per-function pipeline at the
 * `inline_check` boundary:
 *
 *   - Pass 1 (in the parse callback `func`): SSA cleanup + `inline_record`.
 *     The Fn is then COLLECTED into the linked list below and `freeall()`
 *     is NOT called, so its pool-allocated IR survives until pass 2.
 *
 *   - Pass 1.b (after `parse()` returns): a module-wide loop runs
 *     `inline_check` on every collected Fn. This populates direct/inlined/
 *     declined/indirect counters on every inline-marked callee, with full
 *     TU visibility.
 *
 *   - Pass 2 (still after `parse()`): a second loop runs the rest of the
 *     pipeline (gvn → isel → spill → rega) and emits each Fn, skipping
 *     fully-consumed inline-hinted functions (see `inline_fully_consumed`).
 *
 * Memory cost is O(TU size): the per-function `alloc()` pool keeps growing
 * during parse instead of being recycled between functions. For typical
 * SNES SDK TUs (≤ a few dozen functions, < 1 MB total IR), this is
 * negligible. The previous design used `open_memstream` to buffer each
 * function's asm output; that was a POSIX-2008 dependency unavailable on
 * Microsoft UCRT, which is why the design moved to in-place 2-pass. */
typedef struct CollectedFn CollectedFn;
struct CollectedFn {
    Fn *fn;
    CollectedFn *next;
};
static CollectedFn *collected_head;
static CollectedFn *collected_tail;

char debug['Z'+1] = {
	['P'] = 0, /* parsing */
	['M'] = 0, /* memory optimization */
	['N'] = 0, /* ssa construction */
	['C'] = 0, /* copy elimination */
	['F'] = 0, /* constant folding */
	['A'] = 0, /* abi lowering */
	['I'] = 0, /* instruction selection */
	['L'] = 0, /* liveness */
	['S'] = 0, /* spilling */
	['R'] = 0, /* reg. allocation */
	['V'] = 0, /* induction variables (OpenSNES) */
};

extern Target T_amd64_sysv;
extern Target T_amd64_apple;
extern Target T_arm64;
extern Target T_arm64_apple;
extern Target T_rv64;
extern Target T_w65816;

static Target *tlist[] = {
	&T_amd64_sysv,
	&T_amd64_apple,
	&T_arm64,
	&T_arm64_apple,
	&T_rv64,
	&T_w65816,
	0
};
static FILE *outf;
static int dbg;

/* OpenSNES (S5, 2026-10-09): the functions whose ADDRESS is used — in a
 * data item, or anywhere in code but as the target of a direct call. A
 * function that is neither exported nor in this set can only be entered by
 * a call this translation unit compiled, which lets the w65816 backend
 * drop the `rep #$20` it otherwise opens every function with (a callback
 * handed to the NMI or IRQ dispatcher, to the object engine, is entered
 * from assembly in whatever mode that code is in: its address is taken,
 * it keeps the instruction). */
static char **taken_name;
static int taken_n, taken_cap;

/* OpenSNES (lot E1, 2026-11-14): the data objects this translation unit
 * DEFINES (interned names). The w65816 backend gives each its own section,
 * which never crosses a bank (emit.c, wla_emitdat; the linker refuses an
 * object that does not fit its bank's slot), so a pointer derived from one
 * of them alone may step on 16 bits (w65816/emit.c, farptr_web). Every
 * function is emitted after the whole module is parsed (emit_collected),
 * so the set is complete when it is read. A common symbol is not one. */
static uint32_t *datdef_id;
static int datdef_n, datdef_cap;

static void
datdef_note(char *name)
{
	if (datdef_n == datdef_cap) {
		datdef_cap = datdef_cap ? datdef_cap * 2 : 64;
		datdef_id = realloc(datdef_id, datdef_cap * sizeof *datdef_id);
		if (!datdef_id)
			die("out of memory");
	}
	datdef_id[datdef_n++] = intern(name);
}

int
datdef_has(uint32_t id)
{
	int i;

	for (i = 0; i < datdef_n; i++)
		if (datdef_id[i] == id)
			return 1;
	return 0;
}

static void
addrtaken_note(const char *name)
{
	int i;

	for (i = 0; i < taken_n; i++)
		if (strcmp(taken_name[i], name) == 0)
			return;
	if (taken_n == taken_cap) {
		taken_cap = taken_cap ? taken_cap * 2 : 64;
		taken_name = realloc(taken_name, taken_cap * sizeof *taken_name);
		if (!taken_name)
			die("out of memory");
	}
	taken_name[taken_n] = emalloc(strlen(name) + 1);
	strcpy(taken_name[taken_n++], name);
}

/* L4 side table: the set, written as `; sframe addr` lines at the end of the unit */
int
addrtaken_count(void)
{
	return taken_n;
}

const char *
addrtaken_name(int i)
{
	return taken_name[i];
}

int
addrtaken(const char *name)
{
	int i;

	for (i = 0; i < taken_n; i++)
		if (strcmp(taken_name[i], name) == 0)
			return 1;
	return 0;
}

static void
addrtaken_scan(Fn *fn)
{
	Blk *b;
	Ins *i;
	Phi *p;
	uint n;
	int a;

#define NOTE(r) do { if (rtype(r) == RCon && fn->con[(r).val].type == CAddr) \
	addrtaken_note(str(fn->con[(r).val].sym.id)); } while (0)
	for (b = fn->start; b; b = b->link) {
		for (p = b->phi; p; p = p->link)
			for (n = 0; n < p->narg; n++)
				NOTE(p->arg[n]);
		for (i = b->ins; i < &b->ins[b->nins]; i++)
			for (a = 0; a < 2; a++)
				if (!(i->op == Ocall && a == 0))
					NOTE(i->arg[a]);
		NOTE(b->jmp.arg);
	}
#undef NOTE
}

static void
data(Dat *d)
{
	if (dbg)
		return;
	/* OpenSNES: no symbol the C uses may start with `_` (wla_name_guard,
	 * emit.c): the datum's name and every address it holds, judged once
	 * the whole unit is parsed. */
	if (d->type == DStart)
		wla_name_def(d->name, "object");
	else if (d->type != DEnd && d->isref && d->u.ref.name)
		wla_name_ref(d->u.ref.name);
	/* OpenSNES function inlining: data items that reference a symbol
	 * (e.g., `static void (*fp)(void) = foo;` -> `data $fp = { l $foo }`)
	 * count as indirect references to that symbol. Used by the inline
	 * pass to decide whether the symbol's standalone body must still
	 * be emitted.
	 *
	 * IMPORTANT — parsedat (parse.c) declares the local `Dat d` without
	 * initialising it before the DStart callback fires, so `d->isref`
	 * and `d->u.ref.name` carry stack garbage at that point. On Linux
	 * the bytes happen to be zero often enough that the test below
	 * fails; on macOS arm64 the stack is occasionally non-zero and the
	 * garbage pointer survives both checks, dereferencing into invalid
	 * memory and producing the SIGBUS hunted in chantier A6.11. Gate
	 * the lookup on a payload-bearing data type so we never trust the
	 * isref byte during the DStart/DEnd bookends. */
	if (d->type != DStart && d->type != DEnd
	&&  d->isref && d->u.ref.name) {
		inline_record_dat_ref(d->u.ref.name);
		addrtaken_note(d->u.ref.name);
	}
	emitdat(d, outf);
	if (d->type == DEnd && d->lnk && !d->lnk->common)
		datdef_note(d->name);
	if (d->type == DEnd) {
		fputs("/* end data */\n\n", outf);
		/* NOTE: no freeall() here — collected functions need to survive
		 * the rest of the parse. Pool is reclaimed in one shot by the
		 * post-parse `emit_collected` path. */
	}
}

/* OpenSNES function inlining: pass 2 — the rest of the per-function
 * pipeline (gvn → simpl → isel → rega) plus the asm emit. Split out of
 * `func()` so the post-parse `emit_collected` loop can run it on every
 * function AFTER the module-wide `inline_check` phase has finalised
 * consumption tallies. */
static void
finalize_and_emit(Fn *fn, FILE *out)
{
	uint n;

	/* OpenSNES: jump threading through blocks that only choose (cfg.c).
	 * BEFORE gvn, on plain SSA: gvn keeps one definition per value
	 * wherever it first met it, so after it a block this pass makes
	 * unreachable may hold the only definition of a value used elsewhere
	 * (gcm then asserts). To a fixed point, one block per round. */
	fillcfg(fn);
	filluse(fn);
	while (threadjnz(fn)) {
		fillcfg(fn);
		filluse(fn);
	}
	filldom(fn);
	reassoc(fn);
	gvn(fn);
	fillcfg(fn);
	filluse(fn);
	simpljnz(fn);
	filluse(fn);
	ivar(fn);
	filldom(fn);
	gcm(fn);
	filluse(fn);
	ssacheck(fn);
	T.abi1(fn);
	simpl(fn);
	fillcfg(fn);
	filluse(fn);
	T.isel(fn);
	fillcfg(fn);
	if (T.skiprega) {
		/* OpenSNES: see cmplast() — only where compare and branch
		 * must be adjacent to be fused */
		filluse(fn);
		cmplast(fn);
		filluse(fn);
		filldom(fn);
		sinkload(fn);
	}
	filllive(fn);
	fillloop(fn);
	fillcost(fn);
	if (!T.skiprega) {
		spill(fn);
		rega(fn);
		fillcfg(fn);
		simpljmp(fn);
	}
	/* When skiprega is set (w65816), phi nodes are preserved and
	 * lowered to copies by the emit code (emitphimoves).
	 * We skip simpljmp since it requires phi nodes to be gone. */
	fillcfg(fn);
	assert(fn->rpo[0] == fn->start);
	for (n=0;; n++)
		if (n == fn->nblk-1) {
			fn->rpo[n]->link = 0;
			break;
		} else
			fn->rpo[n]->link = fn->rpo[n+1];
	T.emitfn(fn, out);
	fprintf(out, "/* end function %s */\n\n", fn->name);
}

static void
func(Fn *fn)
{
	CollectedFn *c;

	if (dbg)
		fprintf(stderr, "**** Function %s ****", fn->name);
	/* OpenSNES: the function's name and every symbol it names, recorded
	 * before an inliner can drop either and judged once the whole unit is
	 * parsed (wla_name_guard, emit.c). */
	wla_name_def(fn->name, "function");
	for (int ci = 0; ci < fn->ncon; ci++)
		if (fn->con[ci].type == CAddr)
			wla_name_ref(str(fn->con[ci].sym.id));
	if (debug['P']) {
		fprintf(stderr, "\n> After parsing:\n");
		printfn(fn, stderr);
	}
	T.abi0(fn);
	fillcfg(fn);
	filluse(fn);
	if (!keeplocals)
		promote(fn);
	filluse(fn);
	ssa(fn);
	filluse(fn);
	ssacheck(fn);
	fillalias(fn);
	loadopt(fn);
	filluse(fn);
	fillalias(fn);
	coalesce(fn);
	filluse(fn);
	filldom(fn);
	ssacheck(fn);
	/* OpenSNES function inlining: hook after the SSA cleanup pipeline
	 * (promote/ssa/loadopt/coalesce). At this point allocas are gone
	 * and copies are dense; the heuristic measures canonical IR. */
	inline_record(fn);

	if (dbg) {
		/* Debug mode: run the rest of the pipeline immediately so the
		 * per-pass `debug[...]` traces fire in their natural order. No
		 * asm output is expected. */
		inline_check(fn);
		/* keep this copy of the pipeline in step with
		 * finalize_and_emit(): a trace must show what is emitted */
		fillcfg(fn); filluse(fn);
		while (threadjnz(fn)) {
			fillcfg(fn); filluse(fn);
		}
		filldom(fn);
		reassoc(fn);
		gvn(fn);
		fillcfg(fn); filluse(fn); simpljnz(fn); filluse(fn);
		ivar(fn);
		filldom(fn); gcm(fn);
		filluse(fn); ssacheck(fn);
		T.abi1(fn); simpl(fn);
		fillcfg(fn); filluse(fn);
		T.isel(fn);
		fillcfg(fn);
		if (T.skiprega) {
			filluse(fn); cmplast(fn);
			filluse(fn); filldom(fn); sinkload(fn);
		}
		filllive(fn); fillloop(fn); fillcost(fn);
		if (!T.skiprega) {
			spill(fn); rega(fn);
			fillcfg(fn); simpljmp(fn);
		}
		fillcfg(fn);
		fprintf(stderr, "\n");
		freeall();
		return;
	}

	/* Normal mode: collect the Fn for the post-parse 2-pass emit. The
	 * Fn's pool memory must survive until pass 2 runs, so NO freeall()
	 * happens here. */
	c = emalloc(sizeof *c);
	c->fn = fn;
	c->next = NULL;
	if (collected_tail) collected_tail->next = c;
	else                collected_head = c;
	collected_tail = c;
}

/* OpenSNES function inlining: post-parse 2-pass emit.
 *
 * Pass 1.b: run `inline_check` on every collected Fn so each callee's
 *           consumption counters reflect every TU caller.
 * Pass 2:   run the rest of the per-function pipeline and emit asm,
 *           skipping inline-hinted functions that are fully consumed
 *           (see `inline_fully_consumed`).
 *
 * One module-wide `freeall()` at the end reclaims the pool that grew
 * across every parsed function. */
static void
emit_collected(FILE *out)
{
	CollectedFn *c;

	/* what whole-function inlining asks first: how many direct calls
	 * each function has, and whose address is taken (the scan below is
	 * run again after inlining; a clone takes no new address) */
	for (c = collected_head; c; c = c->next) {
		inline_count_sites(c->fn);
		addrtaken_scan(c->fn);
	}

	/* Pass 1.b: module-wide inline_check phase */
	for (c = collected_head; c; c = c->next)
		inline_check(c->fn);

	/* the address-taken set, over the code as it stands after inlining
	 * (no later pass creates a reference to a function) */
	for (c = collected_head; c; c = c->next)
		addrtaken_scan(c->fn);

	/* Pass 2: finalize + emit, skipping fully-consumed inline bodies */
	for (c = collected_head; c; c = c->next) {
		Fn *fn = c->fn;
		if (fn->lnk.inline_hint && inline_fully_consumed(fn->name))
			continue;
		if (inline_absorbed(fn->name))
			continue;
		finalize_and_emit(fn, out);
	}

	freeall();
	collected_head = collected_tail = NULL;
}

static void
dbgfile(char *fn)
{
	emitdbgfile(fn, outf);
}

int
main(int ac, char *av[])
{
	Target **t;
	FILE *inf, *hf;
	char *f, *sep;
	int c;

#ifdef HAS_BACKTRACE
	signal(SIGBUS,  crash_handler);
	signal(SIGSEGV, crash_handler);
#endif

	T = Deftgt;
	outf = stdout;
	while ((c = getopt(ac, av, "ghd:o:t:")) != -1)
		switch (c) {
		case 'g':
			keeplocals = 1;
			break;
		case 'd':
			for (; *optarg; optarg++)
				if (isalpha(*optarg)) {
					debug[toupper(*optarg)] = 1;
					dbg = 1;
				}
			break;
		case 'o':
			if (strcmp(optarg, "-") != 0) {
				outf = fopen(optarg, "w");
				if (!outf) {
					fprintf(stderr, "cannot open '%s'\n", optarg);
					exit(1);
				}
			}
			break;
		case 't':
			if (strcmp(optarg, "?") == 0) {
				puts(T.name);
				exit(0);
			}
			for (t=tlist;; t++) {
				if (!*t) {
					fprintf(stderr, "unknown target '%s'\n", optarg);
					exit(1);
				}
				if (strcmp(optarg, (*t)->name) == 0) {
					T = **t;
					break;
				}
			}
			break;
		case 'h':
		default:
			hf = c != 'h' ? stderr : stdout;
			fprintf(hf, "%s [OPTIONS] {file.ssa, -}\n", av[0]);
			fprintf(hf, "\t%-11s prints this help\n", "-h");
			fprintf(hf, "\t%-11s output to file\n", "-o file");
			fprintf(hf, "\t%-11s generate for a target among:\n", "-t <target>");
			fprintf(hf, "\t%-11s ", "");
			for (t=tlist, sep=""; *t; t++, sep=", ") {
				fprintf(hf, "%s%s", sep, (*t)->name);
				if (*t == &Deftgt)
					fputs(" (default)", hf);
			}
			fprintf(hf, "\n");
			fprintf(hf, "\t%-11s dump debug information\n", "-d <flags>");
			exit(c != 'h');
		}

	do {
		f = av[optind];
		if (!f || strcmp(f, "-") == 0) {
			inf = stdin;
			f = "-";
		} else {
			inf = fopen(f, "r");
			if (!inf) {
				fprintf(stderr, "cannot open '%s'\n", f);
				exit(1);
			}
		}
		parse(inf, f, dbgfile, data, func);
		fclose(inf);
		wla_name_refs_check();
		/* Pass 1.b + 2 for this file, while its types are still alive
		 * (parse() resets the type table per file; the collected
		 * functions index into it). */
		if (!dbg)
			emit_collected(outf);
		freetyps();
	} while (++optind < ac);

	if (!dbg)
		T.emitfin(outf);

	exit(0);
}
