#include "all.h"

enum {
	SecText,
	SecData,
	SecBss,
};

static int datasec_counter = 0;

/*
 * Initialized data handling for SNES (w65816):
 *
 * Problem: Initialized static variables like "static u8 x = 5;" need to
 * live in RAM (writable), but their initial values must come from ROM.
 *
 * Solution:
 * 1. Variable storage goes in RAMSECTION (RAM)
 * 2. Initial values go in a ROM section with format:
 *    [ram_addr:2][size:2][data:N]
 * 3. crt0 copies init data from ROM to RAM at startup
 *
 * We buffer data items and emit both sections at DEnd when we know the size.
 */

/* Buffer for accumulating initialized data. It grows with the object: a
 * fixed 16384 items (2026-10-14) refused a const table of 16385 elements,
 * 16 KB of u8, with "too many data items" and no name. What bounds an
 * object now is the cartridge — a section cannot span a ROM bank — and the
 * linker says so, naming it. */
typedef struct {
	int type;       /* DB, DH, DW, DL, or -1 for string, -2 for ref, -3 for zero-fill */
	int64_t num;    /* numeric value or size for zero-fill */
	char *str;      /* string value (if type == -1) */
	struct {        /* reference (if type == -2) */
		char *name;
		int64_t off;
	} ref;
	int reftype;    /* original type for references (DB, DH, etc.) */
} InitItem;
static InitItem *init_items;
static int init_count, init_cap;
static int64_t init_total_size;

/* room for one more item */
static void
init_grow(void)
{
	if (init_count < init_cap)
		return;
	init_cap = init_cap ? 2 * init_cap : 1024;
	init_items = realloc(init_items, (size_t)init_cap * sizeof *init_items);
	if (!init_items)
		die("out of memory for an initialized object");
}

/* Current data definition info */
static char *cur_data_name;
static Lnk *cur_data_lnk;
static int has_nonzero_data;

/* Size of each data type in bytes */
static int dtype_size[] = {
	[DB] = 1,
	[DH] = 2,
	[DW] = 4,
	[DL] = 4
};

/* Is p a `\ooo` escape (three octal digits)? The front end writes every
 * byte that is not printable, and `"` and `\` themselves, that way. */
static int
octal_escape(const char *p)
{
	return p[0] == '\\'
		&& p[1] >= '0' && p[1] <= '3'
		&& p[2] >= '0' && p[2] <= '7'
		&& p[3] >= '0' && p[3] <= '7';
}

/* Emit a string for WLA-DX, whose .ASC knows no octal escape: each one is
 * written as a number between the pieces of text,
 * "Hello\012World\000" -> "Hello", 10, "World", 0
 * Until 2026-10-09 only \000 was converted. Any other escape was copied
 * into the .ASC string, where WLA-DX reads `\0` as a NUL and anything else
 * as a backslash: "\n" came out as 0, '1', '2', "\xF0" as '\\', '3', '6',
 * '0' — wrong bytes, and more of them than the C code counts. A newline, a
 * tab, a quote or a backslash in a string literal, or any byte above 0x7E,
 * was enough.
 */
static void
emit_wladx_string(char *str, FILE *f)
{
	char *p = str;
	int in_string = 0;
	int need_comma = 0;

	/* Skip opening quote if present */
	if (*p == '"')
		p++;

	fputs("\t.ASC ", f);

	while (*p) {
		/* an octal escape: a number, outside the quotes */
		if (octal_escape(p)) {
			if (in_string) {
				fputc('"', f);
				in_string = 0;
			}
			if (need_comma)
				fputs(", ", f);
			fprintf(f, "%d", (p[1]-'0')*64 + (p[2]-'0')*8 + (p[3]-'0'));
			need_comma = 1;
			p += 4;
			continue;
		}
		/* Check for closing quote */
		if (*p == '"' && p[1] == '\0') {
			if (in_string)
				fputc('"', f);
			break;
		}
		/* Regular character */
		if (!in_string) {
			if (need_comma)
				fputs(", ", f);
			fputc('"', f);
			in_string = 1;
			need_comma = 1;
		}
		fputc(*p, f);
		p++;
	}

	/* Close string if still open and not ended by closing quote */
	if (in_string && *p != '"')
		fputc('"', f);

	fputc('\n', f);
}

/* Calculate string length including null terminators */
static int64_t
string_length(char *str)
{
	char *p = str;
	int64_t len = 0;

	if (*p == '"')
		p++;

	while (*p) {
		if (octal_escape(p)) {
			len++;  /* one byte */
			p += 4;
		} else if (*p == '"' && p[1] == '\0') {
			break;
		} else {
			len++;
			p++;
		}
	}
	return len;
}

static void wla_emitdat(Dat *d, FILE *f);

/* OpenSNES: WLA-DX reads a trailing `.b`, `.w` or `.l` (either case) of a
 * label operand as a size suffix: `jmp @x.l` names `x`, `jsl g.b` calls `g`.
 * No label may end that way, or it either fails the link ("unknown label")
 * or, when the shorter name exists, binds silently to it. */
int
wla_size_suffix(const char *s)
{
	size_t n = strlen(s);

	return n >= 2 && s[n-2] == '.' && strchr("bBwWlL", s[n-1]);
}

/* Every label the backend defines goes through here: the function's name,
 * each block's name, each datum's name. A symbol (function or datum) of
 * that shape is a file-scope static of a source named b.c, w.c or l.c
 * (cproc names a static `name.<stem>`): the user renames the file. A block
 * label of that shape is the compiler's own fault. QBE_LABEL_FAULT=noguard
 * skips the guard (the provoked fault, to show what the assembler does). */
void
wla_label_guard(const char *name, const char *what, const char *fn)
{
	static int off = -1;
	const char *dot;

	if (off < 0) {
		char *e = getenv("QBE_LABEL_FAULT");
		off = e && strcmp(e, "noguard") == 0;
	}
	if (off || !wla_size_suffix(name))
		return;
	if (strcmp(what, "block") != 0) {
		dot = strrchr(name, '.');
		err("%s `%s` ends in `%s`, which the assembler reads as a size "
		    "suffix (it would call or read `%.*s`): a file-scope static of a "
		    "source named %s.c is misread by the assembler; rename the file",
		    what, name, dot, (int)(dot - name), name, dot + 1);
	}
	die("internal compiler error: block label `%s` of function %s ends in "
	    "`%s`, which the assembler reads as a size suffix "
	    "(compiler/qbe/emit.c, wla_label_guard)",
	    name, fn ? fn : "?", strrchr(name, '.'));
}

/* OpenSNES: WLA-DX makes a label that starts with `_` local to the section
 * that defines it (wla-dx phase_3.c and wlalink write.c: such a label never
 * enters the global map; doc/asmsyntax.rst "Labels"), and every C function
 * and object has a section of its own: nothing else can reach it. A
 * reference to `_t.main` that finds no label is then retried by wlalink
 * as `main` (write.c, FIX_REFERENCES: "try removing the namespace"), so a
 * static `_t` of main.c read the function main without a word; elsewhere the
 * link fails, and an external `_sizeof_x` binds to the size of `x`. So no
 * symbol the C uses may start with `_` (C reserves
 * those names at file scope for the implementation; the runtime's `__mul16`
 * and the like are written by the back end, never through the IR). A
 * label the compiler makes for an unnamed object (`.L<stem>_string.N`)
 * starts with `_` when the source file's name does. QBE_LABEL_FAULT=noguard
 * skips this guard too. */
static int wla_target(void);

void
wla_name_guard(const char *name, const char *what)
{
	static int off = -1;
	const char *tu, *lab;
	size_t n, tn;
	int stat;

	if (off < 0) {
		char *e = getenv("QBE_LABEL_FAULT");
		off = e && strcmp(e, "noguard") == 0;
	}
	lab = name;
	if (lab[0] == '.' && lab[1] == 'L')
		lab += 2;
	if (off || lab[0] != '_' || !wla_target())
		return;
	tu = getenv("CC65816_TU");
	if (lab != name)
		err("the label `%s` of an unnamed object (a string literal, a "
		    "block-scope static or a compound literal) starts with `_`, "
		    "and the assembler keeps a label that starts with `_` inside "
		    "its own section; it does because the name of the source file "
		    "does (or a character a label cannot hold, turned into `_`): "
		    "rename the file", lab);
	n = strlen(lab);
	tn = tu ? strlen(tu) : 0;
	stat = tn && n > tn + 1 && lab[n-tn-1] == '.'
	       && strcmp(lab + n - tn, tu) == 0;
	if (stat)
		n -= tn + 1;
	err("%s%s `%.*s` starts with `_`, and the assembler keeps a "
	    "label that starts with `_` inside its own section: %s; rename "
	    "it (C reserves names starting with `_` at file scope for the "
	    "implementation)",
	    stat ? "static " : "", what, (int)n, lab,
	    strcmp(what, "name") == 0
	    ? "no definition in another section can be reached through it (the "
	      "link fails, or binds it to another symbol without a word)"
	    : "no other function could reach it (it would read another "
	      "address without a word, or fail the link)");
}

/* The guard judges a name the unit USES: a function or an object of this
 * unit that nothing names is harmless (nothing tries to reach its label;
 * the library's `__opensnes_force_emit_*` anchors are such objects), and a
 * definition read from another unit is refused in that unit. So the names
 * a function or an object holds are kept, with the `_` definitions of the
 * unit, until the whole unit is parsed (a global's storage is emitted after
 * the functions that read it); a used name the unit defines is refused as
 * that definition. Only names that start with `_` are kept. */
typedef struct { char *name; const char *what; } NameUse;
static NameUse *name_defs, *name_refs;
static int name_defs_n, name_defs_cap, name_refs_n, name_refs_cap;

static int
name_kept(const char *name)
{
	if (name[0] == '.' && name[1] == 'L')
		name += 2;
	return name[0] == '_';
}

static void
name_push(NameUse **v, int *n, int *cap, const char *name, const char *what)
{
	if (*n == *cap) {
		*cap = *cap ? 2 * *cap : 8;
		*v = realloc(*v, *cap * sizeof **v);
		if (!*v)
			die("out of memory");
	}
	(*v)[*n].name = emalloc(strlen(name) + 1);
	strcpy((*v)[*n].name, name);
	(*v)[(*n)++].what = what;
}

void
wla_name_def(const char *name, const char *what)
{
	if (name_kept(name))
		name_push(&name_defs, &name_defs_n, &name_defs_cap, name, what);
}

void
wla_name_ref(const char *name)
{
	if (name_kept(name))
		name_push(&name_refs, &name_refs_n, &name_refs_cap, name, "name");
}

void
wla_name_refs_check(void)
{
	int i, j;

	for (i = 0; i < name_refs_n; i++) {
		const char *what = "name";

		for (j = 0; j < name_defs_n; j++)
			if (strcmp(name_defs[j].name, name_refs[i].name) == 0)
				what = name_defs[j].what;
		wla_name_guard(name_refs[i].name, what);
	}
	for (i = 0; i < name_refs_n; i++)
		free(name_refs[i].name);
	for (i = 0; i < name_defs_n; i++)
		free(name_defs[i].name);
	name_refs_n = name_defs_n = 0;
}

static void
wla_emitlnk(char *n, Lnk *l, int s, FILE *f)
{
	char *pfx;
	char *name;
	(void)l;  /* WLA-DX doesn't use linkage flags */

	pfx = n[0] == '"' ? "" : T.assym;

	/* WLA-DX: strip .L prefix from local labels (e.g., .Lstring.1 -> string.1)
	 * WLA-DX doesn't support labels starting with '.' */
	name = n;
	if (n[0] == '.' && n[1] == 'L')
		name = n + 2;

	/* WLA-DX compatible section syntax for w65816 */
	switch (s) {
	case SecText:
		fprintf(f, ".SECTION \".text.%s\" SUPERFREE\n", name);
		break;
	case SecData:
		/* OpenSNES #127.3: C const data is read through far addressing
		 * (#121: `lda.l sym`, `lda.l sym,x`, `[tcc__r9]`) and handed to
		 * the lib as far pointers, so it never needed the code bank.
		 * SEMISUPERFREE BANKS ASSET_BANKS lets the linker walk the memory
		 * map's asset banks (highest first) and keeps bank $00 for code;
		 * ASSET_BANKS is a string .DEFINE in every memmap the SDK ships
		 * (wrap_asm includes it before this unit). */
		fprintf(f, ".SECTION \".rodata.%d\" SEMISUPERFREE BANKS ASSET_BANKS\n", ++datasec_counter);
		break;
	case SecBss:
		/* BSS goes to RAM (SLOT 1) not ROM. OpenSNES B2: a `section ".far"`
		 * object lives in bank $7E (SLOT 2 = $2000-$FFFF), outside the 8 KB
		 * bank-0 band — the C side reads it with far addressing (QUALFAR). */
		if (l && l->sec && strstr(l->sec, ".far"))
			fprintf(f, ".RAMSECTION \".far.%d\" BANK $7E SLOT 2\n", ++datasec_counter);
		else
			fprintf(f, ".RAMSECTION \".bss.%d\" BANK 0 SLOT 1\n", ++datasec_counter);
		break;
	}
	/* WLA-DX: skip .globl since we compile as single file.
	 * Symbols are visible within the same compilation unit. */
	fprintf(f, "%s%s:\n", pfx, name);
}

/* The two emitters above speak WLA-DX for the w65816 target. The
 * upstream ELF/Mach-O emitters (QBE e0ded59, the fork's base) are kept
 * verbatim below so the amd64 / arm64 / rv64 targets still assemble:
 * that is what lets `tools/test.sh` (the upstream suite) run natively on
 * the host and exercise the shared passes this fork patched. The public
 * emitlnk / emitdat dispatch on the selected target. */

static void
elf_emitlnk(char *n, Lnk *l, int s, FILE *f)
{
	static char *sec[2][3] = {
		[0][SecText] = ".text",
		[0][SecData] = ".data",
		[0][SecBss] = ".bss",
		[1][SecText] = ".abort \"unreachable\"",
		[1][SecData] = ".section .tdata,\"awT\"",
		[1][SecBss] = ".section .tbss,\"awT\"",
	};
	char *pfx, *sfx;

	pfx = n[0] == '"' ? "" : T.assym;
	sfx = "";
	if (T.apple && l->thread) {
		l->sec = "__DATA";
		l->secf = "__thread_data,thread_local_regular";
		sfx = "$tlv$init";
		fputs(
			".section __DATA,__thread_vars,"
			"thread_local_variables\n",
			f
		);
		fprintf(f, "%s%s:\n", pfx, n);
		fprintf(f,
			"\t.quad __tlv_bootstrap\n"
			"\t.quad 0\n"
			"\t.quad %s%s%s\n\n",
			pfx, n, sfx
		);
	}
	if (l->sec) {
		fprintf(f, ".section %s", l->sec);
		if (l->secf)
			fprintf(f, ",%s", l->secf);
	} else
		fputs(sec[l->thread != 0][s], f);
	fputc('\n', f);
	if (l->align)
		fprintf(f, ".balign %d\n", l->align);
	if (l->export)
		fprintf(f, ".globl %s%s\n", pfx, n);
	fprintf(f, "%s%s%s:\n", pfx, n, sfx);
}


static void
elf_emitdat(Dat *d, FILE *f)
{
	static struct {
		char decl[8];
		int64_t mask;
	} di[] = {
		[DB] = {"\t.byte", 0xffL},
		[DH] = {"\t.short", 0xffffL},
		[DW] = {"\t.int", 0xffffffffL},
		[DL] = {"\t.quad", -1L},
	};
	static int64_t zero;
	char *p;

	switch (d->type) {
	case DStart:
		zero = 0;
		break;
	case DEnd:
		if (d->lnk->common) {
			if (zero == -1)
				die("invalid common data definition");
			p = d->name[0] == '"' ? "" : T.assym;
			fprintf(f, ".comm %s%s,%"PRId64,
				p, d->name, zero);
			if (d->lnk->align)
				fprintf(f, ",%d", d->lnk->align);
			fputc('\n', f);
		}
		else if (zero != -1) {
			elf_emitlnk(d->name, d->lnk, SecBss, f);
			fprintf(f, "\t.fill %"PRId64",1,0\n", zero);
		}
		break;
	case DZ:
		if (zero != -1)
			zero += d->u.num;
		else
			fprintf(f, "\t.fill %"PRId64",1,0\n", d->u.num);
		break;
	default:
		if (zero != -1) {
			elf_emitlnk(d->name, d->lnk, SecData, f);
			if (zero > 0)
				fprintf(f, "\t.fill %"PRId64",1,0\n", zero);
			zero = -1;
		}
		if (d->isstr) {
			if (d->type != DB)
				err("strings only supported for 'b' currently");
			fprintf(f, "\t.ascii %s\n", d->u.str);
		}
		else if (d->isref) {
			p = d->u.ref.name[0] == '"' ? "" : T.assym;
			fprintf(f, "%s %s%s%+"PRId64"\n",
				di[d->type].decl, p, d->u.ref.name,
				d->u.ref.off);
		}
		else {
			fprintf(f, "%s %"PRId64"\n",
				di[d->type].decl,
				d->u.num & di[d->type].mask);
		}
		break;
	}
}

static int
wla_target(void)
{
	return strcmp(T.name, "w65816") == 0;
}

void
emitlnk(char *n, Lnk *l, int s, FILE *f)
{
	if (wla_target())
		wla_emitlnk(n, l, s, f);
	else
		elf_emitlnk(n, l, s, f);
}

void
emitdat(Dat *d, FILE *f)
{
	if (wla_target())
		wla_emitdat(d, f);
	else
		elf_emitdat(d, f);
}

void
emitfnlnk(char *n, Lnk *l, FILE *f)
{
	emitlnk(n, l, SecText, f);
}

/* Emit buffered init data items to file
 *
 * WLA-DX directive byte counts diverge from QBE's `dtype_size` for two
 * cases:
 *   - `.dl <symbol>` writes a 24-bit long address (3 bytes), not 4.
 *   - `.dl <number>` writes 4 bytes, but DL items are 8 bytes wide on
 *     this target (cproc treats `unsigned long` and pointers as 8 bytes
 *     to match the SSA register width).
 * Without padding, `static const` aggregates with pointer fields end
 * up shorter in ROM than the C struct layout cproc compiles against,
 * and every field after the first pointer is read at the wrong offset.
 * We close the gap by emitting `.dsb N, 0` after each WLA directive
 * whose written size is smaller than the QBE `dtype_size`.
 */
static int reftype_emit_size[] = {
	[DB] = 1,  /* .db <sym>  — 1 byte (unlikely path) */
	[DH] = 2,  /* .dw <sym>  — 16-bit address */
	[DW] = 3,  /* .dl <sym>  — 24-bit address */
	[DL] = 3,  /* .dl <sym>  — 24-bit address */
};

/* NOTE: WLA-DX's `.dl` writes 24-bit values for NUMBERS too (verified
 * empirically: `.dl 0` in a struct produced a 3-byte hole — the anim.h
 * AnimClip NULL-durations field, 2026-07-07). The old table claimed 4
 * bytes, so numeric DW/DL fields got NO pad (dtype_size 4 - "4" = 0)
 * and, worse, values above 24 bits would be silently truncated. Numeric
 * DW/DL are therefore emitted as two explicit `.dw` halves (see below)
 * and this table only covers DB/DH. */
static int numtype_emit_size[] = {
	[DB] = 1,  /* .db <n>  */
	[DH] = 2,  /* .dw <n>  */
};

static void
emit_init_data(FILE *f)
{
	static char *dtoa[] = {
		[DB] = "\t.db",
		[DH] = "\t.dw",
		[DW] = "\t.dl",
		[DL] = "\t.dl"
	};
	char *p;
	int i, type, pad;

	for (i = 0; i < init_count; i++) {
		if (init_items[i].type == -1) {
			/* String */
			emit_wladx_string(init_items[i].str, f);
		} else if (init_items[i].type == -2) {
			/* Reference */
			char *refname = init_items[i].ref.name;
			if (refname[0] == '.' && refname[1] == 'L')
				refname = refname + 2;
			p = refname[0] == '"' ? "" : T.assym;
			type = init_items[i].reftype;
			fprintf(f, "%s %s%s%+"PRId64"\n",
				dtoa[type], p, refname,
				init_items[i].ref.off);
			pad = dtype_size[type] - reftype_emit_size[type];
			if (pad > 0)
				fprintf(f, "\t.dsb %d, 0\n", pad);
		} else if (init_items[i].type == -3) {
			/* Zero-fill */
			fprintf(f, "\t.dsb %"PRId64", 0\n", init_items[i].num);
		} else {
			/* Numeric value */
			type = init_items[i].type;
			if (type == DW || type == DL) {
				/* 32-bit literal: two .dw halves — right-sized
				 * (4 bytes, matching dtype_size) and immune to
				 * WLA `.dl`'s 24-bit truncation. */
				fprintf(f, "\t.dw %"PRId64"\n",
					init_items[i].num & 0xFFFF);
				fprintf(f, "\t.dw %"PRId64"\n",
					(init_items[i].num >> 16) & 0xFFFF);
				pad = dtype_size[type] - 4;
			} else {
				fprintf(f, "%s %"PRId64"\n",
					dtoa[type], init_items[i].num);
				pad = dtype_size[type] - numtype_emit_size[type];
			}
			if (pad > 0)
				fprintf(f, "\t.dsb %d, 0\n", pad);
		}
	}
}

static void
wla_emitdat(Dat *d, FILE *f)
{
	char *p;
	char *name;
	int sec_id;

	switch (d->type) {
	case DStart:
		/* Reset state for new data definition */
		init_count = 0;
		init_total_size = 0;
		cur_data_name = d->name;
		cur_data_lnk = d->lnk;
		has_nonzero_data = 0;
		break;

	case DEnd:
		wla_label_guard(cur_data_name, "datum", 0);
		if (d->lnk->common) {
			/* Common data - not supported for now */
			if (has_nonzero_data)
				die("initialized common data not supported");
			p = d->name[0] == '"' ? "" : T.assym;
			fprintf(f, ".comm %s%s,%"PRId64,
				p, d->name, init_total_size);
			if (d->lnk->align)
				fprintf(f, ",%d", d->lnk->align);
			fputc('\n', f);
		}
		else if (!has_nonzero_data) {
			/* Pure BSS - only zeros, emit RAMSECTION (bank $7E for `.far`, B2) */
			sec_id = ++datasec_counter;
			if (cur_data_lnk && cur_data_lnk->sec && strstr(cur_data_lnk->sec, ".far"))
				fprintf(f, ".RAMSECTION \".far.%d\" BANK $7E SLOT 2\n", sec_id);
			else
				fprintf(f, ".RAMSECTION \".bss.%d\" BANK 0 SLOT 1\n", sec_id);
			p = cur_data_name[0] == '"' ? "" : T.assym;
			name = cur_data_name;
			if (name[0] == '.' && name[1] == 'L')
				name = name + 2;
			fprintf(f, "%s%s:\n", p, name);
			fprintf(f, "\tdsb %"PRId64"\n", init_total_size);
			fputs(".ENDS\n", f);
		}
		else if (cur_data_lnk && cur_data_lnk->sec
		         && (strcmp(cur_data_lnk->sec, ".rodata") == 0
		             || strcmp(cur_data_lnk->sec, "\".rodata\"") == 0)) {
			/* Const data (section ".rodata") - keep in ROM */
			sec_id = ++datasec_counter;
			p = cur_data_name[0] == '"' ? "" : T.assym;
			name = cur_data_name;
			if (name[0] == '.' && name[1] == 'L')
				name = name + 2;
			fprintf(f, ".SECTION \".rodata.%d\" SEMISUPERFREE BANKS ASSET_BANKS\n", sec_id);  /* #127.3, see emitlnk */
			fprintf(f, "%s%s:\n", p, name);
			emit_init_data(f);
			fputs(".ENDS\n", f);
		}
		else {
			/* Mutable initialized data - emit RAM section + ROM init record.
			 * OpenSNES B2: a `section ".far"` object lives in bank $7E
			 * (SLOT 2); the init record carries the target bank byte so
			 * crt0's CopyInitData writes through a 24-bit pointer. */
			int far = cur_data_lnk && cur_data_lnk->sec
			          && strstr(cur_data_lnk->sec, ".far");
			sec_id = ++datasec_counter;
			p = cur_data_name[0] == '"' ? "" : T.assym;
			name = cur_data_name;
			if (name[0] == '.' && name[1] == 'L')
				name = name + 2;

			/* 1. Emit RAMSECTION for the variable */
			if (far)
				fprintf(f, ".RAMSECTION \".far.%d\" BANK $7E SLOT 2\n", sec_id);
			else
				fprintf(f, ".RAMSECTION \".data.%d\" BANK 0 SLOT 1\n", sec_id);
			fprintf(f, "%s%s:\n", p, name);
			fprintf(f, "\tdsb %"PRId64"\n", init_total_size);
			fputs(".ENDS\n\n", f);

			/* 2. Emit ROM section with init data */
			/* Format: [target_addr:2][target_bank:1][size:2][data:N]
			 * (templates/data_init_start.asm, crt0.asm CopyInitData) */
			/* Use APPENDTO to add to the existing .data_init section */
			fprintf(f, ".SECTION \".data_init.%d\" SEMIFREE APPENDTO \".data_init\"\n", sec_id);
			fprintf(f, "\t.dw %s%s\n", p, name);  /* RAM target address */
			fprintf(f, "\t.db :%s%s\n", p, name);  /* RAM target bank ($00 or $7E) */
			fprintf(f, "\t.dw %"PRId64"\n", init_total_size);  /* Size */
			emit_init_data(f);  /* Actual data bytes */
			fputs(".ENDS\n", f);
		}
		break;

	case DZ:
		/* Zero-fill: buffered like any other item. An object of zeros
		 * only never reads the buffer (pure BSS at DEnd), but a zero-fill
		 * that comes BEFORE the first value is part of the object: it was
		 * skipped until 2026-10-08, so `int t[4] = { [2] = 7 };` or a
		 * struct starting with zero bit-fields was emitted short — the
		 * values moved to the front, and for a RAM object the init record
		 * announced more bytes than it carried, shifting every record
		 * after it. (difftest_stmt, seed 62) */
		init_grow();
		init_items[init_count].type = -3;
		init_items[init_count].num = d->u.num;
		init_count++;
		init_total_size += d->u.num;
		break;

	default:
		/* DB, DH, DW, DL - actual data */
		has_nonzero_data = 1;

		init_grow();

		if (d->isstr) {
			if (d->type != DB)
				err("strings only supported for 'b' currently");
			init_items[init_count].type = -1;
			init_items[init_count].str = d->u.str;
			init_total_size += string_length(d->u.str);
		}
		else if (d->isref) {
			/* Must copy the string - tokval.str is a static buffer
			 * that gets overwritten by subsequent tokens */
			size_t len = strlen(d->u.ref.name) + 1;
			char *name_copy = emalloc(len);
			memcpy(name_copy, d->u.ref.name, len);
			init_items[init_count].type = -2;
			init_items[init_count].ref.name = name_copy;
			init_items[init_count].ref.off = d->u.ref.off;
			init_items[init_count].reftype = d->type;
			init_total_size += dtype_size[d->type];
		}
		else {
			init_items[init_count].type = d->type;
			init_items[init_count].num = d->u.num;
			init_total_size += dtype_size[d->type];
		}
		init_count++;
		break;
	}
}

typedef struct Asmbits Asmbits;

struct Asmbits {
	bits n;
	int size;
	Asmbits *link;
};

static Asmbits *stash;

int
stashbits(bits n, int size)
{
	Asmbits **pb, *b;
	int i;

	assert(size == 4 || size == 8 || size == 16);
	for (pb=&stash, i=0; (b=*pb); pb=&b->link, i++)
		if (size <= b->size && b->n == n)
			return i;
	b = emalloc(sizeof *b);
	b->n = n;
	b->size = size;
	b->link = 0;
	*pb = b;
	return i;
}

static void
emitfin(FILE *f, char *sec[3])
{
	Asmbits *b;
	int lg, i;
	union { int32_t i; float f; } u;

	if (!stash)
		return;
	fprintf(f, "/* floating point constants */\n");
	for (lg=4; lg>=2; lg--)
		for (b=stash, i=0; b; b=b->link, i++) {
			if (b->size == (1<<lg)) {
				fprintf(f,
					".section %s\n"
					".p2align %d\n"
					"%sfp%d:",
					sec[lg-2], lg, T.asloc, i
				);
				if (lg == 4)
					fprintf(f,
						"\n\t.quad %"PRId64
						"\n\t.quad 0\n\n",
						(int64_t)b->n);
				else if (lg == 3)
					fprintf(f,
						"\n\t.quad %"PRId64
						" /* %f */\n\n",
						(int64_t)b->n,
						*(double *)&b->n);
				else if (lg == 2) {
					u.i = b->n;
					fprintf(f,
						"\n\t.int %"PRId32
						" /* %f */\n\n",
						u.i, (double)u.f);
				}
			}
		}
	while ((b=stash)) {
		stash = b->link;
		free(b);
	}
}

void
elf_emitfin(FILE *f)
{
	static char *sec[3] = { ".rodata", ".rodata", ".rodata" };

	emitfin(f ,sec);
	fprintf(f, ".section .note.GNU-stack,\"\",@progbits\n");
}

void
elf_emitfnfin(char *fn, FILE *f)
{
	fprintf(f, ".type %s, @function\n", fn);
	fprintf(f, ".size %s, .-%s\n", fn, fn);
}

void
macho_emitfin(FILE *f)
{
	static char *sec[3] = {
		"__TEXT,__literal4,4byte_literals",
		"__TEXT,__literal8,8byte_literals",
		".abort \"unreachable\"",
	};

	emitfin(f, sec);
}

static uint32_t *file;
static uint nfile;
static uint curfile;

void
emitdbgfile(char *fn, FILE *f)
{
	uint32_t id;
	uint n;

	id = intern(fn);
	for (n=0; n<nfile; n++)
		if (file[n] == id) {
			/* gas requires positive
			 * file numbers */
			curfile = n + 1;
			return;
		}
	if (!file)
		file = vnew(0, sizeof *file, PHeap);
	vgrow(&file, ++nfile);
	file[nfile-1] = id;
	curfile = nfile;
	fprintf(f, ".file %u %s\n", curfile, fn);
}

void
emitdbgloc(uint line, uint col, FILE *f)
{
	if (col != 0)
		fprintf(f, "\t.loc %u %u %u\n", curfile, line, col);
	else
		fprintf(f, "\t.loc %u %u\n", curfile, line);
}
