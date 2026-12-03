/* kpanel: read filter and library-size counter for target-exon coverage (tadapt lane C).
   usage: kpanel -t target.fa -n norm.fa -o hits.fa -c counts.tsv -p PREFIX [-k 27] [-j threads] [-s norm_step] < reads.fa
   reads.fa: FASTA with one header line and one sequence line per read (fasterq-dump --fasta-unsorted).
   target.fa: sequences of ONE target gene (any number of records). A read sharing >= 1 exact canonical k-mer with it, at any
              position, is written to hits.fa as ">PREFIX|name".
   norm.fa:   records ">N<int>[ anything]"; the integer is the gene index. k-mers shared between two genes are ignored. Each read is
              counted for the first unambiguous gene found at every norm_step-th position (library-size normaliser).
              With -m M only reads whose spot number is divisible by M are counted (systematic sample; the same spots for both mates).
   counts.tsv: "gene_index<TAB>reads" for non-zero genes, then "#reads N", "#bases B", "#target_hits H", "#norm_reads M". */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int K = 27, NSTEP = 8, NEVERY = 1;
static uint64_t MASK;
static int8_t CODE[256];
#define EMPTY (~0ULL)
typedef struct { uint64_t *key; int32_t *val; uint64_t mask, n; } tab_t;
static tab_t TT, TN;
static int n_genes = 0;

static inline uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
static void tab_init(tab_t *t, size_t nbases) {
    uint64_t size; for (size = 1024; size < (uint64_t)nbases * 2 + 1024; size <<= 1);
    t->key = malloc(size * sizeof(uint64_t)); t->val = malloc(size * sizeof(int32_t));
    if (!t->key || !t->val) { fprintf(stderr, "kpanel: out of memory\n"); exit(2); }
    memset(t->key, 0xff, size * sizeof(uint64_t)); t->mask = size - 1; t->n = 0;
}
static void tab_put(tab_t *t, uint64_t k, int32_t v) {
    uint64_t i = mix(k) & t->mask;
    while (t->key[i] != EMPTY) { if (t->key[i] == k) { if (t->val[i] != v) t->val[i] = -2; return; } i = (i + 1) & t->mask; }
    t->key[i] = k; t->val[i] = v; t->n++;
}
static inline int32_t tab_get(const tab_t *t, uint64_t k) {      /* -1 = absent, -2 = ambiguous */
    uint64_t i = mix(k) & t->mask;
    while (t->key[i] != EMPTY) { if (t->key[i] == k) return t->val[i]; i = (i + 1) & t->mask; }
    return -1;
}
static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
    char *b = malloc(n + 1); if (!b || (long)fread(b, 1, n, f) != n) { fprintf(stderr, "kpanel: cannot read %s\n", path); exit(2); }
    fclose(f); b[n] = 0; *len = n; return b;
}
static void load_ref(const char *path, tab_t *t, int is_norm) {
    size_t n; char *b = slurp(path, &n); tab_init(t, n);
    int32_t gene = 0; uint64_t f = 0, r = 0; int len = 0, records = 0;
    for (size_t i = 0; i < n; i++) {
        char c = b[i];
        if (c == '>') {
            gene = is_norm ? atoi(b + i + 2) : 0; if (gene >= n_genes && is_norm) n_genes = gene + 1;
            while (i < n && b[i] != '\n') i++;
            len = 0; f = r = 0; records++; continue;
        }
        if (c == '\n' || c == '\r') continue;
        int x = CODE[(unsigned char)c];
        if (x < 0) { len = 0; f = r = 0; continue; }
        f = ((f << 2) | (uint64_t)x) & MASK;
        r = (r >> 2) | ((uint64_t)(3 - x) << (2 * (K - 1)));
        if (++len >= K) tab_put(t, f < r ? f : r, gene);
    }
    free(b);
    if (!records || !t->n) { fprintf(stderr, "kpanel: empty reference %s\n", path); exit(2); }
    fprintf(stderr, "kpanel: %s records %d k-mers %llu\n", path, records, (unsigned long long)t->n);
}

/* spot number of a read name such as "SRR123.4567 ..." (0 when absent): normaliser sampling by spot keeps mates together */
static inline uint64_t spot_of(const char *h, size_t n) {
    size_t i = 0; while (i < n && h[i] != '.' && h[i] != ' ') i++;
    if (i >= n || h[i] != '.') return 0;
    uint64_t v = 0; for (i++; i < n && h[i] >= '0' && h[i] <= '9'; i++) v = v * 10 + (uint64_t)(h[i] - '0');
    return v;
}

/* one read: bit 0 = target hit; *gene = normaliser gene or -1 (only looked up when do_norm) */
static int scan_read(const char *s, size_t n, int do_norm, int32_t *gene) {
    uint64_t f = 0, r = 0; int len = 0, hit = 0; *gene = -1;
    for (size_t i = 0; i < n; i++) {
        int x = CODE[(unsigned char)s[i]];
        if (x < 0) { len = 0; f = r = 0; continue; }
        f = ((f << 2) | (uint64_t)x) & MASK;
        r = (r >> 2) | ((uint64_t)(3 - x) << (2 * (K - 1)));
        if (++len < K) continue;
        size_t p = i + 1 - K; uint64_t can = f < r ? f : r;
        if (!hit && tab_get(&TT, can) != -1) hit = 1;
        if (do_norm && *gene < 0 && p % NSTEP == 0) { int32_t g = tab_get(&TN, can); if (g >= 0) *gene = g; }
        if (hit && (*gene >= 0 || !do_norm)) break;
    }
    return hit;
}

#define CHUNK (8u << 20)
typedef struct job { char *data; size_t len; struct job *next; } job_t;
static job_t *q_head = NULL, *q_tail = NULL, *free_list = NULL;
static int q_done = 0;
static pthread_mutex_t qm = PTHREAD_MUTEX_INITIALIZER, om = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t q_more = PTHREAD_COND_INITIALIZER, q_free = PTHREAD_COND_INITIALIZER;
static FILE *fo; static const char *PREFIX = "r";
typedef struct { uint64_t *count; uint64_t reads, bases, hits, norm; } stat_t;

static void *worker(void *arg) {
    stat_t *st = arg; size_t ocap = CHUNK + (CHUNK >> 1); char *out = malloc(ocap);
    for (;;) {
        pthread_mutex_lock(&qm);
        while (!q_head && !q_done) pthread_cond_wait(&q_more, &qm);
        job_t *j = q_head;
        if (!j) { pthread_mutex_unlock(&qm); break; }
        q_head = j->next; if (!q_head) q_tail = NULL;
        pthread_mutex_unlock(&qm);
        size_t olen = 0, pl = strlen(PREFIX); char *p = j->data, *end = j->data + j->len;
        while (p < end) {
            if (*p != '>') { char *nl = memchr(p, '\n', end - p); if (!nl) break; p = nl + 1; continue; }
            char *h_end = memchr(p, '\n', end - p); if (!h_end) break;
            char *s = h_end + 1; if (s >= end) break;
            char *s_end = memchr(s, '\n', end - s); if (!s_end) s_end = end;
            size_t n = s_end - s; while (n && s[n - 1] == '\r') n--;
            int32_t g; int hit = scan_read(s, n, NEVERY <= 1 || spot_of(p + 1, h_end - p - 1) % NEVERY == 0, &g);
            st->reads++; st->bases += n;
            if (g >= 0) { st->count[g]++; st->norm++; }
            if (hit) {
                st->hits++;
                size_t hl = h_end - p - 1; const char *sp = memchr(p + 1, ' ', hl); if (sp) hl = sp - p - 1;
                size_t need = olen + pl + hl + n + 8;
                if (need > ocap) { ocap = need * 2; out = realloc(out, ocap); }
                out[olen++] = '>'; memcpy(out + olen, PREFIX, pl); olen += pl; out[olen++] = '|';
                memcpy(out + olen, p + 1, hl); olen += hl; out[olen++] = '\n';
                memcpy(out + olen, s, n); olen += n; out[olen++] = '\n';
            }
            p = s_end + 1;
        }
        if (olen) { pthread_mutex_lock(&om); fwrite(out, 1, olen, fo); pthread_mutex_unlock(&om); }
        pthread_mutex_lock(&qm); j->next = free_list; free_list = j; pthread_cond_signal(&q_free); pthread_mutex_unlock(&qm);
    }
    free(out); return NULL;
}

int main(int argc, char **argv) {
    const char *tref = NULL, *nref = NULL, *outp = NULL, *cnt = NULL; int o, threads = 4;
    while ((o = getopt(argc, argv, "t:n:o:c:p:k:j:s:m:")) != -1) {
        if (o == 't') tref = optarg; else if (o == 'n') nref = optarg; else if (o == 'o') outp = optarg; else if (o == 'c') cnt = optarg;
        else if (o == 'p') PREFIX = optarg; else if (o == 'k') K = atoi(optarg); else if (o == 'j') threads = atoi(optarg); else if (o == 's') NSTEP = atoi(optarg);
        else if (o == 'm') NEVERY = atoi(optarg);
    }
    if (!tref || !nref || !outp || !cnt || K < 15 || K > 31 || threads < 1 || NSTEP < 1 || NEVERY < 1) { fprintf(stderr, "usage: kpanel -t target.fa -n norm.fa -o hits.fa -c counts.tsv -p PREFIX [-k 27] [-j 4] [-s 8] [-m 1]\n"); return 2; }
    MASK = (1ULL << (2 * K)) - 1;
    memset(CODE, -1, sizeof CODE); CODE['A'] = CODE['a'] = 0; CODE['C'] = CODE['c'] = 1; CODE['G'] = CODE['g'] = 2; CODE['T'] = CODE['t'] = 3;
    load_ref(tref, &TT, 0); load_ref(nref, &TN, 1);
    fo = fopen(outp, "ab"); if (!fo) { perror(outp); return 2; }
    int nbuf = threads * 2 + 2;
    for (int i = 0; i < nbuf; i++) { job_t *j = calloc(1, sizeof *j); j->data = malloc(CHUNK + 1); j->next = free_list; free_list = j; }
    pthread_t *th = malloc(threads * sizeof *th); stat_t *st = calloc(threads, sizeof *st);
    for (int i = 0; i < threads; i++) { st[i].count = calloc(n_genes, sizeof(uint64_t)); pthread_create(&th[i], NULL, worker, &st[i]); }
    char *carry = malloc(CHUNK); size_t nc = 0; int eof = 0;
    while (!eof) {
        pthread_mutex_lock(&qm);
        while (!free_list) pthread_cond_wait(&q_free, &qm);
        job_t *j = free_list; free_list = j->next;
        pthread_mutex_unlock(&qm);
        memcpy(j->data, carry, nc); size_t len = nc; nc = 0;
        while (len < CHUNK) { size_t got = fread(j->data + len, 1, CHUNK - len, stdin); len += got; if (!got) { eof = 1; break; } }
        if (!eof) {                                   /* cut before the last record start so that every chunk holds whole records */
            size_t cut = len; while (cut > 1 && !(j->data[cut - 1] == '>' && j->data[cut - 2] == '\n')) cut--;
            if (cut <= 1) { fprintf(stderr, "kpanel: no record boundary in a %u byte chunk\n", CHUNK); return 2; }
            cut--; nc = len - cut; memcpy(carry, j->data + cut, nc); len = cut;
        }
        j->len = len; j->next = NULL;
        pthread_mutex_lock(&qm);
        if (q_tail) q_tail->next = j; else q_head = j; q_tail = j;
        pthread_cond_signal(&q_more); pthread_mutex_unlock(&qm);
    }
    pthread_mutex_lock(&qm); q_done = 1; pthread_cond_broadcast(&q_more); pthread_mutex_unlock(&qm);
    uint64_t reads = 0, bases = 0, hits = 0, norm = 0;
    for (int i = 0; i < threads; i++) { pthread_join(th[i], NULL); reads += st[i].reads; bases += st[i].bases; hits += st[i].hits; norm += st[i].norm; }
    if (fclose(fo)) { perror("close hits"); return 2; }
    FILE *fc = fopen(cnt, "w"); if (!fc) { perror(cnt); return 2; }
    for (int g = 0; g < n_genes; g++) { uint64_t s = 0; for (int i = 0; i < threads; i++) s += st[i].count[g]; if (s) fprintf(fc, "%d\t%llu\n", g, (unsigned long long)s); }
    fprintf(fc, "#reads\t%llu\n#bases\t%llu\n#target_hits\t%llu\n#norm_reads\t%llu\n", (unsigned long long)reads, (unsigned long long)bases, (unsigned long long)hits, (unsigned long long)norm);
    if (fclose(fc)) { perror("close counts"); return 2; }
    return 0;
}
