// RUN: %clang -std=c11 -ffast-math -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - 
// RUN: %clang -std=c11 -ffast-math -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - 
// RUN: %clang -std=c11 -ffast-math -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - 
// RUN: %clang -std=c11 -ffast-math -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - 
// RUN: %clang -std=c11 -ffast-math -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli - 
// RUN: %clang -std=c11 -ffast-math -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli - 
// RUN: %clang -std=c11 -ffast-math -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli - 
// RUN: %clang -std=c11 -ffast-math -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -

// Regression test for a loop nest where both inner loops are inactive and have
// no computable trip count, inside an active loop. The reverse pass of a
// wholly inactive dynamic loop is assumed to have one iteration, which must
// not free the per-iteration cache chunks of a loop nested inside it.
// (EnzymeAD/Enzyme.jl#3456)

#include "../test_utils.h"

void* __enzyme_augmentfwd(void*, ...);
void __enzyme_reverse(void*, ...);
int enzyme_const, enzyme_dup;

extern void exit(int);

// A tracking allocator for the tape: every freed pointer must be live, and
// every allocation must have been freed by the end. Fresh memory is filled
// with a nonzero pattern so that freeing an uninitialized slot is caught.
#define ARENA_SIZE (1 << 20)
#define MAX_LIVE 4096
static char arena[ARENA_SIZE] __attribute__((aligned(16)));
static unsigned long arena_used = 0;
static void *live_ptr[MAX_LIVE];
static unsigned long live_size[MAX_LIVE];
static int nlive = 0;

static int find_live(void *p) {
  for (int i = 0; i < nlive; i++)
    if (live_ptr[i] == p)
      return i;
  return -1;
}

void *malloc(unsigned long size) {
  unsigned long sz = (size + 15) & ~15ul;
  if (sz == 0)
    sz = 16;
  if (arena_used + sz > ARENA_SIZE || nlive == MAX_LIVE) {
    fprintf(stderr, "arena exhausted\n");
    exit(1);
  }
  char *p = arena + arena_used;
  arena_used += sz;
  for (unsigned long i = 0; i < sz; i++)
    p[i] = 0x5a;
  live_ptr[nlive] = p;
  live_size[nlive] = size;
  nlive++;
  return p;
}

void free(void *p) {
  if (!p)
    return;
  int i = find_live(p);
  if (i < 0) {
    fprintf(stderr, "free of a pointer that is not live: %p\n", p);
    exit(1);
  }
  nlive--;
  live_ptr[i] = live_ptr[nlive];
  live_size[i] = live_size[nlive];
}

void *realloc(void *p, unsigned long size) {
  char *n = malloc(size);
  if (p) {
    int i = find_live(p);
    if (i < 0) {
      fprintf(stderr, "realloc of a pointer that is not live: %p\n", p);
      exit(1);
    }
    unsigned long m = live_size[i] < size ? live_size[i] : size;
    for (unsigned long k = 0; k < m; k++)
      n[k] = ((char *)p)[k];
    free(p);
  }
  return n;
}

struct Table {
  unsigned long n;
};
struct Archetype {
  unsigned *tables;
  unsigned ntables;
};
struct Query {
  struct Archetype *archetypes;
  unsigned narchetypes;
  struct Table *tables;
};

// Adds x times the size of every nonempty table to *out, visiting the tables
// of each archetype in turn, restarting the search from the last position
// each time a table is found.
void run_loop(const struct Query *q, const double *x, double *out) {
  double acc = 0;
  int arch = 1, tab = 1;
  for (;;) {
    unsigned long n = 0;
    int found = 0;
    while (arch <= (int)q->narchetypes) {
      const struct Archetype *a = &q->archetypes[arch - 1];
      while (tab <= (int)a->ntables) {
        unsigned long tn = q->tables[a->tables[tab - 1] - 1].n;
        if (tn == 0) {
          tab++;
          continue;
        }
        n = tn;
        found = 1;
        tab++;
        break;
      }
      if (found)
        break;
      arch++;
      tab = 1;
    }
    if (!found)
      break;
    acc += (double)n * *x;
  }
  *out += acc;
}

int main() {
  // The second archetype's only table is reached after skipping the first
  // archetype, so the first iteration of the archetype loop does not enter
  // the table loop then.
  unsigned t1[1] = {1};
  unsigned t2[1] = {2};
  struct Archetype archetypes[2] = {{t1, 1}, {t2, 1}};
  struct Table tables[3] = {{1}, {2}, {3}};
  struct Query q = {archetypes, 2, tables};

  double x = 2.0, x_b = 0.0;
  double out = 0.0, out_b = 1.0;
  void *tape = __enzyme_augmentfwd((void *)run_loop, enzyme_const, &q,
                                   enzyme_dup, &x, &x_b, enzyme_dup, &out,
                                   &out_b);
  __enzyme_reverse((void *)run_loop, enzyme_const, &q, enzyme_dup, &x, &x_b,
                   enzyme_dup, &out, &out_b, tape);

  APPROX_EQ(out, 6.0, 1e-10);
  APPROX_EQ(x_b, 3.0, 1e-10);
  TEST_EQ(nlive, 0);
  return 0;
}
