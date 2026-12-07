# ECE5755 Lab 5 - GPT-2
#   make            build baseline and optimized binaries
#   make run        run both once
#   make ablation   build every ablation variant used in the report
#   make bench      time all variants (scripts/run_bench.sh)
#   make profile    gprof / gcov / cachegrind / perf (scripts/run_profile.sh)
#   make report     charts + tables + PDF
#   make zip        package lab5.zip

CC      ?= gcc
OPTFLAGS = -O3 -march=native -fopenmp -ffp-contract=off -Wall
BIN      = bin

.PHONY: all run ablation bench profile report zip clean

all: $(BIN)/gpt2_base $(BIN)/gpt2_opt

$(BIN):
	mkdir -p $(BIN)

# Baseline: exactly "gcc gpt2.c" (no optimization flags), as in the handout.
$(BIN)/gpt2_base: gpt2.c | $(BIN)
	$(CC) gpt2.c -o $@ -lm

$(BIN)/gpt2_opt: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) gpt2_opt.c -o $@ -lm

# --- ablation variants (cumulative, in the order of the report) ---
$(BIN)/base_O3: gpt2.c | $(BIN)
	$(CC) -O3 -march=native gpt2.c -o $@ -lm
$(BIN)/opt_layout: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) -DLIBC_RAND -DNO_HUGEPAGE -DNO_BATCH -DSCALAR gpt2_opt.c -o $@ -lm
$(BIN)/opt_batch: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) -DLIBC_RAND -DNO_HUGEPAGE -DSCALAR gpt2_opt.c -o $@ -lm
$(BIN)/opt_simd: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) -DLIBC_RAND -DNO_HUGEPAGE gpt2_opt.c -o $@ -lm
$(BIN)/opt_rng: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) -DNO_HUGEPAGE gpt2_opt.c -o $@ -lm
# --- leave-one-out variants (full build minus one optimization) ---
$(BIN)/loo_batch: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) -DNO_BATCH gpt2_opt.c -o $@ -lm
$(BIN)/loo_simd: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) -DSCALAR gpt2_opt.c -o $@ -lm
$(BIN)/loo_rng: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) -DLIBC_RAND gpt2_opt.c -o $@ -lm
$(BIN)/loo_huge: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) -DNO_HUGEPAGE gpt2_opt.c -o $@ -lm
# init bit-exactness check against glibc rand()
$(BIN)/gpt2_verify: gpt2_opt.c | $(BIN)
	$(CC) $(OPTFLAGS) -DVERIFY_INIT gpt2_opt.c -o $@ -lm

ABLATION = base_O3 opt_layout opt_batch opt_simd opt_rng loo_batch loo_simd loo_rng loo_huge gpt2_verify
ablation: all $(addprefix $(BIN)/,$(ABLATION))

run: all
	./$(BIN)/gpt2_base
	./$(BIN)/gpt2_opt

bench: ablation
	./scripts/run_bench.sh

profile: all
	./scripts/run_profile.sh

report:
	python3.12 scripts/make_charts.py
	cd report && tectonic lab5_report.tex

zip:
	rm -rf lab5 lab5.zip && mkdir -p lab5/scripts lab5/results
	cp gpt2.c gpt2_opt.c Makefile README.md lab5/
	cp scripts/* lab5/scripts/
	cp -r results/* lab5/results/
	cp report/lab5_report.pdf lab5/
	zip -qr lab5.zip lab5 && rm -rf lab5
	@echo "wrote lab5.zip"

clean:
	rm -rf $(BIN) gmon.out *.gcda *.gcno *.gcov cachegrind.out.* perf.data*
