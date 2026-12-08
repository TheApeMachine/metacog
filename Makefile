PAPER_DIR ?= paper
PAPER_SEEDS ?= 15
PAPER_TRAIN_EPS ?= 80
PAPER_EVAL_EPS ?= 100
PAPER_HF_MODEL ?=
PAPER_HF_RESULTS ?= $(PAPER_DIR)/hf_results_gemma4_12b.json,$(PAPER_DIR)/hf_results_qwen25_7b.json,$(PAPER_DIR)/hf_results_mistral_7b.json
PAPER_WSP_RESULTS ?= $(PAPER_DIR)/wsp_results_gemma4_12b.json,$(PAPER_DIR)/wsp_results_qwen25_7b.json,$(PAPER_DIR)/wsp_results_mistral_7b.json

.PHONY: run paper paper-clean

run:
	.venv/bin/python v5.py --mode hf-chat \
	--model google/gemma-4-12B-it \
	--jev-backend bev \
	--hindsight-url http://localhost:8888/mcp \
	--workspace-root ./workspace \
	--docker-image python:3.12-slim \
	--learn --save gemma_chat.pkl

paper:
	.venv/bin/python paper_gen.py \
		--out-dir $(PAPER_DIR) \
		--seeds $(PAPER_SEEDS) \
		--train-episodes $(PAPER_TRAIN_EPS) \
		--eval-episodes $(PAPER_EVAL_EPS) \
		$(if $(PAPER_HF_MODEL),--hf-model $(PAPER_HF_MODEL),) \
		$(if $(PAPER_HF_RESULTS),--hf-results $(PAPER_HF_RESULTS),) \
		$(if $(PAPER_WSP_RESULTS),--wsp-results $(PAPER_WSP_RESULTS),)
	@command -v pdflatex >/dev/null 2>&1 || { echo "Error: pdflatex not found in PATH (TeX files generated in $(PAPER_DIR)/)."; exit 1; }
	cd $(PAPER_DIR) && \
		pdflatex -interaction=nonstopmode -halt-on-error metacog_paper.tex && \
		bibtex metacog_paper && \
		pdflatex -interaction=nonstopmode -halt-on-error metacog_paper.tex && \
		pdflatex -interaction=nonstopmode -halt-on-error metacog_paper.tex
	@echo "Built $(PAPER_DIR)/metacog_paper.pdf"

paper-clean:
	rm -f $(PAPER_DIR)/*.aux $(PAPER_DIR)/*.bbl $(PAPER_DIR)/*.blg $(PAPER_DIR)/*.log $(PAPER_DIR)/*.out $(PAPER_DIR)/*.toc $(PAPER_DIR)/*.fls $(PAPER_DIR)/*.fdb_latexmk