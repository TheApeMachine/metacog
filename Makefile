.PHONY: run

run:
	.venv/bin/python v5.py --mode hf-chat \
	--model google/gemma-4-12B-it \
	--jev-backend bev \
	--hindsight-url http://localhost:8888/mcp \
	--workspace-root ./workspace \
	--docker-image python:3.12-slim \
	--learn --save gemma_chat.pkl