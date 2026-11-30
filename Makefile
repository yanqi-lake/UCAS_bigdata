# 个贷违约预测 —— 常用命令（在项目根目录执行）
# 环境：WSL Ubuntu-24.04 + .venv（python3.12）

PY := .venv/bin/python

.PHONY: setup verify eda e1 e2 e3 e4 submission test clean help

help:
	@echo "make setup   创建 .venv 并安装 requirements.txt"
	@echo "make verify  数据自检（MD5/行列数/提交样例对齐）"
	@echo "make eda     P1 数据治理与 EDA（表格 + 图）"
	@echo "make e1      P3 目标域四模型基线（E1）"
	@echo "make e2      P4 目标域+源域直接融合（E2）"
	@echo "make test    跑单测"
	@echo "make clean   清缓存"

setup:
	python3 -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt

verify:
	$(PY) scripts/00_verify_data.py

eda:
	$(PY) scripts/01_eda.py --section all

e1:
	PYTHONPATH=. $(PY) scripts/15_run_e1.py

e2:
	PYTHONPATH=. $(PY) scripts/16_run_transfer.py

e3:
	PYTHONPATH=. $(PY) scripts/17_run_e3.py

e4:
	PYTHONPATH=. $(PY) scripts/18_ablation.py

submission:
	PYTHONPATH=. $(PY) scripts/19_submission.py

test:
	$(PY) -m pytest

clean:
	rm -rf .pytest_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
