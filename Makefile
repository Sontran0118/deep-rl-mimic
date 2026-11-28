.PHONY: smoke
smoke:
	python scripts/train.py --config configs/walk.yaml --total-steps 1000
