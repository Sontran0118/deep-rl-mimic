.PHONY: smoke gate test

# End-to-end check: real MimicEnv + PPO for 1000 steps in a throwaway run directory.
smoke:
	python scripts/train.py --config configs/walk.yaml --total-steps 1000 --n-envs 2 --run-dir runs/smoke --overwrite

# PPO sanity gate: Pendulum-v1 should reach a return of about -200.
gate:
	python scripts/train.py --config configs/pendulum.yaml --overwrite

test:
	python -m unittest discover -s tests
