.PHONY: run smoke clean
run:
	bash run.sh $(ARGS)
smoke:
	python benchmark.py --cpu-only --count 8 --size 32 --batches 1 4 --repeats 1 --output smoke_artifacts
clean:
	rm -rf artifacts smoke_artifacts
