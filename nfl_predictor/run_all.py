"""Runs the full pipeline: collect → compile → learn → predict → record → publish."""
import sys
import time

import bot_collector
import bot_compiler
import bot_learner
import bot_predictor
import publisher

STEPS = [("collect", bot_collector.run), ("compile", bot_compiler.run), ("learn", bot_learner.learn),
         ("predict", bot_predictor.run), ("record", bot_learner.run_record), ("publish", publisher.run)]

if __name__ == "__main__":
    skip = set(sys.argv[1:])  # e.g. `python run_all.py collect` reuses existing downloads
    for name, fn in STEPS:
        if name in skip:
            print(f"== {name}: skipped")
            continue
        t = time.time()
        print(f"== {name}")
        fn()
        print(f"   done in {time.time() - t:.1f}s")
