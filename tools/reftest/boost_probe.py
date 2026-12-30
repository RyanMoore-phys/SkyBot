"""probe.py, with every start of the exploration boost written down in $BOOST_LOG (ASS-047 5.2, gentler way). Only reads: the call itself is passed on unchanged."""
import os
import runpy
import sys

from developmental_ai.policy import actor_critic as A

owners = [c for c in vars(A).values() if isinstance(c, type) and "start_entropy_boost" in vars(c)]
assert owners, "nobody starts an exploration boost"
for c in owners:
    def told(self, factor, updates, _first=c.start_entropy_boost):
        _first(self, factor, updates)
        open(os.environ["BOOST_LOG"], "a").write(f"{self._ent_boost_factor} {self._ent_boost_total}\n")
    c.start_entropy_boost = told
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
