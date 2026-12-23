"""The bench reads only the frames it uses (wm_bench.windows; GOV-038 3.2.1): the same bytes as through the memory map and as from memory,
at the first and last clip and frame too. FALSIFIER: a file that ends too soon is refused, not read as zeros."""
import os
import sys
import tempfile

import numpy as np

sys.path[:0] = [".", "tools/devworld"]
import wm_bench as W  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (9, 40, 8, 8, 3), np.uint8)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.npy")
        np.save(p, x)
        m = np.load(p, mmap_mode="r")
        c, s = np.array([0, 8, 0, 8, 3, 3]), np.array([0, 20, 20, 0, 7, 8])
        want = np.stack([x[i, j:j + 20] for i, j in zip(c, s)])
        for frames in (x, m):
            got = W.windows(frames, c, s, 20)
            assert got.dtype == np.uint8 and np.array_equal(got, want)
        assert len(W._FILES) == 1, "the file was read through the map"
        try:                                                      # a clip beyond the end of the file
            W.windows(m, np.array([9]), np.array([0]), 20)
            raise AssertionError("a short read went unnoticed")
        except OSError:
            pass
    print("[wm_bench_windows] the same bytes from memory and by single reads; a read past the end is refused: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
