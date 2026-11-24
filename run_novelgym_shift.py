"""V5 tool changes with action costs, zero curiosity, and dense recovery probes."""
import sys
from benchmarks.nonstationary.overnight import main


if __name__ == "__main__":
    defaults = ["--tier", "novelgym_cost_12h", "--root", "runs/nonstationary/shift_12h",
                "--novelty", "tool_swap", "--minimum-updates", "8", "--maximum-updates", "128",
                "--pre-change-updates", "2",
                "--treatments", "none", "constant", "oracle", "detected"]
    raise SystemExit(main([*defaults, *sys.argv[1:]]))
