"""Which device the fixed-point analyses run on.

Every script that solves fixed points asks `fixed_point_device` for its
device. The answer is the GPU. A process that sees no GPU stops there instead
of running the solves on the CPU, unless the caller allows the CPU
(``--allow-cpu`` on the command line).

On the two-task MPN one Adam step of the dense solve took 1.7 ms on an A100
against 16 ms on 16 CPU cores (2026-12-16), and one probe takes up to 500 000
steps, so a silent fall-back to the CPU turns hours into days.
"""
import torch

ALLOW_CPU_FLAG = "--allow-cpu"


def fixed_point_device(allow_cpu=False):
    """Return the GPU; without one, the CPU if `allow_cpu`, otherwise raise.

    Call it before anything is deleted or written, so a job started without a
    GPU leaves the earlier results in place.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        print(f"[device] no GPU visible: solving fixed points on the CPU "
              f"({ALLOW_CPU_FLAG}).")
        return torch.device("cpu")
    raise RuntimeError(
        "No GPU is visible to this process, and the fixed-point analyses run "
        "on the GPU by default. Request a GPU for the job, or pass "
        f"{ALLOW_CPU_FLAG} to the analysis script to solve on the CPU (about "
        "ten times slower for the modulation solves).")


def add_allow_cpu_argument(parser):
    """Add ``--allow-cpu`` to the argument parser of a fixed-point script."""
    parser.add_argument(
        ALLOW_CPU_FLAG, action="store_true",
        help="Solve the fixed points on the CPU when the process sees no GPU "
             "(about ten times slower for the modulation solves). Without it "
             "the script stops instead of falling back to the CPU.")


def split_allow_cpu(argv):
    """For a script that reads positional arguments from ``sys.argv``: the
    arguments without ``--allow-cpu``, and whether it was among them."""
    return [arg for arg in argv if arg != ALLOW_CPU_FLAG], ALLOW_CPU_FLAG in argv
