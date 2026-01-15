import argparse
import subprocess
import os
import re
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ------------------ Args ------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--program", required=True)
    p.add_argument("--rows", nargs="+", type=int, required=True)
    p.add_argument("--sparsity", nargs="+", type=int, required=True)
    p.add_argument("--loops", nargs="+", type=int, required=True)
    p.add_argument("--procs", nargs="+", type=int, required=True)
    p.add_argument("--output", default="mpi_results.txt")
    return p.parse_args()


# ------------------ Run ------------------
def run_command(cmd, outfile):
    print("Running:", " ".join(cmd))
    with open(outfile, "a") as f:
        subprocess.run(cmd, stdout=f, stderr=f, text=True)


# ------------------ Parse ------------------
RESULT_RE = re.compile(
    r"\[RESULT\]\s*const\s*=\s*([\d\.]+),\s*commun\s*=\s*([\d\.]+),\s*"
    r"CSR\s*=\s*([\d\.]+),\s*total_CSR\s*=\s*([\d\.]+),\s*"
    r"t_with_desnse\s*=\s*([\d\.]+),\s*serial\s*=\s*([\d\.]+),\s*"
    r"rows\s*=\s*(\d+),\s*sparsity\s*=\s*(\d+),\s*loops\s*=\s*(\d+),\s*procs\s*=\s*(\d+)"
)


def parse_output(file):
    data = defaultdict(dict)
    with open(file) as f:
        for line in f:
            m = RESULT_RE.search(line)
            if not m:
                continue

            csr_t = float(m.group(3))
            rows = int(m.group(7))
            sparsity = int(m.group(8))
            loops = int(m.group(9))
            procs = int(m.group(10))

            key = (rows, sparsity, loops)
            data[key][procs] = {"csr": csr_t}
    return data


# ------------------ Plot ------------------
def plot_results(data):
    for key in sorted(data):
        rows, sparsity, loops = key

        if 1 not in data[key]:
            print(f"Missing procs=1 for {key}, skipping")
            continue

        procs = sorted(data[key])
        base = data[key][1]["csr"]

        speedup = []
        efficiency = []

        for p in procs:
            t = data[key][p]["csr"]
            s = base / t
            speedup.append(s)
            efficiency.append(s / p)

        fig, axes = plt.subplots(2, 1, figsize=(10, 12))

        axes[0].plot(procs, speedup, marker="o")
        axes[0].set_title(f"CSR Speedup (MPI)\nrows={rows}, sparsity={sparsity}, loops={loops}")
        axes[0].set_xlabel("Processes")
        axes[0].set_ylabel("Speedup")
        axes[0].grid(True)

        axes[1].plot(procs, efficiency, marker="s")
        axes[1].set_title("Efficiency")
        axes[1].set_xlabel("Processes")
        axes[1].set_ylabel("Efficiency")
        axes[1].set_ylim(0, 1.05)
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(f"csr_mpi_rows{rows}_sp{sparsity}_loops{loops}.png", dpi=300)
        plt.close()


# ------------------ Main ------------------
def main():
    args = parse_args()
    open(args.output, "w").close()

    for r in args.rows:
        for s in args.sparsity:
            for l in args.loops:
                for p in args.procs:
                    cmd = [
                        "mpirun", "-np", str(p),
                        args.program,
                        "-r", str(r),
                        "-s", str(s),
                        "-l", str(l)
                    ]
                    run_command(cmd, args.output)

    data = parse_output(args.output)
    plot_results(data)
    print("Correct MPI CSR speedup & efficiency plots generated!")


if __name__ == "__main__":
    main()
