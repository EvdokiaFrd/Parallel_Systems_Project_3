import argparse
import subprocess
import os
import re
from collections import defaultdict
import matplotlib.pyplot as plt

# -----------------------------
# Arguments
# -----------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="MPI Polynomial Benchmark")
    parser.add_argument("--program", required=True, help="Path to MPI executable")
    parser.add_argument("--degrees", nargs="+", required=True, type=int)
    parser.add_argument("--procs", nargs="+", required=True, type=int)
    parser.add_argument("--output", default="mpi_results.txt")
    return parser.parse_args()

# -----------------------------
# Run MPI command
# -----------------------------
def run_command(cmd, output_file):
    print("Running:", " ".join(cmd))
    with open(output_file, "a") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.DEVNULL, text=True)

# -----------------------------
# Parse [RESULT] output
# -----------------------------
def parse_mpi_output(filename):
    data = defaultdict(dict)
    pattern = re.compile(
        r"\[RESULT\] n = (\d+) procs = (\d+), send = ([\d\.]+), compute = ([\d\.]+), receive = ([\d\.]+), total = ([\d\.]+)"
    )

    with open(filename) as f:
        for line in f:
            line = line.strip()
            m = pattern.match(line)
            if m:
                n = int(m.group(1))
                p = int(m.group(2))
                send_t = float(m.group(3))
                comp_t = float(m.group(4))
                recv_t = float(m.group(5))
                total_t = float(m.group(6))
                data[n][p] = {
                    "send": send_t,
                    "compute": comp_t,
                    "receive": recv_t,
                    "total": total_t
                }
    return data

# -----------------------------
# Plot results
# -----------------------------
def plot_results(data):
    for n in sorted(data.keys()):
        procs = sorted(data[n].keys())
        if 1 not in procs:
            print(f"Skipping n={n} (no serial run)")
            continue

        T1 = data[n][1]["total"]
        speedup = [T1 / data[n][p]["total"] for p in procs]
        efficiency = [T1 / (p * data[n][p]["total"]) for p in procs]

        fig = plt.figure(figsize=(8, 10))
        gs = fig.add_gridspec(3, 1, height_ratios=[3, 3, 1])

        ax_speed = fig.add_subplot(gs[0])
        ax_eff   = fig.add_subplot(gs[1])
        ax_tbl   = fig.add_subplot(gs[2])

        # -------- Speedup --------
        ax_speed.plot(procs, speedup, marker="o")
        ax_speed.set_title(f"MPI Speedup (n={n})")
        ax_speed.set_xlabel("Processes")
        ax_speed.set_ylabel("Speedup")
        ax_speed.grid(True)

        # -------- Efficiency --------
        ax_eff.plot(procs, efficiency, marker="o")
        ax_eff.set_title(f"MPI Efficiency (n={n})")
        ax_eff.set_xlabel("Processes")
        ax_eff.set_ylabel("Efficiency")
        ax_eff.set_ylim(0, 1.05)
        ax_eff.grid(True)

        # -------- Table --------
        ax_tbl.axis("off")

        table_data = [[p, f"{speedup[i]:.2f}", f"{efficiency[i]:.2f}"]
                      for i, p in enumerate(procs)]

        tbl = ax_tbl.table(
            cellText=table_data,
            colLabels=["Procs", "Speedup", "Efficiency"],
            cellLoc="center",
            loc="center"
        )

        tbl.scale(1, 1.5)

        plt.tight_layout()
        plt.savefig(f"mpi_n_{n}.png", dpi=300)
        plt.close()


# -----------------------------
# Main
# -----------------------------
def main():
    args = parse_args()

    if not os.path.isfile(args.program):
        print("Executable not found")
        return

    open(args.output, "w").close()

    for n in args.degrees:
        for p in args.procs:
            cmd = ["mpirun", "-np", str(p), args.program, str(n)]
            run_command(cmd, args.output)

    data = parse_mpi_output(args.output)
    plot_results(data)
    print("MPI plots generated successfully!")

if __name__ == "__main__":
    main()
