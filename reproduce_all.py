"""
Regenerate every figure, table and number of the paper. Run from the repository folder:

    python reproduce_all.py                 # everything (about 15 minutes)
    python reproduce_all.py --skip-model    # only the data processing (about 1 minute)

Outputs go to figures/. The notebooks are executed in place, so their saved outputs are refreshed.
See docs/reproduction.md for which output belongs to which paper item.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
PROCESSING, MODEL = REPO / "processing", REPO / "model"

# Data processing scripts, in order (each writes its own figures/tables to figures/)
SCRIPTS = [
    "fit_decay.py",               # Table III numbers (friction fits)
    "plot_decay.py",              # Fig. 12
    "plot_imu_figure.py",         # Fig. 11
    "compare_imu_batch.py",       # Sec. VI-A, angular velocity (imu_validation_results.csv)
    "imu_orientation_check.py",   # Sec. VI-A, orientation (imu_orientation_results.csv)
    "plot_sine_compare.py",       # Fig. 13
    "analyse_repeatability.py",   # Sec. VI-C numbers (figures/results_repeatability/)
    "cutoff_frequency_paper.py",  # Fig. 16 and App. A numbers
]


def run_script(name):
    env = {**os.environ, "MPLBACKEND": "Agg"}                      # no windows
    log = REPO / "figures" / "logs" / f"{Path(name).stem}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, name], cwd=PROCESSING, env=env, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode == 0, log


def run_notebook(path, replace=None, save=True):
    """Execute a notebook top to bottom with a Jupyter kernel (needs ipykernel). replace = (old, new) text
    applied to the code before running (used for the cutoff switch). Outputs are saved back if save."""
    import json
    from jupyter_client.manager import start_new_kernel
    nb = json.loads(path.read_text(encoding="utf-8"))
    km, kc = start_new_kernel(kernel_name="python3", cwd=str(path.parent))
    kc.execute_interactive("%matplotlib inline", timeout=120)
    ok, count = True, 0
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            count += 1
            code = "".join(cell["source"])
            if replace and replace[0] in code:
                code = code.replace(*replace)
            outputs = []

            def hook(msg, outputs=outputs, count=count):
                mt, c = msg["header"]["msg_type"], msg["content"]
                if mt == "stream":
                    outputs.append({"output_type": "stream", "name": c["name"], "text": c["text"]})
                elif mt in ("display_data", "execute_result"):
                    o = {"output_type": mt, "data": c["data"], "metadata": c.get("metadata", {})}
                    if mt == "execute_result":
                        o["execution_count"] = count
                    outputs.append(o)
                elif mt == "error":
                    outputs.append({"output_type": "error", "ename": c["ename"], "evalue": c["evalue"],
                                    "traceback": c["traceback"]})
            reply = kc.execute_interactive(code, output_hook=hook, timeout=3600)
            cell["outputs"], cell["execution_count"] = outputs, count
            if reply["content"]["status"] != "ok":
                ok = False
                print("\n".join(next(o for o in outputs if o["output_type"] == "error")["traceback"]))
                break
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)
    if save:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-model", action="store_true", help="skip the simulation and inertia notebooks")
    args = ap.parse_args()

    steps = [(f"processing/{s}", lambda s=s: run_script(s)[0]) for s in SCRIPTS]
    if not args.skip_model:
        switch = ("CUTOFF_MEAS = 10.0   # [Hz]", "CUTOFF_MEAS = 4.0   # [Hz]")
        steps += [
            ("model/inertia_setup_vs_shell.ipynb (Fig. 15, Sec. VI-E)", lambda: run_notebook(MODEL / "inertia_setup_vs_shell.ipynb")),
            ("model/simulation_ypr.ipynb, 10 Hz (Fig. 14, Table II)", lambda: run_notebook(MODEL / "simulation_ypr.ipynb")),
            ("model/simulation_ypr.ipynb, 4 Hz (Sec. VI-D3 check)",
             lambda: run_notebook(MODEL / "simulation_ypr.ipynb", replace=switch, save=False)),
            ("model/simulation.ipynb, original coordinates", lambda: run_notebook(MODEL / "simulation.ipynb")),
            ("processing/baseline_noise.py (Sec. VI-D noise level)", lambda: run_script("baseline_noise.py")[0]),
            ("model/test_conventions.py (original vs ypr)",
             lambda: subprocess.run([sys.executable, "test_conventions.py"], cwd=MODEL).returncode == 0),
        ]

    t_all = time.time()
    for name, step in steps:
        t0 = time.time()
        print(f"{name} ...", end=" ", flush=True)
        ok = step()
        print(f"{'ok' if ok else 'FAILED'} ({time.time() - t0:.0f} s)")
        if not ok:
            print("Stopped. The log of a script is in figures/logs/.")
            sys.exit(1)
    print(f"Done in {time.time() - t_all:.0f} s. Outputs in figures/; see docs/reproduction.md.")


if __name__ == "__main__":
    main()
