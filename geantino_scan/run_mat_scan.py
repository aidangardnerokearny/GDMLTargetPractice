#!/usr/bin/env python3
"""One command: GDML in, material-budget plots out.

    python3 scans/run_material_scan.py --gdml gdml/MAIA_v0.gdml -o scan_maia
    python3 scans/run_material_scan.py --gdml my.gdml -o scan --phi 75            # one plane at phi=75
    python3 scans/run_material_scan.py --gdml my.gdml -o scan --phi 0 180 --nphi 36   # phi-averaged

Steps (each checks its result before the next one runs):
  1. write a geantino YAML with a theta direction GRID: one ray through the centre
     of every theta bin, all in ONE fixed phi plane (default 90 deg, straight up),
     so every ray samples the same azimuthal slice of the detector. Geantinos fly
     straight, so this is an exact, noise-free scan. --phi MIN MAX with --nphi N
     instead spreads N planes over the range (events = ntheta x nphi)
  2. gdmltp dry-run (in the container) -> beam.dat + gdmltp_run.mac + staged GDML
  3. build the patched g4sim (material-budget branches) if it is not there yet
  4. run g4sim on the macro (in the container) -> output_0.root, log in g4sim.log
  5. sanity-check the ntuple (branches present, step vectors cleared per event)
  6. material_scan.py -> output_0_material.root   (runs on the host, needs PyROOT+TGeo)
  7. plot_material.py -> output_0_material.pdf/.png

Run it from any directory, with the Python that has PyROOT (the one you use for
the analysis scripts). Containers are run with Apptainer, as on the OSPool AP.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent          # GDMLTargetPractice/
SCANS = REPO / "scans"


def die(msg):
    sys.exit(f"\n[material-scan] ERROR: {msg}")


def say(msg):
    print(f"[material-scan] {msg}", flush=True)


def run(cmd, cwd, log=None):
    """Run a command, streaming its output (and copying it to `log` if given)."""
    say("$ " + " ".join(str(c) for c in cmd))
    with subprocess.Popen([str(c) for c in cmd], cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as p:
        out = open(log, "w") if log else None
        for line in p.stdout:
            sys.stdout.write(line)
            if out:
                out.write(line)
        if out:
            out.close()
    if p.returncode != 0:
        die(f"command failed (exit {p.returncode}): {cmd[0]} ... (see output above)")


def apptainer(sif, *args, binds=()):
    """apptainer exec with this repo first on PYTHONPATH, so the dry-run uses YOUR
    checkout's gdmltp (with theta/phi support), not the copy baked into the image."""
    cmd = ["apptainer", "exec", "--env", f"PYTHONPATH={REPO}"]
    for b in binds:
        cmd += ["--bind", str(b)]
    return cmd + [str(sif), *args]


def outside_home(*paths):
    """Directories Apptainer won't see by default (it mounts $HOME and the cwd)."""
    home = Path.home().resolve()
    dirs = sorted({Path(p).resolve() for p in paths})
    dirs = [d for d in dirs if home not in d.parents and d != home]
    return [d for d in dirs if not any(o in d.parents for o in dirs)]   # parent covers child


# --------------------------------------------------------------------------- #
def write_yaml(path, gdml, a):
    path.write_text(f"""\
# written by run_material_scan.py -- geantino direction grid (one ray per bin centre)
generator: geant4
geometry:
  gdml: {gdml}
beam:
  particle: geantino
  energy: {{ mode: mono, value: "{a.energy}" }}   # irrelevant for geantinos
  position: "0 0 0 mm"
  direction:
    theta: {{ dist: grid, n: {a.ntheta}, min: "{a.theta[0]} deg", max: "{a.theta[1]} deg" }}
    phi:   {phi_yaml(a)}
run:
  events: {a.ntheta * n_phi(a)}         # one event per grid ray
  seed: {a.seed}
""")


def n_phi(a):
    return 1 if len(a.phi) == 1 else a.nphi


def phi_yaml(a):
    if len(a.phi) == 1:                      # a single plane: every ray at exactly this phi
        return f'"{a.phi[0]} deg"'
    return f'{{ dist: grid, n: {a.nphi}, min: "{a.phi[0]} deg", max: "{a.phi[1]} deg" }}'


def check_macro(mac, events):
    text = mac.read_text()
    if "/gun/beamFile" not in text or "/gun/direction" in text:
        die(f"{mac} has no /gun/beamFile (or still has /gun/direction): the dry-run used a "
            "gdmltp without theta/phi support. Apply theta-direction.patch to this checkout.")
    if f"/run/beamOn {events}" not in text:
        die(f"{mac} does not request {events} events")
    n = sum(1 for line in (mac.parent / "beam.dat").read_text().splitlines()
            if line.strip() and not line.startswith("#"))
    if n != events:
        die(f"beam.dat has {n} rays but {events} events were requested")
    say(f"macro OK: replays {n} rays from beam.dat")


def ensure_g4sim(sif, build, rebuild):
    exe = build / "g4sim"
    if rebuild and build.exists():
        shutil.rmtree(build)
    if not exe.exists():
        say(f"building patched g4sim in {build}")
        run(apptainer(sif, "bash", "-c",
                      f"cmake -S {REPO / 'g4sim'} -B {build} && cmake --build {build} -j4"),
            cwd=REPO)
    if b"step_nX0" not in exe.read_bytes():
        die(f"{exe} has no step_nX0 branch: it was built from unpatched sources. "
            "Apply the material-budget patch to g4sim/ and rerun with --rebuild.")
    say(f"g4sim OK: {exe}")
    return exe


def check_ntuple(root_file):
    """Branches present, and step vectors reset every event (the missing-.clear() bug)."""
    import ROOT
    f = ROOT.TFile.Open(str(root_file))
    if not f or f.IsZombie():
        die(f"cannot open {root_file}")
    t = f.Get("tree")
    need = ["step_trackID", "step_length", "step_nX0", "step_nLambda"]
    missing = [b for b in need if not t.GetBranch(b)]
    if missing:
        die(f"{root_file} lacks {', '.join(missing)}")
    for i in range(min(50, t.GetEntries())):
        t.GetEntry(i)
        if len(t.step_nX0) != len(t.step_trackID):
            die(f"event {i}: step_nX0 has {len(t.step_nX0)} entries but step_trackID has "
                f"{len(t.step_trackID)} -- step_nX0/step_nLambda are not cleared in "
                "RunAction::FillEvent. Add step_nX0.clear(); step_nLambda.clear(); and rebuild.")
    say(f"ntuple OK: {t.GetEntries()} events, step vectors consistent")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gdml", required=True, help="geometry to scan")
    ap.add_argument("-o", "--outdir", required=True, help="new or empty output directory")
    ap.add_argument("--ntheta", type=int, default=180, help="theta bins (one ray row each)")
    ap.add_argument("--nphi", type=int, default=1,
                    help="phi planes when --phi is a range MIN MAX (ignored for one angle)")
    ap.add_argument("--theta", type=float, nargs=2, default=[0, 180], metavar=("MIN", "MAX"),
                    help="theta range of the grid, deg (default 0 180)")
    ap.add_argument("--phi", type=float, nargs="+", default=[90.0], metavar="DEG",
                    help="one angle = a single phi plane (default 90 = straight up); "
                         "two angles MIN MAX = a grid of --nphi planes over that range")
    ap.add_argument("--energy", default="1 GeV")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--exclude", nargs="+", default=[], help="layers to leave off the plot")
    ap.add_argument("--sif", default=REPO / "gdmltp.sif", type=Path)
    ap.add_argument("--build", default=REPO / "build-x0", type=Path,
                    help="g4sim build directory (built here if missing)")
    ap.add_argument("--rebuild", action="store_true", help="force a fresh g4sim build")
    ap.add_argument("--force", action="store_true", help="allow a non-empty output directory")
    a = ap.parse_args()
    if len(a.phi) not in (1, 2):
        ap.error("--phi takes one angle (a plane) or two (MIN MAX, with --nphi)")

    gdml = Path(a.gdml).resolve()
    out = Path(a.outdir).resolve()
    sif, build = a.sif.resolve(), a.build.resolve()
    if not gdml.is_file():
        die(f"no GDML at {gdml}")
    if not sif.is_file():
        die(f"no container image at {sif} (apptainer pull it, or pass --sif)")
    if shutil.which("apptainer") is None:
        die("apptainer not found on PATH")
    if out.exists() and any(out.iterdir()) and not a.force:
        die(f"{out} is not empty; pick a new directory or pass --force")
    out.mkdir(parents=True, exist_ok=True)
    binds = outside_home(gdml.parent, out, REPO)

    # 1-2: YAML -> beam.dat + macro
    yaml = out / "geantino_scan.yaml"
    write_yaml(yaml, gdml, a)
    say(f"wrote {yaml}")
    run(apptainer(sif, "python3", "-m", "gdmltp", "run", "--config", yaml, "-o", out,
                  "--dry-run", binds=binds), cwd=REPO)
    check_macro(out / "gdmltp_run.mac", a.ntheta * n_phi(a))

    # 3-4: patched g4sim
    exe = ensure_g4sim(sif, build, a.rebuild)
    for stale in out.glob("output_*.root"):
        stale.unlink()
    run(apptainer(sif, exe, "gdmltp_run.mac", binds=binds), cwd=out, log=out / "g4sim.log")
    ntuple = out / "output_0.root"
    if not ntuple.exists():
        die(f"g4sim finished but wrote no {ntuple.name} (see {out / 'g4sim.log'})")
    nav = sum(1 for line in open(out / "g4sim.log") if "GeomNav" in line)
    if nav:
        say(f"WARNING: {nav} Geant4 navigation warnings in g4sim.log -- possible overlaps; "
            "spikes in the plot at specific theta may come from these rays")

    # 5-7: check, histogram, plot
    check_ntuple(ntuple)
    hists = out / "output_0_material.root"
    run([sys.executable, SCANS / "material_scan.py", ntuple, "--gdml", out / gdml.name,
         "-o", hists, "--bins", a.ntheta, "--range", *a.theta], cwd=out)   # same bins as the grid
    plot_cmd = [sys.executable, SCANS / "plot_material.py", hists]
    if a.exclude:
        plot_cmd += ["--exclude", *a.exclude]
    run(plot_cmd, cwd=out)

    say("done:")
    for p in (yaml, out / "g4sim.log", ntuple, hists,
              hists.with_suffix(".pdf"), hists.with_suffix(".png")):
        say(f"  {p}")


if __name__ == "__main__":
    main()
