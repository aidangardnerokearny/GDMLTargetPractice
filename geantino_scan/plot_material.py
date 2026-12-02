#!/usr/bin/env python3
"""Average material per direction vs theta, from material_scan.py output.

For every theta bin this plots the AVERAGE over the rays in that bin of the
radiation (top) and nuclear interaction (middle) lengths crossed from the IP
outwards, split by detector layer and stacked inside -> outside, so the top of
each band is the cumulative material up to that layer. The bottom panel is the
number of rays in each bin -- the denominator of the average.

    <X/X0>_bin = (sum over rays in bin of X/X0 per ray) / (number of rays in bin)

material_scan.py files come in two flavours: newer ones store the per-layer
SUMS over rays, older ones had already divided by the ray count. Dividing an
already-averaged file again shrinks every layer by ~the rays per bin, so they
seem to disappear next to the total. This script therefore CHECKS which flavour
it has, against the per-ray total stored in the same file, and divides only
when the histograms are sums. It prints what it found.

    python plot_material.py output_0_material.root
    python plot_material.py output_0_material.root --exclude Nozzle
"""
import argparse
from pathlib import Path

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)

# Layers inside -> outside; also the stacking order (innermost at the bottom).
LAYERS = ["Nozzle", "Vertex", "InnerTrackers", "OuterTrackers",
          "Solenoid", "ECal", "HCal", "Yoke"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",       # one per layer, same order
          "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
OTHER_COLOR = "#8a8984"                                       # air, beam pipe, supports...


# --------------------------------------------------------------------------- #
# Reading: everything becomes plain Python lists, one value per theta bin
# --------------------------------------------------------------------------- #
def contents(h):
    return [h.GetBinContent(b) for b in range(1, h.GetNbinsX() + 1)]


def layer_of(name):
    """'ECalBarrel' / 'ECalEndcap' -> 'ECal'; anything not in LAYERS -> 'Other'."""
    g = name.replace("Barrel", "").replace("Endcap", "")
    return g if g in LAYERS else "Other"


def load_layers(f, dirname):
    """{layer: [value per theta bin]} from one directory, barrel + endcap summed."""
    out = {}
    for key in f.Get(dirname).GetListOfKeys():
        g = layer_of(key.GetName())
        vals = contents(key.ReadObj())
        out[g] = [a + b for a, b in zip(out[g], vals)] if g in out else vals
    return out


# --------------------------------------------------------------------------- #
# The normalisation
# --------------------------------------------------------------------------- #
def detect_format(layers, total, rays):
    """'sums' or 'means', decided by comparing the layers with the per-ray total
    (a TProfile, so always a mean) in well-populated bins."""
    r_mean, r_sum = [], []
    for b, n in enumerate(rays):
        if n >= 1 and total[b] > 0:
            s = sum(v[b] for v in layers.values())
            r_mean.append(s / total[b])              # ~1 if layers are already means
            r_sum.append(s / (total[b] * n))         # ~1 if layers are sums over rays
    if not r_mean:
        raise SystemExit("no theta bin has rays and nonzero material")
    med = lambda xs: sorted(xs)[len(xs) // 2]
    m, s = med(r_mean), med(r_sum)
    if abs(m - 1) < 1e-3:
        return "means", m, s
    if abs(s - 1) < 1e-3:
        return "sums", m, s
    raise SystemExit(f"layers match neither the per-ray total (ratio {m:.3g}) nor the total "
                     f"x rays (ratio {s:.3g}); the file is inconsistent -- rerun material_scan.py")


def average_per_ray(layers, rays):
    """The normalisation: each bin's sum divided by the number of rays in that
    bin. A ray that misses a layer adds 0 to that layer but still counts in the
    denominator, so this is the average over every direction in the bin."""
    return {g: [s / n if n > 0 else 0.0 for s, n in zip(vals, rays)]
            for g, vals in layers.items()}


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def as_hist(name, values, template):
    h = template.Clone(name)
    h.Reset()
    h.SetDirectory(0)
    for b, v in enumerate(values, start=1):
        h.SetBinContent(b, v)
    return h


def ytitle(pad, text, pad_h):
    """Y title as fixed-position text (ROOT's own offset misbehaves in short pads)."""
    t = ROOT.TLatex()
    t.SetNDC()
    t.SetTextFont(42)
    t.SetTextAngle(90)
    t.SetTextAlign(22)
    t.SetTextSize(0.026 / pad_h)
    t.DrawLatex(0.035, 0.5 * (1 + pad.GetBottomMargin() - pad.GetTopMargin()), text)
    return t


def style(h, pad_h, show_x):
    h.GetYaxis().SetTitle("")
    h.GetYaxis().SetLabelSize(0.026 / pad_h)
    h.GetYaxis().SetNdivisions(505)
    h.GetXaxis().SetTitle("#theta [deg]" if show_x else "")
    h.GetXaxis().SetTitleSize(0.032 / pad_h)
    h.GetXaxis().SetLabelSize(0.028 / pad_h if show_x else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="output of material_scan.py")
    ap.add_argument("-o", "--out", help="output name without extension")
    ap.add_argument("--exclude", nargs="+", default=[], help="layers to leave out, e.g. Nozzle")
    ap.add_argument("--ymax", type=float, nargs=2, metavar=("X0", "LAMBDA"))
    args = ap.parse_args()

    f = ROOT.TFile.Open(args.root)
    if not f or not f.Get("X0") or not f.Get("rays"):
        raise SystemExit(f"{args.root}: not a material_scan.py output (needs X0/, lambda/, rays)")
    rays_h = f.Get("rays")
    rays = contents(rays_h)

    # ---- read, check the flavour, normalise -------------------------------
    panels = []
    for dirname, sym, totname in (("X0", "X/X_{0}", "total_X0"),
                                  ("lambda", "#lambda/#lambda_{I}", "total_lambda")):
        layers = load_layers(f, dirname)
        total = contents(f.Get(totname))
        fmt, r_mean, r_sum = detect_format(layers, total, rays)
        print(f"{dirname:>6}: layer histograms are {fmt.upper()} "
              f"(layers/total = {r_mean:.4g}, layers/(total x rays) = {r_sum:.4g})")
        avg = average_per_ray(layers, rays) if fmt == "sums" else layers
        err = [f.Get(totname).GetBinError(b) for b in range(1, len(rays) + 1)]
        worst = max(abs(sum(v[b] for v in avg.values()) - total[b])
                    for b in range(len(rays)) if rays[b] > 0)
        print(f"        stacked layers vs per-ray total: max difference {worst:.2e} (expect ~0)")
        panels.append((avg, total, err, f"#LT{sym}#GT per ray"))

    n_rays = int(sum(rays))
    print(f"{n_rays} rays; {sum(1 for n in rays if n == 0)} of {len(rays)} theta bins empty")

    # A real detector is not flat in theta (the solenoid alone goes ~1/sin(theta)).
    centre = [panels[0][1][b] for b in range(len(rays))
              if rays[b] > 0 and 20 < rays_h.GetBinCenter(b + 1) < 160]
    if centre and max(centre) > 0 and (max(centre) - min(centre)) / max(centre) < 0.01:
        print("WARNING: total X/X0 is flat in theta to <1% -- every ray sees the same material. "
              "Check the step vectors are cleared each event: "
              "Length$(step_nX0) - Length$(step_trackID) must be 0.")

    # ---- canvas: X0, lambda, rays -----------------------------------------
    order = [g for g in LAYERS if g not in args.exclude] + ["Other"]
    color = dict(zip(LAYERS, COLORS), Other=OTHER_COLOR)
    c = ROOT.TCanvas("c", "", 1000, 1150)
    keep = []
    legend = ROOT.TLegend(0.15, 0.66, 0.97, 0.95)
    legend.SetNColumns(4)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.SetTextSize(0.026 / 0.5)

    for i, (y0, y1) in enumerate([(0.50, 1.0), (0.25, 0.50), (0.0, 0.25)]):
        ph = y1 - y0
        c.cd()
        pad = ROOT.TPad(f"p{i}", "", 0, y0, 1, y1)
        pad.SetLeftMargin(0.13)
        pad.SetRightMargin(0.03)
        pad.SetTopMargin(0.012 / ph)
        pad.SetBottomMargin(0.075 / ph if i == 2 else 0.006 / ph)
        pad.SetGridy()
        pad.Draw()
        pad.cd()
        keep.append(pad)

        if i == 2:                                    # the denominator
            rays_h.SetTitle("")
            rays_h.SetLineColor(ROOT.kBlack)
            rays_h.SetFillColor(ROOT.TColor.GetColor("#d9d8d2"))
            rays_h.SetMinimum(0)
            rays_h.Draw("hist")
            style(rays_h, ph, show_x=True)
            keep.append(ytitle(pad, "rays / bin", ph))
            continue

        avg, total, err, label = panels[i]
        stack = ROOT.THStack(f"stack{i}", "")
        top = 0.0
        for g in order:                               # inside -> outside
            if g not in avg:
                continue
            h = as_hist(f"h{i}_{g}", avg[g], rays_h)
            h.SetFillColor(ROOT.TColor.GetColor(color[g]))
            h.SetLineColor(ROOT.kWhite)
            stack.Add(h, "hist")
            keep.append(h)
            if i == 0:
                legend.AddEntry(h, g, "f")
        stack.Draw()
        top = stack.GetMaximum()

        if not args.exclude:                          # per-ray total, filled independently
            tot = as_hist(f"tot{i}", total, rays_h)
            for b, e in enumerate(err, start=1):
                tot.SetBinError(b, e)
            tot.SetMarkerStyle(20)
            tot.SetMarkerSize(0.4)
            tot.SetMarkerColor(ROOT.kBlack)
            tot.SetLineColor(ROOT.kBlack)
            tot.Draw("same e1")
            keep.append(tot)
            top = max(top, max(t + e for t, e in zip(total, err)))
            if i == 0:
                legend.AddEntry(tot, "total #pm spread", "pe")

        stack.SetMaximum(args.ymax[i] if args.ymax else top * (1.5 if i == 0 else 1.1))
        style(stack, ph, show_x=False)
        keep.append(ytitle(pad, ("cumulative " if i == 0 else "") + label, ph))
        if i == 0:
            legend.Draw()
        pad.RedrawAxis()
        keep.append(stack)

    out = args.out or str(Path(args.root).with_suffix(""))
    for ext in ("pdf", "png"):
        c.SaveAs(f"{out}.{ext}")


if __name__ == "__main__":
    main()
