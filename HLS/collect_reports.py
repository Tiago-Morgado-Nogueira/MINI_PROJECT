"""
collect_reports.py - after run_hls.tcl: table with latency and resources of both accelerators.

  python collect_reports.py [folder]     (default: current folder)

Searches the folder recursively for every csynth.xml (works for run_hls.tcl projects AND for
components created in the Vitis GUI, e.g. python collect_reports.py C:/vitis/MINI_PROJECT/vitis_hls)
and, next to it, the C/RTL co-simulation report (measured latency). Writes hls_versions.md / .json.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

FCLK_MHZ = 90.0        # FCLK_CLK0 of the board design (Vivado); used only to convert cycles to us
CLOCK_NS = 1000.0 / FCLK_MHZ
AVAIL = {"BRAM_18K": 280, "DSP": 220, "FF": 106400, "LUT": 53200}


def txt(node, *names):
    for n in names:
        e = node.find(n)
        if e is not None and e.text is not None:
            return e.text.strip()
    return None


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def parse_csynth(xml):
    r = ET.parse(xml).getroot()
    perf = r.find("PerformanceEstimates")
    lat = perf.find("SummaryOfOverallLatency")
    res = r.find("AreaEstimates/Resources")
    return {
        "clock_est_ns": num(txt(perf, "SummaryOfTimingAnalysis/EstimatedClockPeriod")),
        "lat_best": num(txt(lat, "Best-caseLatency")), "lat_avg": num(txt(lat, "Average-caseLatency")),
        "lat_worst": num(txt(lat, "Worst-caseLatency")), "interval": num(txt(lat, "Interval-min")),
        "BRAM_18K": num(txt(res, "BRAM_18K")), "DSP": num(txt(res, "DSP", "DSP48E")),
        "FF": num(txt(res, "FF")), "LUT": num(txt(res, "LUT")),
    }


def parse_cosim(rpt):
    """Line like '|  Verilog|  Pass|  min |  avg |  max | ...' -> latency min/avg/max in cycles."""
    for line in rpt.read_text(errors="ignore").splitlines():
        if re.search(r"\|\s*(Verilog|VHDL)\s*\|\s*Pass", line):
            v = [num(x) for x in line.split("|")[3:6]]
            return {"cosim_min": v[0], "cosim_avg": v[1], "cosim_max": v[2]}
    return {}


def main():
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    rows = {}
    # works for run_hls.tcl (proj_cnn/sol/syn/report/csynth.xml) and for Vitis unified GUI components
    # (<component>/hls/syn/report/csynth.xml): every csynth.xml below the folder given as argument
    for xml in sorted(root.rglob("syn/report/csynth.xml")):
        r = parse_csynth(xml)
        sol = xml.parents[2]                                   # folder that contains syn/ and sim/
        co = next(sol.glob("sim/report/*cosim.rpt"), None)
        if co:
            r.update(parse_cosim(co))
        rows[sol.parent.name] = r      # proj_cnn / proj_snn or the Vitis component name
    if not rows:
        print(f"no csynth.xml found under {root.resolve()} - run C Synthesis first")
        return
    us = lambda c: f"{c * CLOCK_NS / 1000:.1f}" if c is not None else "?"
    pct = lambda k, v: f"{v:.0f} ({100 * v / AVAIL[k]:.0f}%)" if v is not None else "?"
    L = [f"| accelerator | latency [cycles] | latency [us] @{FCLK_MHZ:.0f} MHz | co-sim min/avg/max [cycles] | est. clock [ns] | "
         "BRAM_18K | DSP | FF | LUT |", "|---" * 9 + "|"]
    for k, r in rows.items():
        lat = r["lat_worst"] if r["lat_best"] == r["lat_worst"] else None
        lat_s = f"{r['lat_best']:.0f}" if lat else f"{r['lat_best']:.0f} - {r['lat_worst']:.0f}" if r["lat_best"] is not None else "?"
        co = f"{r['cosim_min']:.0f} / {r['cosim_avg']:.0f} / {r['cosim_max']:.0f}" if "cosim_min" in r else "-"
        L.append(f"| {k} | {lat_s} | {us(r['lat_worst'])} | {co} | {r['clock_est_ns']} | "
                 + " | ".join(pct(x, r[x]) for x in ("BRAM_18K", "DSP", "FF", "LUT")) + " |")
    table = "\n".join(L)
    print(table)
    Path("hls_versions.md").write_text("# HLS accelerators (xc7z020, synthesised for 10 ns, running at FCLK_CLK0)\n\n" + table + "\n")
    Path("hls_versions.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
