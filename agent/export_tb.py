"""
export_tb.py — Export TensorBoard scalars to PNG charts + CSV files
====================================================================
Reads all event files under agent/logs/tb_logs/, extracts every scalar
tag, and saves:
  agent/logs/tb_export/
    charts/   ← one PNG per metric tag (all runs overlaid)
    data/     ← one CSV per metric tag (all runs)
    summary/  ← combined summary CSV of final values per run

Usage:
    python agent/export_tb.py
"""

import os
import sys
import csv
import struct
import glob
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Paths ─────────────────────────────────────────────────────────────────────
AGENT_DIR   = os.path.dirname(os.path.abspath(__file__))
TB_LOGS_DIR = os.path.join(AGENT_DIR, "logs", "tb_logs")
EXPORT_DIR  = os.path.join(AGENT_DIR, "logs", "tb_export")
CHARTS_DIR  = os.path.join(EXPORT_DIR, "charts")
DATA_DIR    = os.path.join(EXPORT_DIR, "data")
SUMMARY_DIR = os.path.join(EXPORT_DIR, "summary")

for d in [CHARTS_DIR, DATA_DIR, SUMMARY_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Colour palette (one per run) ──────────────────────────────────────────────
PALETTE = [
    "#E63946",  # red
    "#2A9D8F",  # teal
    "#E9C46A",  # gold
    "#457B9D",  # steel blue
    "#F4A261",  # orange
    "#6A0572",  # purple
]

# ─────────────────────────────────────────────────────────────────────────────
# Minimal TFRecord / tf.Event parser (no TensorFlow dependency)
# TFRecord format: len(8B) + masked_crc32(4B) + data + masked_crc32(4B)
# We parse proto manually for scalar Summary values only.
# ─────────────────────────────────────────────────────────────────────────────

import struct, zlib

def _masked_crc32(data: bytes) -> int:
    crc = zlib.crc32(data) & 0xFFFFFFFF
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF

def _read_records(path: str):
    """Yield raw proto bytes from a TFRecord file."""
    with open(path, "rb") as f:
        while True:
            header = f.read(12)
            if len(header) < 12:
                break
            (length,) = struct.unpack("<Q", header[:8])
            data = f.read(length)
            f.read(4)   # skip data CRC
            if len(data) < length:
                break
            yield data

def _decode_varint(buf: bytes, pos: int):
    result, shift = 0, 0
    while pos < len(buf):
        b = buf[pos]; pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise EOFError("varint decode failed")

def _parse_event(data: bytes):
    """
    Extract (wall_time, step, tag, value) from a serialised tf.Event proto.
    Only handles scalar Summary values (type=simple_value).
    Returns None if not a scalar summary event.
    """
    pos   = 0
    wtime = None
    step  = None
    tag   = None
    value = None

    while pos < len(data):
        if pos >= len(data):
            break
        field_tag_wire = data[pos]; pos += 1
        field_num  = field_tag_wire >> 3
        wire_type  = field_tag_wire & 0x07

        if wire_type == 1:          # 64-bit fixed
            raw = data[pos:pos+8]; pos += 8
            if field_num == 1:      # wall_time (double)
                wtime = struct.unpack("<d", raw)[0]

        elif wire_type == 0:        # varint
            v, pos = _decode_varint(data, pos)
            if field_num == 2:      # step
                step = v

        elif wire_type == 2:        # length-delimited
            length, pos = _decode_varint(data, pos)
            payload = data[pos:pos+length]; pos += length

            if field_num == 5:      # summary message
                # parse inner Summary proto
                sp = 0
                while sp < len(payload):
                    st_wire = payload[sp]; sp += 1
                    st_num  = st_wire >> 3
                    st_type = st_wire & 0x07
                    if st_type == 2:
                        slen, sp = _decode_varint(payload, sp)
                        spayload = payload[sp:sp+slen]; sp += slen
                        if st_num == 1:   # repeated Value
                            # parse Value submessage
                            vp = 0
                            vtag = None; vval = None
                            while vp < len(spayload):
                                vfw = spayload[vp]; vp += 1
                                vfn = vfw >> 3; vwt = vfw & 0x07
                                if vwt == 2:
                                    vlen, vp = _decode_varint(spayload, vp)
                                    vdat = spayload[vp:vp+vlen]; vp += vlen
                                    if vfn == 1:
                                        vtag = vdat.decode("utf-8", errors="replace")
                                elif vwt == 5:  # 32-bit float: simple_value
                                    vval = struct.unpack("<f", spayload[vp:vp+4])[0]
                                    vp += 4
                                elif vwt == 1:
                                    vp += 8
                                elif vwt == 0:
                                    _, vp = _decode_varint(spayload, vp)
                                else:
                                    break
                            if vtag is not None and vval is not None:
                                tag = vtag; value = vval
                    elif st_type == 1:
                        sp += 8
                    elif st_type == 0:
                        _, sp = _decode_varint(payload, sp)
                    elif st_type == 5:
                        sp += 4
                    else:
                        break
        else:
            break   # unknown wire type — stop parsing this record

    if tag is not None and value is not None and step is not None:
        return wtime, step, tag, value
    return None

# ─────────────────────────────────────────────────────────────────────────────
# Collect data from all runs
# Structure: data[tag][run_name] = [(step, value), ...]
# ─────────────────────────────────────────────────────────────────────────────

def collect_all_runs(tb_dir: str):
    data = defaultdict(lambda: defaultdict(list))
    runs = sorted([
        d for d in os.listdir(tb_dir)
        if os.path.isdir(os.path.join(tb_dir, d))
    ])

    if not runs:
        print(f"[!] No run directories found in {tb_dir}")
        sys.exit(1)

    for run in runs:
        run_dir  = os.path.join(tb_dir, run)
        ev_files = glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))
        if not ev_files:
            print(f"    [!] No event files in {run_dir}, skipping.")
            continue

        print(f"  Parsing run: {run} ({len(ev_files)} event file(s))")
        for ef in ev_files:
            for record in _read_records(ef):
                result = _parse_event(record)
                if result:
                    _, step, tag, value = result
                    data[tag][run].append((step, float(value)))

    return runs, data

# ─────────────────────────────────────────────────────────────────────────────
# Export helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_filename(tag: str) -> str:
    """Convert 'rollout/ep_rew_mean' -> 'rollout_ep_rew_mean'."""
    return tag.replace("/", "_").replace(" ", "_")

def export_chart(tag: str, run_data: dict, runs: list, out_dir: str):
    """Save a single PNG for one tag, with all runs overlaid."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#1A1D27")

    ax.tick_params(colors="#AAAAAA")
    ax.xaxis.label.set_color("#AAAAAA")
    ax.yaxis.label.set_color("#AAAAAA")
    ax.title.set_color("#FFFFFF")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333344")

    ax.grid(color="#2A2D3A", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_title(tag, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Value", fontsize=10)

    has_data = False
    for i, run in enumerate(runs):
        pts = run_data.get(run, [])
        if not pts:
            continue
        pts.sort(key=lambda x: x[0])
        steps  = [p[0] for p in pts]
        values = [p[1] for p in pts]
        color  = PALETTE[i % len(PALETTE)]

        ax.plot(steps, values, color=color, alpha=0.35, linewidth=1.0)
        # Smoothed line (EMA)
        if len(values) > 3:
            alpha_ema = 0.3
            smoothed = [values[0]]
            for v in values[1:]:
                smoothed.append(alpha_ema * v + (1 - alpha_ema) * smoothed[-1])
            ax.plot(steps, smoothed, color=color, linewidth=2.0, label=run)
        else:
            ax.plot(steps, values, color=color, linewidth=2.0, label=run)
        has_data = True

    if not has_data:
        plt.close(fig)
        return

    legend = ax.legend(
        facecolor="#1A1D27", edgecolor="#444455",
        labelcolor="#CCCCCC", fontsize=9, loc="best"
    )
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{int(x):,}"
    ))

    plt.tight_layout()
    fname = os.path.join(out_dir, _safe_filename(tag) + ".png")
    fig.savefig(fname, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"    [OK] chart -> {os.path.basename(fname)}")
    return fname

def export_csv(tag: str, run_data: dict, runs: list, out_dir: str):
    """Save one CSV per tag with columns: step, <run1>, <run2>, ..."""
    # Build unified step index
    all_steps = sorted({s for r in runs for s, _ in run_data.get(r, [])})
    if not all_steps:
        return

    # Map step -> value per run (last value if duplicates)
    run_maps = {}
    for run in runs:
        m = {}
        for s, v in run_data.get(run, []):
            m[s] = v
        run_maps[run] = m

    fname = os.path.join(out_dir, _safe_filename(tag) + ".csv")
    with open(fname, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step"] + runs)
        for step in all_steps:
            row = [step] + [run_maps[r].get(step, "") for r in runs]
            writer.writerow(row)
    print(f"    [OK] data  -> {os.path.basename(fname)}")

def export_summary(run_data_by_tag: dict, runs: list, out_dir: str):
    """Save a summary CSV: for each run, the final value of every tag."""
    rows = []
    tags = sorted(run_data_by_tag.keys())
    for run in runs:
        row = {"run": run}
        for tag in tags:
            pts = run_data_by_tag[tag].get(run, [])
            if pts:
                pts.sort(key=lambda x: x[0])
                row[tag] = round(pts[-1][1], 6)
            else:
                row[tag] = ""
        rows.append(row)

    fname = os.path.join(out_dir, "final_values_summary.csv")
    fieldnames = ["run"] + tags
    with open(fname, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  [OK] summary -> {fname}")

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  V2X TensorBoard Exporter")
    print(f"  Source : {TB_LOGS_DIR}")
    print(f"  Output : {EXPORT_DIR}")
    print("=" * 60)

    print("\n[1/3] Collecting event data from all runs...")
    runs, data = collect_all_runs(TB_LOGS_DIR)

    tags = sorted(data.keys())
    print(f"\n  Found {len(runs)} run(s), {len(tags)} metric tag(s):")
    for t in tags:
        print(f"    - {t}")

    print(f"\n[2/3] Exporting charts -> {CHARTS_DIR}/")
    saved_charts = []
    for tag in tags:
        chart = export_chart(tag, data[tag], runs, CHARTS_DIR)
        if chart:
            saved_charts.append(chart)

    print(f"\n[3/3] Exporting CSV data -> {DATA_DIR}/")
    for tag in tags:
        export_csv(tag, data[tag], runs, DATA_DIR)

    export_summary(data, runs, SUMMARY_DIR)

    print("\n" + "=" * 60)
    print(f"  Done! {len(saved_charts)} charts + {len(tags)} CSVs saved.")
    print(f"  Folder: {EXPORT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
