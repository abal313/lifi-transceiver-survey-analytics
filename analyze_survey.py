"""
CLI analysis & plotting pipeline for the 111-study practical Li-Fi hardware survey
(Alizadeh & Amirabadi, 2026). Loads primary CSV extractions from data/, exports
derived cross-layer tables, and generates four publication figures in figures/.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from lifi_survey.metrics import (
    normalize_emitter_bandwidths,
    compute_receiver_metrics,
    compute_energy_per_bit_corpus,
    compute_reporting_completeness,
    compute_rc_ceiling_analysis,
    fit_emitter_dimension_power_law,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def main():
    parser = argparse.ArgumentParser(description="Run cross-layer Li-Fi hardware survey analytics.")
    parser.add_argument("--dpi", type=int, default=220, help="Output figure DPI (default: 220)")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df_emit = pd.read_csv(os.path.join(data_dir, "extraction_emitters.csv"))
    df_rx = pd.read_csv(os.path.join(data_dir, "extraction_receivers.csv"))
    df_bb = pd.read_csv(os.path.join(data_dir, "extraction_baseband.csv"))
    df_std = pd.read_csv(os.path.join(data_dir, "extraction_standards.csv"))
    df_prisma = pd.read_csv(os.path.join(data_dir, "prisma_log.csv"))

    df_emit_proc = normalize_emitter_bandwidths(df_emit)
    df_rx_proc = compute_receiver_metrics(df_rx)
    df_eb = compute_energy_per_bit_corpus(df_rx_proc, df_bb)
    df_comp = compute_reporting_completeness(df_emit, df_rx, df_bb, df_std)
    df_rc = compute_rc_ceiling_analysis(df_emit)
    pl_fit = fit_emitter_dimension_power_law(df_emit_proc)

    df_eb.to_csv(os.path.join(data_dir, "derived_energy_per_bit.csv"), index=False)
    df_comp.to_csv(os.path.join(data_dir, "derived_reporting_completeness.csv"), index=False)
    df_rc.to_csv(os.path.join(data_dir, "derived_rc_ceiling_vs_measured.csv"), index=False)

    prisma_queries = df_prisma[df_prisma["query_string"] != "TOTAL"]
    print("======================================================================")
    print("  LI-FI HARDWARE SURVEY ANALYTICS (CROSS-LAYER EXTRACTION PIPELINE)")
    print("======================================================================")
    print(f"PRISMA Queries Logged: {int(prisma_queries['records_returned'].sum())} records -> "
          f"{int(prisma_queries['full_text_assessed'].sum())} full-text screened -> "
          f"{int(prisma_queries['included'].sum())} query-included studies (+1 snowballing = 111 total).")
    print(f"GaN micro-LED Dimension Scaling (n={pl_fit['n_devices']}): "
          f"f_3dB,e ~ D^(-{pl_fit['alpha']:.2f}), Pearson r = {pl_fit['r_pearson']:.2f}")

    beta_valid = df_emit_proc.dropna(subset=["beta_electrical_norm"]).sort_values("beta_electrical_norm")
    print(f"\n1. Bandwidth Utilization Ratio beta = B_occ / f_3dB,e [n={len(beta_valid)}]: "
          f"range [{beta_valid['beta_electrical_norm'].min():.2f}, {beta_valid['beta_electrical_norm'].max():.2f}], "
          f"median = {beta_valid['beta_electrical_norm'].median():.2f}")

    psi_valid = df_rx_proc.dropna(subset=["Psi_BA_GHz_mm2"]).sort_values("Psi_BA_GHz_mm2")
    phi_valid = df_rx_proc.dropna(subset=["Phi_TIA"]).sort_values("Phi_TIA", ascending=False)
    print(f"2. Receiver Psi_BA [n={len(psi_valid)}] & Phi_TIA [n={len(phi_valid)}]:")
    for _, r in phi_valid.iterrows():
        print(f"   {r['ref_key']:6s} | {r['first_author']:16s} ({r['year']}) | {r['process_technology']:12s} | "
              f"f3dB={r['f3dB_num_GHz']:.2f} GHz | Phi_TIA={r['Phi_TIA']:.1f}")

    fe_eb = df_eb[df_eb["subsystem_class"].str.contains("Analogue")]["E_b_pJ_per_bit"]
    bb_eb = df_eb[df_eb["subsystem_class"].str.contains("FPGA")]["E_b_pJ_per_bit"]
    print(f"3. Cross-Layer Energy per Bit [n={len(df_eb)}]: "
          f"Analogue median = {fe_eb.median():.1f} pJ/bit | FPGA median = {bb_eb.median()/1e3:.1f} nJ/bit")
    print(f"4. Reporting Completeness Audit: {int(df_comp['Reported_Count'].sum())}/{int(df_comp['Total_Applicable'].sum())} "
          f"audited entries ({100.0 * df_comp['Reported_Count'].sum() / df_comp['Total_Applicable'].sum():.1f}%).")

    # ------------------------------------------------------------------
    # FIGURE 1: Emitter Convention Normalization & Ambiguity Intervals
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=args.dpi)
    plot_df = df_emit_proc.dropna(subset=["dimension_um", "f3dB_reported_MHz"]).copy()

    palette = {
        "Electrical (-3 dB E-E)": ("#1b7837", "s", 75),
        "Optical (-3 dB E-O -> /sqrt(3))": ("#d95f02", "^", 75),
        "Both E-E & E-O Reported": ("#7570b3", "D", 95),
        "Unstated (Ambiguity Interval)": ("#2b5c8f", "o", 60),
    }

    for _, r in plot_df.iterrows():
        cat = r["convention_category"]
        d = r["dimension_um"]
        if cat == "Unstated (Ambiguity Interval)":
            ax.plot([d, d], [r["f3dB_e_low_MHz"], r["f3dB_e_high_MHz"]], color="#2b5c8f", alpha=0.45, lw=2.2, zorder=2)
        elif cat == "Optical (-3 dB E-O -> /sqrt(3))":
            ax.plot([d, d], [r["f3dB_e_norm_MHz"], r["f3dB_reported_MHz"]], color="#d95f02", alpha=0.55, lw=2.0, ls=":", zorder=2)
        elif cat == "Both E-E & E-O Reported":
            ax.plot([d, d], [r["f3dB_e_low_MHz"], r["f3dB_e_high_MHz"]], color="#7570b3", alpha=0.85, lw=2.8, zorder=3)

    for cat, (col, marker, sz) in palette.items():
        sub = plot_df[plot_df["convention_category"] == cat]
        if len(sub) > 0:
            ax.scatter(sub["dimension_um"], sub["f3dB_e_norm_MHz"], c=col, marker=marker, s=sz,
                       label=f"{cat} (n={len(sub)})", edgecolors="white", linewidth=0.8, zorder=4)

    landmarks = [
        ("ref65", "Khan 2021 (VCSEL 7 um, 11 GHz E-E)", (10, -8)),
        ("ref4",  "Li 2023 (20 um uLED, 3.69 GHz E-E)", (10, 6)),
        ("ref1",  "Lee 2026 (VCSEL 12 um, 3.18 GHz)", (10, -10)),
        ("ref52", "Jin 2025 (10 um, E-E 1.27 / E-O 2.19 GHz,\nratio = 1.7293 vs sqrt(3) = 1.7321)", (12, 34)),
        ("ref53", "Rao 2024 (60 um, 1.98 GHz E-O -> 1.14 GHz E-E)", (-155, 14)),
        ("ref45", "Guo 2025 (34 um, 172 MHz)", (8, -10)),
    ]
    for ref_k, txt, offset in landmarks:
        row = plot_df[plot_df["ref_key"] == ref_k]
        if len(row) > 0:
            r0 = row.iloc[0]
            ax.annotate(txt, (r0["dimension_um"], r0["f3dB_e_norm_MHz"]),
                        xytext=offset, textcoords="offset points", fontsize=8.2, color="#111111",
                        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8))

    d_line = np.logspace(np.log10(6.5), np.log10(105.0), 100)
    f_line = pl_fit["coeff_A"] * (d_line ** (-pl_fit["alpha"]))
    ax.plot(d_line, f_line, "--", color="#444444", lw=1.5,
            label=f"GaN $\\mu$LED Scaling Fit: $f_{{3\\mathrm{{dB,e}}}} \\propto D^{{-{pl_fit['alpha']:.2f}}}$ ($r = {pl_fit['r_pearson']:.2f}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5.5, 115)
    ax.set_ylim(100, 16000)
    ax.set_xlabel(r"Characteristic Active Emitter Dimension $D$ ($\mu$m)", fontsize=11, weight="bold")
    ax.set_ylabel(r"Convention-Resolved Electrical $-3$ dB Bandwidth $f_{3\mathrm{dB,e}}$ (MHz)", fontsize=10.5, weight="bold")
    ax.set_title(r"Emitter $-3$ dB Modulation Bandwidth vs. Active Dimension ($n=27$ Sized Devices)" "\n"
                 r"Vertical Bars Show the $\sqrt{3}$ ($+73\%$) Optical-to-Electrical Convention Ambiguity Interval",
                 fontsize=11.2, weight="bold", pad=12)
    ax.grid(True, which="both")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.7)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "emitter_convention_normalization.png"), dpi=args.dpi)
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE 2: Bandwidth Utilization Ratio beta = B_occ / f_3dB,e
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.8, 6.0), dpi=args.dpi)
    b_df = beta_valid.copy()
    labels = [f"{r['first_author']} {r['year']} ({r['ref_key']})\n[{r['data_rate_Mbps']/1e3:.2f} Gbps]"
              for _, r in b_df.iterrows()]
    betas = b_df["beta_electrical_norm"].values
    regime_colors = ["#2b5c8f" if b <= 1.0 else ("#e68a00" if b <= 2.0 else "#c0392b") for b in betas]

    y_pos = np.arange(len(b_df))
    bars = ax.barh(y_pos, betas, color=regime_colors, height=0.68, edgecolor="#222222", linewidth=0.7, alpha=0.9)
    ax.axvline(1.0, color="#2b5c8f", linestyle="--", linewidth=1.4)
    ax.axvline(2.0, color="#c0392b", linestyle=":", linewidth=1.4)
    ax.axvline(np.median(betas), color="#1b7837", linestyle="-.", linewidth=1.5)

    for bar, b_val, (_, r) in zip(bars, betas, b_df.iterrows()):
        conv_tag = " [E-O / sqrt(3)]" if r["f3dB_convention"] == "optical" else (" [E-E]" if "BOTH" in str(r["f3dB_convention"]) else "")
        ax.text(b_val + 0.14, bar.get_y() + bar.get_height() / 2.0,
                f"$\\beta = {b_val:.2f}$ ($B_{{\\mathrm{{occ}}}}={int(r['B_occ_MHz'])}$ MHz, $f_{{3\\mathrm{{dB,e}}}}={r['f3dB_e_norm_MHz']:.0f}$ MHz{conv_tag})",
                va="center", ha="left", fontsize=8.2, color="#111111")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 13.8)
    ax.set_xlabel(r"Convention-Normalized Bandwidth Utilization Ratio $\beta = B_{\mathrm{occ}} / f_{3\mathrm{dB,e}}$", fontsize=10.8, weight="bold")
    ax.set_title(r"Signal-to-Device Bandwidth Utilization Ratio $\beta$ Across $n=13$ Co-Reporting Links" "\n"
                 r"Device-Limited ($\beta \leq 1$, $n=4$), Equalisation-Assisted ($1 < \beta \leq 2$, $n=5$), and DSP-Dominated ($\beta > 2$, $n=4$)",
                 fontsize=10.6, weight="bold", pad=12)
    ax.grid(True, axis="x")

    p1 = mpatches.Patch(color="#2b5c8f", label=r"Device-Limited ($\beta \leq 1$, $n=4$)")
    p2 = mpatches.Patch(color="#e68a00", label=r"Equalisation-Assisted ($1 < \beta \leq 2$, $n=5$)")
    p3 = mpatches.Patch(color="#c0392b", label=r"DSP-Dominated ($\beta > 2$, $n=4$)")
    l_med = plt.Line2D([0], [0], color="#1b7837", ls="-.", lw=1.5, label=f"Corpus Median ($\\beta = {np.median(betas):.2f}$)")
    ax.legend(handles=[p1, p2, p3, l_med], loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.6)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "bandwidth_utilization_beta.png"), dpi=args.dpi)
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE 3: Receiver Bandwidth-Area Product Psi_BA & TIA FoM Phi_TIA
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.6), dpi=args.dpi)
    area_grid = np.logspace(-2.2, 1.4, 200)
    for psi_c, lbl_x in [(0.004, 0.22), (0.04, 0.045), (0.4, 2.50)]:
        bw_curve = (psi_c / area_grid) * 1000.0
        ax1.plot(area_grid, bw_curve, "--", color="#888888", lw=1.0, alpha=0.65)
        ax1.text(lbl_x, (psi_c / lbl_x) * 1000.0 * 1.12, f"$\\Psi_{{\\mathrm{{BA}}}} = {psi_c}$ GHz$\\cdot$mm$^2$",
                 fontsize=7.6, color="#555555", rotation=-27)

    rx_offsets = {
        "ref74": (10, -18),
        "ref69": (-25, 16),
        "ref13": (-95, -24),
        "ref20": (12, 14),
        "ref15": (14, -10),
        "ref22": (-110, 8),
        "ref19": (-115, 6),
    }

    for _, r in psi_valid.iterrows():
        is_cots = "COTS" in str(r["process_technology"])
        col = "#d95f02" if is_cots else "#1b7837"
        mk = "^" if is_cots else "o"
        ax1.scatter(r["A_pd_mm2"], r["f3dB_num_MHz"], c=col, marker=mk, s=85,
                    edgecolors="white", linewidth=0.9, zorder=4)
        offset = rx_offsets.get(r["ref_key"], (8, 5))
        short_author = "Schneider-H." if "Schneider" in r["first_author"] else r["first_author"]
        ax1.annotate(f"{short_author} {r['year']}\n($\\Psi_{{\\mathrm{{BA}}}}={r['Psi_BA_GHz_mm2']:.3f}$)",
                     (r["A_pd_mm2"], r["f3dB_num_MHz"]), xytext=offset, textcoords="offset points",
                     fontsize=7.9, arrowprops=dict(arrowstyle="->", color="#666666", lw=0.75))

    p_cmos = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1b7837", markersize=8, label="Custom CMOS/BiCMOS Receivers")
    p_cots = plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#d95f02", markersize=8, label="COTS PIN/APD Modules")
    ax1.legend(handles=[p_cmos, p_cots], loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.007, 30)
    ax1.set_ylim(1.5, 3500)
    ax1.set_xlabel(r"Photodetector Active Area $A_{\mathrm{pd}}$ (mm$^2$)", fontsize=10.5, weight="bold")
    ax1.set_ylabel(r"Receiver $-3$ dB Bandwidth $f_{3\mathrm{dB}}$ (MHz)", fontsize=10.5, weight="bold")
    ax1.set_title(r"(a) Photodetector Bandwidth-Area Product $\Psi_{\mathrm{BA}} = f_{3\mathrm{dB}} A_{\mathrm{pd}}$" "\n"
                  "Custom CMOS/BiCMOS vs. COTS PIN/APD Modules", fontsize=10.3, weight="bold")
    ax1.grid(True, which="both")

    phi_df = phi_valid.sort_values("Phi_TIA", ascending=True)
    y_p = np.arange(len(phi_df))
    phi_labels = [f"{r['first_author']} {r['year']} ({r['ref_key']})\n{r['process_technology']}" for _, r in phi_df.iterrows()]
    bars2 = ax2.barh(y_p, phi_df["Phi_TIA"], color=["#2b5c8f", "#2b5c8f", "#1b7837", "#d95f02"],
                     height=0.52, edgecolor="#222222", lw=0.8)
    for bar, (_, r) in zip(bars2, phi_df.iterrows()):
        val = r["Phi_TIA"]
        ax2.text(val * 1.10, bar.get_y() + bar.get_height() / 2.0,
                 f"$\\Phi_{{\\mathrm{{TIA}}}} = {val:.1f}$\n($Z_T={r['Z_T_Ohm']/1e3:.1f}$ k$\\Omega$, $i_n={r['i_n_pA_rtHz']:.1f}$ pA/$\\sqrt{{\\mathrm{{Hz}}}}$)",
                 va="center", ha="left", fontsize=8.1)

    ax2.set_xscale("log")
    ax2.set_yticks(y_p)
    ax2.set_yticklabels(phi_labels, fontsize=8.6)
    ax2.set_xlim(5, 12000)
    ax2.set_xlabel(r"Transimpedance FoM $\Phi_{\mathrm{TIA}} = Z_T f_{3\mathrm{dB}} / (P \cdot i_n)$ [$\Omega\cdot$GHz / (mW$\cdot$pA/$\sqrt{\mathrm{Hz}}$)]",
                   fontsize=9.5, weight="bold")
    ax2.set_title(r"(b) Transimpedance Amplifier Figure of Merit $\Phi_{\mathrm{TIA}}$" "\n"
                  r"Positive-Feedback Miller Compensation (Yang 2025) Leads by $3\times$", fontsize=10.3, weight="bold")
    ax2.grid(True, which="both", axis="x")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "receiver_front_end_tradeoffs.png"), dpi=args.dpi)
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE 4: Cross-Layer Energy per Bit E_b & Programmatic Completeness Audit
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 6.2), dpi=args.dpi)

    cls_styles = {
        "Analogue Front-End (CMOS TIA/Rx)": ("#1b7837", "o", "Analogue CMOS Front-Ends ($0.12 - 483$ pJ/bit)"),
        "Digital Baseband (CMOS ASIC)": ("#7570b3", "D", "Synthesized CMOS Baseband ASIC ($91.7$ pJ/bit)"),
        "Digital Baseband (FPGA / SoC)": ("#c0392b", "s", "FPGA / Reconfigurable Basebands ($14.4 - 3205$ nJ/bit)"),
    }
    for cls_name, (col, mk, lbl) in cls_styles.items():
        sub = df_eb[df_eb["subsystem_class"] == cls_name]
        ax1.scatter(sub["data_rate_Mbps"], sub["E_b_pJ_per_bit"], c=col, marker=mk, s=80,
                    label=lbl, edgecolors="white", linewidth=0.9, zorder=4)

    fe_med = float(fe_eb.median())
    bb_med = float(bb_eb.median())
    ax1.axhspan(0.08, 600, color="#1b7837", alpha=0.08)
    ax1.axhspan(10000, 5000000, color="#c0392b", alpha=0.08)
    ax1.axhline(fe_med, color="#1b7837", ls="--", lw=1.2)
    ax1.axhline(bb_med, color="#c0392b", ls="--", lw=1.2)
    ax1.text(0.7, fe_med * 1.5, f"Analogue Front-End Median: ${fe_med:.1f}$ pJ/bit", color="#1b7837", fontsize=8.1, weight="bold")
    ax1.text(260.0, bb_med * 1.65, f"FPGA Baseband Median: ${bb_med/1e3:.1f}$ nJ/bit\n($\\sim 2.3\\times 10^4\\times$ Energy Gap)", color="#c0392b", fontsize=8.0, weight="bold")

    eb_annotations = [
        ("ref75", "Pan 2020 (65nm, 0.12 pJ/bit)", (-115, 8)),
        ("ref12", "Parapari 2020 (2.31 pJ/bit)", (-110, -14)),
        ("ref77", "Ahmed 2019 (15.1 pJ/bit)", (10, -12)),
        ("ref28", "Li 2018 CMOS ASIC (91.7 pJ/bit)", (10, -4)),
        ("ref79", "Adiono 2024 RFSoC (14.4 nJ/bit)", (10, -6)),
        ("ref80", "Qi 2025 Dual-FPGA (300.4 nJ/bit)", (10, -18)),
        ("ref23", "Adiono 2024 Zynq (354.8 nJ/bit)", (10, 10)),
        ("ref24", "Ricci 2023 MAX10 (3205 nJ/bit)", (12, -14)),
    ]
    for rk, txt, off in eb_annotations:
        row = df_eb[df_eb["ref_key"] == rk]
        if len(row) > 0:
            r0 = row.iloc[0]
            ax1.annotate(txt, (r0["data_rate_Mbps"], r0["E_b_pJ_per_bit"]),
                         xytext=off, textcoords="offset points", fontsize=7.8,
                         arrowprops=dict(arrowstyle="->", color="#555555", lw=0.7))

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.5, 65000)
    ax1.set_ylim(0.05, 2.5e8)
    ax1.set_xlabel(r"Measured Link / Subsystem Data Rate $R_b$ (Mbps)", fontsize=10.3, weight="bold")
    ax1.set_ylabel(r"Energy Efficiency $E_b = P_{\mathrm{tot}} / R_b$ (pJ/bit)", fontsize=10.3, weight="bold")
    ax1.set_title(r"(a) Cross-Layer Energy per Bit $E_b = P_{\mathrm{tot}} / R_b$ vs. Data Rate" "\n"
                  r"Spans $7.4$ Orders of Magnitude ($0.12$ pJ/bit CMOS TIA to $3205$ nJ/bit FPGA)", fontsize=10.0, weight="bold")
    ax1.grid(True, which="both")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # Panel B: Driven directly by programmatic df_comp (sorted by Completeness_Pct)
    sub_colors = {"Emitters": "#1b7837", "Receivers": "#e68a00", "Baseband": "#2b5c8f", "Standards": "#c0392b"}
    comp_plot = df_comp[~df_comp["Parameter"].isin(["Emitters: Junction Cap. C_j", "Emitters: Series Res. R_S"])].sort_values("Completeness_Pct", ascending=True)
    y_c = np.arange(len(comp_plot))
    cols = [sub_colors[sc.split(" ")[0]] for sc in comp_plot["Sub-Corpus"]]
    bars_c = ax2.barh(y_c, comp_plot["Completeness_Pct"], color=cols, height=0.68, edgecolor="#222222", lw=0.6, alpha=0.88)

    overall_pct = 100.0 * df_comp["Reported_Count"].sum() / df_comp["Total_Applicable"].sum()
    ax2.axvline(overall_pct, color="#222222", ls="--", lw=1.3, label=f"Audited Mean ({overall_pct:.1f}%)")
    for bar, (_, r) in zip(bars_c, comp_plot.iterrows()):
        ax2.text(r["Completeness_Pct"] + 1.5, bar.get_y() + bar.get_height() / 2.0,
                 f"{int(r['Reported_Count'])}/{int(r['Total_Applicable'])} ({r['Completeness_Pct']:.0f}%)",
                 va="center", ha="left", fontsize=7.8)

    ax2.set_yticks(y_c)
    ax2.set_yticklabels(comp_plot["Parameter"], fontsize=8.1)
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Parameter Reporting Completeness Across Extracted CSVs (%)", fontsize=9.9, weight="bold")
    ax2.set_title("(b) Cross-Layer Parameter Reporting Completeness Audit\n"
                  "Computed Directly From the 4 Primary Extraction CSV Tables", fontsize=10.0, weight="bold")
    ax2.grid(True, axis="x")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "baseband_energy_per_bit_scaling.png"), dpi=args.dpi)
    plt.close()

    print("\nSaved 4 figures in figures/ and 3 derived CSV tables in data/.")


if __name__ == "__main__":
    main()
