# Li-Fi Hardware Transceiver Survey: Dataset & Cross-Layer Analytics (111 Studies)

**Authors:** Abolfazl Alizadeh, Mohammad Ali Amirabadi (Department of Electrical Engineering, Ferdowsi University of Mashhad)  
**Companion Repository** for the manuscript *"Optoelectronic Limits of Practical Li-Fi Transceivers: A Convention-Resolved Survey of Emitter Bandwidth, Front-End Noise and Baseband Energy Across 111 Hardware Implementations"* (under peer review, 2026).

> **Note:** This repository hosts the structured PRISMA extraction CSV tables and reproducible Python analytics scripts used to generate the cross-layer quantitative comparisons and figures.

## Metrics Computed (`lifi_survey/metrics.py`)

1. **Optical vs. Electrical $-3\text{ dB}$ Bandwidth Normalization ($\sqrt{3}$ Factor):** Maps optical $-3\text{ dB}$ figures ($f_{3\text{dB,o}}$) to electrical $-3\text{ dB}$ bandwidth ($f_{3\text{dB,e}} = f_{3\text{dB,o}} / \sqrt{3}$) and plots ambiguity intervals $[f_{\text{rep}}/\sqrt{3}, f_{\text{rep}}]$ for studies leaving the convention unstated ($18/30 = 60\%$). Also fits GaN micro-LED dimension scaling ($f_{3\text{dB,e}} \propto D^{-\alpha}$, excluding VCSELs).
2. **Bandwidth Utilization Ratio ($\beta = B_{\text{occ}} / f_{3\text{dB,e}}$):** Partitions $n=13$ co-reporting links into device-limited ($\beta \le 1$), equalisation-assisted ($1 < \beta \le 2$), and DSP-dominated ($\beta > 2$) regimes (median $\beta = 1.47$).
3. **Equivalent-Circuit RC Ceiling Audit:** Compares $f_{\text{RC}} = (2\pi R_S C_j)^{-1}$ against measured $-3\text{ dB}$ bandwidths (`data/derived_rc_ceiling_vs_measured.csv`).
4. **Receiver Front-End Figures of Merit:** Computes photodetector bandwidth-area product $\Psi_{\text{BA}} = f_{3\text{dB}} A_{\text{pd}}$ and transimpedance amplifier FoM $\Phi_{\text{TIA}} = Z_T f_{3\text{dB}} / (P_{\text{DC}} \cdot i_n)$.
5. **Cross-Layer Energy-per-Bit ($E_b = P_{\text{tot}} / R_b$) & Reporting Completeness Audit:** Quantifies the $7.4$-order-of-magnitude span between CMOS analogue front-ends (median $14.0\text{ pJ/bit}$) and FPGA real-time basebands (median $327.6\text{ nJ/bit}$), alongside programmatic completeness auditing across all 4 extraction CSVs.

## Repository Layout

```text
├── data/
│   ├── extraction_emitters.csv              # 34 semiconductor emitter hardware studies
│   ├── extraction_receivers.csv             # 15 photodetector & TIA front-end studies
│   ├── extraction_baseband.csv              # 31 real-time FPGA / ASIC / MCU baseband studies
│   ├── extraction_standards.csv             # 19 primary IEEE 802.11bb / 802.15.13 / G.9991 testbeds
│   ├── prisma_log.csv                       # PRISMA-2020 search log (110 query-included + 1 snowballing = 111 total)
│   ├── derived_energy_per_bit.csv           # Generated cross-layer E_b table
│   ├── derived_rc_ceiling_vs_measured.csv   # Generated RC cutoff vs. measured BW table
│   └── derived_reporting_completeness.csv   # Generated reporting completeness audit
├── lifi_survey/
│   ├── __init__.py
│   └── metrics.py                           # Programmatic normalization & FoM pipeline
├── tests/
│   └── test_survey_metrics.py               # Automated integrity & metric verification
├── figures/
│   ├── emitter_convention_normalization.png
│   ├── bandwidth_utilization_beta.png
│   ├── receiver_front_end_tradeoffs.png
│   └── baseband_energy_per_bit_scaling.png
├── analyze_survey.py
├── requirements.txt
└── LICENSE
```

## Usage

```bash
pip install -r requirements.txt
python3 analyze_survey.py --dpi 220
```

## Outputs

### 1. Emitter $-3\text{ dB}$ Bandwidth vs. Active Dimension & $\sqrt{3}$ Convention Ambiguity
![Emitter Convention Normalization](figures/emitter_convention_normalization.png)

### 2. Signal-to-Device Bandwidth Utilization Ratio ($\beta$)
![Bandwidth Utilization Ratio Beta](figures/bandwidth_utilization_beta.png)

### 3. Receiver Front-End Trade-Offs ($\Psi_{\text{BA}}$ and $\Phi_{\text{TIA}}$)
![Receiver Front-End Tradeoffs](figures/receiver_front_end_tradeoffs.png)

### 4. Cross-Layer Energy per Bit ($E_b$) & Reporting Completeness Audit
![Baseband Energy per Bit Scaling](figures/baseband_energy_per_bit_scaling.png)
