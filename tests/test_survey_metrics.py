import os
import numpy as np
import pandas as pd
from lifi_survey.metrics import (
    SQRT3,
    normalize_emitter_bandwidths,
    compute_receiver_metrics,
    compute_energy_per_bit_corpus,
    compute_reporting_completeness,
    compute_rc_ceiling_analysis,
    fit_emitter_dimension_power_law,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def test_no_tbd_placeholders_in_primary_csvs():
    for fname in [
        "extraction_emitters.csv",
        "extraction_receivers.csv",
        "extraction_baseband.csv",
        "extraction_standards.csv",
        "prisma_log.csv",
    ]:
        df = pd.read_csv(os.path.join(DATA_DIR, fname))
        assert "(TBD)" not in df.to_string(), f"Unresolved (TBD) in {fname}"


def test_sqrt3_normalization_beta_and_uled_scaling():
    df_emit = pd.read_csv(os.path.join(DATA_DIR, "extraction_emitters.csv"))
    df_proc = normalize_emitter_bandwidths(df_emit)

    ref52 = df_proc[df_proc["ref_key"] == "ref52"].iloc[0]
    empirical_ratio = ref52["f3dB_e_high_MHz"] / ref52["f3dB_e_low_MHz"]
    assert abs(empirical_ratio - SQRT3) / SQRT3 < 0.002

    beta_sub = df_proc.dropna(subset=["beta_electrical_norm"])
    assert len(beta_sub) == 13
    assert np.isclose(beta_sub["beta_electrical_norm"].median(), 1.47, atol=0.02)

    regimes = beta_sub["beta_regime"].value_counts().to_dict()
    assert regimes["Device-Limited (beta <= 1)"] == 4
    assert regimes["Equalisation-Assisted (1 < beta <= 2)"] == 5
    assert regimes["DSP-Dominated (beta > 2)"] == 4

    pl = fit_emitter_dimension_power_law(df_proc)
    assert 0.45 < pl["alpha"] < 0.70  # GaN micro-LEDs only (VCSELs excluded)
    assert pl["r_pearson"] < -0.35


def test_receivers_energy_rc_and_programmatic_completeness():
    df_emit = pd.read_csv(os.path.join(DATA_DIR, "extraction_emitters.csv"))
    df_rx = pd.read_csv(os.path.join(DATA_DIR, "extraction_receivers.csv"))
    df_bb = pd.read_csv(os.path.join(DATA_DIR, "extraction_baseband.csv"))
    df_std = pd.read_csv(os.path.join(DATA_DIR, "extraction_standards.csv"))

    df_rx_proc = compute_receiver_metrics(df_rx)
    phi_sub = df_rx_proc.dropna(subset=["Phi_TIA"]).sort_values("Phi_TIA", ascending=False)
    assert len(phi_sub) == 4
    assert phi_sub.iloc[0]["ref_key"] == "ref71"
    assert np.isclose(phi_sub.iloc[0]["Phi_TIA"], 1418.4, atol=1.0)

    df_eb = compute_energy_per_bit_corpus(df_rx_proc, df_bb)
    span_orders = np.log10(df_eb["E_b_pJ_per_bit"].max() / df_eb["E_b_pJ_per_bit"].min())
    assert np.isclose(span_orders, 7.42, atol=0.1)

    df_rc = compute_rc_ceiling_analysis(df_emit)
    assert df_rc[df_rc["ref_key"] == "ref60"].iloc[0]["measured_to_RC_ratio"] > 1.45

    df_comp = compute_reporting_completeness(df_emit, df_rx, df_bb, df_std)
    assert len(df_comp) == 20
    assert (df_comp["Reported_Count"] <= df_comp["Total_Applicable"]).all()
