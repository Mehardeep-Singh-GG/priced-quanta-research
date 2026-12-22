#!/usr/bin/env python3
"""
Generate all 4 clean, plain-English vector PDF figures for the TMLR manuscript
strictly from verified raw JSON files and execution logs in results/.

Design goals:
- TrueType fonts (pdf.fonttype = 42, zero Type3 fonts) with crisp 7.5-9.0 pt labels.
- Plain-English labels and legends (zero internal milestone IDs or acronym clutter).
- Zero hardcoded data arrays: every number is loaded directly from raw JSONs/logs.
- Colorblind-safe Okabe-Ito palette with distinct hatches and linestyles.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#777777"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.30,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def make_fig1_cross_family() -> None:
    m10b = json.loads((RESULTS_DIR / "m10b_rigorous_results.json").read_text())

    models_order = [
        ("EleutherAI/pythia-70m", "Pythia\n70M"),
        ("gpt2", "GPT-2\n124M"),
        ("EleutherAI/pythia-160m", "Pythia\n160M"),
        ("EleutherAI/pythia-410m", "Pythia\n410M*"),
        ("HuggingFaceTB/SmolLM2-360M", "SmolLM2\n360M\u2020"),
    ]
    labels = [lbl for _, lbl in models_order]
    fact_ret, skill_ret, ratios, t_halfwidths = [], [], [], []
    t_crit = float(stats.t.ppf(0.975, df=2)) / np.sqrt(3.0)
    runs_by_model: dict[str, list[dict]] = {}
    for r in m10b["raw_runs"]:
        runs_by_model.setdefault(r["model_id"], []).append(r)

    for key, _ in models_order:
        s = m10b["model_summaries"][key]
        fact_ret.append(100.0 * s["know_2b_mean"] / s["know_16b_mean"])
        skill_ret.append(100.0 * s["skill_2b_mean"] / s["skill_16b_mean"])
        seed_ratios = [float(r["ratio_trans"]) for r in runs_by_model[key]]
        ratios.append(float(np.mean(seed_ratios)))
        t_halfwidths.append(t_crit * float(np.std(seed_ratios, ddof=1)))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.4, 2.55), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.38}
    )

    x = np.arange(len(labels))
    w = 0.38
    b1 = ax1.bar(
        x - w / 2, fact_ret, w, color=C_VERMILION, edgecolor=C_DARK, linewidth=0.55,
        hatch="///", label="Factual recall (2-bit / FP16)"
    )
    skill_colors = [C_BLUE, C_BLUE, C_BLUE, C_SKY, "#CCCCCC"]
    skill_hatches = ["", "", "", "//", "xx"]
    b2 = ax1.bar(
        x + w / 2, skill_ret, w, color=skill_colors, edgecolor=C_DARK, linewidth=0.55,
        label="In-context lookup (*near chance; \u2020BPE)"
    )
    for bar, ht in zip(b2, skill_hatches):
        if ht:
            bar.set_hatch(ht)
    ax1.axhline(50.0, color=C_GRAY, linestyle="--", linewidth=0.8, label="50% retention threshold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("2-bit retention (% of FP16)")
    ax1.set_ylim(0, 142)
    ax1.set_title("(a) 2-bit retention across five models", pad=5)
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.9)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2, color=C_DARK)
    for bar in b2:
        h = bar.get_height()
        if 42.0 <= h <= 52.0:
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 7.2, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.2, color=C_DARK,
                bbox=dict(fc="white", ec="none", alpha=0.90, pad=0.4),
            )
        else:
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2, color=C_DARK)

    y = np.arange(len(labels))
    bar_cols = [C_BLUE, C_BLUE, C_BLUE, C_SKY, "#CCCCCC"]
    hatches = ["", "", "", "//", "xx"]
    for yi, mu, hw, col, ht in zip(y, ratios, t_halfwidths, bar_cols, hatches):
        ax2.barh(yi, mu, height=0.54, color=col, edgecolor=C_DARK, linewidth=0.55, hatch=ht)
        lo_err = min(hw, max(0.0, mu - 0.05))
        ax2.errorbar(mu, yi, xerr=[[lo_err], [hw]], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.5)
        ax2.text(mu + hw + 0.18, yi, f"{mu:.2f}x", va="center", ha="left", fontsize=7.4, fontweight="bold")

    ax2.axvline(1.0, color=C_VERMILION, linestyle=":", linewidth=1.15, label="Equal degradation (1.0x)")
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl.replace("\n", " ") for lbl in labels], fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Backbone half-life ratio $B_{1/2}^{\mathrm{fact}} / B_{1/2}^{\mathrm{lookup}}$")
    ax2.set_xlim(0, 10.4)
    ax2.set_ylim(4.6, -0.7)
    ax2.set_title("(b) Half-life ratio (95% t-CI, N=3)", pad=5)
    ax2.grid(axis="x")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.0)

    fig.savefig(OUT_DIR / "fig1_cross_family_half_life.pdf")
    plt.close(fig)


def make_fig2_matched_and_7b() -> None:
    p160_1 = json.loads((RESULTS_DIR / "matched_budget_pythia-160m_s1042.json").read_text())
    p160_2 = json.loads((RESULTS_DIR / "matched_budget_pythia-160m_s2042.json").read_text())
    smol_1 = json.loads((RESULTS_DIR / "matched_budget_SmolLM2-360M_s1042.json").read_text())
    smol_2 = json.loads((RESULTS_DIR / "matched_budget_SmolLM2-360M_s2042.json").read_text())
    q3b_unclipped = json.loads((RESULTS_DIR / "matched_budget_Qwen2.5-3B-Instruct_s1042.json").read_text())
    q3b_ms = json.loads((RESULTS_DIR / "multiseed_statistical_analysis_Qwen2.5-3B-Instruct.json").read_text())
    q7b_u = json.loads((RESULTS_DIR / "matched_budget_7b_grand_challenge.json").read_text())
    q7b_c = json.loads((RESULTS_DIR / "matched_budget_7b_calibrated_grand_challenge.json").read_text())
    q7b_s = json.loads((RESULTS_DIR / "matched_budget_7b_scaled_awq_tuning.json").read_text())

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 2.60), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.34}
    )

    p160_u = [100.0 * p160_1["artifacts"]["matched_uniform"]["rag_accuracy"],
              100.0 * p160_2["artifacts"]["matched_uniform"]["rag_accuracy"]]
    p160_k = [100.0 * p160_1["artifacts"]["kac"]["rag_accuracy"],
              100.0 * p160_2["artifacts"]["kac"]["rag_accuracy"]]
    smol_u = [100.0 * smol_1["artifacts"]["matched_uniform"]["rag_accuracy"],
              100.0 * smol_2["artifacts"]["matched_uniform"]["rag_accuracy"]]
    smol_k = [100.0 * smol_1["artifacts"]["kac"]["rag_accuracy"],
              100.0 * smol_2["artifacts"]["kac"]["rag_accuracy"]]
    q3b_u_mu = 100.0 * q3b_ms["metrics_summary"]["retrieval_cloze_accuracy"]["matched_uniform_mean"]
    q3b_u_sd = 100.0 * q3b_ms["metrics_summary"]["retrieval_cloze_accuracy"]["matched_uniform_std"]
    q3b_k_mu = 100.0 * q3b_ms["metrics_summary"]["retrieval_cloze_accuracy"]["gqa_kac_mean"]
    q3b_k_sd = 100.0 * q3b_ms["metrics_summary"]["retrieval_cloze_accuracy"]["gqa_kac_std"]
    q3b_no_clip = 100.0 * q3b_unclipped["artifacts"]["kac"]["rag_accuracy"]

    x = np.arange(3)
    w = 0.30
    gap = 0.05
    u_means = [float(np.mean(p160_u)), float(np.mean(smol_u)), q3b_u_mu]
    k_means = [float(np.mean(p160_k)), float(np.mean(smol_k)), q3b_k_mu]
    u_sds = [float(np.std(p160_u, ddof=1)), float(np.std(smol_u, ddof=1)), q3b_u_sd]
    k_sds = [float(np.std(p160_k, ddof=1)), float(np.std(smol_k, ddof=1)), q3b_k_sd]

    b_u = ax1.bar(
        x - w / 2 - gap / 2, u_means, w, yerr=u_sds, capsize=2.2,
        color="#CCCCCC", edgecolor=C_DARK, linewidth=0.55, hatch="\\\\",
        label="Prefix 4b/3b baseline + BM25"
    )
    b_k = ax1.bar(
        x + w / 2 + gap / 2, k_means, w, yerr=k_sds, capsize=2.2,
        color=C_BLUE, edgecolor=C_DARK, linewidth=0.55,
        label="Priced-Quanta 4b/3b (3B: +clip)"
    )
    x_noclip = 2.0 + w / 2 + gap / 2
    ax1.scatter(
        [x_noclip], [q3b_no_clip], marker="X", s=52, color=C_VERMILION, edgecolor=C_DARK,
        linewidth=0.6, zorder=6, label=f"3B without MSE clip ({q3b_no_clip:.1f}%)"
    )
    ax1.annotate(
        f"No clip\n({q3b_no_clip:.1f}%)",
        xy=(x_noclip - 0.03, q3b_no_clip + 2.0),
        xytext=(1.76, 36.0),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.9),
        fontsize=6.9, color=C_VERMILION, fontweight="bold",
        bbox=dict(fc="white", ec=C_VERMILION, lw=0.5, alpha=0.95, pad=1.4),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Pythia-160M\n(N=2)", "SmolLM2-360M\n(N=2)", "Qwen2.5-3B\n(N=5*)"], fontsize=7.5)
    ax1.set_ylabel("Retrieval cloze accuracy (%)")
    ax1.set_ylim(0, 148)
    ax1.set_title("(a) Matched-budget 4b/3b comparison", pad=5)
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.7)

    for idx, (bar, val, sd) in enumerate(zip(b_u, u_means, u_sds)):
        xoff = -0.06 if idx == 1 else -0.03
        ax1.text(bar.get_x() + bar.get_width() / 2 + xoff, val + sd + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0)
    for idx, (bar, val, sd) in enumerate(zip(b_k, k_means, k_sds)):
        xoff = 0.07 if idx == 1 else 0.04
        ax1.text(bar.get_x() + bar.get_width() / 2 + xoff, val + sd + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    vram_s1 = q7b_u["hardware_profile"]["peak_vram_gb"]
    vram_s2 = q7b_c["hardware_profile"]["allocated_vram_gb"]
    vram_s3 = q7b_s["hardware_profile"]["allocated_vram_gb"]
    stages = [
        f"Uncalibrated\n({vram_s1:.2f} GiB)",
        f"8-seq pilot\u2020\n({vram_s2:.2f} GiB)",
        f"48-seq WikiText-2\n({vram_s3:.2f} GiB)",
    ]
    raw_7b = [
        100.0 * q7b_u["metrics"]["gqa_kac_raw"]["factual_cloze_acc"],
        100.0 * q7b_c["metrics"]["awq_kac_raw"]["factual_cloze_acc"],
        100.0 * q7b_s["metrics"]["scaled_awq_kac_raw"]["factual_cloze_acc"],
    ]
    rag_7b = [
        100.0 * q7b_u["metrics"]["gqa_kac_plus_retrieval"]["factual_cloze_acc"],
        100.0 * q7b_c["metrics"]["awq_kac_plus_retrieval"]["factual_cloze_acc"],
        100.0 * q7b_s["metrics"]["scaled_awq_kac_plus_retrieval"]["factual_cloze_acc"],
    ]
    xs = np.arange(3)
    ax2.plot(xs, rag_7b, marker="o", linewidth=1.7, markersize=5.2, color=C_GREEN, label="With BM25 retrieval")
    ax2.plot(xs, raw_7b, marker="s", linestyle="--", linewidth=1.4, markersize=4.8, color=C_VERMILION, label="Closed-book (no retrieval)")

    rag_offsets = [(-0.04, 6.5), (0.0, 5.2), (-0.06, 5.2)]
    raw_offsets = [(0.18, -4.0), (0.0, -8.5), (0.0, -8.5)]
    for xi, r, rw, ro, rwo in zip(xs, rag_7b, raw_7b, rag_offsets, raw_offsets):
        ax2.text(xi + ro[0], r + ro[1], f"{r:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_GREEN)
        ax2.text(xi + rwo[0], rw + rwo[1], f"{rw:.0f}%", ha="center", va="center", fontsize=7.3, color=C_VERMILION)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=7.0)
    ax2.set_xlim(-0.35, 2.42)
    ax2.set_ylabel("Factual cloze accuracy (%)")
    ax2.set_ylim(0, 128)
    ax2.set_title("(b) Qwen2.5-7B on 8 GiB RTX 4060", pad=5)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.0)

    fig.savefig(OUT_DIR / "fig2_matched_budget_3b_and_7b.pdf")
    plt.close(fig)


def make_fig3_30b_anatomy_and_calibration() -> None:
    m14 = json.loads((RESULTS_DIR / "m14_30b_anatomy_and_baseline_kac.json").read_text())
    m15 = json.loads((RESULTS_DIR / "m15_30b_priced_quanta_v2_results.json").read_text())

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.55, 2.65), gridspec_kw={"width_ratios": [1.02, 1.10], "wspace": 0.78}
    )

    layers = m14["layer_reports"]
    proj_order = [
        ("k_proj", "k\n(KV)"),
        ("q_proj", "q"),
        ("attn_gate_proj", "attn\ngate"),
        ("o_proj", "o"),
        ("v_proj", "v\n(KV)"),
        ("down_proj", "down"),
        ("gate_proj", "gate"),
        ("up_proj", "up"),
    ]
    p_lbls = [lbl for _, lbl in proj_order]
    sr_means, sr_stds, kurt_means = [], [], []
    for pk, _ in proj_order:
        srs = [float(l["projections"][pk]["stable_rank"]) for l in layers]
        ks = [float(l["projections"][pk]["weight_kurtosis"]) for l in layers]
        sr_means.append(float(np.mean(srs)))
        sr_stds.append(float(np.std(srs, ddof=1)))
        kurt_means.append(float(np.mean(ks)))

    px = np.arange(len(proj_order))
    b_cols = [C_BLUE] * 5 + [C_VERMILION] * 3
    b_hatches = [""] * 5 + ["///"] * 3
    bars = ax1.bar(
        px, sr_means, yerr=sr_stds, capsize=2.0, width=0.56, color=b_cols,
        edgecolor=C_DARK, linewidth=0.55, error_kw={"elinewidth": 0.7, "ecolor": C_DARK},
        label="Stable rank (blue: Attn, orange: MLP)"
    )
    for b, ht in zip(bars, b_hatches):
        if ht:
            b.set_hatch(ht)
    ax1.set_xticks(px)
    ax1.set_xticklabels(p_lbls, fontsize=6.7)
    ax1.set_ylabel("Mean stable rank (52 layers)")
    ax1.set_ylim(0, 1120)
    ax1.set_title("(a) 30B weight rank and kurtosis", pad=5)
    ax1.grid(axis="y")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(px, kurt_means, color=C_DARK, marker="D", markersize=3.8, linestyle="--", linewidth=1.2, label="Mean Pearson kurtosis")
    ax1b.set_ylabel("Mean kurtosis (Gaussian = 3)")
    ax1b.set_ylim(0, max(kurt_means) * 1.42)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.4)

    profs = m15["hessian_compensation_telemetry"]["layer_profiles"]
    p_labels, rtn_err, cal_err, reds = [], [], [], []
    for p in profs:
        short_t = p["tensor_name"].split(".")[-2].replace("_proj", "")
        b_str = "1.58b" if p["bits"] < 1.8 else f"{int(p['bits'])}b"
        p_labels.append(f"L{p['layer_idx']} {short_t} ({b_str})")
        rtn_err.append(float(p["err_rtn_stage1"]))
        cal_err.append(float(p["err_hkac_v2"]))
        reds.append(float(p["error_reduction_pct"]))

    macro_red_pct = 100.0 * (1.0 - float(np.mean(cal_err)) / float(np.mean(rtn_err)))
    y = np.arange(len(p_labels))
    h = 0.37
    ax2.barh(y - h / 2, rtn_err, h, color="#CCCCCC", edgecolor=C_DARK, linewidth=0.55, hatch="///", label="Round-to-nearest")
    ax2.barh(y + h / 2, cal_err, h, color=C_GREEN, edgecolor=C_DARK, linewidth=0.55, label="Sparse outliers + scale calib.")
    ax2.set_yticks(y)
    ax2.set_yticklabels(p_labels, fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Calibration output rel. $L_2$ error")
    ax2.set_xlim(0, 0.98)
    ax2.set_title(rf"(b) 30B output error ($-${macro_red_pct:.1f}% mean)", pad=5)
    ax2.grid(axis="x")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.6)
    for yi, re_v, red in zip(y, rtn_err, reds):
        ax2.text(re_v + 0.015, yi, f"$-${red:.1f}%", va="center", ha="left", fontsize=7.0, fontweight="bold", color=C_DARK)

    fig.savefig(OUT_DIR / "fig3_30b_anatomy_and_calibration.pdf")
    plt.close(fig)


def make_fig4_8gb_memory_systems() -> None:
    m18 = json.loads((RESULTS_DIR / "m18_8gb_runtime_proof.json").read_text())
    q7b_s = json.loads((RESULTS_DIR / "matched_budget_7b_scaled_awq_tuning.json").read_text())
    m15 = json.loads((RESULTS_DIR / "m15_30b_priced_quanta_v2_results.json").read_text())
    log_export = (RESULTS_DIR / "colab_jobs/lean_1793175167_5e0b93/worker.log").read_text()
    log_triton = (RESULTS_DIR / "colab_jobs/lean_1793190718_e36d95/worker.log").read_text()

    shard_disk_gib = float(re.search(r"Total Size:\s*([0-9.]+)\s*GiB", log_export).group(1))
    bf16_run_gib = float(re.search(r"Live VRAM:\s*([0-9.]+)\s*GiB", log_export).group(1))
    triton_smoke = json.loads(re.search(r"\[Smoke Test\]:\s*(\{.*\})", log_triton).group(1))
    triton_persist_gib = float(triton_smoke["gpu_persistent_gib"])
    triton_peak_gib = float(triton_smoke["gpu_peak_gib"])
    triton_nvsmi_gib = float(re.search(r"\[A100 nvidia-smi\]:\s*(\d+)\s*MiB", log_triton).group(1)) / 1024.0

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 2.55), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.34}
    )

    fp16_entry = m18["baseline_oom_falsifications"]["30B_FP16_Baseline"]
    q4_entry = m18["baseline_oom_falsifications"]["30B_Uniform_4Bit"]
    crash_fp16 = int(fp16_entry["crash_layer"])
    crash_q4 = int(q4_entry["crash_layer"])

    fp16_layers = [int(p["layer"]) for p in fp16_entry["layer_trace"]]
    fp16_mem = [float(p["memory_gib"]) for p in fp16_entry["layer_trace"]]
    fp16_fail_req = float(re.search(r"Tried to allocate\s*([0-9.]+)\s*GiB", fp16_entry["error_message"]).group(1))
    fp16_layers.append(crash_fp16)
    fp16_mem.append(fp16_mem[-1] + fp16_fail_req)

    q4_layers = [int(p["layer"]) for p in q4_entry["layer_trace"]]
    q4_mem = [float(p["memory_gib"]) for p in q4_entry["layer_trace"]]
    q4_fail_mib = float(re.search(r"Tried to allocate\s*([0-9.]+)\s*MiB", q4_entry["error_message"]).group(1))
    q4_layers.append(crash_q4)
    q4_mem.append(q4_mem[-1] + q4_fail_mib / 1024.0)

    real_trace = m18["lean_30b_8gb_runtime_proof"]["layer_memory_trace"]
    rt_layers = [int(p["layer"]) for p in real_trace]
    rt_gib = [float(p["memory_gib"]) for p in real_trace]

    ax1.plot(fp16_layers, fp16_mem, color=C_VERMILION, linewidth=1.6, linestyle="-",
             label=f"BF16 loading (OOM at layer {crash_fp16})")
    ax1.scatter([crash_fp16], [fp16_mem[-1]], marker="X", s=50, color=C_VERMILION, edgecolor=C_DARK, zorder=6)
    ax1.plot(q4_layers, q4_mem, color=C_ORANGE, linewidth=1.6, linestyle="--",
             label=f"Uniform 4-bit (OOM at layer {crash_q4})")
    ax1.scatter([crash_q4], [q4_mem[-1]], marker="X", s=50, color=C_ORANGE, edgecolor=C_DARK, zorder=6)
    ax1.plot(rt_layers, rt_gib, color=C_GREEN, linewidth=1.7, marker="o", markersize=2.8,
             label=f"Ternary blueprint ({max(rt_gib):.2f} GiB)")
    ax1.axhline(8.00, color=C_DARK, linestyle=":", linewidth=1.15, label="8.00 GiB GPU limit")

    ax1.set_xlabel("Decoder layer loaded (1 to 52)")
    ax1.set_ylabel("GPU memory (GiB)")
    ax1.set_xlim(1, 52)
    ax1.set_ylim(0, 10.4)
    ax1.set_title("(a) 30B memory under an 8 GiB cap", pad=5)
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.5)

    q7b_w = float(q7b_s["exact_storage_accounting"]["gqa_kac_storage_gib"])
    q7b_alloc = float(q7b_s["hardware_profile"]["allocated_vram_gb"])
    m18_w = float(m15["knapsack_30b_summary"]["total_physical_gib"])
    m18_peak = float(m18["lean_30b_8gb_runtime_proof"]["peak_memory_gib"])

    configs = [
        "Qwen-7B\nRTX 4060",
        "30B Ternary\nBlueprint",
        "30B Triton\n52L Live*",
        "30B 4-Shard\nDisk Only",
    ]
    base_bars = [q7b_w, m18_w, triton_persist_gib, shard_disk_gib]
    extra_bars = [
        max(0.0, q7b_alloc - q7b_w),
        max(0.0, m18_peak - m18_w),
        max(0.0, triton_nvsmi_gib - triton_persist_gib),
        0.0,
    ]
    totals = [b + e for b, e in zip(base_bars, extra_bars)]
    xs = np.arange(len(configs))

    ax2.bar(xs, base_bars, width=0.50, color=C_BLUE, edgecolor=C_DARK, linewidth=0.55, label="Packed weights / GPU resident")
    ax2.bar(xs, extra_bars, width=0.50, bottom=base_bars, color=C_SKY, edgecolor=C_DARK, linewidth=0.55,
            hatch="///", label="Runtime, KV & CUDA context")
    ax2.axhline(8.00, color=C_VERMILION, linestyle="--", linewidth=1.1, label="8.00 GiB GPU limit")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(configs, fontsize=7.2)
    ax2.set_ylabel("Memory footprint (GiB)")
    ax2.set_ylim(0, 13.4)
    ax2.set_title("(b) Reconciled 7B & 30B footprints", pad=5)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.6)

    bar_notes = [
        f"{totals[0]:.2f} GiB",
        f"{totals[1]:.2f} GiB",
        f"{triton_peak_gib:.2f} alloc\n({triton_nvsmi_gib:.2f} total)",
        f"{totals[3]:.2f} disk\n({bf16_run_gib:.0f} GiB BF16)",
    ]
    for xi, tot, note in zip(xs, totals, bar_notes):
        ax2.text(xi, tot + 0.25, note, ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    fig.savefig(OUT_DIR / "fig4_8gb_memory_systems.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_cross_family()
    make_fig2_matched_and_7b()
    make_fig3_30b_anatomy_and_calibration()
    make_fig4_8gb_memory_systems()
    print("[OK] Generated 4 clean plain-English TrueType TMLR figures in", OUT_DIR)
