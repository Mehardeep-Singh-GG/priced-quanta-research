# Priced-Quanta: Protecting Attention Routing and Compressing MLP Memory for 8 GiB Language Model Serving

[![Paper Format](https://img.shields.io/badge/Format-TMLR%20Style-0072B2?style=flat-square)](paper/priced_quanta_tmlr_preprint.pdf)
[![Reproducibility](https://img.shields.io/badge/Raw%20JSON%20Audit-100%25%20Verified-009E73?style=flat-square)](scripts/verify_paper_numbers.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-gray?style=flat-square)](LICENSE)

Research manuscript, LaTeX source, vector figures, raw experimental JSON logs, and automated verification scripts for **Priced-Quanta**, separated cleanly from the [Meta Hackathon engineering/demo repository](https://github.com/Mehardeep-Singh-GG/lean-meta-hackathon).

**Authors:**
- **Mehardeep Singh** — Sri Chaitanya Educational Institutions, India (`mehardeep.sim@gmail.com`)
- **Gurarpit Singh** — Vivekananda Institute of Professional Studies (VIPS), Guru Gobind Singh Indraprastha University, New Delhi, India (`gurarpit.sml@gmail.com`)

> **Paper Artifacts (Official TMLR Style — 12-page main body, 20 pages total):**
> - **Anonymous Double-Blind Submission PDF (`\usepackage{tmlr}`):** [`paper/priced_quanta_tmlr_submission.pdf`](paper/priced_quanta_tmlr_submission.pdf)
> - **Preprint PDF (`[preprint]` mode):** [`paper/priced_quanta_tmlr_preprint.pdf`](paper/priced_quanta_tmlr_preprint.pdf)
> - **Plain-Text Export:** [`paper/priced_quanta_tmlr_paper.txt`](paper/priced_quanta_tmlr_paper.txt)
> - **LaTeX Source & BibTeX:** [`paper/main.tex`](paper/main.tex), [`paper/main_preprint.tex`](paper/main_preprint.tex), [`paper/references.bib`](paper/references.bib)
> - **Quantized 30B Weights Release (4 `.safetensors` shards, `8.57 GiB`):** hosted on [`lean-meta-hackathon` v1.0.0](https://github.com/Mehardeep-Singh-GG/lean-meta-hackathon/releases/tag/v1.0.0)

---

## Summary of Findings

Standard post-training quantization assigns the same bit-width to every linear layer in a transformer, even though MLP blocks occupy 75%–88% of non-embedding parameters in modern Grouped-Query Attention (GQA) models and store static factual knowledge while compact attention projections route and copy context. We evaluate pairing aggressive sub-4-bit MLP compression with a compact local BM25 store (`17.8 KiB`) across eight open-weight checkpoints spanning **70M to 29.78B parameters**:

- **Perturbation Analysis & Knapsack Allocation (§2–§3, Appendix A):** Single-layer perturbation bounds comparing attention argmax routing against linearized MLP associative noise (Theorem 1, Lemma 1), plus an efficiency-sorted greedy Multiple-Choice Knapsack allocator with a bounded optimality gap (Proposition 1).
- **Cross-Family Survival & BPE Tokenization Pitfall (§4.1–§4.2, Table 1, Fig. 1):** Uniform quantization degrades factual cloze recall faster than in-context lookup (`1.20x–5.30x` backbone half-life ratios across `Pythia-70M/160M` and `GPT-2`, exact Student-$t$ 95% CIs); we also document a whitespace-digit BPE tokenization bug that collapses standard first-token numeric probes to chance on `SmolLM2` and `Qwen2.5`.
- **Matched-Budget 4-bit/3-bit & Physical 8 GiB RTX 4060 7B Serving (§4.3–§4.4, Tables 2–3, Fig. 2):** Unclipped `Priced-Quanta` improves retrieval cloze on `Pythia-160M` (`+5.5 pp`, `-1.50 nats`) and `SmolLM2-360M` (`+1.0 pp` retrieval, `+8.0 pp` closed-book). On `Qwen2.5-3B-Instruct`, per-group MSE clipping recovers `94.0%` retrieval cloze across 5 seeds while trading off closed-book recall (`62.4% -> 20.2%`, explicitly disclosing the clipping confound). On an `8.00 GiB` RTX 4060 GPU, 4-bit/2-bit AWQ-calibrated `Priced-Quanta` compresses `Qwen2.5-7B-Instruct` (`14.19 GiB` FP16) into `3.84 GiB` weights (`4.34 GiB` VRAM) and reaches `88.0%` retrieval cloze using 48 disjoint WikiText-2 sequences.
- **30B Anatomy, Sparse-Outlier Calibration & Live 8 GiB Triton Serving (§5, Tables 4–7, Figs. 3–4):** Full 52-layer spectral profiling of `meta-models/Muse-Glimmer-30B` (`29.78B` params, `55.46 GiB` BF16), a `6.08 GiB` (`1.75 bpp`) ternary knapsack blueprint, `-47.0%` calibration output relative $L_2$ error reduction across eight 30B projections via kurtosis-weighted sparse FP16 outliers and output-optimal scale refinement (transparently noting a transpose bug in `src/lean/compress/priced_quanta_v2.py:341` that disabled off-diagonal Cholesky error propagation), and live 52-layer Split-K fused Triton execution beneath an `8.00 GiB` GPU cap (`7.29 GiB` PyTorch / `7.92 GiB` total GPU + `3.21 GiB` host RAM offload at `9.0 tok/s`).

---

## Methodological Transparency & Audit Errata

All code-level findings, calibration overlaps, tokenizer artifacts, and scope limits uncovered during independent multi-round peer review are documented directly in the manuscript and in [`AUDIT_ERRATA.md`](AUDIT_ERRATA.md).

---

## Repository Structure

```text
priced-quanta-research/
├── paper/
│   ├── main.tex                              # Double-blind anonymous TMLR source
│   ├── main_preprint.tex                     # De-anonymized [preprint] TMLR source
│   ├── priced_quanta_tmlr_submission.pdf     # 20-page anonymous submission PDF (12p main body)
│   ├── priced_quanta_tmlr_preprint.pdf       # 20-page preprint PDF
│   ├── priced_quanta_tmlr_paper.txt          # Plain-text export of the submission paper
│   ├── references.bib                        # 54 verified BibTeX references
│   ├── tmlr.sty, tmlr.bst, math_commands.tex # Official TMLR style files (unmodified)
│   └── figures/                              # 4 vector PDF figures generated from results/
├── results/                                  # Verified raw JSON logs & Colab worker logs
│   ├── colab_jobs/                           # Sanitized A100 52-layer export & Triton logs
│   └── archived_diagnostics/                 # Excluded M16 diagnostic + audit notice
├── prereg/                                   # Historical preregistration logs
├── scripts/
│   ├── generate_tmlr_figures.py              # Regenerates all 4 vector PDFs from results/
│   └── verify_paper_numbers.py               # Automated audit asserting paper numbers vs JSONs
├── src/lean/                                 # Core compression, anatomy, theory & runtime code
├── experiments/                              # Benchmark & calibration scripts
├── AUDIT_ERRATA.md                           # Full code-audit log & errata
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

---

## Quick Reproduction

### 1. Verify Every Paper Number Against Raw JSONs
```bash
pip install -r requirements.txt
python3 scripts/verify_paper_numbers.py
```

### 2. Regenerate All 4 Vector PDF Figures Directly From Raw Data
```bash
python3 scripts/generate_tmlr_figures.py
```

### 3. Recompile Both TMLR PDFs (Anonymous & Preprint)
Using [Tectonic](https://tectonic-typesetting.github.io/) (or standard `pdflatex` + `bibtex`):
```bash
cd paper
tectonic main.tex           # Anonymous double-blind submission PDF
tectonic main_preprint.tex  # De-anonymized preprint PDF
```

---

## Citation

```bibtex
@misc{singh2026pricedquanta,
  title  = {Priced-Quanta: Protecting Attention Routing and Compressing MLP Memory for 8 GiB Language Model Serving},
  author = {Mehardeep Singh and Gurarpit Singh},
  year   = {2026},
  url    = {https://github.com/Mehardeep-Singh-GG/priced-quanta-research}
}
```
