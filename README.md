# FedSec-AI: Privacy-Preserving Federated Log Anomaly Detection, Triage, and Response Framework

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Federated Learning](https://img.shields.io/badge/Federated-FedAvg-2f5d8a.svg)]()
[![Dataset: AIT--LDS](https://img.shields.io/badge/Dataset-AIT--LDS%20v1.1-green.svg)](https://zenodo.org/records/5789064)

**FedSec-AI** is an enterprise-grade, privacy-preserving cybersecurity framework that enables collaborative threat detection across competitive or regulated organizations without centralizing raw telemetry, private vocabularies, or site baseline thresholds.

By combining **Transformer Sequence Autoencoders**, **Federated Averaging (FedAvg)**, **Deterministic Hash-Bucketing ($K=4096$)**, **Dual-Tier Threat Explanation (Local SLM + ATT&CK Engine)**, and **Local SOAR Playbook Inversion**, FedSec-AI detects, classifies, explains, and remediates multi-stage cyber intrusions in real time on commodity edge hardware.

---

## 📌 System Architecture

```text
 ┌────────────────────────────────────────────────────────────────────────┐
 │                      CENTRAL PARAMETER SERVER (FedAvg)                 │
 │         Aggregates ONLY Abstract Numerical Weight Tensors (FP16)        │
 └─────────────▲──────────────────────────▲───────────────────────────────┘
               │ Local Weight Updates     │ Global Model Broadcast
 ══════════════╪══════════════════════════╪════════════════════════════════
 ORGANISATION BOUNDARY (Raw logs never leave client host)
 ┌─────────────┴──────────────────────────▼───────────────────────────────┐
 │ 1. Ingestion: 1-in/1-out Anonymization -> URL Decomp -> Drain3 Parser  │
 │ 2. Alignment: Deterministic Hash-Bucketing (K=4096) -> Windows (W=20)  │
 │ 3. Detection: 4-Layer Bottleneck Transformer Autoencoder (L_win > Thresh)│
 │ 4. Triage: Federated Classifier Head + 70% Confidence Abstention Gate │
 │ 5. Explainability: Local SLM (LLaMA-3.2) / Instant ATT&CK Fallback     │
 │ 6. Containment: Disk Inversion -> Unmask Real IP -> Dry-Run Playbook   │
 └────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Key Technical Innovations

1. **Deterministic Cross-Site Hash-Bucketing ($K=4096$):**
   * Eliminates the template ID permutation dilemma across independent Drain3 parsers without inter-client vocabulary sharing or central dictionary servers.
   * Format-aware decomposition (RFC 3164 syslog header stripping and Apache URL token splitting) boosts cross-site template overlap to **90.9%–100.0%**.

2. **Privacy-Preserving Bottleneck Sequence Autoencoder:**
   * A 4-layer Transformer Autoencoder ($d_{\text{model}}=64$, $32$-d bottleneck) trained on normal sequence transitions.
   * Achieves **0.9984 global AUROC** and **98.6% recall** on AIT-LDS multi-testbed access logs, retaining **0.9969 AUROC** under extreme 95% training data scarcity.
   * Proved **1.0000 zero-shot AUROC** on completely unseen organizational testbeds (`spiral`).

3. **Autonomous Triage with 70% Abstention Gate:**
   * 2-layer MLP classifier operating over frozen bottleneck representations with inverse-frequency weighting.
   * Evaluated via 4-fold **Leave-One-Testbed-Out (LOTO)** cross-validation on unseen environments:
     * **96.4% Autonomous Coverage**
     * **96.3% Confident Accuracy**
     * **3.6% Safe Abstention Rate** (defers ambiguous alerts to human SOC review rather than hallucinating).

4. **Dual-Tier Threat Explanation (Air-Gapped & Resilient):**
   * **Tier 1:** Local Small Language Model (LLaMA-3.2 3B via Ollama) generating 2-sentence analyst hypotheses and triage recommendations ($\approx 31\text{ ms}$).
   * **Tier 2:** Deterministic ATT&CK Fallback Engine providing instantaneous ($<1\text{ ms}$), zero-hallucination regex mapping when offline or air-gapped.

5. **Local SOAR Inversion & Non-Destructive Playbooks:**
   * Inverts flagged window offsets directly against local raw disk logs to de-anonymize the true attacker IP address.
   * Generates actionable, dry-run network containment commands (`iptables`, `ufw`) and account quarantine scripts without transmitting PII.

6. **Hardware & Communication Efficiency:**
   * Weight tying and FP16 quantization cut communication overhead by **68.7%** ($25.1\text{ MB}$ per client over 15 federated rounds).
   * Micro-batched CPU inference scales up to **53,616 logs/second** at $<35\text{ W}$ power consumption.

---

## 📊 Empirical Results Summary

| Metric / Experiment | Baseline Local | Centralized (Privacy Leak) | FedSec-AI (Ours) |
| :--- | :---: | :---: | :---: |
| **Global Access AUROC** | 0.9972 | 0.9985 | **0.9984** |
| **Attack Detection Recall** | 96.8% | 98.7% | **98.6%** |
| **Raw Telemetry Shared** | 0 MB | 100% (All Logs) | **0 MB (Strictly Private)** |
| **Zero-Shot Cold Start AUROC (`spiral`)** | 0.8120 | N/A | **1.0000** |
| **95% Data Scarcity AUROC** | 0.9124 | 0.9971 | **0.9969** |
| **LOTO Unseen Site Accuracy (70% Gate)** | 84.1% | N/A | **96.3%** |
| **Single-Window Latency (CPU)** | — | — | **0.37 ms** |
| **Peak Throughput (Micro-batch $B=128$)** | — | — | **53,616 logs/s** |

---

## 📁 Repository Structure

```text
├── src/
│   ├── models/
│   │   └── autoencoder.py         # 4-layer Bottleneck Transformer Autoencoder
│   ├── ingestion/
│   │   ├── anonymizer.py          # 1-in / 1-out Regex-based PII Masking
│   │   ├── preprocessor.py        # Drain3 Parser, RFC 3164 Strip & Tokenizer
│   │   └── prepare_data.py        # Single-stream Ingestion & Windowing Worker
│   ├── explanation/
│   │   └── slm_explainer.py       # Dual-Tier XAI (Ollama LLaMA-3.2 + ATT&CK)
│   └── soar/
│       └── soar_engine.py         # Disk Inversion & Dry-Run Playbook Generator
├── fed_common.py                  # Single-process McMahan FedAvg Simulator
├── fed_autoencoder.py             # Federated Autoencoder Training & Scarcity Sweeps
├── fed_classifier.py              # Federated Triage Classifier & 4-Fold LOTO
├── fed_efficient_comm.py          # Weight Tying & FP16 Quantization Benchmarks
├── dp_fed_experiment.py           # Differential Privacy Gradient Noise Sweep
├── demo_replay.py                 # End-to-End SOC Triage, Explanation & Playbook Demo
├── bench_efficiency.py            # Latency Breakdown & Micro-batch Throughput Bench
├── check_overlap.py               # Cross-Site Template Divergence Analysis
├── prepare_all.py                 # Batch Ingestion Orchestrator for All Sites
├── sites.json                     # Testbed Path Registry (cup, spiral, insect, onion)
├── results/                       # Empirical JSON Metrics & Convergence Logs
├── requirements.txt               # Python Dependencies
└── README.md
```

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/ic7400/Federated-Framework-for-Cyber-Threat-Intelligence.git
cd Federated-Framework-for-Cyber-Threat-Intelligence
```

### 2. Environment Setup
```bash
conda create -n fedsec python=3.10 -y
conda activate fedsec
pip install -r requirements.txt
```

### 3. Optional: Install Ollama (For Tier-1 SLM Explanation)
If you wish to test Tier-1 real-time generative explanations:
```bash
# Install Ollama and pull LLaMA-3.2
ollama pull llama3.2:3b
ollama serve
```
*(If Ollama is not running, FedSec-AI automatically falls back to the instantaneous Tier-2 MITRE ATT&CK Knowledge Engine without crashing).*

---

## 💻 Running the Pipeline

### Step 1: Preprocess & Window Raw Logs
Extract Drain3 templates, bucket into $K=4096$ tokens, and form sliding windows ($W=20$):
```bash
python prepare_all.py
```

### Step 2: Run Federated Autoencoder Training
Train the collaborative Transformer Autoencoder across all sites using FedAvg:
```bash
python fed_autoencoder.py --source access --rounds 15 --vocab-size 4096
```

### Step 3: Run Triage Classifier & 4-Fold LOTO Validation
Train the triage classifier head over bottleneck representations and evaluate on unseen testbeds:
```bash
python fed_classifier.py --mode loto
```

### Step 4: Run End-to-End SOC Replay Demo
Simulate real-time streaming detection, explanation, and dry-run playbook synthesis:
```bash
python demo_replay.py --site cup --source access --samples 5
```

### Step 5: Benchmark Latency & Differential Privacy
```bash
# Hardware latency and micro-batch throughput:
python bench_efficiency.py

# Differential privacy noise sweep (sigma in [0.0, 0.10]):
python dp_fed_experiment.py
```

---

## 👥 Authors & Contributions

* **Nandini Verma** (21103042) — *Project Architect & ML Lead*  
  System architecture, LogAutoencoder in PyTorch, McMahan FedAvg simulator, weight tying & FP16 quantization.
* **Vanshika Aggarwal** (211030XX) — *Data Engineering Lead*  
  Format-aware preprocessing (RFC 3164 stripping, URL token decomposition), Drain3 template mining, collision analysis.
* **Kushal Makkar** (211030YY) — *Threat Intelligence & SOAR Lead*  
  Federated classifier head, 4-fold LOTO cross-validation, dual-tier XAI (Ollama SLM + ATT&CK engine), SOAR playbook inversion.

---

## 📜 Citation & License

This project is licensed under the [MIT License](LICENSE).

If you find this codebase or methodology helpful in your research, please cite:
```bibtex
@misc{verma2024fedsecai,
  author = {Verma, Nandini and Aggarwal, Vanshika and Makkar, Kushal},
  title = {FedSec-AI: Privacy-Preserving Federated Log Anomaly Detection, Triage, and Automated Incident Response},
  year = {2024},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/ic7400/Federated-Framework-for-Cyber-Threat-Intelligence}}
}
```
