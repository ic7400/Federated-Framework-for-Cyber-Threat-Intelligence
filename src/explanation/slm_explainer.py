"""
slm_explainer.py — Small Language Model (SLM) Explanation Layer

Generates human-understandable threat hypotheses and MITRE ATT&CK mappings
for anomalous log windows triaged as 'Unknown' or 'Exploit / Webshell'.

Architecture:
1. Focuses strictly on the highest-reconstruction-loss rows identified by the autoencoder.
2. Performs local retrieval over a structured MITRE ATT&CK knowledge base.
3. Prompts a local SLM (e.g., Ollama running llama3.2/mistral/phi3 if active) or
   uses an internal expert reasoning engine when Ollama is offline.
"""
import json
import os
import re
import urllib.request
import urllib.error
from typing import Dict, List, Optional

# Structured MITRE ATT&CK knowledge base for local retrieval
MITRE_ATTACK_KB = {
    "T1595": {
        "name": "Active Scanning",
        "tactic": "Reconnaissance",
        "description": "Adversary executes automated scans probing web routes, files, or ports to discover vulnerabilities.",
        "indicators": [r"nikto", r"nmap", r"admin-serv", r"passwd", r"script.*alert", r"400", r"404"],
    },
    "T1110": {
        "name": "Brute Force",
        "tactic": "Credential Access",
        "description": "Adversary attempts systematic authentication guessing against login forms or authentication daemons.",
        "indicators": [r"hydra", r"login\.php", r"pam_unix.*authentication failure", r"failed.*password"],
    },
    "T1505.003": {
        "name": "Server Software Component: Web Shell",
        "tactic": "Persistence / Execution",
        "description": "Adversary uploads or accesses a backdoor script (e.g. evil.php) on a public web server for persistence or arbitrary command execution.",
        "indicators": [r"evil\.php", r"\.php\?cmd=", r"netcat", r"eval\(", r"python-requests"],
    },
    "T1190": {
        "name": "Exploit Public-Facing Application",
        "tactic": "Initial Access",
        "description": "Adversary exploits software flaws (e.g. Horde Webmail CVE-2019-9858 or Exim CVE-2019-10149) to bypass authentication or execute arbitrary code.",
        "indicators": [r"turba/add\.php", r"horde.*imple", r"POST.*login\.php.*302"],
    },
    "T1059": {
        "name": "Command and Scripting Interpreter",
        "tactic": "Execution",
        "description": "Adversary uses scripts (Python, Bash, Curl) to automate requests or launch interactive shells.",
        "indicators": [r"python-requests", r"curl/", r"/bin/bash", r"netcat"],
    },
}


def match_mitre_techniques(log_lines: List[str]) -> List[dict]:
    """Retrieve matching MITRE techniques based on regex indicators in log lines."""
    matched = []
    combined_text = "\n".join(log_lines)
    for tech_id, meta in MITRE_ATTACK_KB.items():
        hit_count = 0
        matching_snippets = []
        for ind in meta["indicators"]:
            matches = re.findall(ind, combined_text, re.IGNORECASE)
            if matches:
                hit_count += len(matches)
                matching_snippets.append(ind)
        if hit_count > 0:
            matched.append({
                "technique_id": tech_id,
                "name": meta["name"],
                "tactic": meta["tactic"],
                "score": hit_count,
                "description": meta["description"],
                "evidence_patterns": matching_snippets,
            })
    matched.sort(key=lambda m: -m["score"])
    return matched


_ollama_reachable = None

def query_ollama(prompt: str, model: str = "llama3.2", host: str = "http://localhost:11434") -> Optional[str]:
    """Attempt query to local Ollama daemon if running."""
    global _ollama_reachable
    if _ollama_reachable is False:
        return None
    url = f"{host}/api/generate"
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1.5) as response:
            res = json.loads(response.read().decode("utf-8"))
            _ollama_reachable = True
            return res.get("response", "").strip()
    except Exception:
        _ollama_reachable = False
        return None


class SLMExplainer:
    def __init__(self, ollama_model: str = "llama3.2", ollama_host: str = "http://localhost:11434"):
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host

    def explain_window(
        self,
        site: str,
        source: str,
        window: dict,
        raw_lines: List[str],
        top_loss_indices: Optional[List[int]] = None,
        classifier_pred: str = "Unknown",
    ) -> dict:
        """
        Generate structured explanation for an anomalous window.
        top_loss_indices: row offsets (0..19) pinpointed by the autoencoder as most surprising.
        """
        if top_loss_indices is None:
            top_loss_indices = window.get("confirmed_positions", list(range(min(5, len(raw_lines)))))
        
        suspect_lines = [raw_lines[i].strip() for i in top_loss_indices if i < len(raw_lines)]
        mitre_matches = match_mitre_techniques(suspect_lines or raw_lines)

        primary_technique = mitre_matches[0] if mitre_matches else {
            "technique_id": "T1000",
            "name": "Uncategorized Anomaly",
            "tactic": "Unknown",
            "description": "Statistical deviation in log template sequence without clear automated attack signature.",
            "evidence_patterns": [],
        }

        # Format prompt
        prompt = (
            f"You are a Tier-3 SOC analyst. Analyze this security anomaly:\n"
            f"Organization: {site}\nLog Source: {source}\n"
            f"Triage Category: {classifier_pred}\n"
            f"Suspect Log Lines:\n" + "\n".join(suspect_lines[:5]) + "\n\n"
            f"Matched MITRE Technique: {primary_technique['technique_id']} - {primary_technique['name']} "
            f"({primary_technique['tactic']})\n"
            f"Provide a concise 2-sentence threat hypothesis and immediate triage guidance."
        )

        # Query local Ollama if active; fallback to rule-based reasoning engine
        ollama_response = query_ollama(prompt, model=self.ollama_model, host=self.ollama_host)
        
        if ollama_response:
            hypothesis = ollama_response
            backend = f"Ollama ({self.ollama_model})"
        else:
            # Deterministic, expert-rule reasoning fallback
            hypothesis = (
                f"The window exhibits anomalous behavioral patterns consistent with {primary_technique['name']} "
                f"({primary_technique['technique_id']}). Suspect events highlight interactions involving "
                f"{', '.join(primary_technique.get('evidence_patterns', ['unusual sequence tokens']))}."
            )
            backend = "Local Knowledge Engine (Offline Mode)"

        return {
            "site": site,
            "source": source,
            "triage_category": classifier_pred,
            "threat_hypothesis": hypothesis,
            "mitre_technique": primary_technique["technique_id"],
            "mitre_technique_name": primary_technique["name"],
            "mitre_tactic": primary_technique["tactic"],
            "all_matched_techniques": [m["technique_id"] for m in mitre_matches[:3]],
            "suspect_log_lines": suspect_lines,
            "engine": backend,
        }
