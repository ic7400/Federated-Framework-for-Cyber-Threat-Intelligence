"""
soar_engine.py — Security Orchestration, Automation, and Response (SOAR) Engine

Translates detected and classified log anomaly windows into actionable incident
response records and dry-run containment playbooks.

Key Capabilities:
1. Anonymization Inversion:
   Reads window start/end line offsets and queries the local raw log file to
   recover real entity indicators (Attacker IP, target user, affected endpoints).
   Raw IPs never cross the network during federation; de-anonymization is strictly local.
2. Dry-Run Playbook Generator:
   Emits containment commands for Linux firewalls (iptables/ufw), account lockout,
   and file quarantine.
3. Incident Reporting:
   Generates structured JSON incident summaries and Markdown SOC briefs.
"""
import json
import os
import re
from datetime import datetime
from typing import Dict, List, Optional


_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_USER_RE = re.compile(r"(?:user[=:\s]+<?([a-zA-Z0-9_\-\.]+)?>?|for\s+user\s+([a-zA-Z0-9_\-\.]+))", re.IGNORECASE)
_URI_RE = re.compile(r'"(?:GET|POST|HEAD|PUT|DELETE|OPTIONS)\s+([^\s\?]+)')


class SOAREngine:
    def __init__(self, sites_config_path: str = "sites.json"):
        if os.path.exists(sites_config_path):
            self.sites_cfg = json.load(open(sites_config_path))
        else:
            self.sites_cfg = {}

    def get_raw_lines(self, site: str, source: str, start: int, end: int) -> List[str]:
        """Fetch real raw log lines using window offsets."""
        path = self.sites_cfg.get(site, {}).get(source, {}).get("data")
        if not path or not os.path.exists(path):
            return []
        lines = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                if idx >= end:
                    break
                if idx >= start:
                    lines.append(line.strip())
        return lines

    def extract_entities(self, raw_lines: List[str]) -> Dict[str, List[str]]:
        """Extract unmasked IPs, accounts, and endpoints from raw lines."""
        ips = set()
        users = set()
        uris = set()

        for line in raw_lines:
            for ip in _IPV4_RE.findall(line):
                # Ignore localhost
                if not ip.startswith("127."):
                    ips.add(ip)
            for m in _USER_RE.findall(line):
                u = m[0] or m[1]
                if u and u.lower() not in ("root", "null", "none"):
                    users.add(u)
            for uri in _URI_RE.findall(line):
                uris.add(uri)

        return {
            "attacker_ips": sorted(ips),
            "target_users": sorted(users),
            "accessed_uris": sorted(uris),
        }

    def determine_severity(self, triage_class: str) -> str:
        triage_lower = triage_class.lower()
        if "exploit" in triage_lower or "webshell" in triage_lower:
            return "CRITICAL"
        if "credential" in triage_lower or "brute" in triage_lower:
            return "HIGH"
        if "recon" in triage_lower or "scan" in triage_lower:
            return "MEDIUM"
        if "unknown" in triage_lower:
            return "HIGH"
        return "LOW"

    def generate_playbook(self, entities: Dict[str, List[str]], severity: str, triage_class: str) -> List[str]:
        """Generate executable dry-run containment commands."""
        commands = []
        commands.append("# --- Phase 1: Network Containment ---")
        for ip in entities["attacker_ips"]:
            commands.append(f"iptables -A INPUT -s {ip} -j DROP")
            commands.append(f"ufw insert 1 deny from {ip} to any comment 'FedSec-AI Auto-Block'")

        if "credential" in triage_class.lower() or entities["target_users"]:
            commands.append("\n# --- Phase 2: Identity & Credential Quarantine ---")
            for user in entities["target_users"]:
                commands.append(f"passwd -l {user}   # Lock account password")
                commands.append(f"pkill -u {user}    # Terminate active sessions")

        if severity == "CRITICAL" or "exploit" in triage_class.lower():
            commands.append("\n# --- Phase 3: Web Server & Application Remediation ---")
            for uri in entities["accessed_uris"]:
                if uri.endswith(".php") and ("evil" in uri or "shell" in uri or "static" in uri):
                    commands.append(f"mkdir -p /var/quarantine")
                    commands.append(f"mv /var/www{uri} /var/quarantine/$(basename {uri}).isolated")
                    commands.append(f"chmod 000 /var/quarantine/$(basename {uri}).isolated")
            commands.append("systemctl restart apache2")

        return commands

    def create_incident_report(
        self,
        incident_id: str,
        site: str,
        source: str,
        window: dict,
        triage_class: str,
        anomaly_score: float,
        threshold: float,
        explanation: Optional[dict] = None,
    ) -> dict:
        """Create structured incident object with de-anonymized entities and containment playbooks."""
        start, end = window.get("start", 0), window.get("end", 0)
        raw_lines = self.get_raw_lines(site, source, start, end)
        entities = self.extract_entities(raw_lines)
        severity = self.determine_severity(triage_class)
        playbook = self.generate_playbook(entities, severity, triage_class)

        report = {
            "incident_id": incident_id,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "organization": site,
            "source": source,
            "window_range": {"start_line": start, "end_line": end},
            "anomaly_score": round(anomaly_score, 4),
            "threshold": round(threshold, 4),
            "triage_class": triage_class,
            "severity": severity,
            "entities": entities,
            "explanation": explanation or {},
            "dry_run_playbook": playbook,
            "status": "CONTAINMENT_RECOMMENDED",
        }
        return report

    def format_markdown_brief(self, report: dict) -> str:
        """Render a readable SOC incident brief."""
        ent = report["entities"]
        expl = report.get("explanation", {})
        md = [
            f"# [INCIDENT REPORT] {report['incident_id']} - {report['severity']}",
            f"**Organization**: `{report['organization']}` | **Source**: `{report['source']}` | **Time**: `{report['timestamp']}`",
            f"**Triage Class**: **{report['triage_class']}** | **Anomaly Score**: `{report['anomaly_score']}` (Threshold: `{report['threshold']}`)",
            "",
            "## 1. De-anonymized Entities (Local Inversion)",
            f"- **Attacker IP(s)**: `{', '.join(ent['attacker_ips']) or 'None detected'}`",
            f"- **Target Account(s)**: `{', '.join(ent['target_users']) or 'None targeted'}`",
            f"- **Target URI(s)**: `{', '.join(ent['accessed_uris'][:5]) or 'N/A'}`",
            "",
            "## 2. Threat Hypothesis & MITRE ATT&CK",
            f"- **Technique**: `{expl.get('mitre_technique', 'N/A')}` - **{expl.get('mitre_technique_name', 'N/A')}** ({expl.get('mitre_tactic', 'N/A')})",
            f"- **Summary**: {expl.get('threat_hypothesis', 'Statistical anomaly flagged by autoencoder.')}",
            "",
            "## 3. Recommended Containment Playbook (Dry-Run)",
            "```bash",
            "\n".join(report["dry_run_playbook"]),
            "```",
        ]
        return "\n".join(md)
