"""
test_phase4.py — Test SLM Explainer and SOAR Engine on real attack windows.
"""
import json
import sys
import os

from src.explanation.slm_explainer import SLMExplainer
from src.soar.soar_engine import SOAREngine

def main():
    print("=== Testing Phase 4: SLM Explainer + SOAR Response Engine ===")
    
    # 1. Initialize Explainer and SOAR Engine
    explainer = SLMExplainer()
    soar = SOAREngine(sites_config_path="sites.json")
    
    # 2. Load cup_access_windows.json
    windows_path = "data/artifacts/cup_access_windows.json"
    if not os.path.exists(windows_path):
        print(f"File not found: {windows_path}")
        return
        
    windows = json.load(open(windows_path))
    attack_windows = [w for w in windows if w.get("confirmed_types")]
    print(f"Total windows: {len(windows)}, Confirmed attack windows: {len(attack_windows)}")
    
    # Group attack windows by primary type
    by_type = {}
    for w in attack_windows:
        atype = w["confirmed_types"][0]
        if atype not in by_type:
            by_type[atype] = w
            
    print(f"Attack types found in cup access: {list(by_type.keys())}\n")
    
    # Test on each distinct attack type
    for atype, win in by_type.items():
        print(f"--- Testing Attack Type: [{atype}] (lines {win['start']} - {win['end']}) ---")
        
        # Invert to raw lines
        raw_lines = soar.get_raw_lines("cup", "access", win["start"], win["end"])
        print(f"Retrieved {len(raw_lines)} raw log lines.")
        if raw_lines:
            print(f"Sample raw line: {raw_lines[0][:100]}...")
            
        # Map triage class
        triage_class = "Exploit / Webshell" if atype in ("upload", "mail-curl") else (
            "Credential Attack" if atype == "hydra" else "Reconnaissance"
        )
        
        # Generate SLM Explanation
        explanation = explainer.explain_window(
            site="cup",
            source="access",
            window=win,
            raw_lines=raw_lines,
            top_loss_indices=win.get("confirmed_positions"),
            classifier_pred=triage_class,
        )
        
        # Generate Incident Report & Dry-Run Playbook
        incident = soar.create_incident_report(
            incident_id=f"INC-CUP-{win['start']}",
            site="cup",
            source="access",
            window=win,
            triage_class=triage_class,
            anomaly_score=4.8210,
            threshold=1.2340,
            explanation=explanation,
        )
        
        # Format Markdown Brief
        brief = soar.format_markdown_brief(incident)
        print("\n" + brief + "\n" + "=" * 70 + "\n")

if __name__ == "__main__":
    main()
