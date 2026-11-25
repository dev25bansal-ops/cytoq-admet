import subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
def test_headline_claim_verifiable():
    r = subprocess.run([sys.executable, str(REPO/"05_leader_integration"/"verify_headline_claim.py")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL CHECKS PASSED" in r.stdout
