#!/usr/bin/env bash
# Runs every verification script.  verify_r40.py, koszul_scan.py and koszul_exhaustive19.py use the Python standard library only.
# strassen49.py and check_numeric_r32.py need numpy, verify_r31_hp.py needs mpmath (each is skipped with a notice if missing).
# Logs go to verification/logs/.  Total about 2 minutes (the Koszul scans dominate).
set -u
cd "$(dirname "$0")/code"; mkdir -p ../logs
{ date -u +%FT%TZ; python3 --version; } | tee ../logs/environment.txt
rc=0
run() { n=$(echo "$*" | tr ' .' '__'); echo "== $*"; ( time python3 "$@" ) > "../logs/$n.log" 2>&1; e=$?; echo "   exit=$e"; [ $e -ne 0 ] && rc=1; }
have() { python3 -c "import $1" 2>/dev/null; }
run verify_r40.py                      # 1600 identities over Z for the rank-40 decomposition (exact)
run koszul_scan.py 9000                # multi-Koszul scan, ceiling > 16, side <= 9000: best bound 18
run koszul_exhaustive19.py             # ALL multi-Koszul candidates that could give bound 19: none (max rank/multiplier 17.5)
if have numpy; then
  run strassen49.py                    # Strassen x Strassen restricted to Sym4 x Sym4 equals T (49 terms)
  run check_numeric_r32.py             # residual of the floating-point 32-term solution (not a certificate)
else echo "== numpy not installed: skipping strassen49.py and check_numeric_r32.py"; fi
if have mpmath; then run verify_r31_hp.py   # 31-term decomposition, 100-digit residual < 1e-85 (numerical [N], not exact)
else echo "== mpmath not installed: skipping verify_r31_hp.py"; fi
echo "== scripts/sanity_check.py (floating point, not a certificate)"
( cd ../../scripts && python3 sanity_check.py ) > ../logs/sanity_check_py.log 2>&1; cat ../logs/sanity_check_py.log
[ $rc -eq 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECK FAILED"
exit $rc
