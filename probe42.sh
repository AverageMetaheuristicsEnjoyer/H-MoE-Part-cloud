#!/bin/bash
D=/workspace-SR006.nfs3/dimativator/fineweb-validation-32768-20261125
ls -la "$D" 2>&1 | head -10
echo "== manifest"; head -c 2000 "$D/manifest.json" 2>&1; echo
echo "== size check"; python3 - <<'EOF'
import os, json
d='/workspace-SR006.nfs3/dimativator/fineweb-validation-32768-20261125'
p=os.path.join(d,'validation.uint16')
if os.path.exists(p):
    n=os.path.getsize(p)
    print('bytes', n, 'tokens', n//2, 'blocks1025', (n//2)/1025)
else:
    print('MISSING', p)
EOF
echo "== DONE"
