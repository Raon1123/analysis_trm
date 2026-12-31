#!/bin/sh
# cert.sh ckpt den T : export, then summarise the certificate search
S=/tmp/claude-0/s/769466023992/scratchpad; n=$(basename $1 | tr '.' '_'); python3 export.py $1 $2 $S/toy/$n.txt $3
timeout ${4:-100} python3 ../lean/mkcert.py $S/toy/$n.txt --top ${5:-0} --chain ${6:-3} > $S/toy/$n.rep 2>&1; grep -E '^(sim|--|hold|EXACT|NO|CERT|cert)|head|^[A-Za-z]' $S/toy/$n.rep | cut -c1-170 | head -${7:-24}
