#!/bin/bash
# Run every test ROM under a directory tree and summarise.
# usage: tools/run_tests.sh DIR
DIR=${1:?usage: tools/run_tests.sh DIR}
MT=$(dirname "$0")/../build/mt
pass=0; fail=0
while IFS= read -r rom; do
    out=$(timeout 120 "$MT" test "$rom" 3600 2>&1)
    rc=$?
    name=${rom#$DIR/}
    if [ $rc -eq 0 ]; then
        pass=$((pass+1)); echo "PASS  $name"
    elif [ $rc -eq 2 ]; then
        # No $6000 protocol: show what the ROM printed on screen.
        txt=$(timeout 60 "$MT" text "$rom" 1200 2>&1 | tr '\n' '|' | cut -c1-150)
        case "$txt" in
            *PASSED*|*Passed*|*"\$01"*) pass=$((pass+1)); echo "PASS  $name   [$txt]";;
            *) fail=$((fail+1)); echo "????  $name   [$txt]";;
        esac
    else
        fail=$((fail+1)); echo "FAIL  $name   $(echo "$out" | tr '\n' '|' | cut -c1-160)"
    fi
done < <(find "$DIR" -name '*.nes' | sort)
echo "pass $pass, other $fail"
