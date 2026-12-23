#!/bin/bash
# wait.sh <variant>: until its run ended; prints the result rows
f=/c/dev/morpheus/output/bench/h3tune/$1/log.txt
for i in $(seq 1 115); do grep -q "ROW\|Traceback\|capture done" $f 2>/dev/null && break; sleep 5; done
grep -h "^@@\|ROW\|Traceback\|Error\|condcache step" $f | cut -c1-${2:-430}
