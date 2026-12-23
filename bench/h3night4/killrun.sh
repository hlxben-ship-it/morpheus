# killrun.sh <variant>: stop only that bench run (by pid)
for p in $(pgrep -f "variants/$1.json"); do case "$(ps -o comm= -p $p)" in python*|timeout) kill $p; echo killed $p;; esac; done; cat /root/bench_queue.txt; tail -2 /root/bench_queue.log 2>/dev/null
