for p in $(pgrep -f "h3tune/wq.sh loop"); do kill $p; done; sleep 1; pgrep -af "wq.sh|run.py|warm_worker" || echo "nothing of mine running"
