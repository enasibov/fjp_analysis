#!/bin/sh
while true; do
  ps -eo pid,rss,args | grep 'bench.py run' | grep -v grep | while read pid rss rest; do
    if [ "$rss" -gt 10500000 ]; then kill -9 $pid; echo "killed $pid $rss $(date)" >> results/watchdog.log; fi
  done
  sleep 1
done
