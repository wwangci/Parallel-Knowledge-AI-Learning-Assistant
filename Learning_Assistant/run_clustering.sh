#!/bin/bash
export HTTP_PROXY=http://172.29.16.1:7897
export HTTPS_PROXY=http://172.29.16.1:7897
cd /mnt/d/Parallel_Knowledge_AI_Learning_Assistant/Parallel_Knowledge_AI_Learning_Assistant/Learning_Assistant
/usr/bin/python3 run_cluster.py >> /tmp/clustering.log 2>&1
