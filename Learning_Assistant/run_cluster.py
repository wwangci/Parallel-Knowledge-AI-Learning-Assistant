# run_clustering.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from Clustering_Agent.analyzer import analyze_all_users
from Common.llm import llm

if __name__ == "__main__":
    analyze_all_users(llm)
    print("聚类分析完成")