"""从实战表现和牌谱一致率两个角度评价策略。

看最终顺位和放铳率时，用 benchmark.play_match 跑半庄，再用 metrics.summarize 汇总。
看策略能否选出牌谱中的实际弃牌时，用 compare 在相同局面上比较两种排序。
"""
