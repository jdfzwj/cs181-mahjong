"""从天凤凤凰卓牌谱提取可用于离线比较的弃牌样本。

用 houou.iter_games 逐场读取半庄，再将每场的 events 传给 tenhou.read_mjai。
只比较策略与牌谱的弃牌选择时，传入 labels=False 即可跳过对手暗手分析。
"""
