"""Task 2 40-dimensional SGF behavioral features, shared by clean runners."""
from __future__ import annotations
import os
import re
import numpy as np

def parse_moves_from_sgf(sgf_content: str):
    moves = []
    pattern = re.compile(r';([BW])\[([a-t]{0,2})\]')
    for m in pattern.finditer(sgf_content):
        color = m.group(1)
        coord = m.group(2)
        if len(coord) == 2:
            col = ord(coord[0]) - ord('a')
            row = ord(coord[1]) - ord('a')
            if 0 <= col < 19 and 0 <= row < 19:
                moves.append((color, col, row))
    return moves

def extract_40dim_task2(games: list) -> np.ndarray:
    """
    40 維圍棋行為特徵（Task 2 版本）
    包含執黑、執白各側特徵以及整體對局節奏特徵
    """
    feat = np.zeros(40, dtype=np.float32)
    game_feats = []

    for game in games:
        sgf_content = game.get('sgf_content', '')
        moves_all = parse_moves_from_sgf(sgf_content)

        black = [(c, r) for color, c, r in moves_all if color == 'B']
        white = [(c, r) for color, c, r in moves_all if color == 'W']
        all_cr = [(c, r) for _, c, r in moves_all]

        if len(all_cr) < 10:
            continue

        total = len(all_cr)
        nb = len(black)
        nw = len(white)
        b_cols = np.array([c for c, r in black], dtype=float) if black else np.array([9.0])
        b_rows = np.array([r for c, r in black], dtype=float) if black else np.array([9.0])

        gf = np.zeros(40, dtype=np.float32)

        # 0-4: 黑棋開局特徵
        early_b = black[:min(20, nb)]
        if early_b:
            corner = sum(1 for c, r in early_b if c <= 1 or c >= 17 or r <= 1 or r >= 17) / len(early_b)
            gf[0] = corner
            star_pts = {(3,3),(3,15),(15,3),(15,15)}
            gf[1] = sum(1 for c, r in early_b if (c,r) in star_pts) / len(early_b)
            gf[2] = sum(1 for c, r in early_b if c == 9 and r == 9) / len(early_b)
            if early_b:
                c0, r0 = early_b[0]
                gf[3] = (abs(c0-9) + abs(r0-9)) / 18.0
            gf[4] = np.mean([min(c, r, 18-c, 18-r) for c, r in early_b[:10]]) / 9.0 if early_b else 0

        # 5-9: 黑棋全局分布
        gf[5] = np.mean(b_cols) / 18.0
        gf[6] = np.std(b_cols) / 18.0 if nb > 1 else 0
        gf[7] = np.mean(b_rows) / 18.0
        gf[8] = np.std(b_rows) / 18.0 if nb > 1 else 0
        gf[9] = sum(1 for c, r in black if 6 <= c <= 12 and 6 <= r <= 12) / nb if nb else 0

        # 10-14: 黑棋邊緣 + 象限
        gf[10] = sum(1 for c, r in black if c <= 1 or c >= 17 or r <= 1 or r >= 17) / nb if nb else 0
        gf[11] = sum(1 for c, r in black if c < 9 and r < 9) / nb if nb else 0
        gf[12] = sum(1 for c, r in black if c >= 9 and r < 9) / nb if nb else 0
        gf[13] = sum(1 for c, r in black if c < 9 and r >= 9) / nb if nb else 0
        gf[14] = sum(1 for c, r in black if c >= 9 and r >= 9) / nb if nb else 0

        # 15-19: 攻防節奏（全盤）
        if total > 1:
            all_c = [c for c, r in all_cr]
            all_r = [r for c, r in all_cr]
            jumps = [abs(all_c[i]-all_c[i-1]) + abs(all_r[i]-all_r[i-1]) for i in range(1, total)]
            gf[15] = np.mean(jumps) / 18.0
            gf[16] = np.std(jumps) / 18.0 if len(jumps) > 1 else 0
            gf[17] = sum(1 for j in jumps if j > 10) / len(jumps)
            gf[18] = sum(1 for j in jumps if j < 3) / len(jumps)
            # 後半 vs 前半節奏
            mid = len(jumps) // 2
            gf[19] = np.mean(jumps[mid:]) / (np.mean(jumps[:mid]) + 1e-6) - 1.0
            gf[19] = float(np.clip(gf[19], -2, 2))
        else:
            gf[15:20] = 0

        # 20-24: 黑棋跳躍自身
        if nb > 1:
            my_jumps = [abs(b_cols[i]-b_cols[i-1]) + abs(b_rows[i]-b_rows[i-1]) for i in range(1, nb)]
            gf[20] = np.mean(my_jumps) / 18.0
            gf[21] = np.std(my_jumps) / 18.0 if len(my_jumps) > 1 else 0
            gf[22] = sum(1 for j in my_jumps if j > 10) / len(my_jumps)
            gf[23] = sum(1 for j in my_jumps if j < 3) / len(my_jumps)
            gf[24] = nb / max(total, 1)
        else:
            gf[20:25] = 0

        # 25-29: 白棋特徵
        if white:
            w_cols = np.array([c for c, r in white], dtype=float)
            w_rows = np.array([r for c, r in white], dtype=float)
            gf[25] = np.mean(w_cols) / 18.0
            gf[26] = np.std(w_cols) / 18.0 if nw > 1 else 0
            gf[27] = np.mean([min(c, r, 18-c, 18-r) for c, r in white]) / 9.0
            gf[28] = sum(1 for c, r in white if 6 <= c <= 12 and 6 <= r <= 12) / nw
            gf[29] = nw / max(total, 1)
        else:
            gf[25:30] = 0

        # 30-34: 熵特徵
        def entropy_norm(arr, n_bins=19):
            hist, _ = np.histogram(arr, bins=n_bins, range=(0, 18))
            hist = hist / (hist.sum() + 1e-9)
            h = -np.sum(hist * np.log2(hist + 1e-9))
            return h / np.log2(n_bins)

        gf[30] = entropy_norm(b_cols)
        gf[31] = entropy_norm(b_rows)
        if white:
            w_cols_a = np.array([c for c, r in white], dtype=float)
            w_rows_a = np.array([r for c, r in white], dtype=float)
            gf[32] = entropy_norm(w_cols_a)
            gf[33] = entropy_norm(w_rows_a)
        else:
            gf[32] = gf[33] = 0

        # 34: 對局手數
        gf[34] = total / 361.0

        # 35-39: 黑棋獨特落點率、非對稱性
        unique_b = len(set(black))
        gf[35] = unique_b / nb if nb else 0
        if nb:
            left = sum(1 for c, r in black if c < 9) / nb
            right = sum(1 for c, r in black if c > 9) / nb
            gf[36] = abs(left - right)
            top = sum(1 for c, r in black if r < 9) / nb
            bot = sum(1 for c, r in black if r > 9) / nb
            gf[37] = abs(top - bot)
        else:
            gf[36] = gf[37] = 0

        # 38: 黑棋三三點率
        sansan = {(2,2),(2,16),(16,2),(16,16)}
        early_b2 = black[:min(20, nb)]
        gf[38] = sum(1 for c, r in early_b2 if (c,r) in sansan) / len(early_b2) if early_b2 else 0

        # 39: 整體平均邊距（黑棋）
        gf[39] = np.mean([min(c, r, 18-c, 18-r) for c, r in black]) / 9.0 if black else 0

        game_feats.append(gf)

    if not game_feats:
        return np.zeros(40, dtype=np.float32)

    return np.mean(game_feats, axis=0)
