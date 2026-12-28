#!/usr/bin/env python3
"""MoranSwipe 离线英文滑行前缀树编译器 (MRTRIE01)。

特性：
1. 100% 复用现有 MRTRIE01 二进制格式（MoranBinaryTrie.kt 零新格式开销，~2.18 MB / 冷加载 ~18 ms）。
2. 数据源默认采用 Fcitx5 官方开源 `en_dict.fscd`（122,905 带词频英语词表），精选 Top 40,000
   高频词 + 无歧义缩略词映射 + 现代科技/开发者高频词；文件头 6 参数偏置严格置零，运行时自动继承
   主魔然树或端侧三桶自学习偏移场，零重训即可配合现役 ONNX 模型直接启用中英双语离线滑行。
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import re
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
M3_DIR = ROOT_DIR / "m3"
if str(M3_DIR) not in sys.path:
    sys.path.insert(0, str(M3_DIR))

from build_trie_v3 import BinaryMoranTrieDecoder, _CodeRecord, compile_binary_trie

# 两字母纯正英语核心高频词（保留原始高词频）
VALID_2LETTER_CORE = {
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi",
    "if", "in", "is", "it", "me", "my", "no", "of", "oh", "ok",
    "on", "or", "so", "to", "up", "us", "we", "ya", "yo",
}

# 两字母实用缩写（限低词频，绝不抢占 see/the/are 等常见三字母单词）
VALID_2LETTER_ABBREV = {
    "ad", "ah", "ai", "cd", "cv", "dj", "dr", "eh", "ex", "ha",
    "id", "ip", "iq", "mr", "ms", "os", "pc", "pm", "pr", "qa",
    "qr", "tv", "ui", "uk", "vs",
}

# 明确混入 fscd 多语语料中的法/德/西/荷高频外语词与分词残片（严格避开英语真词如 die/war/hat/son/ton/met/den/par/con/sin/van/dan）
NON_ENGLISH_NOISE = {
    "notre", "votre", "nous", "vous", "dans", "avec", "pour", "mais", "cette", "sont",
    "tout", "tous", "bien", "fait", "aussi", "comme", "tres", "chez", "sous", "entre",
    "sans", "apres", "avant", "encore", "alors", "donc", "depuis", "pendant", "toujours",
    "jamais", "beaucoup", "rien", "autre", "autres", "meme", "quelque", "quelques",
    "plusieurs", "chaque", "aucun", "aucune", "leurs", "leur", "celles", "celui", "ceux",
    "lequel", "laquelle", "nos", "vos", "des", "les", "une", "aux", "qui", "ils", "elles",
    "ces", "ses", "mes", "tes", "mon", "est", "pas", "sur", "que", "del", "las", "los",
    "por", "para", "pero", "ser", "cuando", "donde", "porque", "como", "este", "esta", "estos",
    "estas", "esto", "ese", "esa", "esos", "esas", "eso", "aquel", "todo", "toda", "todos",
    "todas", "muy", "tambien", "sobre", "hasta", "desde", "quien", "cual", "cuales",
    "habia", "tiene", "tienen", "puede", "pueden", "hacer", "hace", "dicho", "sido",
    "estan", "estaba", "der", "das", "und", "von", "mit", "ist", "ein", "eine", "einem",
    "einen", "einer", "eines", "ich", "nicht", "sich", "auf", "fur", "dem", "als", "auch",
    "noch", "nach", "wie", "oder", "aber", "aus", "bei", "nur", "bis", "zum", "zur", "wir",
    "sie", "ihr", "mir", "dir", "uns", "euch", "sind", "sein", "wird", "kann", "muss",
    "soll", "habe", "haben", "hatte", "waren", "werden", "wurde", "dieser", "diese",
    "dieses", "welche", "welcher", "welches", "durch", "gegen", "ohne", "unter", "uber",
    "zwischen", "wieder", "immer", "schon", "sehr", "mehr", "hier", "dort", "dann", "denn",
    "weil", "wenn", "dass", "het", "een", "voor", "dat", "ook", "maar", "niet", "wel",
    "nog", "zou", "bij", "uit", "aan", "wat", "hoe", "waar", "naar", "gon", "wan",
}

# 英语不规则变形及高频常用专名（防词干表漏掉）
IRREGULAR_AND_PROPER_ALLOW = {
    "heard", "goes", "does", "did", "was", "were", "been", "done", "gone", "saw", "seen",
    "came", "took", "taken", "gave", "given", "knew", "known", "thought", "brought", "bought",
    "caught", "taught", "fought", "sought", "found", "built", "sent", "spent", "kept", "slept",
    "felt", "left", "held", "told", "sold", "paid", "said", "laid", "made", "had", "got",
    "gotten", "ran", "won", "began", "begun", "drank", "drunk", "sang", "sung", "swam", "swum",
    "wrote", "written", "spoke", "spoken", "broke", "broken", "chose", "chosen", "drove",
    "driven", "rode", "ridden", "rose", "risen", "woke", "woken", "ate", "eaten", "fell",
    "fallen", "flew", "flown", "grew", "grown", "threw", "thrown", "blew", "blown", "drew",
    "drawn", "wore", "worn", "tore", "torn", "bore", "born", "swore", "sworn", "stole",
    "stolen", "froze", "frozen", "shook", "shaken", "forgave", "forgiven", "forgot",
    "forgotten", "hid", "hidden", "bit", "bitten", "beat", "beaten", "led", "fed", "met",
    "sat", "stood", "understood", "meant", "dealt", "dreamt", "learnt", "burnt", "spelt",
    "lent", "bent", "swept", "wept", "crept", "leapt", "knelt", "anymore", "anyway",
    "everyday", "everyone", "everything", "everywhere", "someone", "something", "somewhere",
    "anyone", "anything", "anywhere", "nobody", "nothing", "nowhere", "yourself", "myself",
    "himself", "herself", "itself", "ourselves", "themselves", "cannot", "gonna", "wanna",
    "gotta", "kinda", "sorta", "yeah", "yep", "nope", "hey", "wow", "hmm", "oops",
    "york", "london", "paris", "tokyo", "beijing", "shanghai", "china", "japan", "korea",
    "america", "american", "english", "chinese", "europe", "asia", "africa", "california",
    "texas", "florida", "ohio", "francisco", "chicago", "boston", "seattle", "washington",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "oct", "nov", "dec", "inc", "ltd", "corp", "llc", "dept", "govt", "univ",
    "john", "james", "robert", "michael", "william", "david", "richard", "charles", "joseph",
    "thomas", "chris", "daniel", "paul", "mark", "donald", "george", "kenneth", "steve",
    "steven", "edward", "brian", "ronald", "anthony", "kevin", "jason", "jeff", "ryan",
    "alex", "eric", "adam", "jack", "jim", "joe", "tom", "bob", "ben", "sam", "tim", "dan",
    "dave", "mike", "nick", "max", "leo", "mary", "patricia", "linda", "barbara", "elizabeth",
    "jennifer", "maria", "susan", "margaret", "dorothy", "lisa", "nancy", "karen", "betty",
    "helen", "sandra", "donna", "carol", "ruth", "sharon", "michelle", "laura", "sarah",
    "anna", "ann", "emily", "emma", "olivia", "alice", "amy", "jane", "kate", "lucy", "lily",
    "clinton", "obama", "trump", "biden", "wilson", "reagan", "lincoln", "smith", "johnson",
    "williams", "brown", "jones", "miller", "davis", "taylor", "clark", "lewis", "walker",
}

# 无歧义常用缩略词：纯字母码 -> 自然带撇号展示（严禁覆盖 its/were/well/hell/ill/id/wed/shell 等高频原生词）
SAFE_CONTRACTIONS: Dict[str, str] = {
    "dont": "don't",
    "cant": "can't",
    "wont": "won't",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "werent": "weren't",
    "havent": "haven't",
    "hasnt": "hasn't",
    "hadnt": "hadn't",
    "wouldnt": "wouldn't",
    "couldnt": "couldn't",
    "shouldnt": "shouldn't",
    "youre": "you're",
    "theyre": "they're",
    "thats": "that's",
    "whats": "what's",
    "heres": "here's",
    "theres": "there's",
    "whos": "who's",
    "wheres": "where's",
    "lets": "let's",
    "im": "I'm",
    "ive": "I've",
    "youve": "you've",
    "weve": "we've",
    "theyve": "they've",
    "youll": "you'll",
    "theyll": "they'll",
    "youd": "you'd",
    "theyd": "they'd",
    "hes": "he's",
    "shes": "she's",
}

# 现代科技、开发者与日常网聊高频词补充（按名次插补到 Top 40k 中确保易出）
MODERN_TECH_WORDS: Dict[str, Tuple[int, str]] = {
    "github": (32000, "GitHub"),
    "gitlab": (24000, "GitLab"),
    "google": (58000, "Google"),
    "openai": (30000, "OpenAI"),
    "chatgpt": (36000, "ChatGPT"),
    "gemini": (36000, "Gemini"),
    "claude": (42000, "Claude"),
    "deepseek": (28000, "DeepSeek"),
    "android": (52000, "Android"),
    "iphone": (50000, "iPhone"),
    "ipad": (40000, "iPad"),
    "macos": (32000, "macOS"),
    "windows": (54000, "Windows"),
    "linux": (46000, "Linux"),
    "ubuntu": (36000, "Ubuntu"),
    "python": (48000, "Python"),
    "kotlin": (32000, "Kotlin"),
    "java": (45000, "Java"),
    "rust": (40000, "Rust"),
    "golang": (26000, "Golang"),
    "docker": (36000, "Docker"),
    "gradle": (28000, "Gradle"),
    "cmake": (24000, "CMake"),
    "onnx": (28000, "ONNX"),
    "pytorch": (30000, "PyTorch"),
    "rime": (30000, "Rime"),
    "fcitx": (28000, "Fcitx"),
    "moran": (30000, "Moran"),
    "vscode": (32000, "VSCode"),
    "wifi": (48000, "WiFi"),
    "bluetooth": (42000, "Bluetooth"),
    "emoji": (38000, "emoji"),
    "anime": (44000, "anime"),
    "manga": (38000, "manga"),
    "wechat": (40000, "WeChat"),
    "bilibili": (36000, "Bilibili"),
    "youtube": (50000, "YouTube"),
    "twitter": (46000, "Twitter"),
    "reddit": (42000, "Reddit"),
    "discord": (44000, "Discord"),
    "telegram": (42000, "Telegram"),
    "spotify": (38000, "Spotify"),
    "netflix": (42000, "Netflix"),
    "steam": (44000, "Steam"),
    "app": (56000, "app"),
    "apps": (48000, "apps"),
    "api": (48000, "API"),
    "sdk": (36000, "SDK"),
    "cli": (34000, "CLI"),
    "gui": (30000, "GUI"),
    "ssh": (38000, "SSH"),
    "vpn": (44000, "VPN"),
    "url": (46000, "URL"),
    "http": (44000, "HTTP"),
    "https": (44000, "HTTPS"),
    "html": (42000, "HTML"),
    "css": (40000, "CSS"),
    "json": (42000, "JSON"),
    "yaml": (34000, "YAML"),
    "toml": (26000, "TOML"),
    "sql": (38000, "SQL"),
    "gpu": (44000, "GPU"),
    "cpu": (46000, "CPU"),
    "ram": (40000, "RAM"),
    "ssd": (38000, "SSD"),
    "apk": (38000, "APK"),
    "adb": (34000, "ADB"),
    "git": (48000, "git"),
    "vim": (36000, "vim"),
    "pdf": (46000, "PDF"),
    "png": (40000, "PNG"),
    "jpg": (40000, "JPG"),
    "gif": (42000, "GIF"),
    "zip": (42000, "zip"),
    "ok": (63000, "ok"),
    "okay": (60000, "okay"),
    "lol": (54000, "lol"),
    "lmao": (46000, "lmao"),
    "btw": (46000, "btw"),
    "imo": (40000, "imo"),
    "asap": (44000, "asap"),
    "fyi": (40000, "fyi"),
    "faq": (38000, "FAQ"),
    "diy": (38000, "DIY"),
    "tldr": (34000, "tldr"),
    "swipe": (46000, "swipe"),
    "gboard": (34000, "Gboard"),
    "proxy": (40000, "proxy"),
    "colab": (34000, "Colab"),
    "prompt": (46000, "prompt"),
    "token": (44000, "token"),
    "model": (56000, "model"),
    "debug": (42000, "debug"),
    "commit": (46000, "commit"),
    "release": (52000, "release"),
    "config": (42000, "config"),
    "server": (52000, "server"),
    "client": (50000, "client"),
    "xiaomi": (36000, "Xiaomi"),
    "redmi": (32000, "Redmi"),
    "huawei": (36000, "Huawei"),
    "apple": (54000, "Apple"),
    "nvidia": (38000, "NVIDIA"),
    "intel": (40000, "Intel"),
    "amd": (36000, "AMD"),
    "cuda": (34000, "CUDA"),
    "lora": (32000, "LoRA"),
    "comfyui": (28000, "ComfyUI"),
    "cin": (30000, "cin"),
    "cout": (28000, "cout"),
    "printf": (30000, "printf"),
    "scanf": (26000, "scanf"),
    "struct": (36000, "struct"),
    "const": (36000, "const"),
    "async": (36000, "async"),
    "await": (38000, "await"),
    "regex": (34000, "regex"),
    "vector": (40000, "vector"),
    "shader": (32000, "shader"),
}


def load_moran_english_stems(path: Optional[pathlib.Path]) -> Optional[set]:
    if path is None or not path.exists():
        return None
    stems = set()
    started = False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip() == "...":
            started = True
            continue
        if not started or not line or line.startswith("#"):
            continue
        w = line.split("\t")[0].strip()
        if w.isascii() and w.isalpha():
            stems.add(w.lower())
    return stems if len(stems) >= 10000 else None


def is_valid_english_morph(w: str, stems: set) -> bool:
    """结合词干词典与标准英语屈折/派生规则验证纯正英文单词，拦截非英语污染词。"""
    if w in stems or w in IRREGULAR_AND_PROPER_ALLOW or w in SAFE_CONTRACTIONS or w in MODERN_TECH_WORDS:
        return True
    n = len(w)
    if n < 3:
        return False
    # 常见前后缀剥离
    for pref in ("un", "re", "pre", "non", "dis", "mis", "over", "under", "out", "sub", "inter", "super", "anti", "auto", "multi", "micro", "macro", "co"):
        if w.startswith(pref) and len(w) - len(pref) >= 4:
            sub = w[len(pref):]
            if sub in stems:
                return True
    if w.endswith("s") and w[:-1] in stems:
        return True
    if w.endswith("es") and (w[:-2] in stems or w[:-1] in stems):
        return True
    if w.endswith("ies") and n > 4 and (w[:-3] + "y") in stems:
        return True
    if w.endswith("ves") and n > 4 and ((w[:-3] + "f") in stems or (w[:-3] + "fe") in stems):
        return True
    if w.endswith("ed") and (w[:-2] in stems or w[:-1] in stems):
        return True
    if w.endswith("ied") and n > 4 and (w[:-3] + "y") in stems:
        return True
    if w.endswith("ed") and n > 4 and w[-3] == w[-4] and w[:-3] in stems:
        return True
    if w.endswith("ing") and n > 4:
        b = w[:-3]
        if (
            b in stems
            or (b + "e") in stems
            or (len(b) >= 2 and b[-1] == b[-2] and b[:-1] in stems)
            or (b.endswith("y") and (b[:-1] + "ie") in stems)
        ):
            return True
    if w.endswith("er") and n > 4:
        b = w[:-2]
        if (
            b in stems
            or (b + "e") in stems
            or (b.endswith("i") and (b[:-1] + "y") in stems)
            or (len(b) >= 2 and b[-1] == b[-2] and b[:-1] in stems)
        ):
            return True
    if w.endswith("ers") and n > 5:
        b = w[:-3]
        if b in stems or (b + "e") in stems or (len(b) >= 2 and b[-1] == b[-2] and b[:-1] in stems):
            return True
    if w.endswith("est") and n > 5:
        b = w[:-3]
        if (
            b in stems
            or (b + "e") in stems
            or (b.endswith("i") and (b[:-1] + "y") in stems)
            or (len(b) >= 2 and b[-1] == b[-2] and b[:-1] in stems)
        ):
            return True
    if w.endswith("ly") and n > 4:
        b = w[:-2]
        if (
            b in stems
            or (b + "e") in stems
            or (b.endswith("i") and (b[:-1] + "y") in stems)
            or (w.endswith("ally") and w[:-4] in stems)
        ):
            return True
    if w.endswith("ness") and n > 6:
        b = w[:-4]
        if b in stems or (b.endswith("i") and (b[:-1] + "y") in stems):
            return True
    if w.endswith("ment") and n > 6 and (w[:-4] in stems or (w[:-4] + "e") in stems):
        return True
    if w.endswith("ments") and n > 7 and (w[:-5] in stems or (w[:-5] + "e") in stems):
        return True
    if w.endswith("al") and n > 5 and (w[:-2] in stems or (w[:-2] + "e") in stems):
        return True
    if w.endswith("ial") and n > 6 and (w[:-3] in stems or (w[:-3] + "e") in stems or (w[:-3] + "y") in stems):
        return True
    if w.endswith("or") and n > 5 and (w[:-2] in stems or (w[:-2] + "e") in stems):
        return True
    if w.endswith("ors") and n > 6 and (w[:-3] in stems or (w[:-3] + "e") in stems):
        return True
    if w.endswith("ation") and n > 7 and (w[:-5] in stems or (w[:-5] + "e") in stems or (w[:-5] + "ate") in stems):
        return True
    if w.endswith("ations") and n > 8 and (w[:-6] in stems or (w[:-6] + "e") in stems or (w[:-6] + "ate") in stems):
        return True
    if w.endswith("able") and n > 6 and (w[:-4] in stems or (w[:-4] + "e") in stems):
        return True
    if w.endswith("ful") and n > 5 and (w[:-3] in stems or (w[:-3].endswith("i") and (w[:-4] + "y") in stems)):
        return True
    if w.endswith("less") and n > 6 and w[:-4] in stems:
        return True
    if w.endswith("ic") and n > 5 and (w[:-2] in stems or (w[:-2] + "e") in stems or (w[:-2] + "y") in stems):
        return True
    return False


def parse_aosp_wordlist(aosp_path: pathlib.Path) -> List[Tuple[int, str, str]]:
    """解析 Google AOSP LatinIME 官方 en_US_wordlist.combined(.gz)（Apache-2.0）。"""
    raw = aosp_path.read_bytes()
    text = gzip.decompress(raw).decode("utf-8", errors="ignore") if raw[:2] == b"\x1f\x8b" else raw.decode("utf-8", errors="ignore")
    items: List[Tuple[int, str, str]] = []
    pat = re.compile(r"^\s*word=([^,]+),f=(\d+)(?:,flags=([^,]*))?")
    for line in text.splitlines():
        if not line.startswith(" word="):
            continue
        m = pat.match(line)
        if not m:
            continue
        word = m.group(1).strip()
        freq = int(m.group(2))
        flags = (m.group(3) or "").strip()
        items.append((freq, word, flags))
    return items


# 不可被带撇号形式误覆盖的原生无撇号高频词（如 its != it's, were != we're, well != we'll）
NO_APOSTROPHE_COLLISION = {
    "its", "were", "well", "hell", "ill", "id", "wed", "shell", "wont", "cant",
    "shed", "he'll", "hed", "wed", "lets", "thats", "whats", "heres", "theres",
}


def build_english_records_from_aosp(
    aosp_path: pathlib.Path,
    max_words: int = 65000,
    min_len: int = 2,
    max_len: int = 16,
) -> Dict[str, _CodeRecord]:
    raw_items = parse_aosp_wordlist(aosp_path)

    # 先统计哪些纯字母无撇号词在 AOSP 中本身有可观词频，防止带撇号词抢占原生高频词（如 its / were / well / hell / shed）
    plain_freqs: Dict[str, int] = {}
    for freq, word, flags in raw_items:
        if "'" in word or not word.isascii() or not word.isalpha():
            continue
        if flags in ("nonword", "babytalk"):
            continue
        k = word.lower()
        if freq > plain_freqs.get(k, 0):
            plain_freqs[k] = freq

    best: Dict[str, Tuple[float, str]] = {}
    dropped_flags = 0
    dropped_2 = 0
    for freq, word, flags in raw_items:
        if not word.isascii():
            continue
        if flags in ("nonword", "babytalk", "offensive", "drugs"):
            dropped_flags += 1
            continue
        if "'" in word:
            # 仅允许英文常见单撇号缩略（排除所有格 's 等，除非在 SAFE_CONTRACTIONS 中）
            if word.count("'") != 1 or word.startswith("'") or word.endswith("'"):
                continue
            key = word.replace("'", "").lower()
            if not (min_len <= len(key) <= max_len and key.isalpha()):
                continue
            if key in SAFE_CONTRACTIONS:
                disp = SAFE_CONTRACTIONS[key]
                eff = max(float(freq), 135.0)
            else:
                # 若无撇号真词高频存在，绝不拿带撇号版本覆盖它
                if plain_freqs.get(key, 0) >= 65 or word.endswith("'s"):
                    continue
                disp = word
                eff = float(freq) - 6.0
        else:
            key = word.lower()
            if not (min_len <= len(key) <= max_len and key.isalpha()):
                continue
            if len(key) == 2:
                if key in VALID_2LETTER_CORE:
                    eff = float(freq)
                    disp = key
                elif key in VALID_2LETTER_ABBREV:
                    eff = min(float(freq), 108.0)
                    disp = word if word.isupper() else key
                else:
                    dropped_2 += 1
                    continue
            else:
                if key in NON_ENGLISH_NOISE:
                    dropped_flags += 1
                    continue
                eff = float(freq)
                if flags == "abbreviation":
                    eff -= 26.0
                # 仅在确实为专有名词且无小写版本时保留首字母大写，避免普通词无端大写
                disp = SAFE_CONTRACTIONS.get(key, word if (word[0].isupper() and key not in ("ok", "the", "and")) else key)

        cur = best.get(key)
        if cur is None or eff > cur[0]:
            best[key] = (eff, disp)

    # 补齐无歧义常用缩略词
    for key, disp in SAFE_CONTRACTIONS.items():
        cur = best.get(key)
        if cur is None or cur[0] < 135.0:
            best[key] = (max(cur[0] if cur else 0.0, 135.0), disp)

    # 融入 2015-2026 现代科技/开发者高频词（按 AOSP f=0..222 尺度换算到 105..148 区间）
    for key, (f_legacy, disp) in MODERN_TECH_WORDS.items():
        mapped_f = 95.0 + max(0.0, min(1.0, (f_legacy - 20000.0) / 45000.0)) * 55.0
        cur = best.get(key)
        if cur is None or mapped_f > cur[0]:
            best[key] = (mapped_f, disp)

    ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))[:max_words]
    print(
        f"[en_trie/aosp] kept={len(ranked)} (pool={len(best)}), "
        f"dropped_flags={dropped_flags}, dropped_2letter={dropped_2}"
    )
    records: Dict[str, _CodeRecord] = {}
    for rank, (key, (eff_f, display)) in enumerate(ranked):
        # 融合 AOSP 官方对数频率 f 与排名 Zipf 平滑，严格对齐中文 trie log_w 尺度（Top~4.7, 末位~0.3）
        zipf_w = 500000.0 / ((rank + 8.0) ** 1.12)
        aosp_boost = 0.85 + 0.30 * max(0.0, min(1.0, eff_f / 222.0))
        records[key] = _CodeRecord(code=key, preview=display, top_weight=zipf_w * aosp_boost, flags=0)
    return records


def parse_fscd(fscd_path: pathlib.Path) -> List[Tuple[int, str]]:
    """解析 Fcitx5 官方 FSCD0000 拼写词频二进制词典。"""
    raw = fscd_path.read_bytes()
    if len(raw) < 12 or raw[:8] != b"FSCD0000":
        raise ValueError(f"非法 FSCD 文件头: {fscd_path}")
    cnt = struct.unpack("<I", raw[8:12])[0]
    pos = 12
    items: List[Tuple[int, str]] = []
    for _ in range(cnt):
        w = struct.unpack("<H", raw[pos:pos + 2])[0]
        pos += 2
        end = raw.index(0, pos)
        word = raw[pos:end].decode("utf-8", errors="ignore")
        pos = end + 1
        items.append((w, word))
    return items


def build_english_records(
    fscd_path: pathlib.Path,
    max_words: int = 40000,
    min_len: int = 2,
    max_len: int = 16,
    moran_eng_path: Optional[pathlib.Path] = None,
) -> Dict[str, _CodeRecord]:
    raw_items = parse_fscd(fscd_path)
    stems = load_moran_english_stems(moran_eng_path)

    # 先收集清洗后的纯正英文词最高词频
    best: Dict[str, Tuple[int, str]] = {}
    dropped_2 = 0
    dropped_noise = 0
    dropped_non_en = 0
    for freq, word in raw_items:
        if not word.isascii():
            continue
        if "'" in word:
            # 仅吸收白名单无歧义缩略词，避免误覆盖 its/were/well/hell 等原生高频词
            key = word.replace("'", "").lower()
            if key in SAFE_CONTRACTIONS and min_len <= len(key) <= max_len and key.isalpha():
                cur = best.get(key)
                eff_freq = max(freq, 42000)
                if cur is None or eff_freq > cur[0]:
                    best[key] = (eff_freq, SAFE_CONTRACTIONS[key])
            continue
        key = word.lower()
        if not (min_len <= len(key) <= max_len and key.isalpha()):
            continue
        # 1) 两字母词严格白名单（彻底消灭 se/de/ar/sa/wo/ca/la/el 等 110+ 脏词）
        if len(key) == 2:
            if key in VALID_2LETTER_CORE:
                eff_freq = freq
            elif key in VALID_2LETTER_ABBREV:
                eff_freq = min(freq, 26000)
            else:
                dropped_2 += 1
                continue
        else:
            # 2) 无条件外语污染词黑名单（notre/nos/des/les/une/von/mit/gon 等）
            if key in NON_ENGLISH_NOISE:
                dropped_noise += 1
                continue
            # 3) 若提供纯净英文词干表，则叠加形态学白名单二次清洗
            if stems is not None and not is_valid_english_morph(key, stems):
                dropped_non_en += 1
                continue
            eff_freq = freq

        # 强制白名单缩略词使用带撇号自然展示（如 dont -> don't, cant -> can't）
        display = SAFE_CONTRACTIONS.get(key, key)
        if key in SAFE_CONTRACTIONS:
            eff_freq = max(eff_freq, 42000)
        cur = best.get(key)
        if cur is None or eff_freq > cur[0]:
            best[key] = (eff_freq, display)

    # 确保所有白名单缩略词均存在
    for key, disp in SAFE_CONTRACTIONS.items():
        if key not in best:
            best[key] = (42000, disp)

    # 融入精选现代科技/开发者高频词（保留已有更高频词，只补齐或适度提权）
    for key, (freq, disp) in MODERN_TECH_WORDS.items():
        cur = best.get(key)
        if cur is None or freq > cur[0]:
            best[key] = (freq, disp)

    ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))[:max_words]
    print(
        f"[en_trie] clean stats: kept={len(ranked)} (pool={len(best)}), "
        f"dropped_2letter={dropped_2}, dropped_noise={dropped_noise}, "
        f"dropped_non_en={dropped_non_en}, stems={'ON' if stems else 'OFF'}"
    )
    records: Dict[str, _CodeRecord] = {}
    for rank, (key, (_freq, display)) in enumerate(ranked):
        # Zipf 排名先验：拉平 fscd 顶部 65534~64900 的挤压区间，对齐中文 trie 的 log_w 梯度
        zipf_w = 500000.0 / ((rank + 8.0) ** 1.15)
        records[key] = _CodeRecord(code=key, preview=display, top_weight=zipf_w, flags=0)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="编译离线英文滑行前缀树 (MRTRIE01)")
    parser.add_argument(
        "--aosp",
        type=pathlib.Path,
        default=None,
        help="推荐：Google AOSP LatinIME 官方 en_US_wordlist.combined(.gz)（16 万纯正美式英语词表，Apache-2.0）",
    )
    parser.add_argument("--fscd", type=pathlib.Path, default=None, help="备选：Fcitx5 官方 en_dict.fscd 路径")
    parser.add_argument(
        "--moran-eng",
        type=pathlib.Path,
        default=None,
        help="可选（仅 --fscd 模式）：魔然 moran_english.dict.yaml 纯净英语词干白名单",
    )
    parser.add_argument("--out", type=pathlib.Path, default=M3_DIR / "assets" / "moran_en_trie.bin")
    parser.add_argument("--max-words", type=int, default=65000)
    args = parser.parse_args()

    if args.aosp is None and args.fscd is None:
        parser.error("必须指定 --aosp 或 --fscd 之一作为英文词源")

    t0 = time.perf_counter()
    if args.aosp is not None:
        records = build_english_records_from_aosp(args.aosp, max_words=args.max_words)
    else:
        records = build_english_records(
            args.fscd,
            max_words=args.max_words,
            moran_eng_path=args.moran_eng,
        )
    pack = compile_binary_trie(
        records,
        args.out,
        thumb_wx=(0.0, 0.0, 0.0),
        thumb_wy=(0.0, 0.0, 0.0),
    )

    dec = BinaryMoranTrieDecoder(args.out)
    probes = {}
    for w in ["the", "see", "note", "now", "ugly", "highly", "se", "de", "ar", "sa", "ilo", "notre", "nos", "dont", "its", "im", "github", "gboard", "cin", "years", "problems", "ok"]:
        probes[w] = dec.lookup_code(w)

    print(
        json.dumps(
            {
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "pack": pack,
                "probes": probes,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
