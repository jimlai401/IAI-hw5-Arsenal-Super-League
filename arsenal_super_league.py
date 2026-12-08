import os
import re
import sys
import json
import random
import logging
import argparse
import unicodedata

import openai
import tiktoken

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(funcName)s() - %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S",
    level=logging.WARNING,
)


def read_json(file):
    with open(file, "r", encoding="utf8") as f:
        return json.load(f)


def write_json(file, data, indent=2):
    with open(file, "w", encoding="utf8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def write_txt(file, text):
    with open(file, "w", encoding="utf8") as f:
        f.write(text)


def display_width(text):
    w = 0
    for ch in str(text):
        w += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return w


def pad_display(text, width):
    text = str(text)
    return text + (" " * max(0, width - display_width(text)))


def parse_json_object(text):
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return None


class Config:
    def __init__(self, config_file):
        abs_config = os.path.abspath(config_file)
        base_dir = os.path.dirname(abs_config)
        data = read_json(abs_config)
        self.model = data["model"]
        self.static_dir = os.path.join(base_dir, *data["static_dir"])
        self.state_dir = os.path.join(base_dir, *data["state_dir"])
        self.output_dir = os.path.join(base_dir, *data["output_dir"])
        os.makedirs(self.state_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)


class GPT:
    def __init__(self, model):
        self.model = model
        self.tokenizer = tiktoken.encoding_for_model(self.model)
        self.model_candidate_tokens = {
            "gpt-3.5-turbo": {"gpt-3.5-turbo": 4096, "gpt-3.5-turbo-16k": 16384},
            "gpt-4": {"gpt-4": 8192, "gpt-4-32k": 32768},
            "gpt-4o-mini": {"gpt-4o-mini": 128000},
            "gpt-5-nano": {"gpt-5-nano": 400000},
        }

    def get_specific_tokens_model(self, text_in, out_tokens):
        in_tokens = len(self.tokenizer.encode(text_in))
        tokens = in_tokens + out_tokens
        for candidate, max_tokens in self.model_candidate_tokens.get(self.model, {}).items():
            if max_tokens >= tokens:
                return in_tokens, candidate
        return in_tokens, ""

    def run_gpt(self, text_in, out_tokens=1400):
        _, specific_model = self.get_specific_tokens_model(text_in, out_tokens)
        if not specific_model:
            return ""
        extra_args = {}
        if specific_model.startswith("gpt-5"):
            extra_args["reasoning_effort"] = "minimal"

        for _ in range(2):
            completion = openai.ChatCompletion.create(
                model=specific_model,
                n=1,
                max_completion_tokens=out_tokens,
                messages=[{"role": "user", "content": text_in}],
                **extra_args,
            )
            out = (completion.choices[0].message.content or "").strip()
            if out:
                return out
        return ""


class State:
    def __init__(self, save_file=""):
        self.save_file = save_file
        self.lang = "en"
        self.matchday = 1
        self.max_matchdays = 7
        self.clubs = {}
        self.schedule = []
        self.starting_xi = []
        self.morale = 55
        self.confidence = 55
        self.log = []
        self.match_records = []
        self.ended = False
        self.sacked = False

    def save(self):
        data = {
            "lang": self.lang,
            "matchday": self.matchday,
            "max_matchdays": self.max_matchdays,
            "clubs": self.clubs,
            "schedule": self.schedule,
            "starting_xi": self.starting_xi,
            "morale": self.morale,
            "confidence": self.confidence,
            "log": self.log,
            "match_records": self.match_records,
            "ended": self.ended,
            "sacked": self.sacked,
        }
        write_json(self.save_file, data, indent=2)

    def load(self):
        data = read_json(self.save_file)
        for k, v in data.items():
            setattr(self, k, v)


def build_round_robin_schedule(club_names):
    """Standard Berger round-robin for 8 clubs: 7 matchdays, 4 matches each, zero byes."""
    teams = list(club_names)
    random.shuffle(teams)
    n = len(teams)
    schedule = []
    for md in range(n - 1):
        pairs = []
        for i in range(n // 2):
            t1, t2 = teams[i], teams[n - 1 - i]
            if md % 2 == 1 and i == 0:
                pairs.append([t2, t1])
            else:
                pairs.append([t1, t2])
        schedule.append(pairs)
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return schedule


def roll_match_score(home_str, away_str, edge_bonus=0.0):
    """Roll a lively, chaotic scoreline using strength, tactical edge, and variance."""
    diff = (home_str - away_str) / 10.0 + edge_bonus
    lam_h = max(0.35, min(3.8, 1.45 + 0.40 * diff))
    lam_a = max(0.35, min(3.8, 1.40 - 0.40 * diff))

    if random.random() < 0.25:
        lam_h += random.uniform(0.4, 1.1)
        lam_a += random.uniform(0.4, 1.1)

    def sample_goals(lam):
        g = 0
        for _ in range(5):
            if random.random() < (lam / 4.1):
                g += 1
        return g

    return sample_goals(lam_h), sample_goals(lam_a)


class Game:
    def __init__(self, config):
        self.state_dir = config.state_dir
        self.output_dir = config.output_dir
        self.static_clubs = read_json(os.path.join(config.static_dir, "clubs.json"))
        self.gpt = GPT(config.model)
        self.state = State()
        self.summary_file = ""
        self.max_saves = 4

    def zh(self):
        return self.state.lang == "zh"

    def t(self, en_text, zh_text):
        return zh_text if self.zh() else en_text

    def c_name(self, club_key):
        c = self.state.clubs[club_key]
        return c["name_zh"] if self.zh() else c["name_en"]

    def p_name(self, player):
        return player["name_zh"] if self.zh() else player["name_en"]

    def p_trait(self, player):
        return player["trait_zh"] if self.zh() else player["trait_en"]

    def lang_instruction(self):
        if self.zh():
            return (
                "Respond ONLY in Traditional Chinese (繁體中文, Taiwan usage). "
                "Never use Simplified Chinese. Use the exact club and player names given in the prompt."
            )
        return "Respond in clear, fun, accessible English."

    # ------------------------------------------------------------------
    # INIT & STARTUP
    # ------------------------------------------------------------------
    def init_new_season(self, lang):
        self.state.lang = lang
        clubs = {}
        for key, cdata in self.static_clubs.items():
            low, high = cdata["budget_range"]
            players = []
            for p in cdata["players"]:
                players.append({
                    "name_en": p["name_en"],
                    "name_zh": p["name_zh"],
                    "role": p["role"],
                    "icon": p.get("icon", "⚽"),
                    "trait_en": p["trait_en"],
                    "trait_zh": p["trait_zh"],
                    "status": "Fit",
                    "out_matches": 0,
                    "yellow_cards": 0,
                    "form_note": "Normal",
                    "bad_form": False,
                })
            clubs[key] = {
                "key": key,
                "name_en": cdata["name_en"],
                "name_zh": cdata["name_zh"],
                "short": cdata["short"],
                "strength": cdata.get("strength", 82),
                "budget": random.randint(low, high),
                "style_en": cdata["style_en"],
                "style_zh": cdata["style_zh"],
                "players": players,
                "P": 0, "W": 0, "D": 0, "L": 0,
                "GF": 0, "GA": 0, "Pts": 0,
            }
        self.state.clubs = clubs
        self.state.schedule = build_round_robin_schedule(list(clubs.keys()))
        self.state.starting_xi = self.auto_pick_xi("Arsenal")
        self.state.morale = 55
        self.state.confidence = 55
        self.state.log = [
            f"Season kicked off! {self.c_name('Arsenal')} starts with £{clubs['Arsenal']['budget']}M."
        ]

    def auto_pick_xi(self, club_key):
        fit = [p for p in self.state.clubs[club_key]["players"] if p["out_matches"] == 0]
        gks = [p["name_en"] for p in fit if p["role"] == "GK"][:1]
        defs = [p["name_en"] for p in fit if p["role"] == "DEF"][:4]
        mids = [p["name_en"] for p in fit if p["role"] == "MID"][:3]
        fwds = [p["name_en"] for p in fit if p["role"] == "FWD"][:3]
        xi = gks + defs + mids + fwds
        for p in fit:
            if len(xi) >= 11:
                break
            if p["name_en"] not in xi:
                xi.append(p["name_en"])
        return xi[:11]

    def run_start(self):
        print("\nChoose Language / 選擇語言:")
        print("(1) English")
        print("(2) 繁體中文 (Traditional Chinese)")
        while True:
            l_in = input("Select (1/2): ").strip()
            if l_in in ("1", "2"):
                lang = "en" if l_in == "1" else "zh"
                break

        self.state.lang = lang
        print("\n========================================================")
        print(self.t(
            "   ⚽ ARSENAL SUPER LEAGUE: CHAOS MANAGER (v4) ⚽",
            "   ⚽ 兵工廠超級聯賽：混亂總教練 (v4) ⚽"
        ))
        print("========================================================")
        print(self.t(
            "8 Clubs | 7 Matchdays | Lose 4 games = Sacked early!\n",
            "8 支豪門 | 7 輪聯賽 | 輸滿 4 場直接下課 (Game Over)！\n"
        ))

        while True:
            prompt = self.t(
                "(1) New Season\n(2) Load Saved Season\nChoose: ",
                "(1) 開啟新賽季\n(2) 讀取存檔\n請選擇: "
            )
            choice = input(prompt).strip()
            if choice in ("1", "2"):
                start_type = "new" if choice == "1" else "load"
                break

        print(self.t("\nSave Slots:", "\n存檔欄位："))
        exists = {}
        for i in range(1, self.max_saves + 1):
            sid = str(i)
            path = os.path.join(self.state_dir, f"save_{sid}.json")
            exists[sid] = os.path.exists(path)
            label = self.t("Existing Save", "舊有存檔") if exists[sid] else self.t("Empty Slot", "空白存檔")
            print(f"({sid}) {label}")

        while True:
            sid = input(self.t("\nSelect slot (1-4): ", "\n選擇欄位 (1-4): ")).strip()
            if start_type == "new" and sid in exists:
                break
            if start_type == "load" and exists.get(sid, False):
                break

        self.summary_file = os.path.join(self.output_dir, f"summary_{sid}.txt")
        save_file = os.path.join(self.state_dir, f"save_{sid}.json")
        self.state = State(save_file)

        if start_type == "new":
            self.init_new_season(lang)
            self.state.save()
        else:
            self.state.load()
            self.state.lang = lang

        self.run_loop()

    # ------------------------------------------------------------------
    # MAIN 7-MATCHDAY LOOP
    # ------------------------------------------------------------------
    def run_loop(self):
        while not self.state.ended:
            if self.state.clubs["Arsenal"]["L"] >= 4:
                self.state.sacked = True
                self.do_end()
                break
            if self.state.matchday > self.state.max_matchdays:
                self.do_end()
                break

            self.do_matchday_cycle()
            self.tick_cooldowns()
            self.state.matchday += 1
            self.state.save()

            if self.state.clubs["Arsenal"]["L"] >= 4:
                print(self.t(
                    "\n🚨 [BREAKING NEWS] 4 losses! The Arsenal Board has sacked you!",
                    "\n🚨 [突發新聞] 吞下第 4 敗！兵工廠董事會忍無可忍，宣布將你解雇！"
                ))
                self.state.sacked = True
                self.do_end()
                break

    def tick_cooldowns(self):
        for club in self.state.clubs.values():
            for p in club["players"]:
                if p["out_matches"] > 0:
                    p["out_matches"] -= 1
                    if p["out_matches"] == 0:
                        p["status"] = "Fit"
                # Clear temporary 1-match bad form after a matchday passes
                if p.get("bad_form") and random.random() < 0.7:
                    p["bad_form"] = False
                    p["form_note"] = "Normal"

    def get_arsenal_opponent(self):
        for home, away in self.state.schedule[self.state.matchday - 1]:
            if home == "Arsenal":
                return away, True
            if away == "Arsenal":
                return home, False
        return None, True

    # ------------------------------------------------------------------
    # MATCHDAY CYCLE (SPLICED ARTETA + FOCUSED NEWS + HARSH EVALUATION)
    # ------------------------------------------------------------------
    def do_matchday_cycle(self):
        md = self.state.matchday
        opp_key, is_home = self.get_arsenal_opponent()
        ars = self.state.clubs["Arsenal"]

        print("\n" + "=" * 66)
        print(self.t(
            f"  📅 MATCHDAY {md} / {self.state.max_matchdays}: {self.c_name('Arsenal')} vs {self.c_name(opp_key)}",
            f"  📅 第 {md} / {self.state.max_matchdays} 輪：{self.c_name('Arsenal')} vs {self.c_name(opp_key)}"
        ))
        venue = (
            self.t("Emirates Stadium (Home)", "酋長球場 (主場)")
            if is_home
            else self.t(f"{self.c_name(opp_key)} Stadium (Away)", f"{self.c_name(opp_key)} 主場 (客場)")
        )
        print(self.t(
            f"  🏟️ Venue: {venue} | 💰 Budget: £{ars['budget']}M | 🔥 Morale: {self.state.morale} | 💪 Confidence: {self.state.confidence}",
            f"  🏟️ 場地：{venue} | 💰 預算：£{ars['budget']}M | 🔥 士氣：{self.state.morale} | 💪 信心：{self.state.confidence}"
        ))
        print("=" * 66)

        # 1. Focused News: Arsenal Alerts + 1-3 Rival Transfers
        self.run_arsenal_alerts_and_rival_transfers(md)

        # 2. Mind-Reading Scout
        scout_report = self.run_scout(opp_key)

        # 3. Transfer Market (with Arteta Transfer Tip right above it)
        listings = self.build_transfer_listings()
        self.run_transfer_market(listings, opp_key)

        # 4. Starting XI (with Arteta Lineup Tip right above it)
        self.select_starting_xi(opp_key)

        # 5. Tactic (with Arteta Tactic Tip right above it)
        self.print_arteta_tactic_tip(opp_key, scout_report)
        tactic = input(self.t(
            "\n🗣️ Tactical Order (e.g. 'Press high, feed Saka' — or press Enter to say nothing): ",
            "\n🗣️ 賽前戰術喊話 (例如「高位逼搶多餵球給薩卡」，直接按 Enter 則無指示)："
        )).strip()

        # 6. Match + Harsh Grader + Analysis
        self.run_match_and_analysis(opp_key, is_home, venue, scout_report, tactic)
        self.simulate_other_matches(md)
        self.print_standings()
        input(self.t("\n⏎ Press Enter to continue... ", "\n⏎ 按 Enter 繼續... "))

    def run_arsenal_alerts_and_rival_transfers(self, md):
        print(self.t("\n📰 [CLUB & TRANSFER NEWS]", "\n📰 [兵工廠焦點 & 轉會快報]"))
        ars = self.state.clubs["Arsenal"]

        # Arsenal-specific grounded event (injuries, yellow card warnings, bad form, or minor boost)
        fit_ars = [p for p in ars["players"] if p["out_matches"] == 0]
        if fit_ars:
            target = random.choice(fit_ars)
            roll = random.random()
            if roll < 0.25:
                # Bad form (e.g., hungover / tired)
                target["bad_form"] = True
                target["form_note"] = self.t("⚠️ Tired (x0.6 form)", "⚠️ 狀態低迷 (x0.6)")
                alert = self.t(
                    f"  ⚠️ [ARSENAL] {self.p_name(target)} stayed up gaming all night — sluggish today (x0.6 form)!",
                    f"  ⚠️ [兵工廠快訊] {self.p_name(target)} 昨晚熬夜打電動，今天體力下滑 (戰力 x0.6)！"
                )
            elif roll < 0.45:
                # Minor training knock (out 1 match)
                target["status"] = "Injured"
                target["out_matches"] = 1
                alert = self.t(
                    f"  🚑 [ARSENAL] {self.p_name(target)} tweaked a hamstring in training (out 1 match)!",
                    f"  🚑 [兵工廠傷情] {self.p_name(target)} 訓練拉傷大腿，本場確定缺陣！"
                )
            elif roll < 0.65:
                # Yellow card accumulation warning
                target["yellow_cards"] += 1
                if target["yellow_cards"] >= 2:
                    target["status"] = "Suspended"
                    target["out_matches"] = 1
                    target["yellow_cards"] = 0
                    alert = self.t(
                        f"  🟥 [ARSENAL] {self.p_name(target)} hit the yellow-card limit and is SUSPENDED today!",
                        f"  🟥 [兵工廠紀律] {self.p_name(target)} 累積黃牌達標，本場自動停賽！"
                    )
                else:
                    target["form_note"] = self.t("🟨 On a yellow (risky)", "🟨 身背黃牌 (小心犯規)")
                    alert = self.t(
                        f"  🟨 [ARSENAL] {self.p_name(target)} is one yellow card away from a ban — careful!",
                        f"  🟨 [兵工廠警告] {self.p_name(target)} 已累積 1 張黃牌，再拿牌下場就停賽！"
                    )
            elif roll < 0.85:
                # Good merch / confidence boost
                bonus = random.randint(10, 25)
                ars["budget"] += bonus
                self.state.morale = min(100, self.state.morale + 5)
                alert = self.t(
                    f"  🌟 [ARSENAL] New away kit went viral! +£{bonus}M merch revenue & +5 Morale.",
                    f"  🌟 [兵工廠好消息] 新客場球衣賣爆！進帳 £{bonus}M 且士氣 +5。"
                )
            else:
                alert = self.t(
                    "  ✅ [ARSENAL] Calm week at London Colney — everyone is focused.",
                    "  ✅ [兵工廠日常] 訓練基地氣氛平穩，全隊專心備戰。"
                )
            print(alert)
            self.state.log.append(f"MD{md}: {alert.strip()}")

        # 1 to 3 Rival Transfers
        rivals = [k for k in self.state.clubs if k != "Arsenal"]
        num_transfers = random.randint(1, 3)
        for _ in range(num_transfers):
            seller_k, buyer_k = random.sample(rivals, 2)
            seller, buyer = self.state.clubs[seller_k], self.state.clubs[buyer_k]
            candidates = [p for p in seller["players"] if p["role"] != "GK"]
            if len(seller["players"]) > 8 and candidates and buyer["budget"] >= 50:
                moved = random.choice(candidates)
                fee = random.randint(40, min(145, buyer["budget"] - 10))
                seller["players"].remove(moved)
                buyer["players"].append(moved)
                buyer["budget"] -= fee
                seller["budget"] += fee
                msg = self.t(
                    f"  🤝 [TRANSFER] {self.c_name(buyer_k)} signed {moved['icon']} {self.p_name(moved)} from {self.c_name(seller_k)} for £{fee}M!",
                    f"  🤝 [他隊轉會] {self.c_name(buyer_k)} 花費 £{fee}M 從 {self.c_name(seller_k)} 簽下 {moved['icon']} {self.p_name(moved)}！"
                )
                print(msg)
                self.state.log.append(f"MD{md}: {msg.strip()}")

    def run_scout(self, opp_key):
        opp = self.state.clubs[opp_key]
        opp_fit = [f"{p['icon']}{self.p_name(p)}({p['role']})" for p in opp["players"] if p["out_matches"] == 0]
        opp_out = [f"{self.p_name(p)}({p['status']})" for p in opp["players"] if p["out_matches"] > 0]

        scout_prompt = (
            f"You are Arsenal's Mind-Reading Scout. Write 3 simple sentences explaining {self.c_name(opp_key)}'s plan today.\n"
            f"Style: {opp['style_zh'] if self.zh() else opp['style_en']}\n"
            f"Key players: {', '.join(opp_fit[:11])}\n"
            f"Out: {', '.join(opp_out) if opp_out else 'None'}\n"
            f"Name their #1 threat and their main weakness.\n{self.lang_instruction()}"
        )
        scout_report = self.gpt.run_gpt(scout_prompt, 1200) or self.t(
            f"{self.c_name(opp_key)} has dangerous forwards, so keep your defense tight and hit on the break.",
            f"{self.c_name(opp_key)} 前場火力很強，記得穩住後防並抓反擊！"
        )
        print(self.t("\n🔮 [MIND-READING SCOUT REPORT]", "\n🔮 [讀心術球探報告]"))
        print(f"  {scout_report}")
        return scout_report

    def build_transfer_listings(self):
        rivals = [k for k in self.state.clubs if k != "Arsenal"]
        pool = []
        for ck in rivals:
            for p in self.state.clubs[ck]["players"]:
                if len(self.state.clubs[ck]["players"]) > 7:
                    pool.append((ck, p))
        random.shuffle(pool)
        return [{"club_key": ck, "player": p, "ask": random.randint(55, 165)} for ck, p in pool[:5]]

    def run_transfer_market(self, listings, opp_key):
        ars = self.state.clubs["Arsenal"]
        market_summary = ", ".join(
            f"({i}) {self.p_name(x['player'])}[{x['player']['role']}] £{x['ask']}M"
            for i, x in enumerate(listings, 1)
        )
        # Spliced Arteta Tip #1: Transfers
        tip_prompt = (
            f"You are Mikel Arteta. In 1-2 VERY concise sentences, tell the manager which ONE of these 5 players "
            f"(or none) is worth buying with £{ars['budget']}M and roughly what price to offer.\n"
            f"Listings: {market_summary}\n{self.lang_instruction()}"
        )
        tip = self.gpt.run_gpt(tip_prompt, 800) or self.t(
            "Only bid if a star fills a weak spot at a fair price.",
            "預算有限，挑一個能補強戰力的球星出價即可，沒有喜歡就跳過。"
        )
        print(self.t("\n🧠 [ARTETA — TRANSFER TIP]", "\n🧠 [阿爾特塔 — 轉會建議]"))
        print(f"  {tip}")

        print(self.t(
            f"\n💸 [TRANSFER MARKET] (Arsenal Budget: £{ars['budget']}M)",
            f"\n💸 [轉會市場] (兵工廠預算：£{ars['budget']}M)"
        ))
        for i, item in enumerate(listings, 1):
            p = item["player"]
            print(f"  ({i}) {p['icon']} {self.p_name(p)} [{p['role']}] — {self.c_name(item['club_key'])} | £{item['ask']}M")
            print(f"      {self.p_trait(p)}")

        pick = input(self.t(
            "\nEnter 1-5 to bargain (or press Enter to skip): ",
            "\n輸入 1-5 開始議價 (直接按 Enter 跳過)："
        )).strip()
        if pick not in ("1", "2", "3", "4", "5"):
            return

        chosen = listings[int(pick) - 1]
        p = chosen["player"]
        seller_k = chosen["club_key"]
        seller = self.state.clubs[seller_k]
        ask = chosen["ask"]

        offer_str = input(self.t(
            f"💬 {self.c_name(seller_k)} asks £{ask}M for {self.p_name(p)}. Your offer (e.g. '110' or '110M', Enter to cancel): ",
            f"💬 {self.c_name(seller_k)} 對 {self.p_name(p)} 開價 £{ask}M。輸入你的出價 (例如 '110' 或 '110M'，Enter 取消)："
        )).strip()
        if not offer_str:
            return

        # Parse numeric offer reliably so high bids like 400M NEVER get rejected!
        num_match = re.search(r"(\d+)", offer_str)
        offered_fee = int(num_match.group(1)) if num_match else 0

        if offered_fee > ars["budget"]:
            print(self.t(f"  ❌ You only have £{ars['budget']}M!", f"  ❌ 你的預算只有 £{ars['budget']}M，出價超過上限！"))
            return

        if offered_fee >= ask:
            # Guaranteed acceptance when meeting or exceeding asking price!
            ars["budget"] -= offered_fee
            seller["budget"] += offered_fee
            seller["players"].remove(p)
            ars["players"].append(p)
            msg = self.t(
                f"  ✅ DEAL ACCEPTED! {self.c_name(seller_k)} happily takes £{offered_fee}M — {self.p_name(p)} joins Arsenal!",
                f"  ✅ 成交！{self.c_name(seller_k)} 爽快收下 £{offered_fee}M，{self.p_name(p)} 正式加盟兵工廠！"
            )
            print(msg)
            self.state.log.append(msg.strip())
            return

        # Below asking price: LLM judges bargaining / pitch
        neg_prompt = (
            f"{self.c_name(seller_k)} asked £{ask}M for {self.p_name(p)}. "
            f"Arsenal offered '{offer_str}' (parsed £{offered_fee}M).\n"
            f"Accept if offered_fee is at least 80% of £{ask}M or the pitch is very persuasive; otherwise reject.\n"
            f'Output ONLY JSON: {{"accepted": true_or_false, "final_fee": {offered_fee}, "reply": "1 short witty sentence"}}\n'
            f"{self.lang_instruction()}"
        )
        res = parse_json_object(self.gpt.run_gpt(neg_prompt, 800)) or {"accepted": False, "final_fee": offered_fee, "reply": "Too low!"}
        print(f"  {self.c_name(seller_k)}: {res.get('reply', '')}")
        fee = int(res.get("final_fee") or offered_fee)
        if res.get("accepted") and 0 < fee <= ars["budget"]:
            ars["budget"] -= fee
            seller["budget"] += fee
            seller["players"].remove(p)
            ars["players"].append(p)
            msg = self.t(
                f"  ✅ SIGNED! {self.p_name(p)} joins Arsenal for £{fee}M!",
                f"  ✅ 轉會成功！{self.p_name(p)} 以 £{fee}M 加盟兵工廠！"
            )
            print(msg)
            self.state.log.append(msg.strip())

    def select_starting_xi(self, opp_key):
        ars = self.state.clubs["Arsenal"]
        fit_keys = {p["name_en"] for p in ars["players"] if p["out_matches"] == 0}
        self.state.starting_xi = [n for n in self.state.starting_xi if n in fit_keys]
        for p in ars["players"]:
            if len(self.state.starting_xi) >= 11:
                break
            if p["name_en"] in fit_keys and p["name_en"] not in self.state.starting_xi:
                self.state.starting_xi.append(p["name_en"])

        # Spliced Arteta Tip #2: Lineup
        xi_summary = ", ".join(
            f"{self.p_name(p)}[{p['role']}]({'XI' if p['name_en'] in self.state.starting_xi else 'Bench'}, {p['status']}, {p['form_note']})"
            for p in ars["players"]
        )
        lineup_tip_prompt = (
            f"You are Mikel Arteta. In 1-2 VERY concise sentences, tell the manager if they should swap any injured, "
            f"bad-form, or yellow-card-risk starter in Arsenal's XI.\n"
            f"Squad: {xi_summary}\n{self.lang_instruction()}"
        )
        lineup_tip = self.gpt.run_gpt(lineup_tip_prompt, 800) or self.t(
            "Check for any bad-form or yellow-carded starters and swap in fresh bench players.",
            "注意看看先發名單裡有沒有狀態低迷或背黃牌的球員，適時跟替補輪換。"
        )
        print(self.t("\n🧠 [ARTETA — LINEUP TIP]", "\n🧠 [阿爾特塔 — 陣容建議]"))
        print(f"  {lineup_tip}")

        role_headers = [
            ("GK", self.t("🧤 GOALKEEPERS", "🧤 門將 (GK)")),
            ("DEF", self.t("🛡️ DEFENSE", "🛡️ 後衛 (DEF)")),
            ("MID", self.t("⚙️ MIDFIELD", "⚙️ 中場 (MID)")),
            ("FWD", self.t("⚔️ ATTACK", "⚔️ 前鋒 (FWD)")),
        ]

        while True:
            print(self.t("\n📋 [ARSENAL LINEUP] (⭐ = Starting XI)", "\n📋 [兵工廠大名單] (⭐ = 先發十一人)"))
            for r_code, r_title in role_headers:
                print(f"\n  --- {r_title} ---")
                for idx, p in enumerate(ars["players"], 1):
                    if p["role"] != r_code:
                        continue
                    star = "⭐" if p["name_en"] in self.state.starting_xi else "  "
                    if p["out_matches"] == 0:
                        st = self.t("✅ Fit", "✅ 健康")
                    elif p["status"] == "Suspended":
                        st = self.t(f"🟥 Red({p['out_matches']}g)", f"🟥 停賽({p['out_matches']}場)")
                    else:
                        st = self.t(f"🚑 Inj({p['out_matches']}g)", f"🚑 受傷({p['out_matches']}場)")
                    name_col = pad_display(self.p_name(p), 18)
                    st_col = pad_display(st, 13)
                    print(f"  {star} ({idx:2d}) {p['icon']} {name_col} | {st_col} | {p['form_note']}")

            cmd = input(self.t(
                "\nPress Enter to keep XI as-is, or type 'swap A B' (e.g. 'swap 13 15'): ",
                "\n直接按 Enter 維持目前先發，或輸入 'swap A B' (例如 'swap 13 15') 換人："
            )).strip()
            if not cmd:
                break
            m = re.match(r"^swap\s+(\d+)\s+(\d+)$", cmd, re.IGNORECASE)
            if m:
                a, b = int(m.group(1)) - 1, int(m.group(2)) - 1
                if 0 <= a < len(ars["players"]) and 0 <= b < len(ars["players"]):
                    pa, pb = ars["players"][a], ars["players"][b]
                    if pa["out_matches"] > 0 or pb["out_matches"] > 0:
                        print(self.t("Cannot start injured/suspended players!", "受傷或停賽球員無法先發！"))
                        continue
                    in_a = pa["name_en"] in self.state.starting_xi
                    in_b = pb["name_en"] in self.state.starting_xi
                    if in_a and not in_b:
                        self.state.starting_xi[self.state.starting_xi.index(pa["name_en"])] = pb["name_en"]
                        print(f"  🔄 {self.p_name(pa)} ↔ {self.p_name(pb)}")
                    elif in_b and not in_a:
                        self.state.starting_xi[self.state.starting_xi.index(pb["name_en"])] = pa["name_en"]
                        print(f"  🔄 {self.p_name(pb)} ↔ {self.p_name(pa)}")
                    else:
                        print(self.t("Pick one ⭐ starter and one bench player.", "請選一位 ⭐ 先發和一位替補球員交換。"))
                    continue
            print(self.t("Invalid input.", "格式錯誤，請輸入 swap A B 或直接按 Enter。"))

    def print_arteta_tactic_tip(self, opp_key, scout_report):
        # Spliced Arteta Tip #3: Tactic
        tip_prompt = (
            f"You are Mikel Arteta. Based on this scout report for {self.c_name(opp_key)}, give ONE concise "
            f"1-sentence tactical instruction the manager should type for the players.\n"
            f"Scout Report: {scout_report}\n{self.lang_instruction()}"
        )
        tip = self.gpt.run_gpt(tip_prompt, 800) or self.t(
            "Stay compact at the back and attack their weak flank.",
            "防守站穩陣型，抓準對方的邊路空檔打反擊。"
        )
        print(self.t("\n🧠 [ARTETA — TACTIC TIP]", "\n🧠 [阿爾特塔 — 戰術建議]"))
        print(f"  {tip}")

    def run_match_and_analysis(self, opp_key, is_home, venue, scout_report, tactic):
        ars = self.state.clubs["Arsenal"]
        opp = self.state.clubs[opp_key]
        xi_players = [p for p in ars["players"] if p["name_en"] in self.state.starting_xi]

        # Hard Positional & Form Audit in Python (so putting a striker in goal REALLY hurts!)
        gk_count = sum(1 for p in xi_players if p["role"] == "GK")
        def_count = sum(1 for p in xi_players if p["role"] == "DEF")
        bad_form_count = sum(1 for p in xi_players if p.get("bad_form"))

        formation_penalty = 0.0
        formation_notes = []
        if gk_count == 0:
            formation_penalty -= 2.8
            formation_notes.append("DISASTER: No Goalkeeper in Starting XI! An outfield player is forced in goal!")
        if def_count < 3:
            formation_penalty -= 1.0
            formation_notes.append(f"Understaffed defense (only {def_count} defenders).")
        if bad_form_count > 0:
            formation_penalty -= 0.45 * bad_form_count
            formation_notes.append(f"{bad_form_count} starter(s) in bad form (x0.6).")

        xi_text = "\n".join(
            f"- {self.p_name(p)} ({p['role']}) | {self.p_trait(p)} | Form: {p['form_note']}"
            for p in xi_players
        )
        effective_tactic = tactic if tactic else "NONE (Manager said nothing / skipped tactics)."

        # Harsh Tactical Grader LLM
        grade_prompt = (
            f"You are a HARSH, strict football tactical judge evaluating Arsenal vs {self.c_name(opp_key)}.\n"
            f"Manager Tactic: '{effective_tactic}'\n"
            f"Formation Audit: {'; '.join(formation_notes) if formation_notes else 'Balanced formation.'}\n"
            f"Opponent Scout Report: {scout_report}\n\n"
            f"STRICT GRADING RULES:\n"
            f"- If tactic is violent/illegal/nonsensical (e.g. 'Kill Haaland', 'foul everyone') OR Formation Audit says DISASTER -> 'disaster'.\n"
            f"- If tactic is NONE (skipped) -> 'slight_disadvantage'.\n"
            f"- If tactic is generic ('win the game', 'play good') -> 'even'.\n"
            f"- ONLY give 'slight_advantage' or 'big_advantage' if the tactic specifically counters the scout report AND formation is balanced!\n"
            f'Output ONLY JSON: {{"edge": "big_advantage|slight_advantage|even|slight_disadvantage|disaster", "reason": "1 short blunt sentence"}}'
        )
        grade = parse_json_object(self.gpt.run_gpt(grade_prompt, 1000)) or {"edge": "slight_disadvantage", "reason": "Uninspired setup."}
        edge = grade.get("edge", "even")
        if gk_count == 0:
            edge = "disaster"

        edge_map = {
            "big_advantage": 1.3,
            "slight_advantage": 0.6,
            "even": 0.0,
            "slight_disadvantage": -0.7,
            "disadvantage": -1.3,
            "disaster": -2.5,
        }
        tactic_bonus = edge_map.get(edge, 0.0)
        morale_bonus = ((self.state.morale + self.state.confidence) - 115) / 85.0
        home_bonus = 0.2 if is_home else -0.25
        # -0.25 baseline difficulty offset so Super League rivals feel tough!
        total_bonus = tactic_bonus + formation_penalty + morale_bonus + home_bonus - 0.25

        ag, og = roll_match_score(ars.get("strength", 80), opp.get("strength", 85), edge_bonus=total_bonus)

        # Match Engine LLM
        opp_fit = [f"{self.p_name(p)}({p['role']})" for p in opp["players"] if p["out_matches"] == 0]
        match_prompt = (
            f"Narrate an exciting 5-sentence match commentary for {self.c_name('Arsenal')} vs {self.c_name(opp_key)} ({venue}).\n"
            f"OFFICIAL FINAL SCORE: {self.c_name('Arsenal')} {ag} - {og} {self.c_name(opp_key)}.\n"
            f"Tactical Verdict: {edge} ({grade.get('reason')}).\n"
            f"Formation Notes: {'; '.join(formation_notes) if formation_notes else 'Normal XI'}\n"
            f"Manager Tactic: '{effective_tactic}'\n"
            f"Arsenal XI (ONLY these players can score/get cards):\n{xi_text}\n"
            f"{self.c_name(opp_key)} Players: {', '.join(opp_fit[:11])}\n\n"
            f"If verdict is 'disaster' (like no GK or violent tactic), explicitly roast the chaos (e.g. red card or comical goals conceded)!\n"
            f"{self.lang_instruction()}"
        )
        commentary = self.gpt.run_gpt(match_prompt, 1400) or self.t(
            f"Final whistle: {self.c_name('Arsenal')} {ag} - {og} {self.c_name(opp_key)}!",
            f"終場哨響：{self.c_name('Arsenal')} {ag} - {og} {self.c_name(opp_key)}！"
        )
        print(self.t("\n⚽ [MATCH HIGHLIGHTS]", "\n⚽ [比賽精華實況]"))
        print(commentary)

        # Referee / Auditor LLM (higher red-card chance if disaster tactic!)
        valid_names = ", ".join(self.p_name(p) for p in xi_players)
        audit_prompt = (
            f"Check this match commentary for any Arsenal red card or injury.\n"
            f"Valid Arsenal XI: {valid_names}\nCommentary:\n{commentary}\n\n"
            f'Output ONLY JSON: {{"red_card_player": "name or null", "injured_player": "name or null"}}'
        )
        parsed = parse_json_object(self.gpt.run_gpt(audit_prompt, 800)) or {}
        for field, st_label, out_n in [("red_card_player", "Suspended", 1), ("injured_player", "Injured", 2)]:
            target = parsed.get(field)
            if target:
                for p in xi_players:
                    if str(target).lower() in p["name_en"].lower() or str(target) in p["name_zh"]:
                        p["status"] = st_label
                        p["out_matches"] = out_n
                        print(self.t(
                            f"  ⚠️ {self.p_name(p)} is {st_label} ({out_n} match)!",
                            f"  ⚠️ {self.p_name(p)} {st_label}（缺陣 {out_n} 場）！"
                        ))

        # Post-Game Analysis LLM
        analysis_prompt = (
            f"Give a blunt, 3-bullet Post-Game Analysis for {self.c_name('Arsenal')} ({ag}-{og} vs {self.c_name(opp_key)}):\n"
            f"- What worked\n- What failed (mention formation mistakes/bad-form starters if any: {'; '.join(formation_notes)})\n"
            f"- Verdict on Manager Call (Tactic: '{effective_tactic}', Grade: {edge})\n"
            f"Commentary: {commentary}\n{self.lang_instruction()}"
        )
        analysis = self.gpt.run_gpt(analysis_prompt, 1200) or self.t(
            f"- Score: {ag}-{og}.\n- Tactical grade: {edge}.\n- Adjust your XI before next match.",
            f"- 比數：{ag}-{og}。\n- 戰術評價：{edge}。\n- 下輪前記得調整先發。"
        )
        print(self.t("\n📊 [POST-GAME ANALYSIS]", "\n📊 [賽後戰術復盤]"))
        print(analysis)

        self.record_match_result("Arsenal", opp_key, ag, og)
        if ag > og:
            prize, merch = 25, 12 + (self.state.morale // 10)
            self.state.morale = min(100, self.state.morale + 12)
            self.state.confidence = min(100, self.state.confidence + 15)
            res_tag = self.t("WIN", "勝")
        elif ag == og:
            prize, merch = 10, 8 + (self.state.morale // 15)
            self.state.morale = min(100, self.state.morale + 2)
            self.state.confidence = min(100, self.state.confidence + 2)
            res_tag = self.t("DRAW", "平")
        else:
            prize, merch = 5, 5 + (self.state.morale // 20)
            self.state.morale = max(0, self.state.morale - 14)
            self.state.confidence = max(0, self.state.confidence - 16)
            res_tag = self.t("LOSS", "敗")

        ars["budget"] += prize + merch
        print(self.t(
            f"\n🏁 FINAL: {self.c_name('Arsenal')} {ag} - {og} {self.c_name(opp_key)} ({res_tag}) | +£{prize+merch}M",
            f"\n🏁 終場：{self.c_name('Arsenal')} {ag} - {og} {self.c_name(opp_key)} ({res_tag}) | 收入 +£{prize+merch}M"
        ))

        rec = f"MD{self.state.matchday}: {self.c_name('Arsenal')} {ag}-{og} {self.c_name(opp_key)} ({res_tag})"
        self.state.log.append(rec)
        self.state.match_records.append(rec)

    def simulate_other_matches(self, md):
        print(self.t("\n🌍 [OTHER SUPER LEAGUE RESULTS]", "\n🌍 [其他焦點戰報]"))
        for home, away in self.state.schedule[md - 1]:
            if "Arsenal" in (home, away):
                continue
            hs = self.state.clubs[home].get("strength", 85)
            as_ = self.state.clubs[away].get("strength", 85)
            hg, ag = roll_match_score(hs, as_, edge_bonus=0.2)
            self.record_match_result(home, away, hg, ag)
            self.state.clubs[home]["budget"] += 15 if hg > ag else 8
            self.state.clubs[away]["budget"] += 15 if ag > hg else 8
            print(f"  {self.c_name(home)} {hg} - {ag} {self.c_name(away)}")

    def record_match_result(self, home, away, hg, ag):
        hc, ac = self.state.clubs[home], self.state.clubs[away]
        hc["P"] += 1
        ac["P"] += 1
        hc["GF"] += hg
        hc["GA"] += ag
        ac["GF"] += ag
        ac["GA"] += hg
        if hg > ag:
            hc["W"] += 1
            hc["Pts"] += 3
            ac["L"] += 1
        elif hg < ag:
            ac["W"] += 1
            ac["Pts"] += 3
            hc["L"] += 1
        else:
            hc["D"] += 1
            ac["D"] += 1
            hc["Pts"] += 1
            ac["Pts"] += 1

    def get_sorted_standings(self):
        return sorted(
            self.state.clubs.values(),
            key=lambda c: (c["Pts"], c["GF"] - c["GA"], c["GF"]),
            reverse=True,
        )

    def print_standings(self):
        table = self.get_sorted_standings()
        print(self.t("\n🏆 --- SUPER LEAGUE STANDINGS ---", "\n🏆 --- 超級聯賽積分榜 ---"))
        header = f"{'#':<3}{pad_display('Club', 18)}{'P':>3}{'W':>3}{'D':>3}{'L':>3}{'GD':>5}{'Pts':>5}{'Budget':>9}"
        print(header)
        for i, c in enumerate(table, 1):
            gd = c["GF"] - c["GA"]
            you = " ⬅️ YOU" if c["key"] == "Arsenal" else ""
            cname_col = pad_display(self.c_name(c["key"]), 18)
            print(f"{i:<3}{cname_col}{c['P']:>3}{c['W']:>3}{c['D']:>3}{c['L']:>3}{gd:>5}{c['Pts']:>5}  £{c['budget']:>3}M{you}")

    # ------------------------------------------------------------------
    # END OF SEASON REVIEW (Journalist -> Fact-Checker)
    # ------------------------------------------------------------------
    def do_end(self):
        table = self.get_sorted_standings()
        ars_rank = next(i for i, c in enumerate(table, 1) if c["key"] == "Arsenal")
        table_text = "\n".join(
            f"{i}. {self.c_name(c['key'])} - {c['Pts']} pts ({c['W']}W-{c['D']}D-{c['L']}L, GD {c['GF']-c['GA']})"
            for i, c in enumerate(table, 1)
        )
        if self.state.sacked:
            status_note = self.t("SACKED EARLY AFTER 4 LOSSES!", "吞下 4 敗提前下課！")
        elif ars_rank == 1:
            status_note = self.t("SUPER LEAGUE CHAMPIONS!", "超級聯賽總冠軍！")
        else:
            status_note = self.t(f"Finished #{ars_rank} in the Super League.", f"以第 {ars_rank} 名結束賽季。")

        print(f"\n==================== {status_note} ====================")
        self.print_standings()

        facts = (
            f"Outcome: {status_note}\n"
            f"Final Standings:\n{table_text}\n\n"
            f"Match Results:\n" + "\n".join(self.state.match_records) + "\n\n"
            f"Season Log:\n" + "\n".join(self.state.log)
        )

        draft_prompt = (
            f"Write an entertaining end-of-season football magazine review (12-15 sentences) of Arsenal's campaign, "
            f"highlighting key transfers, funny alerts, and pundit reactions.\n\n{facts}\n\n{self.lang_instruction()}"
        )
        draft = self.gpt.run_gpt(draft_prompt, 1800) or facts

        verify_prompt = (
            f"Fact-check this Season Review draft against the TRUE FACTS below. Fix any wrong scores or standings "
            f"while keeping the fun tone. Output only the final corrected review.\n\n"
            f"TRUE FACTS:\n{facts}\n\nDRAFT:\n{draft}\n\n{self.lang_instruction()}"
        )
        final_review = self.gpt.run_gpt(verify_prompt, 1800) or draft

        full_output = f"=== ARSENAL SUPER LEAGUE: SEASON REVIEW ===\n{status_note}\n\n{table_text}\n\n{final_review}\n"
        write_txt(self.summary_file, full_output)
        print(f"\n{full_output}")
        print(self.t(f"Saved Season Review to {self.summary_file}", f"賽季總結已儲存至 {self.summary_file}"))

        self.state.ended = True
        self.state.save()


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_config = os.path.join(script_dir, "game_config.json")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default=default_config)
    args = parser.parse_args()

    openai.api_key = input("OpenAI API Key: ").strip()
    config = Config(args.config_file)
    game = Game(config)
    game.run_start()


if __name__ == "__main__":
    main()
    sys.exit()
